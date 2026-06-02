"""MiniCPM-o adapter for open OmniHalluc-L inference."""

from __future__ import annotations

from .base import *  # noqa: F403

class MiniCPMAdapter(BaseAdapter):
    kind = "minicpm"

    def __init__(self, args: argparse.Namespace):
        os.environ["MAX_NUM_FRAMES"] = str(args.max_video_frames)
        super().__init__(args)
        import numpy as np  # noqa: F401
        import PIL.Image  # noqa: F401
        from minicpmo.utils import get_video_duration, get_video_frame_audio_segments
        from transformers import AutoModel

        self.get_video_duration = get_video_duration
        self.get_video_frame_audio_segments = get_video_frame_audio_segments
        self.model = AutoModel.from_pretrained(
            str(args.model_path),
            trust_remote_code=True,
            attn_implementation="sdpa",
            torch_dtype=torch.bfloat16,
            init_vision=True,
            init_audio=True,
            init_tts=False,
        ).eval().cuda()
        self.model.prepare_processor()
        self._tokenizer = self.model.processor.tokenizer
        self.setup_tokens()
        self.minicpm_decode_mode = str(getattr(args, "minicpm_decode_mode", "forced_logits") or "forced_logits")
        self.minicpm_baseline_mode = str(getattr(args, "minicpm_baseline_mode", "av") or "av")
        self.minicpm_forced_tts_template = str(
            getattr(args, "minicpm_forced_tts_template", "auto") or "auto"
        )
        self.minicpm_prompt_layout = str(getattr(args, "minicpm_prompt_layout", "omni_concat") or "omni_concat")
        self.minicpm_stack_frames = max(1, int(getattr(args, "minicpm_stack_frames", 1) or 1))
        self.minicpm_max_slice_nums = max(1, int(getattr(args, "minicpm_max_slice_nums", 1) or 1))
        self.minicpm_resize_long_edge = max(0, int(getattr(args, "minicpm_resize_long_edge", 0) or 0))
        self.minicpm_audio_adjust_length = bool(getattr(args, "minicpm_audio_adjust_length", False))
        self.minicpm_audio_parts_mode = str(getattr(args, "minicpm_audio_parts_mode", "native") or "native")
        self.media_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.media_lock = threading.RLock()
        self.input_cache: OrderedDict[tuple[str, str, str, str], tuple[Any, dict[str, Any]]] = OrderedDict()
        self.input_cache_lock = threading.RLock()

    @property
    def tokenizer(self):
        return self._tokenizer

    def clear_media_cache(self) -> None:
        max_items = max(1, int(self.args.media_cache_videos))
        if int(self.args.prefetch_workers) > 0:
            max_items = max(max_items, int(self.args.prefetch_workers) + 1)
        while len(self.media_cache) > max_items:
            self.media_cache.popitem(last=False)

    def video_path(self, sample: dict[str, Any]) -> str:
        return str(Path(self.args.video_dir) / f"{sample['video_id']}.mp4")

    def _uniform_audio_segments(self, path: str, n_segments: int, sr: int = 16000) -> list[Any]:
        import numpy as np

        if n_segments <= 0:
            return []
        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
        proc = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-i",
                path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sr),
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-",
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed while decoding MiniCPM audio fallback for {path}: "
                f"{proc.stderr.decode(errors='ignore')[:300]}"
            )
        wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        if wav.size == 0:
            return [np.zeros(sr // 10, dtype=np.float32) for _ in range(n_segments)]
        cuts = np.linspace(0, wav.shape[0], n_segments + 1).round().astype(int)
        min_samples = max(1, sr // 10)
        segments = []
        for idx in range(n_segments):
            seg = wav[cuts[idx] : cuts[idx + 1]]
            if seg.shape[0] < min_samples:
                seg = np.pad(seg, (0, min_samples - seg.shape[0]))
            segments.append(np.ascontiguousarray(seg, dtype=np.float32))
        return segments

    def media_for(self, sample: dict[str, Any]) -> dict[str, Any]:
        vid = sample["video_id"]
        with self.media_lock:
            if vid in self.media_cache:
                self.media_cache.move_to_end(vid)
                return self.media_cache[vid]
        media_start = time.time()
        path = self.video_path(sample)
        frames, audios, stacked_frames = self.get_video_frame_audio_segments(
            path,
            stack_frames=self.minicpm_stack_frames,
            use_ffmpeg=True,
            adjust_audio_length=self.minicpm_audio_adjust_length,
            use_audio=True,
        )
        duration = float(self.get_video_duration(path))
        audios = audios or []
        stacked_frames = stacked_frames or []
        audio_segment_fallback = False
        audio_fallback_reason = ""
        if audios and frames:
            sr = 16000
            too_long = any(len(audio) > 30 * sr for audio in audios)
            count_mismatch = len(audios) != len(frames)
            if count_mismatch or too_long:
                audio_segment_fallback = True
                audio_fallback_reason = (
                    f"len_audios={len(audios)} len_frames={len(frames)} "
                    f"too_long={too_long}"
                )
                audios = self._uniform_audio_segments(path, len(frames), sr=sr)
        item = {
            "video_path": path,
            "frames": frames,
            "audios": audios,
            "stacked_frames": stacked_frames,
            "duration": duration,
            "n_frames": len(frames),
            "n_stacked_frames": sum(1 for frame in stacked_frames if frame is not None),
            "audio_segment_fallback": audio_segment_fallback,
            "audio_fallback_reason": audio_fallback_reason,
            "audio_segment_max_sec": max((len(audio) / 16000.0 for audio in audios), default=0.0),
            "media_load_time_sec": time.time() - media_start,
        }
        with self.media_lock:
            if vid in self.media_cache:
                self.media_cache.move_to_end(vid)
                return self.media_cache[vid]
            self.media_cache[vid] = item
            self.clear_media_cache()
        return item

    def _resize_image_for_processor(self, image: Any, meta: dict[str, Any]) -> Any:
        if not self.minicpm_resize_long_edge:
            return image
        try:
            import PIL.Image
        except Exception:
            return image
        if not isinstance(image, PIL.Image.Image):
            return image
        width, height = image.size
        long_edge = max(width, height)
        meta["minicpm_original_frame_width_max"] = max(
            int(meta.get("minicpm_original_frame_width_max", 0)), int(width)
        )
        meta["minicpm_original_frame_height_max"] = max(
            int(meta.get("minicpm_original_frame_height_max", 0)), int(height)
        )
        if long_edge <= self.minicpm_resize_long_edge:
            return image
        scale = float(self.minicpm_resize_long_edge) / float(long_edge)
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        resampling = getattr(PIL.Image, "Resampling", PIL.Image).LANCZOS
        meta["minicpm_resized_frame_count"] = int(meta.get("minicpm_resized_frame_count", 0)) + 1
        meta["minicpm_resized_frame_width_max"] = max(
            int(meta.get("minicpm_resized_frame_width_max", 0)), int(new_size[0])
        )
        meta["minicpm_resized_frame_height_max"] = max(
            int(meta.get("minicpm_resized_frame_height_max", 0)), int(new_size[1])
        )
        return image.resize(new_size, resampling)

    def input_cache_key(
        self,
        sample: dict[str, Any],
        mode: str,
        prompt: str,
        perturb: tuple[str, dict[str, Any]] | None,
    ) -> tuple[str, str, str, str]:
        return (
            sample["sample_id"],
            mode,
            prompt,
            json.dumps(perturb, sort_keys=True) if perturb else "",
        )

    def clear_input_cache(self) -> None:
        max_samples = max(1, int(self.args.prefetch_workers) + 1)
        sample_order: list[str] = []
        for key in self.input_cache:
            sid = key[0]
            if sid not in sample_order:
                sample_order.append(sid)
        while len(sample_order) > max_samples:
            drop_sid = sample_order.pop(0)
            for key in [k for k in self.input_cache if k[0] == drop_sid]:
                self.input_cache.pop(key, None)

    def _system_message(self) -> tuple[dict[str, Any] | None, str]:
        system_mode = str(getattr(self.args, "minicpm_system_mode", "plain") or "plain")
        if system_mode == "none":
            return None, system_mode
        if system_mode == "official_omni":
            return self.model.get_sys_prompt(ref_audio=None, mode="omni", language="en"), system_mode
        if system_mode == "official_default":
            return self.model.get_sys_prompt(ref_audio=None, mode="default", language="en"), system_mode
        return {"role": "system", "content": ["You are a helpful assistant."]}, system_mode

    def _run_minicpm_generate(self, sample: dict[str, Any], method: str, start: float) -> dict[str, Any]:
        import numpy as np

        prompt = self.final_question(sample)
        mode = str(getattr(self, "minicpm_baseline_mode", "av")) if method == "baseline" else "t"
        contents_start = time.time()
        contents, meta = self._contents(sample, mode, prompt, None)
        contents_elapsed = time.time() - contents_start
        sys_msg, system_mode = self._system_message()
        has_audio = any(isinstance(x, np.ndarray) for x in contents)
        tts_mode = str(getattr(self.args, "minicpm_generate_tts_template", "auto") or "auto")
        if tts_mode == "never":
            use_tts_template = False
        elif tts_mode == "always":
            use_tts_template = bool(has_audio)
        else:
            use_tts_template = bool(has_audio)
        meta["minicpm_system_mode"] = system_mode
        meta["minicpm_use_tts_template"] = bool(use_tts_template)
        meta["minicpm_generate_tts_template_mode"] = tts_mode
        meta["minicpm_decode_mode"] = "generate"
        answer_parser = str(getattr(self.args, "minicpm_answer_parser", "strict") or "strict")
        enable_thinking = bool(getattr(self.args, "minicpm_enable_thinking", False))
        max_new_tokens = int(getattr(self.args, "minicpm_generate_max_new_tokens", 8) or 8)
        meta["minicpm_answer_parser"] = answer_parser
        meta["minicpm_enable_thinking"] = enable_thinking
        meta["minicpm_generate_max_new_tokens"] = max_new_tokens
        num_beams = int(getattr(self.args, "minicpm_generate_num_beams", 3) or 3)
        do_sample = bool(getattr(self.args, "minicpm_generate_do_sample", False))
        temperature = float(getattr(self.args, "minicpm_generate_temperature", 0.7) or 0.7)
        top_p = float(getattr(self.args, "minicpm_generate_top_p", 0.8) or 0.8)
        meta["minicpm_baseline_mode"] = self.minicpm_baseline_mode
        meta["minicpm_prompt_layout"] = self.minicpm_prompt_layout
        meta["minicpm_stack_frames"] = self.minicpm_stack_frames
        meta["minicpm_max_slice_nums"] = self.minicpm_max_slice_nums
        meta["minicpm_resize_long_edge"] = self.minicpm_resize_long_edge
        meta["minicpm_audio_adjust_length"] = self.minicpm_audio_adjust_length
        meta["minicpm_generate_num_beams"] = num_beams
        meta["minicpm_generate_do_sample"] = do_sample
        meta["minicpm_generate_temperature"] = temperature
        meta["minicpm_generate_top_p"] = top_p
        meta["minicpm_contents_time_sec"] = round(contents_elapsed, 6)
        generate_start = time.time()
        msgs = [{"role": "user", "content": contents}]
        if sys_msg is not None:
            msgs.insert(0, sys_msg)
        answer = self.model.chat(
            msgs=msgs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            num_beams=num_beams,
            temperature=temperature,
            top_p=top_p,
            max_inp_length=self.context_limit,
            use_image_id=False,
            max_slice_nums=self.minicpm_max_slice_nums,
            use_tts_template=bool(use_tts_template),
            enable_thinking=enable_thinking,
            generate_audio=False,
            omni_mode=bool(has_audio),
        )
        meta["minicpm_generate_time_sec"] = round(time.time() - generate_start, 6)
        if isinstance(answer, list):
            answer = answer[0] if answer else ""
        raw_answer = str(answer)
        parsed_answer = extract_generated_yesno(raw_answer, answer_parser)
        result = self.base_result(
            sample,
            method,
            raw_answer,
            time.time() - start,
            meta,
            normalized_pred=parsed_answer,
        )
        result["decode_mode"] = "official_chat_generate"
        return result

    def _prepare_inputs_cpu(
        self,
        sample: dict[str, Any],
        mode: str,
        prompt: str,
        perturb: tuple[str, dict[str, Any]] | None,
    ) -> tuple[Any, dict[str, Any]]:
        import numpy as np
        import PIL.Image
        from copy import deepcopy

        prepare_start = time.time()
        contents_start = time.time()
        contents, meta = self._contents(sample, mode, prompt, perturb)
        meta["minicpm_contents_time_sec"] = round(time.time() - contents_start, 6)
        sys_msg, system_mode = self._system_message()
        msgs = [{"role": "user", "content": contents}]
        if sys_msg is not None:
            msgs.insert(0, sys_msg)
        copy_msgs = deepcopy(msgs)
        images = []
        audios = []
        audio_parts = []
        for i, msg in enumerate(copy_msgs):
            cur = []
            msg_has_audio = False
            content = msg["content"] if isinstance(msg["content"], list) else [msg["content"]]
            for item in content:
                if isinstance(item, PIL.Image.Image):
                    images.append(item)
                    cur.append("<image>./</image>")
                elif isinstance(item, np.ndarray):
                    audios.append(item)
                    msg_has_audio = True
                    audio_parts.append(i)
                    cur.append("<audio>./</audio>")
                elif isinstance(item, str):
                    cur.append(item)
            msg["content"] = self._content_joiner(msg_has_audio).join(cur)
        use_tts_template = self._forced_use_tts_template(bool(audios))
        template_start = time.time()
        prompt_text = self.tokenizer.apply_chat_template(
            copy_msgs,
            tokenize=False,
            add_generation_prompt=True,
            # Follow MiniCPM's official omni path for any multimodal input.
            # The model's own chat examples use the TTS template for omni/video
            # inference; only pure-text inputs should stay on the plain text
            # assistant template.
            use_tts_template=use_tts_template,
            enable_thinking=False,
        )
        meta["minicpm_chat_template_time_sec"] = round(time.time() - template_start, 6)
        answer_prefix = str(getattr(self.args, "assistant_answer_prefix", "") or "")
        if answer_prefix and not use_tts_template:
            prompt_text += answer_prefix
            meta["assistant_answer_prefix"] = answer_prefix
        elif answer_prefix:
            meta["assistant_answer_prefix"] = answer_prefix
            meta["assistant_answer_prefix_ignored_for_tts_template"] = True
        meta["minicpm_system_mode"] = system_mode
        meta["minicpm_use_tts_template"] = bool(use_tts_template)
        meta["minicpm_forced_tts_template_mode"] = self.minicpm_forced_tts_template
        meta["minicpm_prompt_layout"] = self.minicpm_prompt_layout
        meta["minicpm_baseline_mode"] = self.minicpm_baseline_mode
        meta["minicpm_stack_frames"] = self.minicpm_stack_frames
        meta["minicpm_max_slice_nums"] = self.minicpm_max_slice_nums
        meta["minicpm_resize_long_edge"] = self.minicpm_resize_long_edge
        meta["minicpm_audio_adjust_length"] = self.minicpm_audio_adjust_length
        meta["minicpm_audio_parts_mode"] = self.minicpm_audio_parts_mode
        # Do not pass audio_parts here.  MiniCPM's processor merges all audio
        # segments from the same message when audio_parts is supplied, but the
        # prompt still contains one <audio> placeholder per interleaved segment.
        # That leaves most audio placeholders without corresponding audio
        # embeddings.  Leaving audio_parts=None preserves the native interleaved
        # frame/audio layout with one embedding span per placeholder.
        processor_start = time.time()
        inputs = self.model.processor(
            [prompt_text],
            [images],
            [audios],
            [audio_parts] if self.minicpm_audio_parts_mode == "merge" else None,
            max_slice_nums=self.minicpm_max_slice_nums,
            use_image_id=False,
            stream_input=False,
            return_tensors="pt",
            max_length=None,
            sampling_rate=16000,
        )
        meta["minicpm_processor_time_sec"] = round(time.time() - processor_start, 6)
        if "image_sizes" in inputs:
            inputs.pop("image_sizes")
        seq_len = int(inputs["input_ids"].shape[-1])
        meta["context_tokens"] = seq_len
        audio_bounds = inputs.get("audio_bounds") or []
        audio_feature_lens = inputs.get("audio_feature_lens") or []
        try:
            audio_bounds_count = int(len(audio_bounds[0])) if len(audio_bounds) > 0 else 0
        except TypeError:
            audio_bounds_count = 0
        if isinstance(audio_feature_lens, list) and audio_feature_lens:
            first_lens = audio_feature_lens[0]
            if hasattr(first_lens, "numel"):
                audio_feature_chunks = int(first_lens.numel())
            else:
                audio_feature_chunks = int(len(first_lens))
        else:
            audio_feature_chunks = 0
        meta["audio_bounds_count"] = audio_bounds_count
        meta["audio_feature_chunks"] = audio_feature_chunks
        meta["audio_parts_merge"] = False
        if audios and audio_bounds_count != audio_feature_chunks:
            raise RuntimeError(
                "MiniCPM audio placeholder/feature mismatch: "
                f"bounds={audio_bounds_count}, chunks={audio_feature_chunks}"
            )
        if seq_len > self.context_limit:
            raise ContextLimitError(f"MiniCPM context {seq_len} exceeds limit {self.context_limit}")
        meta["minicpm_prepare_inputs_time_sec"] = round(time.time() - prepare_start, 6)
        return inputs, meta

    def _get_prepared_inputs(
        self,
        sample: dict[str, Any],
        mode: str,
        prompt: str,
        perturb: tuple[str, dict[str, Any]] | None,
    ) -> tuple[Any, dict[str, Any]]:
        key = self.input_cache_key(sample, mode, prompt, perturb)
        with self.input_cache_lock:
            cached = self.input_cache.pop(key, None)
        if cached is not None:
            inputs, meta = cached
            return inputs, dict(meta)
        return self._prepare_inputs_cpu(sample, mode, prompt, perturb)

    def _store_prepared_inputs(
        self,
        sample: dict[str, Any],
        mode: str,
        prompt: str,
        perturb: tuple[str, dict[str, Any]] | None,
    ) -> None:
        key = self.input_cache_key(sample, mode, prompt, perturb)
        with self.input_cache_lock:
            if key in self.input_cache:
                return
        prepared = self._prepare_inputs_cpu(sample, mode, prompt, perturb)
        with self.input_cache_lock:
            if key not in self.input_cache:
                self.input_cache[key] = prepared
                self.clear_input_cache()

    def prefetch_sample(self, sample: dict[str, Any]) -> None:
        self.media_for(sample)
        final_prompt = self.final_question(sample)
        tasks: list[tuple[str, str, tuple[str, dict[str, Any]] | None]] = [
            ("av", final_prompt, None),
            ("av_probe", "Question: " + sample["raw_question"] + "\n" + MODALITY_PROMPT, None),
            ("v", final_prompt, None),
            ("a", final_prompt, None),
            ("t", final_prompt, None),
        ]
        for perturb in PERTURBATIONS.values():
            tasks.append(("av_audio_pert", final_prompt, perturb))
        for mode, prompt, perturb in tasks:
            self._store_prepared_inputs(sample, mode, prompt, perturb)

    def prefetch_sample_for_methods(self, sample: dict[str, Any], methods: Sequence[str]) -> None:
        final_prompt = self.final_question(sample)
        tasks: list[tuple[str, str, tuple[str, dict[str, Any]] | None]] = []
        if (
            self.minicpm_decode_mode == "generate"
            and any(method in {"baseline", "text_only"} for method in methods)
        ):
            if "baseline" in methods and self.minicpm_baseline_mode != "t":
                self.media_for(sample)
            return
        for method in methods:
            if method == "baseline":
                tasks.append((self.minicpm_baseline_mode, final_prompt, None))
            elif method == "text_only":
                tasks.append(("t", final_prompt, None))
            elif method == "mad":
                tasks.extend(
                    [
                        ("av_probe", "Question: " + sample["raw_question"] + "\n" + MODALITY_PROMPT, None),
                        ("av", final_prompt, None),
                        ("v", final_prompt, None),
                        ("a", final_prompt, None),
                        ("t", final_prompt, None),
                    ]
                )
            elif method in PERTURBATIONS:
                tasks.append(("av", final_prompt, None))
                tasks.append(("av_audio_pert", final_prompt, PERTURBATIONS[method]))
        seen: set[tuple[str, str, str]] = set()
        for mode, prompt, perturb in tasks:
            key = (mode, prompt, json.dumps(perturb, sort_keys=True) if perturb else "")
            if key in seen:
                continue
            seen.add(key)
            self._store_prepared_inputs(sample, mode, prompt, perturb)


    def _contents(
        self,
        sample: dict[str, Any],
        mode: str,
        prompt: str,
        perturb: tuple[str, dict[str, Any]] | None,
    ) -> tuple[list[Any], dict[str, Any]]:
        media_fetch_start = time.time()
        media = self.media_for(sample) if mode not in {"t"} else None
        media_fetch_time = time.time() - media_fetch_start
        meta = {
            "context_tokens": 0,
            "duration_sec": media["duration"] if media else 0.0,
            "n_video_frames_actual": media["n_frames"] if media else 0,
            "n_audio_segments_actual": 0,
            "tokens_per_t": 0,
            "audio_effective_shift_frames": 0,
            "audio_effective_window_frames": 0,
            "audio_segment_fallback": bool(media.get("audio_segment_fallback")) if media else False,
            "audio_fallback_reason": media.get("audio_fallback_reason", "") if media else "",
            "audio_segment_max_sec": media.get("audio_segment_max_sec", 0.0) if media else 0.0,
            "minicpm_media_fetch_time_sec": round(media_fetch_time, 6),
            "minicpm_media_load_time_sec": round(float(media.get("media_load_time_sec", 0.0)), 6)
            if media
            else 0.0,
        }
        if mode == "t":
            return [prompt], meta

        frames = list(media["frames"])
        audios = list(media["audios"])
        stacked_frames = list(media.get("stacked_frames") or [])
        if perturb is not None:
            kind, params = perturb
            before = len(audios)
            audios = perturb_sequence(audios, kind, params, float(media["duration"]))
            if kind in {"token_shift", "segment_shift"}:
                key = "shift_sec" if "shift_sec" in params else "window_sec"
                meta["audio_effective_shift_frames"] = sec_to_units(
                    float(params[key]), before, float(media["duration"])
                )
            if "window_sec" in params:
                meta["audio_effective_window_frames"] = sec_to_units(
                    float(params["window_sec"]), before, float(media["duration"])
                )
        if mode in {"av", "av_probe", "av_audio_pert"}:
            meta["n_audio_segments_actual"] = len(audios)
            meta["n_stacked_frames_actual"] = sum(1 for frame in stacked_frames if frame is not None)
            content: list[Any] = []
            for idx, frame in enumerate(frames):
                content.append(self._resize_image_for_processor(frame, meta))
                if idx < len(audios):
                    content.append(audios[idx])
                if idx < len(stacked_frames) and stacked_frames[idx] is not None:
                    content.append(self._resize_image_for_processor(stacked_frames[idx], meta))
            content.append(prompt)
            return content, meta
        if mode == "v":
            meta["n_stacked_frames_actual"] = sum(1 for frame in stacked_frames if frame is not None)
            content = []
            for idx, frame in enumerate(frames):
                content.append(self._resize_image_for_processor(frame, meta))
                if idx < len(stacked_frames) and stacked_frames[idx] is not None:
                    content.append(self._resize_image_for_processor(stacked_frames[idx], meta))
            content.append(prompt)
            return content, meta
        if mode == "a":
            meta["n_audio_segments_actual"] = len(audios)
            return audios + [prompt], meta
        raise ValueError(f"unknown MiniCPM mode: {mode}")

    def _forced_use_tts_template(self, has_audio: bool) -> bool:
        if self.minicpm_forced_tts_template == "always":
            return has_audio
        if self.minicpm_forced_tts_template == "never":
            return False
        return has_audio

    def _content_joiner(self, has_audio: bool) -> str:
        if self.minicpm_prompt_layout == "chat_newline":
            return "\n"
        if self.minicpm_prompt_layout == "auto":
            return "" if has_audio else "\n"
        return ""

    def _compute_logits(
        self,
        sample: dict[str, Any],
        mode: str,
        prompt: str,
        perturb: tuple[str, dict[str, Any]] | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        total_start = time.time()
        prepare_fetch_start = time.time()
        inputs, meta = self._get_prepared_inputs(sample, mode, prompt, perturb)
        meta["minicpm_prepare_fetch_time_sec"] = round(time.time() - prepare_fetch_start, 6)
        to_device_start = time.time()
        inputs = inputs.to(self.model.device)
        meta["minicpm_to_device_time_sec"] = round(time.time() - to_device_start, 6)
        with torch.inference_mode():
            model_inputs = {
                "input_ids": inputs["input_ids"],
                "audio_features": inputs.get("audio_features"),
                "audio_feature_lens": inputs.get("audio_feature_lens"),
                "image_bound": inputs.get("image_bound"),
                "audio_bounds": inputs.get("audio_bounds"),
                "spk_bounds": inputs.get("spk_bounds"),
                "pixel_values": inputs.get("pixel_values"),
                "tgt_sizes": inputs.get("tgt_sizes"),
            }
            embed_start = time.time()
            inputs_embeds, _ = self.model.get_vllm_embedding(model_inputs)
            inputs_embeds = self.model.get_omni_embedding(
                model_inputs,
                input_embeddings=inputs_embeds,
                chunk_length=self.model.config.audio_chunk_length,
            )
            meta["minicpm_embedding_time_sec"] = round(time.time() - embed_start, 6)
            forward_start = time.time()
            outputs = self.model.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=inputs.get("attention_mask"),
                use_cache=False,
            )
            meta["minicpm_llm_forward_time_sec"] = round(time.time() - forward_start, 6)
            logits = outputs.logits[0, -1, :].detach()
        meta["minicpm_logits_total_time_sec"] = round(time.time() - total_start, 6)
        return logits, meta
