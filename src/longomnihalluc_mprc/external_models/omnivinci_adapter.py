"""OmniVinci adapter for open OmniHalluc-L inference."""

from __future__ import annotations

from .base import *  # noqa: F403

class OmniVinciAdapter(BaseAdapter):
    kind = "omnivinci"

    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        from transformers import AutoModel, AutoProcessor

        self.model = AutoModel.from_pretrained(
            str(args.model_path),
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
            attn_implementation="sdpa",
        ).eval()
        self.processor_audio = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=True)
        self.processor_noaudio = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=True)
        self.processor = self.processor_audio
        self._tokenizer = self.processor_audio.tokenizer
        self.model.config.num_video_frames = int(args.max_video_frames)
        self.processor_audio.config.num_video_frames = int(args.max_video_frames)
        self.processor_noaudio.config.num_video_frames = int(args.max_video_frames)
        self.model.config.audio_chunk_length = args.omnivinci_audio_length
        self.processor_audio.config.audio_chunk_length = args.omnivinci_audio_length
        self.processor_noaudio.config.audio_chunk_length = args.omnivinci_audio_length
        self.processor_audio.config.load_audio_in_video = True
        self.processor_noaudio.config.load_audio_in_video = False
        self._patch_vision_chunking()
        self.setup_tokens()
        self.audio_cache_dir = Path(args.output_dir) / "_audio_cache" / f"rank{args.rank:03d}"
        self.audio_cache_dir.mkdir(parents=True, exist_ok=True)
        self._audio_wav_cache: dict[tuple[str, str], str] = {}
        self._video_audio_override: dict[str, tuple[str, str]] = {}
        self._source_audio_cache: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self.audio_cache_lock = threading.RLock()
        self.audio_key_locks: dict[tuple[Any, ...], threading.Lock] = {}
        self.processor_lock = threading.RLock()
        self.input_cache: OrderedDict[
            tuple[str, str, str, str],
            tuple[torch.Tensor, Any, Any, dict[str, Any], bool],
        ] = OrderedDict()
        self.input_cache_lock = threading.RLock()
        self.media_cache_lock = threading.RLock()
        self.media_key_locks: dict[tuple[Any, ...], threading.Lock] = {}
        self._omnivinci_video_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._omnivinci_speech_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._omnivinci_processed_video_cache: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
        self._patch_omnivinci_media_caches()

    @property
    def tokenizer(self):
        return self._tokenizer

    def _media_key_lock(self, key: tuple[Any, ...]) -> threading.Lock:
        with self.media_cache_lock:
            lock = self.media_key_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self.media_key_locks[key] = lock
            return lock

    def _audio_key_lock(self, key: tuple[Any, ...]) -> threading.Lock:
        with self.audio_cache_lock:
            lock = self.audio_key_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self.audio_key_locks[key] = lock
            return lock

    def _patch_vision_chunking(self) -> None:
        chunk = int(self.args.omnivinci_vision_chunk)
        if chunk <= 0:
            return
        tower = self.model.get_vision_tower()
        original = tower.forward

        def chunked_forward(images, _orig=original, _chunk=chunk):
            if torch.is_tensor(images) and images.shape[0] > _chunk:
                outs = []
                for i in range(0, images.shape[0], _chunk):
                    outs.append(_orig(images[i : i + _chunk]))
                return torch.cat(outs, dim=0)
            return _orig(images)

        tower.forward = chunked_forward

    def _patch_omnivinci_media_caches(self) -> None:
        processor_mod = sys.modules.get(self.processor.__class__.__module__)
        if processor_mod is None:
            return
        package = self.processor.__class__.__module__.rsplit(".", 1)[0]
        media_mod = sys.modules.get(f"{package}.media")
        if media_mod is None:
            return

        original_load_video = media_mod._load_video
        original_load_speech = media_mod._load_speech
        original_process_images = processor_mod.process_images
        max_video_items = max(2, int(self.args.prefetch_workers) + 2)
        max_speech_items = max(8, (int(self.args.prefetch_workers) + 2) * (len(PERTURBATIONS) + 2))
        max_processed_items = max(2, int(self.args.prefetch_workers) + 2)

        def fast_load_video(video_path: str, *, num_frames: int, config: Any, load_aud: bool = False):
            video_source_path = str(video_path)
            audio_override_path = None
            with self.audio_cache_lock:
                override = self._video_audio_override.get(str(video_path))
            if override is not None:
                video_source_path, audio_override_path = override
            if os.path.isdir(video_source_path):
                return original_load_video(video_source_path, num_frames=num_frames, config=config, load_aud=load_aud)
            try:
                import decord
                import numpy as np
                import PIL.Image

                vr = decord.VideoReader(video_source_path, ctx=decord.cpu(0), num_threads=2)
                frame_count = len(vr)
                if frame_count <= 0:
                    raise ValueError(f"Video '{video_source_path}' has no frames.")
                fps = float(vr.get_avg_fps() or 0.0)
                if fps <= 0:
                    fps = 30.0
                indices = np.round(np.linspace(0, frame_count - 1, num_frames)).astype(int)

                aud_feature = None
                audio_info = None
                if load_aud:
                    try:
                        aud_source = audio_override_path or video_source_path
                        aud_feature, audio_info = cached_load_speech(aud_source, config)
                    except Exception:
                        aud_feature = None
                        audio_info = None

                video_duration = frame_count / fps
                segment_vis_indices_list = None
                segment_aud_indices_list = None
                if getattr(config, "interleaved_vis_aud_in_video", False) and aud_feature is not None:
                    segment_duration = config.interleaved_video_segment_duration
                    if segment_duration == -1:
                        raise ValueError("video_segment_duration is not set")
                    segment_vis_indices_list = []
                    segment_aud_indices_list = []
                    segment_counts = np.ceil(video_duration / segment_duration).astype(int)
                    if isinstance(aud_feature, dict):
                        aud_feas = aud_feature["input_features"]
                    else:
                        aud_feas = aud_feature
                    _ = aud_feas
                    audio_start_sec = audio_info["audio_start_sec"]
                    audio_end_sec = audio_info["audio_end_sample_sec"]
                    stft_frames_per_second = config.audio_sampling_rate // config.audio_hop_length
                    idx_pos = 0
                    aud_sample_start_idx = 0
                    for i in range(segment_counts):
                        end_frame = min((i + 1) * segment_duration * fps, frame_count)
                        seg_indices = []
                        while idx_pos < len(indices) and indices[idx_pos] < end_frame:
                            seg_indices.append(indices[idx_pos])
                            idx_pos += 1
                        segment_vis_indices_list.append(seg_indices)
                        clip_start_sec = i * segment_duration
                        clip_end_sec = min(clip_start_sec + segment_duration, video_duration)
                        overlap = media_mod.get_overlap(
                            [clip_start_sec, clip_end_sec],
                            [audio_start_sec, audio_end_sec],
                        )
                        if overlap is not None:
                            aud_sample_end_idx = round((overlap[1] - audio_start_sec) * stft_frames_per_second)
                            segment_aud_indices_list.append([aud_sample_start_idx, aud_sample_end_idx])
                            aud_sample_start_idx = aud_sample_end_idx
                        else:
                            segment_aud_indices_list.append([])

                batch = vr.get_batch(indices).asnumpy()
                output_frames = [PIL.Image.fromarray(frame) for frame in batch]
                output_frame_times = [float(index) / fps for index in indices]

                video_info: dict[str, Any] = {}
                if getattr(config, "interleaved_vis_aud_in_video", False) and aud_feature is not None:
                    assert segment_vis_indices_list is not None
                    assert segment_aud_indices_list is not None
                    new_segment_vis_indices_list = []
                    processed_frame_index = 0
                    frame_positions_by_index: dict[int, list[int]] = defaultdict(list)
                    for pos, index in enumerate(indices):
                        frame_positions_by_index[int(index)].append(pos)
                    for segment_indices in segment_vis_indices_list:
                        mapped = []
                        for index in segment_indices:
                            positions = frame_positions_by_index.get(int(index), [])
                            if positions:
                                mapped.append(processed_frame_index)
                                processed_frame_index += 1
                        new_segment_vis_indices_list.append(mapped)
                    video_info["segment_vis_indices_list"] = new_segment_vis_indices_list
                    video_info["segment_aud_indices_list"] = segment_aud_indices_list
                    video_info["expected_frame_count"] = len(indices)
                video_info["video_path"] = video_source_path
                if audio_override_path is not None:
                    video_info["audio_override_path"] = audio_override_path
                if audio_info is not None:
                    audio_info["video_path"] = video_source_path
                    if audio_override_path is not None:
                        audio_info["audio_override_path"] = audio_override_path
                video_info["has_audio"] = aud_feature is not None
                video_info["video_duration"] = video_duration
                video_info["audio_info"] = audio_info
                video_info["video_frame_times"] = output_frame_times
                return output_frames, aud_feature, video_info
            except Exception as exc:
                print(
                    f"[rank {self.args.rank}] decord video fallback path={video_path} "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                if audio_override_path is not None:
                    raise
                return original_load_video(video_source_path, num_frames=num_frames, config=config, load_aud=load_aud)

        def cached_load_video(video_path: str, *, num_frames: int, config: Any, load_aud: bool = False):
            key = (
                str(video_path),
                int(num_frames),
                bool(load_aud),
                str(getattr(config, "audio_chunk_length", "")),
                bool(getattr(config, "interleaved_vis_aud_in_video", False)),
                int(getattr(config, "interleaved_video_segment_duration", -1)),
            )
            with self.media_cache_lock:
                cached = self._omnivinci_video_cache.get(key)
                if cached is not None:
                    self._omnivinci_video_cache.move_to_end(key)
                    return cached
            with self._media_key_lock(("video",) + key):
                with self.media_cache_lock:
                    cached = self._omnivinci_video_cache.get(key)
                    if cached is not None:
                        self._omnivinci_video_cache.move_to_end(key)
                        return cached
                loaded = fast_load_video(video_path, num_frames=num_frames, config=config, load_aud=load_aud)
                with self.media_cache_lock:
                    self._omnivinci_video_cache[key] = loaded
                    while len(self._omnivinci_video_cache) > max_video_items:
                        self._omnivinci_video_cache.popitem(last=False)
                return loaded

        def cached_load_speech(speech: Any, config: Any):
            speech_path = speech if isinstance(speech, str) else getattr(speech, "path", speech)
            if not isinstance(speech_path, str):
                return original_load_speech(speech, config)
            key = (
                str(speech_path),
                str(getattr(config, "audio_chunk_length", "")),
                int(getattr(config, "audio_sampling_rate", 16000)),
            )
            with self.media_cache_lock:
                cached = self._omnivinci_speech_cache.get(key)
                if cached is not None:
                    self._omnivinci_speech_cache.move_to_end(key)
                    audio, info = cached
                    return audio, dict(info) if isinstance(info, dict) else info
            with self._media_key_lock(("speech",) + key):
                with self.media_cache_lock:
                    cached = self._omnivinci_speech_cache.get(key)
                    if cached is not None:
                        self._omnivinci_speech_cache.move_to_end(key)
                        audio, info = cached
                        return audio, dict(info) if isinstance(info, dict) else info
                audio, info = original_load_speech(speech, config)
                with self.media_cache_lock:
                    self._omnivinci_speech_cache[key] = (audio, dict(info) if isinstance(info, dict) else info)
                    while len(self._omnivinci_speech_cache) > max_speech_items:
                        self._omnivinci_speech_cache.popitem(last=False)
                return audio, dict(info) if isinstance(info, dict) else info

        def cached_process_images(
            images: Any,
            image_processor: Any,
            model_cfg: Any,
            enable_dynamic_res: bool = False,
            max_tiles: Any = None,
        ):
            if isinstance(images, list) and images:
                key = (
                    id(images),
                    len(images),
                    id(images[0]),
                    id(images[-1]),
                    id(image_processor),
                    bool(enable_dynamic_res),
                    str(max_tiles),
                    str(getattr(model_cfg, "image_aspect_ratio", "")),
                )
                with self.media_cache_lock:
                    cached = self._omnivinci_processed_video_cache.get(key)
                    if cached is not None:
                        self._omnivinci_processed_video_cache.move_to_end(key)
                        return cached
                with self._media_key_lock(("image",) + key):
                    with self.media_cache_lock:
                        cached = self._omnivinci_processed_video_cache.get(key)
                        if cached is not None:
                            self._omnivinci_processed_video_cache.move_to_end(key)
                            return cached
                    processed = original_process_images(
                        images,
                        image_processor,
                        model_cfg,
                        enable_dynamic_res=enable_dynamic_res,
                        max_tiles=max_tiles,
                    ).half()
                    with self.media_cache_lock:
                        self._omnivinci_processed_video_cache[key] = processed
                        while len(self._omnivinci_processed_video_cache) > max_processed_items:
                            self._omnivinci_processed_video_cache.popitem(last=False)
                    return processed
            return original_process_images(
                images,
                image_processor,
                model_cfg,
                enable_dynamic_res=enable_dynamic_res,
                max_tiles=max_tiles,
            )

        media_mod._load_video = cached_load_video
        media_mod._load_speech = cached_load_speech
        processor_mod.process_images = cached_process_images

    def _ensure_interleaved_video_info(self, media: Any) -> None:
        if media is None:
            return
        if not bool(getattr(self.model.config, "load_audio_in_video", False)):
            return
        if not bool(getattr(self.model.config, "interleaved_vis_aud_in_video", False)):
            return
        video_info_batches = media.get("video_info") if isinstance(media, dict) else None
        if not video_info_batches:
            return
        segment_duration = int(getattr(self.model.config, "interleaved_video_segment_duration", 30))
        if segment_duration <= 0:
            segment_duration = 30
        fps_stft = int(getattr(self.model.config, "audio_sampling_rate", 16000)) // int(
            getattr(self.model.config, "audio_hop_length", 160)
        )
        for batch in video_info_batches:
            if batch is None:
                continue
            for info in batch:
                if not isinstance(info, dict) or not info.get("has_audio"):
                    continue
                if "segment_vis_indices_list" in info and "segment_aud_indices_list" in info:
                    continue
                frame_times = list(info.get("video_frame_times") or [])
                expected = int(info.get("expected_frame_count") or len(frame_times) or self.args.max_video_frames)
                duration = float(info.get("video_duration") or 0.0)
                audio_info = info.get("audio_info") or {}
                audio_start = float(audio_info.get("audio_start_sec", 0.0))
                audio_end = float(audio_info.get("audio_end_sample_sec", duration or audio_start))
                if duration <= 0 and frame_times:
                    duration = max(frame_times)
                if duration <= 0:
                    duration = max(audio_end, float(segment_duration))
                segment_count = max(1, int(math.ceil(duration / segment_duration)))
                segment_vis_indices_list: list[list[int]] = [[] for _ in range(segment_count)]
                for pos in range(expected):
                    t = frame_times[pos] if pos < len(frame_times) else (duration * (pos + 0.5) / max(1, expected))
                    seg = min(segment_count - 1, max(0, int(float(t) // segment_duration)))
                    segment_vis_indices_list[seg].append(pos)
                segment_aud_indices_list: list[list[int]] = []
                aud_sample_start_idx = 0
                for seg in range(segment_count):
                    clip_start = seg * segment_duration
                    clip_end = min((seg + 1) * segment_duration, duration)
                    overlap_start = max(clip_start, audio_start)
                    overlap_end = min(clip_end, audio_end)
                    if overlap_start < overlap_end:
                        aud_sample_end_idx = round((overlap_end - audio_start) * fps_stft)
                        segment_aud_indices_list.append([aud_sample_start_idx, aud_sample_end_idx])
                        aud_sample_start_idx = aud_sample_end_idx
                    else:
                        segment_aud_indices_list.append([])
                info["segment_vis_indices_list"] = segment_vis_indices_list
                info["segment_aud_indices_list"] = segment_aud_indices_list
                info["expected_frame_count"] = expected

    def video_path(self, sample: dict[str, Any]) -> str:
        return str(Path(self.args.video_dir) / f"{sample['video_id']}.mp4")

    def _load_audio(self, video_path: str):
        import numpy as np

        with self.audio_cache_lock:
            cached = self._source_audio_cache.get(video_path)
            if cached is not None:
                self._source_audio_cache.move_to_end(video_path)
                return cached
        with self._audio_key_lock(("source", video_path)):
            with self.audio_cache_lock:
                cached = self._source_audio_cache.get(video_path)
                if cached is not None:
                    self._source_audio_cache.move_to_end(video_path)
                    return cached
            sr = 16000
            wav = None
            try:
                import imageio_ffmpeg

                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
                proc = subprocess.run(
                    [
                        ffmpeg,
                        "-nostdin",
                        "-v",
                        "error",
                        "-i",
                        video_path,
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
                if proc.returncode == 0 and proc.stdout:
                    wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            except Exception as exc:
                print(f"[omnivinci] ffmpeg audio decode fallback for {video_path}: {type(exc).__name__}: {exc}", flush=True)
            if wav is None:
                import librosa

                wav, sr = librosa.load(video_path, sr=sr, mono=True)
            with self.audio_cache_lock:
                self._source_audio_cache[video_path] = (wav, sr)
                max_items = max(1, int(self.args.prefetch_workers) + 1)
                while len(self._source_audio_cache) > max_items:
                    self._source_audio_cache.popitem(last=False)
            return wav, sr

    def perturbed_audio_path(self, sample: dict[str, Any], perturb: tuple[str, dict[str, Any]]) -> str:
        import soundfile as sf

        method_key = json.dumps(perturb, sort_keys=True).replace(" ", "").replace("/", "_")
        key = (sample["video_id"], method_key)
        with self.audio_cache_lock:
            cached = self._audio_wav_cache.get(key)
            if cached and os.path.exists(cached):
                return cached
        with self._audio_key_lock(("perturb",) + key):
            with self.audio_cache_lock:
                cached = self._audio_wav_cache.get(key)
                if cached and os.path.exists(cached):
                    return cached
            video_path = self.video_path(sample)
            wav, sr = self._load_audio(video_path)
            kind, params = perturb
            wav = perturb_waveform(wav, sr, kind, params)
            out = self.audio_cache_dir / f"{sample['video_id']}__{abs(hash(method_key))}.wav"
            if not out.exists():
                sf.write(out, wav, sr)
            with self.audio_cache_lock:
                self._audio_wav_cache[key] = str(out)
            return str(out)

    def perturbed_video_path(self, sample: dict[str, Any], perturb: tuple[str, dict[str, Any]]) -> str:
        video_path = self.video_path(sample)
        audio_path = self.perturbed_audio_path(sample, perturb)
        method_key = json.dumps(perturb, sort_keys=True).replace(" ", "").replace("/", "_")
        override_dir = self.audio_cache_dir / "video_audio_overrides"
        override_dir.mkdir(parents=True, exist_ok=True)
        out = override_dir / f"{sample['video_id']}__{abs(hash(method_key))}.mp4"
        if not out.exists():
            try:
                os.symlink(video_path, out)
            except FileExistsError:
                pass
        with self.audio_cache_lock:
            self._video_audio_override[str(out)] = (video_path, audio_path)
        return str(out)

    def prefetch_sample(self, sample: dict[str, Any]) -> None:
        started = time.time()
        video_path = self.video_path(sample)
        if int(self.args.prefetch_video_bytes) != 0:
            limit = int(self.args.prefetch_video_bytes)
            read_total = 0
            with open(video_path, "rb") as f:
                while True:
                    chunk = f.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    read_total += len(chunk)
                    if limit > 0 and read_total >= limit:
                        break
        for perturb in PERTURBATIONS.values():
            self.perturbed_audio_path(sample, perturb)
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
        elapsed = time.time() - started
        if elapsed > 5:
            with self.input_cache_lock, self.media_cache_lock:
                print(
                    f"[rank {self.args.rank}] prefetch_complete sid={sample['sample_id']} "
                    f"dt={elapsed:.1f}s input_cache={len(self.input_cache)} "
                    f"video_cache={len(self._omnivinci_video_cache)} "
                    f"speech_cache={len(self._omnivinci_speech_cache)} "
                    f"image_cache={len(self._omnivinci_processed_video_cache)}",
                    flush=True,
                )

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

    def _prepare_inputs_cpu(
        self,
        sample: dict[str, Any],
        mode: str,
        prompt: str,
        perturb: tuple[str, dict[str, Any]] | None,
    ) -> tuple[torch.Tensor, Any, Any, dict[str, Any], bool]:
        started = time.time()
        conv, load_audio_in_video, meta = self._conversation(sample, mode, prompt, perturb)
        processor = self.processor_audio if load_audio_in_video else self.processor_noaudio
        text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        inputs = processor([text])
        input_ids = inputs.input_ids
        media = getattr(inputs, "media", None)
        media_config = getattr(inputs, "media_config", None)
        if media_config is None:
            media_config = defaultdict(dict)
        media_config.setdefault("video", {})
        elapsed = time.time() - started
        if elapsed > 5:
            print(
                f"[rank {self.args.rank}] prepare_cpu sid={sample['sample_id']} "
                f"mode={mode} perturb={bool(perturb)} dt={elapsed:.1f}s "
                f"load_audio_in_video={load_audio_in_video}",
                flush=True,
            )
        return input_ids, media, media_config, meta, load_audio_in_video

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

    def _get_prepared_inputs(
        self,
        sample: dict[str, Any],
        mode: str,
        prompt: str,
        perturb: tuple[str, dict[str, Any]] | None,
    ) -> tuple[torch.Tensor, Any, Any, dict[str, Any], bool]:
        key = self.input_cache_key(sample, mode, prompt, perturb)
        with self.input_cache_lock:
            cached = self.input_cache.pop(key, None)
        if cached is not None:
            input_ids, media, media_config, meta, load_audio_in_video = cached
            return input_ids, media, media_config, dict(meta), load_audio_in_video
        return self._prepare_inputs_cpu(sample, mode, prompt, perturb)

    def _conversation(
        self,
        sample: dict[str, Any],
        mode: str,
        prompt: str,
        perturb: tuple[str, dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], bool, dict[str, Any]]:
        video_path = self.video_path(sample)
        meta = {
            "context_tokens": 0,
            "duration_sec": 300.0,
            "n_video_frames_actual": int(self.args.max_video_frames) if mode != "t" else 0,
            "tokens_per_t": 0,
            "audio_effective_shift_frames": 0,
            "audio_effective_window_frames": 0,
        }
        if mode == "t":
            content = [{"type": "text", "text": prompt}]
            return [{"role": "user", "content": content}], False, meta
        if mode in {"av", "av_probe"}:
            content = [
                {"type": "video", "video": video_path},
                {"type": "text", "text": prompt},
            ]
            return [{"role": "user", "content": content}], True, meta
        if mode == "v":
            content = [
                {"type": "video", "video": video_path},
                {"type": "text", "text": prompt},
            ]
            return [{"role": "user", "content": content}], False, meta
        if mode == "a":
            content = [
                {"type": "audio", "audio": video_path},
                {"type": "text", "text": prompt},
            ]
            return [{"role": "user", "content": content}], False, meta
        if mode == "av_audio_pert":
            if perturb is None:
                raise ValueError("av_audio_pert requires perturbation")
            kind, params = perturb
            perturbed_video_path = self.perturbed_video_path(sample, perturb)
            if kind in {"token_shift", "segment_shift"}:
                key = "shift_sec" if "shift_sec" in params else "window_sec"
                meta["audio_effective_shift_frames"] = int(params[key])
            if "window_sec" in params:
                meta["audio_effective_window_frames"] = int(params["window_sec"])
            content = [
                {"type": "video", "video": perturbed_video_path},
                {"type": "text", "text": prompt},
            ]
            meta["external_audio_branch_mode"] = "native_interleaved_video_with_perturbed_audio"
            return [{"role": "user", "content": content}], True, meta
        raise ValueError(f"unknown OmniVinci mode: {mode}")

    def _move_media_to_device(self, media: Any) -> Any:
        if media is None:
            return media
        for key, value in list(media.items()):
            if isinstance(value, list):
                media[key] = [x.to(self.model.device) if hasattr(x, "to") else x for x in value]
            elif hasattr(value, "to"):
                media[key] = value.to(self.model.device)
        media.setdefault("speech", [])
        return media

    def _compute_logits(
        self,
        sample: dict[str, Any],
        mode: str,
        prompt: str,
        perturb: tuple[str, dict[str, Any]] | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        input_ids, media, media_config, meta, load_audio_in_video = self._get_prepared_inputs(
            sample, mode, prompt, perturb
        )
        self.model.config.load_audio_in_video = load_audio_in_video
        # The processor is only used during CPU preparation.  Mutating its
        # config from the GPU thread races with prefetch workers and can make
        # OmniVinci's video extractor switch return signatures mid-call.
        input_ids = input_ids.to(self.model.device)
        media = self._move_media_to_device(media)
        self._ensure_interleaved_video_info(media)
        with torch.inference_mode():
            embeds, _, attention_mask = self.model._embed(input_ids, media, media_config, None, None)
            seq_len = int(embeds.shape[1])
            meta["context_tokens"] = seq_len
            if seq_len > self.context_limit:
                raise ContextLimitError(
                    f"OmniVinci embedded context {seq_len} exceeds limit {self.context_limit}"
                )
            outputs = self.model.llm(
                inputs_embeds=embeds,
                attention_mask=attention_mask,
                use_cache=False,
                num_logits_to_keep=1,
            )
            logits = outputs.logits[0, -1, :].detach()
        return logits, meta
