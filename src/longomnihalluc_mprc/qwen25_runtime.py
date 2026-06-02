from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor


PY_BIN_DIR = os.path.dirname(sys.executable)
if PY_BIN_DIR:
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if PY_BIN_DIR not in parts:
        os.environ["PATH"] = PY_BIN_DIR + os.pathsep + os.environ.get("PATH", "")

SYSTEM_MSG = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating "
    "text and speech."
)
ANSWER_QUERY_PROMPT = " Answer only 'Yes' or 'No'. Do not include any explanation."
MODALITY_QUERY_PROMPT = "To answer this question, which modality is needed (audio, video, or both): "

BRANCH_AUDIO = {
    "rev": ("reverse", {}),
    "sh30": ("token_shift", {"shift_sec": 30}),
    "sh60": ("token_shift", {"shift_sec": 60}),
    "seg60": ("segment_shift", {"window_sec": 60}),
    "seg90": ("segment_shift", {"window_sec": 90}),
    "seg120": ("segment_shift", {"window_sec": 120}),
    "swap60": ("segment_swap", {"window_sec": 60, "mode": "adj"}),
    "swap120": ("segment_swap", {"window_sec": 120, "mode": "adj"}),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_yes_no(text: Any) -> str | None:
    value = str(text or "").strip()
    if not value:
        return None
    low = value.lower()
    if low.startswith("yes"):
        return "Yes"
    if low.startswith("no"):
        return "No"
    return None


def video_element(path: str, max_frames: int, max_pixels: int) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "video", "video": path}
    if max_frames:
        out["max_frames"] = int(max_frames)
    if max_pixels:
        out["max_pixels"] = int(max_pixels)
    return out


def sec_to_frames(sec: float, total: int, duration_sec: float) -> int:
    if duration_sec <= 0 or total <= 1:
        return 1
    n = int(round(sec * total / duration_sec))
    return max(1, min(n, max(1, total // 2)))


def segment_swap_perm(total: int, window: int, mode: str) -> list[int]:
    if window >= total:
        window = max(1, total // 2)
    n_seg = total // window
    rem = total - n_seg * window
    order = list(range(n_seg))
    if mode == "adj":
        for i in range(0, n_seg - 1, 2):
            order[i], order[i + 1] = order[i + 1], order[i]
    else:
        raise ValueError(mode)
    perm: list[int] = []
    for src in order:
        perm.extend(range(src * window, (src + 1) * window))
    if rem:
        perm.extend(range(n_seg * window, total))
    return perm


def perturb_audio(audio_features: torch.Tensor, duration_sec: float, kind: str, **params: Any) -> tuple[torch.Tensor, dict[str, Any]]:
    meta = {"effective_window_frames": 0, "effective_shift_frames": 0}
    if kind == "reverse":
        return audio_features.flip(-2), meta
    time_dim = -2
    total = int(audio_features.shape[time_dim])
    if total <= 1:
        return audio_features, meta
    if kind == "token_shift":
        shift = sec_to_frames(float(params["shift_sec"]), total, duration_sec)
        meta["effective_shift_frames"] = shift
        return torch.roll(audio_features, shifts=shift, dims=time_dim), meta
    if kind == "segment_shift":
        window = sec_to_frames(float(params["window_sec"]), total, duration_sec)
        meta["effective_window_frames"] = window
        meta["effective_shift_frames"] = window
        return torch.roll(audio_features, shifts=window, dims=time_dim), meta
    if kind == "segment_swap":
        window = sec_to_frames(float(params["window_sec"]), total, duration_sec)
        perm = segment_swap_perm(total, window, str(params.get("mode", "adj")))
        meta["effective_window_frames"] = window
        if audio_features.dim() == 3:
            return audio_features[:, perm, :], meta
        return audio_features[perm, :], meta
    raise ValueError(kind)


def read_duration_sec(video_path: str) -> float:
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", video_path],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        value = float(proc.stdout.strip())
        return value if math.isfinite(value) else 0.0
    except Exception:
        return 0.0


def repeat_for_batch(tensor: torch.Tensor | None, n: int) -> torch.Tensor | None:
    if tensor is None or n == 1:
        return tensor
    if tensor.dim() >= 2 and tensor.shape[0] == 1:
        return tensor.repeat(n, *([1] * (tensor.dim() - 1)))
    if tensor.dim() >= 3 and tensor.shape[1] == 1:
        return tensor.repeat(1, n, *([1] * (tensor.dim() - 2)))
    return tensor


class Qwen25OpenRunner:
    def __init__(self, model_path: Path, *, dtype: str = "bfloat16") -> None:
        torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            str(model_path),
            torch_dtype=torch_dtype,
            device_map="auto",
            attn_implementation="sdpa",
        )
        self.processor = Qwen2_5OmniProcessor.from_pretrained(str(model_path))
        self.model.disable_talker()
        self.model.eval()
        self.yes_id = self.processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
        self.no_id = self.processor.tokenizer.encode("No", add_special_tokens=False)[0]
        self.audio_id = self.processor.tokenizer.encode("audio", add_special_tokens=False)[0]
        self.video_id = self.processor.tokenizer.encode("video", add_special_tokens=False)[0]
        self.both_id = self.processor.tokenizer.encode("both", add_special_tokens=False)[0]
        self.choice_token_ids = self.build_choice_token_ids()

    @property
    def device(self) -> torch.device:
        return self.model.device

    def build_inputs(self, conversation: list[dict[str, Any]], use_audio_in_video: bool) -> tuple[dict[str, Any], bool]:
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio_in_video)
        inputs = self.processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_audio_in_video,
        )
        return {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}, use_audio_in_video

    def video_inputs(self, video_path: str, question: str, args: SimpleNamespace, use_audio_in_video: bool = True) -> tuple[dict[str, Any], bool]:
        conv = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_MSG}]},
            {"role": "user", "content": [video_element(video_path, args.max_video_frames, args.max_pixels_per_frame), {"type": "text", "text": question}]},
        ]
        return self.build_inputs(conv, use_audio_in_video=use_audio_in_video)

    def text_inputs(self, question: str) -> tuple[dict[str, Any], bool]:
        conv = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_MSG}]},
            {"role": "user", "content": [{"type": "text", "text": question}]},
        ]
        return self.build_inputs(conv, use_audio_in_video=False)

    def audio_inputs(self, audio_path: str, question: str) -> tuple[dict[str, Any], bool]:
        conv = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_MSG}]},
            {"role": "user", "content": [{"type": "audio", "audio": audio_path}, {"type": "text", "text": question}]},
        ]
        return self.build_inputs(conv, use_audio_in_video=True)

    def next_logits(self, prepared: tuple[dict[str, Any], bool]) -> torch.Tensor:
        inputs, use_av = prepared
        self.sync_cuda()
        start = time.perf_counter()
        with torch.inference_mode():
            out = self.model.thinker.forward(**inputs, use_audio_in_video=use_av)
            logits = out.logits[:, -1, :].detach().float()
            del out
            self.sync_cuda()
            self.last_forward_time = time.perf_counter() - start
            return logits

    @staticmethod
    def sync_cuda() -> None:
        if os.environ.get("MPRC_SYNC_TIMING") == "1" and torch.cuda.is_available():
            torch.cuda.synchronize()

    def yesno_record(self, logits: torch.Tensor) -> dict[str, Any]:
        yes = float(logits[0, self.yes_id].item())
        no = float(logits[0, self.no_id].item())
        probs = F.softmax(logits.squeeze(0), dim=-1)
        token = int(torch.argmax(logits, dim=-1).item())
        raw_text = self.processor.tokenizer.decode([token], skip_special_tokens=True).strip()
        pred = normalize_yes_no(raw_text)
        return {
            "prediction": raw_text,
            "prediction_normalized": pred or "",
            "yes_logit_expert": yes,
            "no_logit_expert": no,
            "margin_expert": yes - no,
            "yes_prob_expert": float(probs[self.yes_id].item()),
            "no_prob_expert": float(probs[self.no_id].item()),
            "entropy_expert": float((-(probs * (probs + 1e-10).log()).sum()).item()),
        }

    def build_choice_token_ids(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        tokenizer = self.processor.tokenizer
        for letter in ("A", "B", "C", "D"):
            ids: list[int] = []
            for surface in (letter, f" {letter}"):
                encoded = tokenizer.encode(surface, add_special_tokens=False)
                if len(encoded) == 1 and int(encoded[0]) not in ids:
                    ids.append(int(encoded[0]))
            if not ids:
                encoded = tokenizer.encode(letter, add_special_tokens=False)
                if encoded:
                    ids.append(int(encoded[0]))
            out[letter] = ids
        return out

    def choice_scores(self, logits: torch.Tensor) -> dict[str, float]:
        scores: dict[str, float] = {}
        for letter, token_ids in self.choice_token_ids.items():
            vals = [float(logits[0, tok].item()) for tok in token_ids]
            scores[letter] = max(vals) if vals else -float("inf")
        return scores

    def choice_record(
        self,
        logits: torch.Tensor,
        prefix: str = "expert",
        choice_letters: tuple[str, ...] = ("A", "B", "C", "D"),
    ) -> dict[str, Any]:
        scores = self.choice_scores(logits)
        valid_letters = tuple(letter for letter in choice_letters if letter in scores) or ("A", "B", "C", "D")
        pred = max(valid_letters, key=lambda letter: scores[letter])
        ordered = sorted((scores[letter] for letter in valid_letters), reverse=True)
        margin = ordered[0] - ordered[1] if len(ordered) > 1 else 0.0
        out: dict[str, Any] = {
            f"prediction_{prefix}": pred,
            f"margin_{prefix}": margin,
        }
        for letter, score in scores.items():
            out[f"{letter}_logit_{prefix}"] = score
        if prefix == "expert":
            out["prediction"] = pred
        return out

    def run_audio_pool(
        self,
        sample: dict[str, Any],
        args: SimpleNamespace,
        branches: tuple[str, ...],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        question = sample["question"] + ANSWER_QUERY_PROMPT
        prepared = self.video_inputs(sample["video_path"], question, args, use_audio_in_video=True)
        inputs, use_av = prepared
        thinker = self.model.thinker
        duration_sec = float(sample.get("duration_sec") or 0.0)
        with torch.inference_mode():
            self.sync_cuda()
            model_start = time.perf_counter()
            input_ids = inputs["input_ids"]
            input_features = inputs.get("input_features")
            feat_attn_mask = inputs.get("feature_attention_mask")
            video_grid_thw = inputs.get("video_grid_thw")
            if video_grid_thw is None or video_grid_thw.numel() == 0:
                raise RuntimeError("video_grid_thw is missing")
            t_vis = int(video_grid_thw.reshape(-1, 3)[0][0].item())
            h_grid = int(video_grid_thw.reshape(-1, 3)[0][1].item())
            w_grid = int(video_grid_thw.reshape(-1, 3)[0][2].item())
            tokens_per_t = max(1, (h_grid * w_grid) // int(thinker.spatial_merge_size ** 2))

            inputs_embeds = thinker.get_input_embeddings()(input_ids)
            audio_features = None
            audio_mask = None
            if input_features is not None:
                audio_features = thinker.get_audio_features(input_features, feature_attention_mask=feat_attn_mask).to(inputs_embeds.device, inputs_embeds.dtype)
                _, _, audio_mask = thinker.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
                inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)
            video_features = thinker.get_video_features(inputs.get("pixel_values_videos"), video_grid_thw).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask_3d, _ = thinker.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, video_features=video_features)
            base_embeds = inputs_embeds.clone()
            attn_mask = inputs.get("attention_mask")
            audio_feature_lengths = torch.sum(feat_attn_mask, dim=1) if feat_attn_mask is not None else None
            delta0 = ((1 - attn_mask).sum(dim=-1).unsqueeze(1) if attn_mask is not None else 0)
            position_ids, rope_deltas = thinker.get_rope_index(
                input_ids,
                inputs.get("image_grid_thw"),
                video_grid_thw,
                attn_mask,
                use_av,
                audio_feature_lengths,
                inputs.get("video_second_per_grid"),
            )
            thinker.rope_deltas = rope_deltas - delta0

            def fwd(embeds: torch.Tensor, n_batch: int = 1) -> tuple[torch.Tensor, float]:
                self.sync_cuda()
                start = time.perf_counter()
                out = thinker.model(
                    attention_mask=repeat_for_batch(attn_mask, n_batch),
                    position_ids=repeat_for_batch(position_ids, n_batch),
                    inputs_embeds=embeds,
                    use_cache=False,
                    return_dict=True,
                )
                last = out.last_hidden_state[:, -1:, :]
                logits = thinker.lm_head(last).squeeze(1).detach().float()
                del out, last
                self.sync_cuda()
                return logits, time.perf_counter() - start

            expert_embeds = base_embeds.masked_scatter(video_mask_3d, video_features)
            expert_logits, expert_forward_time = fwd(expert_embeds)
            self.sync_cuda()
            raw_model_time = time.perf_counter() - model_start
            raw = self.yesno_record(expert_logits)
            raw.update({
                "T_vis": t_vis,
                "tokens_per_t": tokens_per_t,
                "duration_sec": duration_sec,
                "n_video_frames_actual": t_vis,
                "model_inference_time": raw_model_time,
                "model_forward_time": expert_forward_time,
            })
            branch_embeds: list[torch.Tensor] = []
            branch_meta: list[dict[str, Any]] = []
            if audio_features is not None and audio_mask is not None:
                for branch in branches:
                    kind, params = BRANCH_AUDIO[branch]
                    perturbed, meta = perturb_audio(audio_features, duration_sec, kind, **params)
                    emb = base_embeds.clone()
                    emb = emb.masked_scatter(audio_mask, perturbed)
                    emb = emb.masked_scatter(video_mask_3d, video_features)
                    branch_embeds.append(emb)
                    branch_meta.append(meta)
            branch_rows: list[dict[str, Any]] = []
            if branch_embeds:
                branch_batch_size = max(1, int(getattr(args, "branch_batch_size", len(branch_embeds)) or len(branch_embeds)))
                logits_parts: list[torch.Tensor] = []
                branch_forward_time = 0.0
                for start_i in range(0, len(branch_embeds), branch_batch_size):
                    batch_embeds = torch.cat(branch_embeds[start_i:start_i + branch_batch_size], dim=0)
                    part_logits, part_time = fwd(batch_embeds, batch_embeds.shape[0])
                    logits_parts.append(part_logits)
                    branch_forward_time += part_time
                    del batch_embeds
                branch_logits = torch.cat(logits_parts, dim=0)
                self.sync_cuda()
                total_model_time = time.perf_counter() - model_start
                for j, branch in enumerate(branches):
                    logits = branch_logits[j:j + 1]
                    fused = 2.0 * expert_logits - logits
                    y_audio = float(logits[0, self.yes_id].item())
                    n_audio = float(logits[0, self.no_id].item())
                    y_fused = float(fused[0, self.yes_id].item())
                    n_fused = float(fused[0, self.no_id].item())
                    beta = float(getattr(args, "plausibility_beta", 0.1))
                    cutoff = torch.log(torch.tensor(beta, device=fused.device)) + expert_logits.max(dim=-1, keepdim=True).values
                    fused_for_pred = fused.masked_fill(expert_logits < cutoff, -float("inf"))
                    token = int(torch.argmax(fused_for_pred, dim=-1).item())
                    raw_text = self.processor.tokenizer.decode([token], skip_special_tokens=True).strip()
                    pred = normalize_yes_no(raw_text)
                    row = dict(raw)
                    row.update({
                        "prediction": raw_text,
                        "prediction_normalized": pred or "",
                        "branch": branch,
                        "audio_main_name": branch,
                        "yes_logit_audio_main": y_audio,
                        "no_logit_audio_main": n_audio,
                        "margin_audio_main": y_audio - n_audio,
                        "signed_delta_audio_main": (y_audio - n_audio) - float(raw["margin_expert"]),
                        "fused_yes_logit": y_fused,
                        "fused_no_logit": n_fused,
                        "jsd_mean": 0.0,
                        "alpha_eff_mean": 1.0,
                        "entropy_mean": raw["entropy_expert"],
                        "gate_tripped": 0.0,
                        "model_inference_time": total_model_time,
                        "model_forward_time": expert_forward_time + branch_forward_time,
                        "expert_forward_time": expert_forward_time,
                        "branch_batch_forward_time": branch_forward_time,
                        "branch_batch_inference_time": total_model_time - raw_model_time,
                        "branch_batch_size": len(branch_embeds),
                        "audio_effective_window_frames": branch_meta[j].get("effective_window_frames", 0),
                        "audio_effective_shift_frames": branch_meta[j].get("effective_shift_frames", 0),
                    })
                    branch_rows.append(row)
            return raw, branch_rows

    def run_mcq_audio_pool(
        self,
        sample: dict[str, Any],
        args: SimpleNamespace,
        branches: tuple[str, ...],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        question = sample["prompt"]
        choice_letters = tuple(str(x).upper() for x in sample.get("choice_letters", ("A", "B", "C", "D")))
        prepared = self.video_inputs(sample["video_path"], question, args, use_audio_in_video=True)
        inputs, use_av = prepared
        thinker = self.model.thinker
        duration_sec = float(sample.get("duration_sec") or 0.0)
        with torch.inference_mode():
            self.sync_cuda()
            model_start = time.perf_counter()
            input_ids = inputs["input_ids"]
            input_features = inputs.get("input_features")
            feat_attn_mask = inputs.get("feature_attention_mask")
            video_grid_thw = inputs.get("video_grid_thw")
            if video_grid_thw is None or video_grid_thw.numel() == 0:
                raise RuntimeError("video_grid_thw is missing")
            t_vis = int(video_grid_thw.reshape(-1, 3)[0][0].item())
            h_grid = int(video_grid_thw.reshape(-1, 3)[0][1].item())
            w_grid = int(video_grid_thw.reshape(-1, 3)[0][2].item())
            tokens_per_t = max(1, (h_grid * w_grid) // int(thinker.spatial_merge_size ** 2))

            inputs_embeds = thinker.get_input_embeddings()(input_ids)
            audio_features = None
            audio_mask = None
            if input_features is not None:
                audio_features = thinker.get_audio_features(input_features, feature_attention_mask=feat_attn_mask).to(inputs_embeds.device, inputs_embeds.dtype)
                _, _, audio_mask = thinker.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
                inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)
            video_features = thinker.get_video_features(inputs.get("pixel_values_videos"), video_grid_thw).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask_3d, _ = thinker.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, video_features=video_features)
            base_embeds = inputs_embeds.clone()
            attn_mask = inputs.get("attention_mask")
            audio_feature_lengths = torch.sum(feat_attn_mask, dim=1) if feat_attn_mask is not None else None
            delta0 = ((1 - attn_mask).sum(dim=-1).unsqueeze(1) if attn_mask is not None else 0)
            position_ids, rope_deltas = thinker.get_rope_index(
                input_ids,
                inputs.get("image_grid_thw"),
                video_grid_thw,
                attn_mask,
                use_av,
                audio_feature_lengths,
                inputs.get("video_second_per_grid"),
            )
            thinker.rope_deltas = rope_deltas - delta0

            def fwd(embeds: torch.Tensor, n_batch: int = 1) -> tuple[torch.Tensor, float]:
                self.sync_cuda()
                start = time.perf_counter()
                out = thinker.model(
                    attention_mask=repeat_for_batch(attn_mask, n_batch),
                    position_ids=repeat_for_batch(position_ids, n_batch),
                    inputs_embeds=embeds,
                    use_cache=False,
                    return_dict=True,
                )
                last = out.last_hidden_state[:, -1:, :]
                logits = thinker.lm_head(last).squeeze(1).detach().float()
                del out, last
                self.sync_cuda()
                return logits, time.perf_counter() - start

            expert_embeds = base_embeds.masked_scatter(video_mask_3d, video_features)
            expert_logits, expert_forward_time = fwd(expert_embeds)
            self.sync_cuda()
            raw_model_time = time.perf_counter() - model_start
            raw = self.choice_record(expert_logits, "expert", choice_letters)
            raw.update({
                "T_vis": t_vis,
                "tokens_per_t": tokens_per_t,
                "duration_sec": duration_sec,
                "n_video_frames_actual": t_vis,
                "model_inference_time": raw_model_time,
                "model_forward_time": expert_forward_time,
            })

            branch_embeds: list[torch.Tensor] = []
            branch_meta: list[dict[str, Any]] = []
            if audio_features is not None and audio_mask is not None:
                for branch in branches:
                    kind, params = BRANCH_AUDIO[branch]
                    perturbed, meta = perturb_audio(audio_features, duration_sec, kind, **params)
                    emb = base_embeds.clone()
                    emb = emb.masked_scatter(audio_mask, perturbed)
                    emb = emb.masked_scatter(video_mask_3d, video_features)
                    branch_embeds.append(emb)
                    branch_meta.append(meta)

            branch_rows: list[dict[str, Any]] = []
            if branch_embeds:
                branch_batch_size = max(1, int(getattr(args, "branch_batch_size", len(branch_embeds)) or len(branch_embeds)))
                logits_parts: list[torch.Tensor] = []
                branch_forward_time = 0.0
                for start_i in range(0, len(branch_embeds), branch_batch_size):
                    batch_embeds = torch.cat(branch_embeds[start_i:start_i + branch_batch_size], dim=0)
                    part_logits, part_time = fwd(batch_embeds, batch_embeds.shape[0])
                    logits_parts.append(part_logits)
                    branch_forward_time += part_time
                    del batch_embeds
                branch_logits = torch.cat(logits_parts, dim=0)
                self.sync_cuda()
                total_model_time = time.perf_counter() - model_start
                for j, branch in enumerate(branches):
                    logits = branch_logits[j:j + 1]
                    fused = 2.0 * expert_logits - logits
                    row = dict(raw)
                    row.update(self.choice_record(logits, "audio_main", choice_letters))
                    row.update(self.choice_record(fused, "fused", choice_letters))
                    row.update({
                        "prediction": row["prediction_fused"],
                        "branch": branch,
                        "audio_main_name": branch,
                        "model_inference_time": total_model_time,
                        "model_forward_time": expert_forward_time + branch_forward_time,
                        "expert_forward_time": expert_forward_time,
                        "branch_batch_forward_time": branch_forward_time,
                        "branch_batch_inference_time": total_model_time - raw_model_time,
                        "branch_batch_size": len(branch_embeds),
                        "audio_effective_window_frames": branch_meta[j].get("effective_window_frames", 0),
                        "audio_effective_shift_frames": branch_meta[j].get("effective_shift_frames", 0),
                    })
                    branch_rows.append(row)
            return raw, branch_rows

    def run_mad(self, sample: dict[str, Any], args: SimpleNamespace) -> dict[str, Any]:
        question = sample["question"]
        answer_question = question + ANSWER_QUERY_PROMPT
        head_question = "Question: " + question + "\n" + MODALITY_QUERY_PROMPT
        start = time.perf_counter()
        forward_time = 0.0
        head_logits = self.next_logits(self.video_inputs(sample["video_path"], head_question, args, use_audio_in_video=True))
        forward_time += float(getattr(self, "last_forward_time", 0.0))
        avb = torch.tensor(
            [
                float(head_logits[0, self.audio_id].item()),
                float(head_logits[0, self.video_id].item()),
                float(head_logits[0, self.both_id].item()),
            ],
            device=head_logits.device,
        )
        audio_prob, video_prob, both_prob = [float(x) for x in torch.softmax(avb, dim=0).tolist()]
        gamma = float(args.gamma)
        weights = {
            "av": 2 + 2 * gamma * both_prob,
            "v": 1 - (both_prob - video_prob) * gamma,
            "a": 1 - (both_prob - audio_prob) * gamma,
            "t": -(video_prob + audio_prob) * gamma,
        }
        branch_logits: dict[str, torch.Tensor] = {}
        branch_logits["av"] = self.next_logits(self.video_inputs(sample["video_path"], answer_question, args, use_audio_in_video=True))
        forward_time += float(getattr(self, "last_forward_time", 0.0))
        branch_logits["v"] = self.next_logits(self.video_inputs(sample["video_path"], answer_question, args, use_audio_in_video=False))
        forward_time += float(getattr(self, "last_forward_time", 0.0))
        branch_logits["t"] = self.next_logits(self.text_inputs(answer_question))
        forward_time += float(getattr(self, "last_forward_time", 0.0))
        if sample.get("audio_path"):
            branch_logits["a"] = self.next_logits(self.audio_inputs(sample["audio_path"], answer_question))
            forward_time += float(getattr(self, "last_forward_time", 0.0))
        fused: torch.Tensor | None = None
        for key, logits in branch_logits.items():
            val = weights[key] * logits
            fused = val if fused is None else fused + val
        assert fused is not None
        yes = float(fused[0, self.yes_id].item())
        no = float(fused[0, self.no_id].item())
        token = int(torch.argmax(fused, dim=-1).item())
        raw_text = self.processor.tokenizer.decode([token], skip_special_tokens=True).strip()
        pred = normalize_yes_no(raw_text)
        return {
            "prediction": raw_text,
            "prediction_normalized": pred or "",
            "yes_logit_fused": yes,
            "no_logit_fused": no,
            "margin_fused": yes - no,
            "mad_audio_prob": audio_prob,
            "mad_video_prob": video_prob,
            "mad_both_prob": both_prob,
            "mad_weight_av": weights["av"],
            "mad_weight_v": weights["v"],
            "mad_weight_a": weights["a"] if "a" in branch_logits else "",
            "mad_weight_t": weights["t"],
            "inference_time": time.perf_counter() - start,
            "model_inference_time": forward_time,
            "model_forward_time": forward_time,
        }

    def run_text_only(self, sample: dict[str, Any]) -> dict[str, Any]:
        question = sample["question"] + ANSWER_QUERY_PROMPT
        start = time.perf_counter()
        logits = self.next_logits(self.text_inputs(question))
        out = self.yesno_record(logits)
        out["inference_time"] = time.perf_counter() - start
        out["model_inference_time"] = float(getattr(self, "last_forward_time", 0.0))
        out["model_forward_time"] = float(getattr(self, "last_forward_time", 0.0))
        return out


def find_audio(video_id: str, audio_dirs: list[Path]) -> str:
    for root in audio_dirs:
        path = root / f"{video_id}.wav"
        if path.exists():
            return str(path)
    return ""
