"""Shared utilities for open external-model OmniHalluc-L inference."""


from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F


QUESTION_PREFIX = "Is the following statement about the video correct: "
ANSWER_PROMPT = " Answer only 'Yes' or 'No'. Do not include any explanation."
MODALITY_PROMPT = "To answer this question, which modality is needed (audio, video, or both): "

METHODS_DEFAULT = [
    "baseline",
    "mad",
    "text_only",
    "sdcd_probe_audio_shift_30",
    "sdcd_probe_audio_shift_60",
    "sdcd_probe_audio_segment_shift_60",
    "sdcd_probe_audio_segment_shift_90",
    "sdcd_probe_audio_segment_swap_adj_60",
    "tacd_reverse_audio",
]

PERTURBATIONS = {
    "sdcd_probe_audio_shift_30": ("token_shift", {"shift_sec": 30}),
    "sdcd_probe_audio_shift_60": ("token_shift", {"shift_sec": 60}),
    "sdcd_probe_audio_segment_shift_60": ("segment_shift", {"window_sec": 60}),
    "sdcd_probe_audio_segment_shift_90": ("segment_shift", {"window_sec": 90}),
    "sdcd_probe_audio_segment_swap_adj_60": ("segment_swap", {"window_sec": 60, "mode": "adj"}),
    "tacd_reverse_audio": ("reverse", {}),
}


class ContextLimitError(RuntimeError):
    pass


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            rows.append(
                {
                    "dataset_index": idx,
                    "sample_id": f"{item['video_id']}__{idx}",
                    "video_id": str(item["video_id"]),
                    "task": item.get(
                        "hallucination_subtype",
                        item.get("hallucination_main_type", "unknown"),
                    ),
                    "raw_question": QUESTION_PREFIX + item["query"],
                    "query": item["query"],
                    "ground_truth": item["answer"],
                    "pair_id": item.get("pair_id"),
                    "_raw": item,
                }
            )
    return rows


def normalize_prediction(text: str) -> str:
    text = str(text or "").strip()
    low = text.lower().strip().strip(".,!?:;\"'")
    if low in {"yes", "y", "true", "correct", "1"}:
        return "Yes"
    if low in {"no", "n", "false", "incorrect", "0"}:
        return "No"
    if re.match(r"^yes\b", low):
        return "Yes"
    if re.match(r"^no\b", low):
        return "No"
    return text


def extract_generated_yesno(text: str, mode: str = "strict") -> str:
    """Extract a Yes/No answer from generated text.

    ``strict`` preserves the project default.  The relaxed modes are intended
    for model.chat outputs where the model may emit thinking text before a
    final answer; they are not used by forced-logit runs.
    """
    raw = str(text or "").strip()
    pred = normalize_prediction(raw)
    if pred in {"Yes", "No"} or mode == "strict":
        return pred

    cleaned = re.sub(r"<\|[^>]+?\|>", " ", raw)
    cleaned = re.sub(r"</?think>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return raw

    explicit = re.findall(
        r"(?:final\s+answer|answer|therefore|so)\s*(?:is)?\s*[:：,]?\s*\b(yes|no)\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if explicit:
        return "Yes" if explicit[-1].lower() == "yes" else "No"

    tokens = re.findall(r"\b(yes|no)\b", cleaned, flags=re.IGNORECASE)
    if not tokens:
        return raw
    lowered = [t.lower() for t in tokens]
    if mode == "unique_yesno":
        kinds = set(lowered)
        if len(kinds) == 1:
            return "Yes" if lowered[0] == "yes" else "No"
        return raw
    if mode == "final_yesno":
        return "Yes" if lowered[-1] == "yes" else "No"
    raise ValueError(f"unknown answer parser mode: {mode}")


def is_valid_yesno(text: str) -> bool:
    return normalize_prediction(text) in {"Yes", "No"}


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_result_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "data", "samples"):
            if isinstance(payload.get(key), list):
                return payload[key]
    return []


def partial_path(output_path: Path, rank: int) -> Path:
    return output_path.with_suffix(output_path.suffix + ".partial") / f"rank{rank:03d}.json"


def load_done(path: Path) -> OrderedDict[str, dict[str, Any]]:
    done: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for row in load_result_list(path):
        sid = str(row.get("sample_id") or "")
        if sid and sid not in done:
            done[sid] = row
    return done


def result_path(output_dir: Path, ds_tag: str, method: str, max_video_frames: int | None = None) -> Path:
    frame_tag = int(max_video_frames or 256)
    return output_dir / f"{ds_tag}__{method}__av__f{frame_tag}.json"


def sec_to_units(sec: float, total: int, duration: float) -> int:
    if total <= 1 or duration <= 0:
        return 1
    n = int(round(sec * total / duration))
    return max(1, min(n, max(1, total // 2)))


def segment_swap_perm(total: int, window: int, mode: str) -> list[int]:
    if total <= 1:
        return list(range(total))
    if window >= total:
        window = max(1, total // 2)
    k = total // window
    rem = total - k * window
    order = list(range(k))
    if mode == "adj":
        for i in range(0, k - 1, 2):
            order[i], order[i + 1] = order[i + 1], order[i]
    else:
        raise ValueError(f"unknown segment swap mode: {mode}")
    perm: list[int] = []
    for src in order:
        perm.extend(range(src * window, (src + 1) * window))
    if rem:
        perm.extend(range(k * window, total))
    return perm


def perturb_sequence(seq: list[Any], kind: str, params: dict[str, Any], duration: float) -> list[Any]:
    if not seq:
        return seq
    total = len(seq)
    if kind == "token_shift":
        shift = sec_to_units(float(params["shift_sec"]), total, duration)
        return seq[-shift:] + seq[:-shift]
    if kind == "segment_shift":
        shift = sec_to_units(float(params["window_sec"]), total, duration)
        return seq[-shift:] + seq[:-shift]
    if kind == "segment_swap":
        window = sec_to_units(float(params["window_sec"]), total, duration)
        return [seq[i] for i in segment_swap_perm(total, window, str(params["mode"]))]
    if kind == "reverse":
        return list(reversed(seq))
    raise ValueError(f"unknown perturbation kind: {kind}")


def perturb_waveform(wav, sr: int, kind: str, params: dict[str, Any]):
    import numpy as np

    if wav.size == 0:
        return wav
    duration = float(wav.shape[0]) / float(sr)
    if kind == "token_shift":
        shift = int(round(float(params["shift_sec"]) * sr))
        shift = max(1, min(shift, max(1, wav.shape[0] // 2)))
        return np.roll(wav, shift)
    if kind == "segment_shift":
        shift = int(round(float(params["window_sec"]) * sr))
        shift = max(1, min(shift, max(1, wav.shape[0] // 2)))
        return np.roll(wav, shift)
    if kind == "segment_swap":
        window = sec_to_units(float(params["window_sec"]), wav.shape[0], duration)
        perm = segment_swap_perm(wav.shape[0], window, str(params["mode"]))
        return wav[perm]
    if kind == "reverse":
        return wav[::-1].copy()
    raise ValueError(f"unknown perturbation kind: {kind}")


def binary_stats(logits: torch.Tensor, yes_ids: list[int], no_ids: list[int]) -> dict[str, float]:
    vals = logits.float()
    yes = vals[torch.tensor(yes_ids, device=vals.device)].max()
    no = vals[torch.tensor(no_ids, device=vals.device)].max()
    pair = torch.stack([no, yes])
    probs = F.softmax(pair, dim=0)
    entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item())
    return {
        "yes_logit": float(yes.item()),
        "no_logit": float(no.item()),
        "yes_prob": float(probs[1].item()),
        "no_prob": float(probs[0].item()),
        "margin": float((yes - no).item()),
        "entropy": entropy,
    }


def jsd_from_stats(a: dict[str, float], b: dict[str, float]) -> float:
    p = torch.tensor([a["no_prob"], a["yes_prob"]], dtype=torch.float64)
    q = torch.tensor([b["no_prob"], b["yes_prob"]], dtype=torch.float64)
    m = 0.5 * (p + q)
    kl_pm = torch.sum(p * torch.log((p / m).clamp_min(1e-12)))
    kl_qm = torch.sum(q * torch.log((q / m).clamp_min(1e-12)))
    return float((0.5 * (kl_pm + kl_qm)).item())


def update_with_prefixed_stats(target: dict[str, Any], prefix: str, stats: dict[str, float]) -> None:
    for key, value in stats.items():
        target[f"{key}_{prefix}"] = round(float(value), 6)


class BaseAdapter:
    kind = "base"

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.context_limit = int(args.context_limit)
        self.device_label = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        self.sample_cache: dict[tuple[str, str], tuple[torch.Tensor, dict[str, Any]]] = {}

    @property
    def tokenizer(self):
        raise NotImplementedError

    def token_ids_for(self, labels: Iterable[str]) -> list[int]:
        out: list[int] = []
        for text in labels:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                out.append(int(ids[0]))
        if not out:
            for text in labels:
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                if ids:
                    out.append(int(ids[0]))
        return sorted(set(out))

    def setup_tokens(self) -> None:
        # The evaluation prompt asks for exactly 'Yes' or 'No'.  Use the same
        # first-token decision surface as greedy generation instead of pooling
        # lower-case or leading-space variants with different calibration.
        if str(getattr(self.args, "assistant_answer_prefix", "") or ""):
            # When an assistant-side answer prefix such as "Answer:" is used,
            # tokenizers usually encode the answer as a leading-space token.
            # Keep the plain token too so prefix whitespace does not change the
            # binary decision surface.
            self.yes_ids = self.token_ids_for([" Yes", "Yes"])
            self.no_ids = self.token_ids_for([" No", "No"])
        else:
            self.yes_ids = self.token_ids_for(["Yes"])
            self.no_ids = self.token_ids_for(["No"])
        self.audio_ids = self.token_ids_for(["audio", " audio"])
        self.video_ids = self.token_ids_for(["video", " video"])
        self.both_ids = self.token_ids_for(["both", " both"])
        if not self.yes_ids or not self.no_ids:
            raise RuntimeError("failed to resolve Yes/No token ids")

    def start_sample(self) -> None:
        self.sample_cache = {}

    def prefetch_sample(self, sample: dict[str, Any]) -> None:
        return None

    def prefetch_sample_for_methods(self, sample: dict[str, Any], methods: Sequence[str]) -> None:
        self.prefetch_sample(sample)

    def final_question(self, sample: dict[str, Any]) -> str:
        return sample["raw_question"] + ANSWER_PROMPT

    def logits_for(
        self,
        sample: dict[str, Any],
        mode: str,
        prompt: str,
        perturb: tuple[str, dict[str, Any]] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        cache_key = (mode, json.dumps(perturb, sort_keys=True) if perturb else "")
        if cache_key not in self.sample_cache:
            self.sample_cache[cache_key] = self._compute_logits(sample, mode, prompt, perturb)
        return self.sample_cache[cache_key]

    def _compute_logits(
        self,
        sample: dict[str, Any],
        mode: str,
        prompt: str,
        perturb: tuple[str, dict[str, Any]] | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        raise NotImplementedError

    def decode_argmax(self, logits: torch.Tensor) -> str:
        token_id = int(torch.argmax(logits.float()).item())
        return self.tokenizer.decode([token_id], skip_special_tokens=True).strip()

    def decode_yesno(self, logits: torch.Tensor) -> str:
        stats = binary_stats(logits, self.yes_ids, self.no_ids)
        return "Yes" if stats["yes_logit"] >= stats["no_logit"] else "No"

    def base_result(
        self,
        sample: dict[str, Any],
        method: str,
        raw_pred: str,
        elapsed: float,
        meta: dict[str, Any],
        normalized_pred: str | None = None,
    ) -> dict[str, Any]:
        pred = normalized_pred if normalized_pred is not None else normalize_prediction(raw_pred)
        return {
            "sample_id": sample["sample_id"],
            "dataset_index": sample["dataset_index"],
            "video_id": sample["video_id"],
            "task": sample["task"],
            "question": sample["raw_question"],
            "raw_question": sample["raw_question"],
            "final_question": self.final_question(sample),
            "ground_truth": sample["ground_truth"],
            "prediction": pred,
            "prediction_raw": raw_pred,
            "prediction_normalized": pred,
            "is_prediction_valid": pred in {"Yes", "No"},
            "inference_time": elapsed,
            "device": self.device_label,
            "method": method,
            "model_kind": self.kind,
            "max_video_frames": int(self.args.max_video_frames),
            "context_limit": int(self.context_limit),
            **meta,
        }

    def run_method(self, sample: dict[str, Any], method: str) -> dict[str, Any]:
        start = time.time()
        try:
            if (
                self.kind == "minicpm"
                and str(getattr(self.args, "minicpm_decode_mode", "forced_logits")) == "generate"
                and method in {"baseline", "text_only"}
            ):
                return self._run_minicpm_generate(sample, method, start)  # type: ignore[attr-defined]

            if method == "baseline":
                mode = str(getattr(self, "minicpm_baseline_mode", "av")) if self.kind == "minicpm" else "av"
                logits, meta = self.logits_for(sample, mode, self.final_question(sample))
                pred = self.decode_yesno(logits)
                result = self.base_result(sample, method, pred, time.time() - start, meta)
                result["decode_mode"] = "forced_yesno_logits"
                stats = binary_stats(logits, self.yes_ids, self.no_ids)
                update_with_prefixed_stats(result, "expert", stats)
                return result

            if method == "text_only":
                logits, meta = self.logits_for(sample, "t", self.final_question(sample))
                pred = self.decode_yesno(logits)
                result = self.base_result(sample, method, pred, time.time() - start, meta)
                result["decode_mode"] = "forced_yesno_logits"
                stats = binary_stats(logits, self.yes_ids, self.no_ids)
                update_with_prefixed_stats(result, "text", stats)
                return result

            if method == "mad":
                return self._run_mad(sample, start)

            if method in PERTURBATIONS:
                return self._run_sdcd_probe(sample, method, start)

            raise ValueError(f"unknown method: {method}")
        except Exception as exc:
            raw = f"ERROR: {type(exc).__name__}: {exc}"
            return self.base_result(
                sample,
                method,
                raw,
                time.time() - start,
                {"error_type": type(exc).__name__},
            )

    def _run_mad(self, sample: dict[str, Any], start: float) -> dict[str, Any]:
        probe_prompt = "Question: " + sample["raw_question"] + "\n" + MODALITY_PROMPT
        probe_logits, probe_meta = self.logits_for(sample, "av_probe", probe_prompt)
        modality = binary_stats(probe_logits, self.yes_ids, self.no_ids)
        modality_logits = []
        for ids in (self.audio_ids, self.video_ids, self.both_ids):
            if ids:
                modality_logits.append(probe_logits[torch.tensor(ids, device=probe_logits.device)].float().max())
            else:
                modality_logits.append(torch.tensor(0.0, device=probe_logits.device))
        probs = F.softmax(torch.stack(modality_logits), dim=0)
        audio_prob, video_prob, both_prob = [float(x) for x in probs.detach().cpu().tolist()]

        prompt = self.final_question(sample)
        av_logits, av_meta = self.logits_for(sample, "av", prompt)
        v_logits, _ = self.logits_for(sample, "v", prompt)
        a_logits, _ = self.logits_for(sample, "a", prompt)
        t_logits, _ = self.logits_for(sample, "t", prompt)

        gamma = float(self.args.gamma)
        weights = {
            "av": 2.0 + 2.0 * gamma * both_prob,
            "v": 1.0 - (both_prob - video_prob) * gamma,
            "a": 1.0 - (both_prob - audio_prob) * gamma,
            "t": -(video_prob + audio_prob) * gamma,
        }
        fused = (
            weights["av"] * av_logits
            + weights["v"] * v_logits
            + weights["a"] * a_logits
            + weights["t"] * t_logits
        )
        pred = self.decode_yesno(fused)
        meta = dict(av_meta)
        meta.update(
            {
                "modality_audio_prob": round(audio_prob, 6),
                "modality_video_prob": round(video_prob, 6),
                "modality_both_prob": round(both_prob, 6),
                "mad_weights": {k: round(v, 6) for k, v in weights.items()},
                "probe_context_tokens": probe_meta.get("context_tokens"),
            }
        )
        result = self.base_result(sample, "mad", pred, time.time() - start, meta)
        result["decode_mode"] = "forced_yesno_logits"
        update_with_prefixed_stats(result, "expert", binary_stats(av_logits, self.yes_ids, self.no_ids))
        update_with_prefixed_stats(result, "mad", binary_stats(fused, self.yes_ids, self.no_ids))
        result["fused_yes_logit"] = result.get("yes_logit_mad")
        result["fused_no_logit"] = result.get("no_logit_mad")
        result["entropy_mean"] = round(float(modality["entropy"]), 6)
        return result

    def _run_sdcd_probe(self, sample: dict[str, Any], method: str, start: float) -> dict[str, Any]:
        prompt = self.final_question(sample)
        expert_logits, expert_meta = self.logits_for(sample, "av", prompt)
        perturb = PERTURBATIONS[method]
        amateur_logits, amateur_meta = self.logits_for(sample, "av_audio_pert", prompt, perturb)
        alpha = float(self.args.alpha_audio)
        fused = (1.0 + alpha) * expert_logits - alpha * amateur_logits
        pred = self.decode_yesno(fused)
        meta = dict(expert_meta)
        meta.update(
            {
                "audio_main_name": method.replace("sdcd_probe_", ""),
                "alpha_audio_default": alpha,
                "alpha_video_default": 0.0,
                "gate_on_default": False,
                "gate_tripped": False,
                "amateur_context_tokens": amateur_meta.get("context_tokens"),
                "audio_effective_shift_frames": amateur_meta.get("audio_effective_shift_frames", 0),
                "audio_effective_window_frames": amateur_meta.get("audio_effective_window_frames", 0),
            }
        )
        result = self.base_result(sample, method, pred, time.time() - start, meta)
        result["decode_mode"] = "forced_yesno_logits"
        expert_stats = binary_stats(expert_logits, self.yes_ids, self.no_ids)
        branch_stats = binary_stats(amateur_logits, self.yes_ids, self.no_ids)
        fused_stats = binary_stats(fused, self.yes_ids, self.no_ids)
        update_with_prefixed_stats(result, "expert", expert_stats)
        update_with_prefixed_stats(result, "audio_main", branch_stats)
        result["fused_yes_logit"] = round(float(fused_stats["yes_logit"]), 6)
        result["fused_no_logit"] = round(float(fused_stats["no_logit"]), 6)
        result["signed_delta_audio_main"] = round(
            float(expert_stats["margin"] - branch_stats["margin"]), 6
        )
        result["jsd_mean"] = round(jsd_from_stats(expert_stats, branch_stats), 6)
        result["entropy_mean"] = round(float(branch_stats["entropy"]), 6)
        result["alpha_eff_mean"] = alpha
        return result
