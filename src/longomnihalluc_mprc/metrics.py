from __future__ import annotations

import math
import re
from collections import OrderedDict
from typing import Any

import numpy as np


MAIN_TYPE_LABELS = [
    ("Cross-modal", "cross_modal_temporal"),
    ("Cross-event", "cross_event_binding"),
    ("Long-range", "long_range_consistency"),
]

SUBTYPE_LABELS = [
    ("TI", "temporal_inversion"),
    ("BM", "boundary_misalignment"),
    ("SM", "scene_misassociation"),
    ("SMB", "synchronous_misbinding"),
    ("CSS", "cross_segment_splicing"),
    ("CSSM", "cross_segment_speaker_misattribution"),
    ("CSIC", "cross_segment_identity_conflation"),
    ("LRSC", "long_range_source_continuity_error"),
]


def pct(num: float, den: float) -> float:
    return 100.0 * num / den if den else float("nan")


def parse_boolish(value: Any) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def norm_yes_no(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            obj = __import__("json").loads(text)
            if isinstance(obj, dict) and "answer" in obj:
                text = str(obj["answer"]).strip()
        except Exception:
            pass
    low = text.lower()
    if low.startswith("yes"):
        return "Yes"
    if low.startswith("no"):
        return "No"
    match = re.search(r"\b(yes|no)\b", low)
    if match:
        return "Yes" if match.group(1) == "yes" else "No"
    return None


def annotation_pair_order(rows: list[dict[str, Any]]) -> list[str]:
    seen: OrderedDict[str, None] = OrderedDict()
    for row in rows:
        seen.setdefault(str(row["pair_id"]), None)
    return list(seen)


def pair_metadata(rows: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    meta: dict[str, dict[str, str]] = {}
    for row in rows:
        pid = str(row["pair_id"])
        meta.setdefault(
            pid,
            {
                "video_id": str(row.get("video_id", "")),
                "main_type": str(row.get("hallucination_main_type", "")),
                "subtype": str(row.get("hallucination_subtype", "")),
            },
        )
    return meta


def score_pair_correct_map(
    pair_correct: dict[str, float],
    pair_ids: list[str],
) -> dict[str, Any]:
    vals = np.asarray([pair_correct.get(pid, float("nan")) for pid in pair_ids], dtype=float)
    valid = vals[~np.isnan(vals)]
    correct = int(valid.sum()) if len(valid) else 0
    return {
        "pairs": int(len(valid)),
        "selected_pairs": len(pair_ids),
        "coverage_pct": pct(len(valid), len(pair_ids)),
        "correct": correct,
        "SPA": pct(correct, len(valid)),
    }


def grouped_pair_scores(
    pair_correct: dict[str, float],
    pair_ids: list[str],
    meta: dict[str, dict[str, str]],
    group_key: str,
    labels: list[tuple[str, str]],
) -> dict[str, Any]:
    row = score_pair_correct_map(pair_correct, pair_ids)
    for label, value in labels:
        sub = [pid for pid in pair_ids if meta[pid].get(group_key) == value]
        score = score_pair_correct_map(pair_correct, sub)
        row[f"{label}_pairs"] = score["pairs"]
        row[f"{label}_correct"] = score["correct"]
        row[label] = score["SPA"]
    return row


def video_bootstrap_ci(
    pair_correct: dict[str, float],
    pair_ids: list[str],
    video_by_pair: dict[str, str],
    *,
    n_boot: int = 5000,
    seed: int = 20260520,
    include_missing_videos: bool = True,
) -> tuple[float, float, float]:
    valid_pairs = [pid for pid in pair_ids if not math.isnan(pair_correct.get(pid, float("nan")))]
    if include_missing_videos:
        videos = sorted({video_by_pair[pid] for pid in pair_ids if pid in video_by_pair})
    else:
        videos = sorted({video_by_pair[pid] for pid in valid_pairs})
    if not videos:
        return float("nan"), float("nan"), float("nan")
    correct = np.zeros(len(videos), dtype=float)
    counts = np.zeros(len(videos), dtype=float)
    idx = {vid: i for i, vid in enumerate(videos)}
    for pid in valid_pairs:
        i = idx[video_by_pair[pid]]
        counts[i] += 1.0
        correct[i] += float(pair_correct[pid])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(videos), size=(n_boot, len(videos)))
    den = counts[draws].sum(axis=1)
    num = correct[draws].sum(axis=1)
    acc = 100.0 * num / den
    lo, hi = np.percentile(acc[np.isfinite(acc)], [2.5, 97.5])
    return float((hi - lo) / 2.0), float(lo), float(hi)
