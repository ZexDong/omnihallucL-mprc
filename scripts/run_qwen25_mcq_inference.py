#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from longomnihalluc_mprc.qwen25_runtime import (  # noqa: E402
    BRANCH_AUDIO,
    Qwen25OpenRunner,
    append_jsonl,
    read_duration_sec,
)

LETTERS = ("A", "B", "C", "D")


def normalize_option(text: Any) -> str:
    value = str(text or "").strip()
    match = re.match(r"^\s*([A-D])\s*[\.\):、-]?\s*(.*)$", value, flags=re.I)
    if match and match.group(2).strip():
        return match.group(2).strip()
    return value


def mcq_prompt(question: str, options: list[str]) -> str:
    opt_lines = "\n".join(f"({letter}) {normalize_option(option)}" for letter, option in zip(LETTERS, options))
    letter_text = ", ".join(LETTERS[: len(options)])
    return (
        "Watch and listen to the video carefully. Answer the multiple-choice "
        "question using the video and audio evidence. Select exactly one option. "
        "Do not explain.\n\n"
        f"Question: {question}\n"
        f"Options:\n{opt_lines}\n"
        f"Final answer ({letter_text}):"
    )


def flatten_omnivideobench(path: Path, video_dir: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for video_row in payload:
        video_id = str(video_row["video"])
        for q_idx, q in enumerate(video_row.get("questions", [])):
            options = [normalize_option(x) for x in q.get("options", [])][:4]
            if len(options) != 4:
                continue
            rows.append({
                "dataset": "omnivideobench",
                "sample_id": f"{video_id}__{q_idx}",
                "video_id": video_id,
                "video_path": str(video_dir / f"{video_id}.mp4"),
                "question": str(q.get("question", "")),
                "options": options,
                "choice_letters": list(LETTERS[: len(options)]),
                "answer": str(q.get("correct_option", "")).strip().upper()[:1],
                "question_type": str(q.get("question_type", "")),
                "audio_type": str(q.get("audio_type", "")),
                "video_type": str(video_row.get("video_type", "")),
            })
    return rows


def flatten_worldsense(path: Path, video_dir: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for video_id, video_row in payload.items():
        for key, q in video_row.items():
            if not re.match(r"^task\d+$", str(key)) or not isinstance(q, dict):
                continue
            options = [normalize_option(x) for x in q.get("candidates", [])][:4]
            if len(options) < 2:
                continue
            choice_letters = list(LETTERS[: len(options)])
            answer = str(q.get("answer", "")).strip().upper()[:1]
            if answer not in choice_letters:
                continue
            rows.append({
                "dataset": "worldsense",
                "sample_id": f"{video_id}__{key}",
                "video_id": str(video_id),
                "video_path": str(video_dir / f"{video_id}.mp4"),
                "question": str(q.get("question", "")),
                "options": options,
                "choice_letters": choice_letters,
                "answer": answer,
                "task_domain": str(q.get("task_domain", "")),
                "task_type": str(q.get("task_type", "")),
                "duration": str(video_row.get("duration", "")),
                "domain": str(video_row.get("domain", "")),
            })
    return rows


def output_base(row: dict[str, Any], dataset_index: int, method: str, shard_id: int) -> dict[str, Any]:
    return {
        "dataset": row["dataset"],
        "dataset_index": dataset_index,
        "sample_id": row["sample_id"],
        "video_id": row["video_id"],
        "answer": row["answer"],
        "choice_letters": row.get("choice_letters", list(LETTERS)),
        "method": method,
        "shard_id": shard_id,
    }


def completed_indices(path: Path, expected_methods: set[str]) -> set[int]:
    seen: dict[int, set[str]] = {}
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            idx = int(row.get("dataset_index", -1))
            if idx >= 0:
                seen.setdefault(idx, set()).add(str(row.get("method", "")))
    return {idx for idx, methods in seen.items() if expected_methods.issubset(methods)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run open Qwen2.5-Omni MCQ generalization inference.")
    parser.add_argument("--dataset", choices=["omnivideobench", "worldsense"], required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--branches", default="")
    parser.add_argument("--max-video-frames", type=int, default=256)
    parser.add_argument("--max-pixels-per-frame", type=int, default=100352)
    parser.add_argument("--branch-batch-size", type=int, default=0)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    default_branches = {
        "omnivideobench": "sh30,sh60,seg60,seg90,rev",
        "worldsense": "sh30,sh60,seg60,seg90,seg120,swap60,swap120,rev",
    }
    branch_names = tuple(x.strip() for x in (args.branches or default_branches[args.dataset]).split(",") if x.strip())
    unknown = [x for x in branch_names if x not in BRANCH_AUDIO]
    if unknown:
        raise SystemExit(f"unknown branches: {unknown}")

    if args.dataset == "omnivideobench":
        rows = flatten_omnivideobench(args.annotations, args.video_dir)
    else:
        rows = flatten_worldsense(args.annotations, args.video_dir)
    args.outdir.mkdir(parents=True, exist_ok=True)
    out_path = args.outdir / f"predictions_shard{args.shard_id:02d}of{args.num_shards:02d}.jsonl"
    expected = {"raw", *(f"branch_{b}" for b in branch_names)}
    done = completed_indices(out_path, expected) if args.resume else set()
    if out_path.exists() and not args.resume:
        out_path.unlink()

    runner = Qwen25OpenRunner(args.model_path, dtype=args.dtype)
    runtime_args = SimpleNamespace(
        max_video_frames=args.max_video_frames,
        max_pixels_per_frame=args.max_pixels_per_frame,
        branch_batch_size=args.branch_batch_size,
    )
    meta = {
        "dataset": args.dataset,
        "annotations": str(args.annotations),
        "video_dir": str(args.video_dir),
        "model_path": str(args.model_path),
        "branches": list(branch_names),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "branch_batch_size": args.branch_batch_size,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "note": "Open-code MCQ generalization run; no previous prediction results are read.",
    }
    (args.outdir / f"run_meta_shard{args.shard_id:02d}of{args.num_shards:02d}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    pending: list[dict[str, Any]] = []
    start_all = time.perf_counter()
    completed = 0
    for idx, row in enumerate(rows):
        if idx % args.num_shards != args.shard_id or idx in done:
            continue
        video_path = Path(row["video_path"])
        if not video_path.exists():
            err = output_base(row, idx, "error", args.shard_id)
            err.update({"error": f"missing video: {video_path}"})
            pending.append(err)
            continue
        sample = {
            "prompt": mcq_prompt(row["question"], row["options"]),
            "video_path": str(video_path),
            "duration_sec": read_duration_sec(str(video_path)),
            "choice_letters": row.get("choice_letters", list(LETTERS)),
        }
        try:
            raw, branch_rows = runner.run_mcq_audio_pool(sample, runtime_args, branch_names)
            raw_out = output_base(row, idx, "raw", args.shard_id)
            raw_out.update(raw)
            pending.append(raw_out)
            for branch, brow in zip(branch_names, branch_rows):
                out = output_base(row, idx, f"branch_{branch}", args.shard_id)
                out.update(brow)
                pending.append(out)
            completed += 1
            print(
                f"[{completed}] idx={idx} video={row['video_id']} raw={raw_out['prediction']} "
                f"elapsed={time.perf_counter() - start_all:.1f}s",
                flush=True,
            )
        except Exception as exc:
            err = output_base(row, idx, "error", args.shard_id)
            err.update({"error_type": type(exc).__name__, "error": str(exc)})
            pending.append(err)
            print(f"[error] idx={idx}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if pending:
            append_jsonl(out_path, pending)
            pending.clear()


if __name__ == "__main__":
    main()
