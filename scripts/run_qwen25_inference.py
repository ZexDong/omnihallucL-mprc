#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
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
    find_audio,
    read_duration_sec,
    read_jsonl,
)


def base_question(row: dict[str, Any]) -> str:
    return "Is the following statement about the video correct: " + str(row["query"])


def output_base(row: dict[str, Any], dataset_index: int, method: str, shard_id: int) -> dict[str, Any]:
    return {
        "dataset_index": dataset_index,
        "video_id": str(row["video_id"]),
        "pair_id": str(row.get("pair_id", "")),
        "answer": str(row["answer"]),
        "method": method,
        "shard_id": shard_id,
        "hallucination_main_type": str(row.get("hallucination_main_type", "")),
        "hallucination_subtype": str(row.get("hallucination_subtype", "")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run open Qwen2.5-Omni Raw AV, MAD, and MPRC branch inference.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, action="append", default=[])
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--branches", default="sh30,sh60,seg60,seg90,swap60")
    parser.add_argument("--max-video-frames", type=int, default=256)
    parser.add_argument("--max-pixels-per-frame", type=int, default=100352)
    parser.add_argument("--branch-batch-size", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--plausibility-beta", type=float, default=0.1)
    parser.add_argument("--write-every", type=int, default=1)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--resume", action="store_true", help="Skip dataset indices already fully written in this shard output.")
    parser.add_argument(
        "--global-resume-glob",
        action="append",
        default=[],
        help="Prediction JSONL glob(s) used to skip completed dataset indices across previous shards.",
    )
    parser.add_argument("--only-text-only", action="store_true", help="Append only the text-only probe for this shard.")
    parser.add_argument("--skip-mad", action="store_true", help="Skip the auxiliary MAD baseline and run only MPRC-required predictions.")
    args = parser.parse_args()

    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise SystemExit("--shard-id must be in [0, num_shards)")
    branch_names = tuple(x.strip() for x in args.branches.split(",") if x.strip())
    unknown = [b for b in branch_names if b not in BRANCH_AUDIO]
    if unknown:
        raise SystemExit(f"unknown branches: {unknown}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(args.annotations)
    runner = Qwen25OpenRunner(args.model_path, dtype=args.dtype)
    runtime_args = SimpleNamespace(
        max_video_frames=args.max_video_frames,
        max_pixels_per_frame=args.max_pixels_per_frame,
        branch_batch_size=args.branch_batch_size,
        gamma=args.gamma,
        plausibility_beta=args.plausibility_beta,
    )
    out_path = args.outdir / f"predictions_shard{args.shard_id:02d}of{args.num_shards:02d}.jsonl"
    if args.only_text_only:
        expected_methods = {"text_only"}
    else:
        expected_methods = {"raw", "text_only", *(f"branch_{b}" for b in branch_names)}
        if not args.skip_mad:
            expected_methods.add("mad")
    completed: set[int] = set()
    resume_paths = [out_path]
    for pattern in args.global_resume_glob:
        resume_paths.extend(Path(x) for x in glob.glob(pattern))
    if args.resume and any(path.exists() for path in resume_paths):
        seen: dict[int, set[str]] = {}
        for resume_path in sorted(set(resume_paths)):
            if not resume_path.exists():
                continue
            with resume_path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    idx = int(row.get("dataset_index", -1))
                    method = str(row.get("method", ""))
                    if idx >= 0:
                        seen.setdefault(idx, set()).add(method)
        completed = {idx for idx, methods in seen.items() if expected_methods.issubset(methods)}
        print(f"[resume] {out_path}: completed_indices={len(completed)}", flush=True)
    elif out_path.exists():
        out_path.unlink()
    meta = {
        "model_path": str(args.model_path),
        "annotations": str(args.annotations),
        "video_dir": str(args.video_dir),
        "audio_dir": [str(x) for x in args.audio_dir],
        "branches": list(branch_names),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "max_video_frames": args.max_video_frames,
        "max_pixels_per_frame": args.max_pixels_per_frame,
        "branch_batch_size": args.branch_batch_size,
        "gamma": args.gamma,
        "plausibility_beta": args.plausibility_beta,
        "only_text_only": bool(args.only_text_only),
        "skip_mad": bool(args.skip_mad),
        "resume": bool(args.resume),
        "global_resume_glob": list(args.global_resume_glob),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "note": "Open-code run; no previous prediction results are read.",
    }
    meta_mode = "text_only" if args.only_text_only else "full"
    (args.outdir / f"run_meta_{meta_mode}_shard{args.shard_id:02d}of{args.num_shards:02d}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    pending: list[dict[str, Any]] = []
    done = 0
    start_all = time.perf_counter()
    for dataset_index, row in enumerate(rows):
        if dataset_index % args.num_shards != args.shard_id:
            continue
        if dataset_index in completed:
            continue
        video_id = str(row["video_id"])
        video_path = args.video_dir / f"{video_id}.mp4"
        if not args.only_text_only and not video_path.exists():
            print(f"[skip] missing video {video_path}", flush=True)
            continue
        sample = {
            "question": base_question(row),
            "video_path": str(video_path),
            "audio_path": "" if args.only_text_only else find_audio(video_id, args.audio_dir),
            "duration_sec": 0.0 if args.only_text_only else read_duration_sec(str(video_path)),
        }
        try:
            text_out = output_base(row, dataset_index, "text_only", args.shard_id)
            text_out.update(runner.run_text_only(sample))
            pending.append(text_out)

            if not args.only_text_only:
                t0 = time.perf_counter()
                raw, branch_rows = runner.run_audio_pool(sample, runtime_args, branch_names)
                raw_out = output_base(row, dataset_index, "raw", args.shard_id)
                raw_out.update(raw)
                raw_out["inference_time"] = time.perf_counter() - t0
                pending.append(raw_out)

                mad_out = None
                if not args.skip_mad:
                    t1 = time.perf_counter()
                    mad = runner.run_mad(sample, runtime_args)
                    mad_out = output_base(row, dataset_index, "mad", args.shard_id)
                    mad_out.update(mad)
                    mad_out["inference_time"] = time.perf_counter() - t1
                    pending.append(mad_out)

                for branch, brow in zip(branch_names, branch_rows):
                    out = output_base(row, dataset_index, f"branch_{branch}", args.shard_id)
                    out.update(brow)
                    pending.append(out)
            done += 1
            status = f"[{done}] idx={dataset_index} video={video_id} text={text_out['prediction_normalized']}"
            if not args.only_text_only:
                status += f" raw={raw_out['prediction_normalized']}"
                if mad_out is not None:
                    status += f" mad={mad_out['prediction_normalized']}"
            print(f"{status} elapsed={time.perf_counter() - start_all:.1f}s", flush=True)
        except Exception as exc:
            err = output_base(row, dataset_index, "error", args.shard_id)
            err.update({"error_type": type(exc).__name__, "error": str(exc)})
            pending.append(err)
            print(f"[error] idx={dataset_index} video={video_id}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if len(pending) >= args.write_every:
            append_jsonl(out_path, pending)
            pending = []

    if pending:
        append_jsonl(out_path, pending)
    print(out_path)


if __name__ == "__main__":
    main()
