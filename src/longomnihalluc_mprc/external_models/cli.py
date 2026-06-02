"""Command-line orchestration for external-model OmniHalluc-L inference."""

from __future__ import annotations

from .base import *  # noqa: F403
from .minicpm_adapter import MiniCPMAdapter
from .omnivinci_adapter import OmniVinciAdapter

def build_adapter(args: argparse.Namespace) -> BaseAdapter:
    if args.model_kind == "minicpm":
        return MiniCPMAdapter(args)
    if args.model_kind == "omnivinci":
        return OmniVinciAdapter(args)
    raise ValueError(args.model_kind)


def merge_outputs(args: argparse.Namespace, methods: list[str], rows: list[dict[str, Any]]) -> None:
    expected = len(rows) if args.max_samples <= 0 else min(len(rows), args.max_samples)
    for method in methods:
        out_path = result_path(Path(args.output_dir), args.ds_tag, method, args.max_video_frames)
        merged: OrderedDict[str, dict[str, Any]] = OrderedDict()
        pdir = out_path.with_suffix(out_path.suffix + ".partial")
        if pdir.exists():
            for p in sorted(pdir.glob("rank*.json")):
                for rec in load_result_list(p):
                    sid = str(rec.get("sample_id") or "")
                    if sid and sid not in merged:
                        merged[sid] = rec
        ordered = sorted(merged.values(), key=lambda r: int(r.get("dataset_index", 0)))
        write_json_atomic(out_path, ordered)
        cfg = {
            "model_kind": args.model_kind,
            "model_path": str(args.model_path),
            "data_file": str(args.data_file),
            "video_dir": str(args.video_dir),
            "method": method,
            "rows": len(ordered),
            "expected_rows": expected,
            "max_video_frames": args.max_video_frames,
            "context_limit": args.context_limit,
            "omnivinci_audio_length": args.omnivinci_audio_length,
            "omnivinci_vision_chunk": args.omnivinci_vision_chunk,
            "assistant_answer_prefix": args.assistant_answer_prefix,
            "minicpm_system_mode": getattr(args, "minicpm_system_mode", None),
            "minicpm_decode_mode": getattr(args, "minicpm_decode_mode", None),
            "minicpm_baseline_mode": getattr(args, "minicpm_baseline_mode", None),
            "minicpm_forced_tts_template": getattr(args, "minicpm_forced_tts_template", None),
            "minicpm_prompt_layout": getattr(args, "minicpm_prompt_layout", None),
            "minicpm_stack_frames": getattr(args, "minicpm_stack_frames", None),
            "minicpm_max_slice_nums": getattr(args, "minicpm_max_slice_nums", None),
            "minicpm_resize_long_edge": getattr(args, "minicpm_resize_long_edge", None),
            "minicpm_audio_adjust_length": getattr(args, "minicpm_audio_adjust_length", None),
            "minicpm_audio_parts_mode": getattr(args, "minicpm_audio_parts_mode", None),
            "minicpm_generate_tts_template": getattr(args, "minicpm_generate_tts_template", None),
            "minicpm_generate_max_new_tokens": getattr(args, "minicpm_generate_max_new_tokens", None),
            "minicpm_generate_num_beams": getattr(args, "minicpm_generate_num_beams", None),
            "minicpm_generate_do_sample": getattr(args, "minicpm_generate_do_sample", None),
            "minicpm_generate_temperature": getattr(args, "minicpm_generate_temperature", None),
            "minicpm_generate_top_p": getattr(args, "minicpm_generate_top_p", None),
            "minicpm_enable_thinking": getattr(args, "minicpm_enable_thinking", None),
            "minicpm_answer_parser": getattr(args, "minicpm_answer_parser", None),
            "prefetch_workers": args.prefetch_workers,
            "prefetch_video_bytes": args.prefetch_video_bytes,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }
        write_json_atomic(out_path.with_suffix(".config.json"), cfg)
        print(f"[merge] {method}: {len(ordered)}/{expected} -> {out_path}")
        if args.score and len(ordered) > 0:
            print(
                "[score] merged external JSON written. Convert it with "
                "scripts/convert_external_predictions.py and score with "
                "scripts/score_mprc.py.",
                file=sys.stderr,
            )


def write_status(status_path: Path, payload: dict[str, Any]) -> None:
    payload = dict(payload)
    payload["timestamp"] = time.time()
    write_json_atomic(status_path, payload)


def run_rank(args: argparse.Namespace, methods: list[str], rows: list[dict[str, Any]]) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / f"{args.ds_tag}__rank{args.rank:03d}.status.json"
    out_paths = {
        method: result_path(output_dir, args.ds_tag, method, args.max_video_frames)
        for method in methods
    }
    partials = {method: partial_path(path, args.rank) for method, path in out_paths.items()}
    results = {method: load_done(partials[method]) for method in methods}
    global_done: dict[str, set[str]] = {}
    for method, out_path in out_paths.items():
        done = set(results[method])
        pdir = out_path.with_suffix(out_path.suffix + ".partial")
        if pdir.exists():
            for part in sorted(pdir.glob("rank*.json")):
                done.update(load_done(part))
        global_done[method] = done

    video_ids = sorted({row["video_id"] for row in rows})
    owned = {vid for i, vid in enumerate(video_ids) if i % args.world_size == args.rank}
    my_rows = [row for row in rows if row["video_id"] in owned]
    my_rows.sort(key=lambda r: (r["video_id"], int(r["dataset_index"])))
    if args.max_samples > 0:
        my_rows = my_rows[: args.max_samples]
    pending_rows = [
        row for row in my_rows if any(row["sample_id"] not in global_done[method] for method in methods)
    ]
    skipped_global = sum(
        1 for row in my_rows if row not in pending_rows and row["sample_id"] not in next(iter(results.values()), {})
    )

    print(
        f"[rank {args.rank}/{args.world_size}] model={args.model_kind} "
        f"videos={len(owned)} rows={len(my_rows)} pending_rows={len(pending_rows)} "
        f"global_skip_rows={skipped_global} methods={','.join(methods)} "
        f"prefetch_workers={args.prefetch_workers}"
    )
    adapter = build_adapter(args)
    total_done = sum(len(results[m]) for m in methods)
    last_save = time.time()
    start_all = time.time()
    last_video = None
    processed_samples = 0
    executor: ThreadPoolExecutor | None = None
    prefetch_futures: dict[int, Future] = {}
    next_prefetch_idx = 0

    def submit_prefetch(row: dict[str, Any] | None) -> Future | None:
        if executor is None or row is None:
            return None
        return executor.submit(adapter.prefetch_sample_for_methods, row, tuple(methods))

    if int(args.prefetch_workers) > 0:
        executor = ThreadPoolExecutor(max_workers=int(args.prefetch_workers))
        next_prefetch_idx = 1
        while next_prefetch_idx < len(pending_rows) and len(prefetch_futures) < int(args.prefetch_workers):
            future = submit_prefetch(pending_rows[next_prefetch_idx])
            if future is not None:
                prefetch_futures[next_prefetch_idx] = future
            next_prefetch_idx += 1

    try:
        for idx, row in enumerate(pending_rows):
            prefetch_future = prefetch_futures.pop(idx, None)
            if prefetch_future is not None:
                try:
                    prefetch_future.result()
                except Exception as exc:
                    print(
                        f"[rank {args.rank}] prefetch warning sid={row['sample_id']} "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
            while next_prefetch_idx < len(pending_rows) and len(prefetch_futures) < int(args.prefetch_workers):
                future = submit_prefetch(pending_rows[next_prefetch_idx])
                if future is not None:
                    prefetch_futures[next_prefetch_idx] = future
                next_prefetch_idx += 1
            if row["video_id"] != last_video:
                last_video = row["video_id"]
                print(f"[rank {args.rank}] video={last_video}", flush=True)
            adapter.start_sample()
            for method in methods:
                if row["sample_id"] in results[method] or row["sample_id"] in global_done[method]:
                    continue
                rec = adapter.run_method(row, method)
                results[method][row["sample_id"]] = rec
                global_done[method].add(row["sample_id"])
                total_done += 1
                if total_done % max(1, args.log_interval) == 0:
                    elapsed = max(1e-6, time.time() - start_all)
                    print(
                        f"[rank {args.rank}] done_method_rows={total_done} "
                        f"rate={total_done/elapsed:.3f}/s last={method} sid={row['sample_id']} "
                        f"pred={rec.get('prediction')}",
                        flush=True,
                    )
            processed_samples += 1
            if processed_samples % max(1, args.save_interval) == 0 or time.time() - last_save > 300:
                for method in methods:
                    write_json_atomic(partials[method], list(results[method].values()))
                write_status(
                    status_path,
                    {
                        "rank": args.rank,
                        "world_size": args.world_size,
                        "processed_samples": len(my_rows) - len(pending_rows) + processed_samples,
                        "total_samples": len(my_rows),
                        "pending_rows_at_start": len(pending_rows),
                        "method_rows": {m: len(results[m]) for m in methods},
                    },
                )
                last_save = time.time()
    finally:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    for method in methods:
        write_json_atomic(partials[method], list(results[method].values()))
    write_status(
        status_path,
        {
            "rank": args.rank,
            "world_size": args.world_size,
            "processed_samples": len(my_rows) - len(pending_rows) + processed_samples,
            "total_samples": len(my_rows),
            "pending_rows_at_start": len(pending_rows),
            "method_rows": {m: len(results[m]) for m in methods},
            "complete": True,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-kind", choices=["minicpm", "omnivinci"], required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ds-tag", required=True)
    parser.add_argument("--methods", default=",".join(METHODS_DEFAULT))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-video-frames", type=int, default=256)
    parser.add_argument("--context-limit", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--alpha-audio", type=float, default=1.0)
    parser.add_argument("--save-interval", type=int, default=4)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--media-cache-videos", type=int, default=1)
    parser.add_argument("--prefetch-workers", type=int, default=1)
    parser.add_argument(
        "--prefetch-video-bytes",
        type=int,
        default=67108864,
        help="Bytes of each video to read ahead for OS page cache; negative means full file.",
    )
    parser.add_argument("--omnivinci-audio-length", default="max_3600")
    parser.add_argument("--omnivinci-vision-chunk", type=int, default=16)
    parser.add_argument(
        "--assistant-answer-prefix",
        default="",
        help=(
            "Optional text appended after the assistant generation prompt before "
            "taking forced logits, e.g. 'Answer:' for models that otherwise put "
            "special/thinking tokens at the first answer position."
        ),
    )
    parser.add_argument(
        "--minicpm-system-mode",
        choices=["none", "plain", "official_omni", "official_default"],
        default="plain",
        help="MiniCPM system prompt variant; official_omni follows the model README for omni input.",
    )
    parser.add_argument(
        "--minicpm-decode-mode",
        choices=["forced_logits", "generate"],
        default="forced_logits",
        help="MiniCPM decode path for baseline/text_only runs.",
    )
    parser.add_argument(
        "--minicpm-generate-tts-template",
        choices=["auto", "always", "never"],
        default="auto",
        help="MiniCPM model.chat TTS-template policy for generate decode runs.",
    )
    parser.add_argument(
        "--minicpm-generate-max-new-tokens",
        type=int,
        default=8,
        help="MiniCPM model.chat generation budget for generate decode runs.",
    )
    parser.add_argument(
        "--minicpm-generate-num-beams",
        type=int,
        default=3,
        help="MiniCPM model.chat beam count; model.chat defaults to 3 when do_sample=False.",
    )
    parser.add_argument(
        "--minicpm-generate-do-sample",
        action="store_true",
        help="Use sampling for MiniCPM model.chat generate runs.",
    )
    parser.add_argument(
        "--minicpm-generate-temperature",
        type=float,
        default=0.7,
        help="MiniCPM model.chat sampling temperature recorded in result metadata.",
    )
    parser.add_argument(
        "--minicpm-generate-top-p",
        type=float,
        default=0.8,
        help="MiniCPM model.chat top-p recorded in result metadata.",
    )
    parser.add_argument(
        "--minicpm-enable-thinking",
        action="store_true",
        help="Enable MiniCPM thinking mode for model.chat generate decode.",
    )
    parser.add_argument(
        "--minicpm-answer-parser",
        choices=["strict", "unique_yesno", "final_yesno"],
        default="strict",
        help="How to extract Yes/No from MiniCPM generated text.",
    )
    parser.add_argument(
        "--minicpm-baseline-mode",
        choices=["av", "v", "a"],
        default="av",
        help="MiniCPM input mode used for the baseline method.",
    )
    parser.add_argument(
        "--minicpm-forced-tts-template",
        choices=["auto", "always", "never"],
        default="auto",
        help="TTS-template policy for MiniCPM forced-logit prompt construction.",
    )
    parser.add_argument(
        "--minicpm-prompt-layout",
        choices=["omni_concat", "chat_newline", "auto"],
        default="omni_concat",
        help="How MiniCPM placeholder/text content is joined before chat templating.",
    )
    parser.add_argument(
        "--minicpm-stack-frames",
        type=int,
        default=1,
        help="MiniCPM official high-refresh stack_frames parameter.",
    )
    parser.add_argument(
        "--minicpm-max-slice-nums",
        type=int,
        default=1,
        help="MiniCPM image slicing budget passed as max_slice_nums; 1 disables extra tiling.",
    )
    parser.add_argument(
        "--minicpm-resize-long-edge",
        type=int,
        default=0,
        help="Resize MiniCPM video frames so the long edge is at most this many pixels before processor; 0 disables.",
    )
    parser.add_argument(
        "--minicpm-audio-adjust-length",
        action="store_true",
        help="Use MiniCPM utility adjust_audio_length=True when slicing audio.",
    )
    parser.add_argument(
        "--minicpm-audio-parts-mode",
        choices=["native", "merge"],
        default="native",
        help="Whether MiniCPM forced-logit processor keeps one audio feature per placeholder or follows model.chat audio_parts merging.",
    )
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.context_limit <= 0:
        args.context_limit = 40960 if args.model_kind == "minicpm" else 32768
    return args


def main() -> None:
    args = parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in methods if m not in METHODS_DEFAULT]
    if unknown:
        raise SystemExit(f"Unknown methods: {unknown}")
    rows = read_jsonl(args.data_file)
    if args.merge_only:
        merge_outputs(args, methods, rows)
        return
    run_rank(args, methods, rows)


if __name__ == "__main__":
    main()
