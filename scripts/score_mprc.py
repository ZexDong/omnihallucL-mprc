#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from longomnihalluc_mprc.calibration import (  # noqa: E402
    BRANCHES,
    build_dataset,
    pair_metrics,
    train_select_mprc,
    video_fold_audit,
    yesno_to_int,
)
from longomnihalluc_mprc.io import read_jsonl, write_csv  # noqa: E402


def load_predictions(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(read_jsonl(path))
    return rows


def item_preds(
    annotation_rows: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    method: str,
) -> tuple[dict[int, int], list[str], list[str], Any]:
    by_idx: dict[int, dict[str, Any]] = {}
    for row in prediction_rows:
        if str(row.get("method")) == method and row.get("error") is None:
            by_idx[int(row["dataset_index"])] = row
    labels = []
    pair_ids = []
    video_ids = []
    preds: dict[int, int] = {}
    for old_i, ann in enumerate(annotation_rows):
        label = yesno_to_int(ann.get("answer"))
        if label is None:
            continue
        new_i = len(labels)
        labels.append(label)
        pair_ids.append(str(ann.get("pair_id")))
        video_ids.append(str(ann.get("video_id", "")))
        pred = yesno_to_int((by_idx.get(old_i) or {}).get("prediction_normalized"))
        if pred is not None:
            preds[new_i] = pred
    import numpy as np
    return preds, pair_ids, video_ids, np.asarray(labels, dtype=int)


def video_bootstrap_pair_ci(
    labels: Any,
    pair_ids: list[str],
    video_ids: list[str],
    preds: dict[int, int],
    *,
    iters: int,
    seed: int,
) -> tuple[float, float]:
    if iters <= 0:
        return 0.0, 0.0
    by_pair: dict[str, list[int]] = defaultdict(list)
    for i in preds:
        by_pair[pair_ids[i]].append(i)
    by_video: dict[str, list[int]] = defaultdict(list)
    for idxs in by_pair.values():
        if len(idxs) != 2:
            continue
        yes = next((i for i in idxs if int(labels[i]) == 1), None)
        no = next((i for i in idxs if int(labels[i]) == 0), None)
        if yes is None or no is None or yes not in preds or no not in preds:
            continue
        video_id = video_ids[yes] or video_ids[no]
        by_video[video_id].append(int(preds[yes] == 1 and preds[no] == 0))
    videos = sorted(by_video)
    if not videos:
        return 0.0, 0.0
    import numpy as np

    rng = np.random.default_rng(seed)
    vals = np.empty(int(iters), dtype=float)
    for b in range(int(iters)):
        correct = total = 0
        for video in rng.choice(videos, size=len(videos), replace=True):
            items = by_video[str(video)]
            correct += int(sum(items))
            total += len(items)
        vals[b] = correct / total if total else 0.0
    low, high = np.quantile(vals, [0.025, 0.975])
    return 100.0 * float(low), 100.0 * float(high)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_seed(value: str) -> int | None:
    lowered = value.strip().lower()
    if lowered in {"random", "none"}:
        return None
    return int(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score open MPRC from fresh Qwen2.5-Omni predictions.")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--model-name", default="Qwen2.5-Omni-7B")
    parser.add_argument("--max-k", type=int, default=5)
    parser.add_argument("--branches", default=",".join(BRANCHES))
    parser.add_argument(
        "--include-text-prior",
        dest="include_text_prior",
        action="store_true",
        default=True,
        help="Include the text-only negative/probe features in MPRC. Enabled by default.",
    )
    parser.add_argument(
        "--no-text-prior",
        "--no-include-text-prior",
        dest="include_text_prior",
        action="store_false",
        help="Disable text-only negative/probe features for a controlled no-text comparison.",
    )
    parser.add_argument(
        "--selector",
        choices=["original", "stability"],
        default="original",
        help="MPRC fold selector: original training-fold accuracy selector or stability-penalized selector.",
    )
    parser.add_argument(
        "--selector-jitter-pp",
        type=float,
        default=0.0,
        help="Optional Gaussian selector jitter in percentage points. Keep 0 for deterministic paper reproduction.",
    )
    parser.add_argument(
        "--seed",
        default="20260523",
        help="Integer seed for optional selector jitter, or 'random' for a non-deterministic sensitivity run.",
    )
    parser.add_argument("--ci-iters", type=int, default=2000, help="Video-level bootstrap iterations for SPA 95%% CI.")
    parser.add_argument("--ci-seed", type=int, default=20260523)
    args = parser.parse_args()
    seed = parse_seed(args.seed)

    annotation_rows = read_jsonl(args.annotations)
    prediction_rows = load_predictions(args.predictions)
    branch_names = tuple(x.strip() for x in args.branches.split(",") if x.strip())

    out_rows: list[dict[str, Any]] = []
    for label, method in [("Raw AV", "raw"), ("Text-only", "text_only"), ("MAD", "mad")]:
        preds, pair_ids, video_ids, labels = item_preds(annotation_rows, prediction_rows, method)
        metrics = pair_metrics(labels, pair_ids, preds)
        ci_low, ci_high = video_bootstrap_pair_ci(
            labels,
            pair_ids,
            video_ids,
            preds,
            iters=args.ci_iters,
            seed=args.ci_seed,
        )
        out_rows.append({
            "model": args.model_name,
            "method": label,
            "rows": metrics["rows"],
            "pairs": metrics["pairs"],
            "correct_pairs": metrics["correct_pairs"],
            "SPA": 100.0 * metrics["pair_acc"],
            "SPA_ci_low": ci_low,
            "SPA_ci_high": ci_high,
            "item_acc": 100.0 * metrics["item_acc"],
            "pY": 100.0 * metrics["pY"],
            "YN": 100.0 * metrics["YN"],
            "YY": 100.0 * metrics["YY"],
            "NY": 100.0 * metrics["NY"],
            "NN": 100.0 * metrics["NN"],
        })

    ds = build_dataset(
        annotation_rows,
        prediction_rows,
        max_k=args.max_k,
        branch_names=branch_names,
        include_text=args.include_text_prior,
    )
    audit = video_fold_audit(ds)
    mprc_preds, selection_rows, candidate_fold_rows = train_select_mprc(
        ds,
        selector=args.selector,
        seed=seed,
        selector_jitter_pp=args.selector_jitter_pp,
    )
    metrics = pair_metrics(ds.labels, ds.pair_ids, mprc_preds)
    ci_low, ci_high = video_bootstrap_pair_ci(
        ds.labels,
        ds.pair_ids,
        ds.video_ids,
        mprc_preds,
        iters=args.ci_iters,
        seed=args.ci_seed,
    )
    out_rows.append({
        "model": args.model_name,
        "method": "MPRC + text-prior" if args.include_text_prior else "MPRC w/o text-prior",
        "selector": args.selector,
        "seed": "random" if seed is None else seed,
        "selector_jitter_pp": args.selector_jitter_pp,
        "include_text_prior": int(args.include_text_prior),
        "rows": metrics["rows"],
        "pairs": metrics["pairs"],
        "correct_pairs": metrics["correct_pairs"],
        "SPA": 100.0 * metrics["pair_acc"],
        "SPA_ci_low": ci_low,
        "SPA_ci_high": ci_high,
        "item_acc": 100.0 * metrics["item_acc"],
        "pY": 100.0 * metrics["pY"],
        "YN": 100.0 * metrics["YN"],
        "YY": 100.0 * metrics["YY"],
        "NY": 100.0 * metrics["NY"],
        "NN": 100.0 * metrics["NN"],
        "mean_selected_K": sum(float(r["branch_count"]) for r in selection_rows) / len(selection_rows),
    })

    args.outdir.mkdir(parents=True, exist_ok=True)
    write_csv(args.outdir / "summary.csv", out_rows)
    write_csv(args.outdir / "selection_by_fold.csv", selection_rows)
    write_csv(args.outdir / "candidate_fold_rows.csv", candidate_fold_rows)
    write_json(args.outdir / "fold_audit.json", audit)
    write_json(args.outdir / "run_summary.json", out_rows)
    print(
        "Fold audit: "
        f"rows={audit['rows']}, pairs={audit['pairs']}, videos={audit['videos']}, "
        f"split_videos={audit['split_videos']}, split_pairs={audit['split_pairs']}"
    )
    for row in out_rows:
        print(
            f"{row['method']}: SPA={row['SPA']:.2f} "
            f"[{row['SPA_ci_low']:.2f}, {row['SPA_ci_high']:.2f}] "
            f"({row['correct_pairs']}/{row['pairs']}), item={row['item_acc']:.2f}, pY={row['pY']:.2f}"
        )


if __name__ == "__main__":
    main()
