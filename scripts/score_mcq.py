#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from longomnihalluc_mprc.calibration import stable_fold  # noqa: E402
from longomnihalluc_mprc.io import read_jsonl, write_csv  # noqa: E402

LETTERS = ("A", "B", "C", "D")


def row_letters(row: dict[str, Any]) -> tuple[str, ...]:
    raw = row.get("choice_letters")
    if isinstance(raw, list):
        out = tuple(str(x).strip().upper() for x in raw if str(x).strip().upper() in LETTERS)
        if out:
            return out
    return LETTERS


def accuracy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = correct = valid = 0
    pred_counts = Counter()
    for row in rows:
        pred = str(row.get("prediction", "")).strip().upper()[:1]
        answer = str(row.get("answer", "")).strip().upper()[:1]
        choices = row_letters(row)
        if answer not in choices:
            continue
        total += 1
        if pred in choices:
            valid += 1
            pred_counts[pred] += 1
            correct += int(pred == answer)
    return {
        "n": total,
        "correct": correct,
        "acc": correct / total if total else 0.0,
        "valid": valid,
        "valid_rate": valid / total if total else 0.0,
        "pred_A": pred_counts["A"] / total if total else 0.0,
        "pred_B": pred_counts["B"] / total if total else 0.0,
        "pred_C": pred_counts["C"] / total if total else 0.0,
        "pred_D": pred_counts["D"] / total if total else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score open MCQ generalization predictions.")
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for path in args.predictions:
        rows.extend(read_jsonl(path))

    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        method = str(row.get("method", ""))
        if method and method != "error":
            by_method[method].append(row)

    summary: list[dict[str, Any]] = []
    for method in sorted(by_method):
        metrics = accuracy(by_method[method])
        summary.append({"method": method, **metrics})

    raw_by_idx = {int(row["dataset_index"]): row for row in by_method.get("raw", [])}
    branch_methods = sorted(m for m in by_method if m.startswith("branch_"))
    folds = sorted({stable_fold(str(row.get("video_id", ""))) for row in raw_by_idx.values()})
    selected_rows: list[dict[str, Any]] = []
    mprc_rows: list[dict[str, Any]] = []
    for fold in folds:
        train_idxs = {idx for idx, row in raw_by_idx.items() if stable_fold(str(row.get("video_id", ""))) != fold}
        test_idxs = {idx for idx, row in raw_by_idx.items() if stable_fold(str(row.get("video_id", ""))) == fold}
        best_method = "raw"
        best_acc = accuracy([raw_by_idx[i] for i in train_idxs])["acc"]
        for method in branch_methods:
            by_idx = {int(row["dataset_index"]): row for row in by_method[method]}
            train_rows = [by_idx[i] for i in train_idxs if i in by_idx]
            acc = accuracy(train_rows)["acc"]
            if acc > best_acc:
                best_acc = acc
                best_method = method
        selected_rows.append({"fold": fold, "selected": best_method, "train_acc": best_acc})
        chosen = raw_by_idx if best_method == "raw" else {int(row["dataset_index"]): row for row in by_method[best_method]}
        mprc_rows.extend(chosen[i] for i in sorted(test_idxs) if i in chosen)

    if mprc_rows:
        summary.append({"method": "MPRC video-fold branch-select", **accuracy(mprc_rows)})

    args.outdir.mkdir(parents=True, exist_ok=True)
    write_csv(args.outdir / "summary.csv", summary)
    write_csv(args.outdir / "selection_by_fold.csv", selected_rows)
    for row in summary:
        print(
            f"{row['method']}: acc={100*row['acc']:.2f} "
            f"({row['correct']}/{row['n']}), valid={100*row['valid_rate']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
