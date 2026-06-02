#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


METHOD_MAP = {
    "baseline": "raw",
    "text_only": "text_only",
    "mad": "mad",
    "sdcd_probe_audio_shift_30": "branch_sh30",
    "sdcd_probe_audio_shift_60": "branch_sh60",
    "sdcd_probe_audio_segment_shift_60": "branch_seg60",
    "sdcd_probe_audio_segment_shift_90": "branch_seg90",
    "sdcd_probe_audio_segment_swap_adj_60": "branch_swap60",
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "data", "samples"):
            rows = payload.get(key)
            if isinstance(rows, list):
                return rows
    raise ValueError(f"unsupported result JSON schema: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert external model JSON outputs to the open MPRC JSONL schema.")
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--ds-tag", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-video-frames", type=int, default=256)
    parser.add_argument("--methods", default=",".join(METHOD_MAP))
    args = parser.parse_args()

    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    unknown = [x for x in methods if x not in METHOD_MAP]
    if unknown:
        raise SystemExit(f"unknown external methods: {unknown}")

    out_rows: list[dict[str, Any]] = []
    for method in methods:
        path = args.result_root / f"{args.ds_tag}__{method}__av__f{args.max_video_frames}.json"
        rows = load_rows(path)
        mapped = METHOD_MAP[method]
        for row in rows:
            rec = dict(row)
            rec["method"] = mapped
            if "answer" not in rec and "ground_truth" in rec:
                rec["answer"] = rec["ground_truth"]
            out_rows.append(rec)

    out_rows.sort(key=lambda r: (int(r.get("dataset_index", -1)), str(r.get("method", ""))))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=True) + "\n")
    print(f"wrote {len(out_rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
