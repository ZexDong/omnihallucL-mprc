# OmniHalluc-L MPRC Open Code

This repository contains the open implementation of **MPRC**
(Modality-Prior Reliability Calibration) for long-form omni hallucination
evaluation.

The code provides the inference, calibration, and scoring pipeline used to
evaluate Qwen2.5-Omni-7B on OmniHalluc-L. The full OmniHalluc-L dataset will be
released after paper acceptance.

## Scope

This repository is an open-code release for the MPRC method. It is designed to
run on a fixed OmniHalluc-L annotation file and a corresponding local video
directory.

The official open reproduction target is:

- Model: Qwen2.5-Omni-7B
- Task: OmniHalluc-L Yes/No hallucination evaluation
- Metric: strict-pair accuracy
- Protocol: video-level five-fold calibration
- Methods: Raw AV, MAD, and MPRC

Other model results reported in the paper are reference results and are not
required for the core open-code reproduction.

## Dataset

The full OmniHalluc-L dataset is not included in this pre-release repository.
It will be released after paper acceptance.

Before the dataset release, this repository includes `data/example_format.jsonl`
only to illustrate the expected JSONL format.

Each annotation row is a single Yes/No claim about a video:

```json
{
  "pair_id": "pair_0001",
  "video_id": "example_video_id",
  "query": "A claim about the video.",
  "answer": "Yes",
  "hallucination_main_type": "cross_modal_temporal",
  "hallucination_subtype": "temporal_inversion",
  "modality_required": "both",
  "distance_bucket": "medium"
}
```

Each strict pair contains two rows with the same `pair_id`: one supported claim
with answer `Yes` and one counterfactual claim with answer `No`.

During inference, each row is processed independently.

## Install

```bash
python -m pip install -e .
```

The important runtime dependencies are listed in `requirements.txt` and
`pyproject.toml`: PyTorch, Transformers, qwen-omni-utils, NumPy,
scikit-learn, decord, soundfile, librosa, and tqdm.

## Qwen2.5-Omni Inference

After the OmniHalluc-L dataset is released, run Qwen2.5-Omni-7B inference with
explicit local paths:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_qwen25_inference.py \
  --model-path /path/to/Qwen2.5-Omni-7B \
  --annotations data/omnihallucl.jsonl \
  --video-dir /path/to/videos \
  --outdir /path/to/output \
  --num-shards 1 \
  --shard-id 0
```

For multiple GPUs, start one process per GPU with the same output directory and
different `--shard-id` values.

The script writes per-item predictions for:

- `raw`: Raw AV prediction
- `text_only`: text-only probe
- `mad`: MAD baseline
- `branch_*`: MPRC audio counterfactual branches

## MPRC Scoring

After all inference shards finish, run:

```bash
python scripts/score_mprc.py \
  --annotations data/omnihallucl.jsonl \
  --predictions /path/to/output/predictions_shard*.jsonl \
  --outdir /path/to/output/scored \
  --selector original
```

The scorer performs video-level five-fold calibration. For each held-out video
fold, MPRC selects the calibration head and audio branch subset using only the
training folds, then evaluates on the held-out fold.

The scorer reports:

- strict-pair accuracy
- item accuracy
- prediction balance
- video-bootstrap confidence intervals
- selected branch subsets by fold
- fold audit statistics

For a valid video-level split, `fold_audit.json` should report:

```text
split_videos = 0
split_pairs = 0
```

## MCQ Generalization

The open MCQ evaluator supports OmniVideoBench and WorldSense-style annotation
files:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_qwen25_mcq_inference.py \
  --dataset omnivideobench \
  --model-path /path/to/Qwen2.5-Omni-7B \
  --annotations /path/to/omnivideobench.json \
  --video-dir /path/to/omnivideobench_videos \
  --outdir /path/to/output/omnivideobench

python scripts/score_mcq.py \
  --predictions /path/to/output/omnivideobench/predictions_shard*.jsonl \
  --outdir /path/to/output/omnivideobench/scored
```

Use `--dataset worldsense` with the WorldSense QA JSON and video directory for
the second generalization benchmark. The scorer reports Raw AV, each audio
counterfactual branch, and a video-fold branch-selection MPRC row.
WorldSense contains both 4-option and 3-option questions; the evaluator keeps
all questions whose answer is within the available option letters and restricts
logit decoding/calibration to those letters.

## Method Summary

MPRC calibrates model reliability using signals available for the same query at
inference time:

- Raw AV confidence
- text-only probe response
- audio counterfactual branch responses
- score geometry and uncertainty features

The final prediction is made independently for each sample. Strict-pair
accuracy is used as the evaluation metric.

## Text-Only Probe Setting

By default, the main MPRC scorer includes text-only probe features. To remove
this signal for a controlled comparison:

```bash
python scripts/score_mprc.py \
  --annotations data/omnihallucl.jsonl \
  --predictions /path/to/output/predictions_shard*.jsonl \
  --outdir /path/to/output/scored_no_text \
  --selector original \
  --no-text-prior
```

## Reproducibility

For the main deterministic reproduction, use:

```bash
--selector original
--selector-jitter-pp 0
--seed 20260523
```

## License

The code license is provided in `LICENSE`.

## Citation

```bibtex
@inproceedings{omnihallucl_mprc,
  title = {OmniHalluc-L: Counterfactual Benchmarking and Modality-Perturbation Calibration for Long-Form Omni Hallucination},
  author = {Anonymous Authors},
  booktitle = {Proceedings of EMNLP},
  year = {2026}
}
```
