#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "usage: $0 MODEL_PATH ANNOTATIONS VIDEO_DIR OUTDIR [GPU_CSV] [MAD_AUDIO_ONLY_DIR ...]" >&2
  echo "note: omit MAD_AUDIO_ONLY_DIR for the paper main MAD setting unless the original run used audio-only WAVs" >&2
  exit 2
fi

MODEL_PATH="$1"
ANNOTATIONS="$2"
VIDEO_DIR="$3"
OUTDIR="$4"
if [[ $# -ge 5 ]]; then
  GPU_CSV="$5"
  shift 5
else
  GPU_CSV="${GPUS:-0}"
  shift 4
fi

PY="${PYTHON:-python}"
IFS=',' read -r -a GPU_LIST <<< "${GPU_CSV}"
WORLD_SIZE="${#GPU_LIST[@]}"
mkdir -p "${OUTDIR}"

AUDIO_ARGS=()
for audio_dir in "$@"; do
  AUDIO_ARGS+=(--audio-dir "${audio_dir}")
done

PIDS=()
for rank in "${!GPU_LIST[@]}"; do
  gpu="${GPU_LIST[$rank]}"
  log="${OUTDIR}/inference_shard$(printf '%02d' "${rank}")_gpu${gpu}.log"
  (
    CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" scripts/run_qwen25_inference.py \
      --model-path "${MODEL_PATH}" \
      --annotations "${ANNOTATIONS}" \
      --video-dir "${VIDEO_DIR}" \
      --outdir "${OUTDIR}" \
      --num-shards "${WORLD_SIZE}" \
      --shard-id "${rank}" \
      --resume \
      "${AUDIO_ARGS[@]}"
  ) > "${log}" 2>&1 &
  PIDS+=("$!")
  sleep 5
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    FAIL=1
  fi
done
if [[ "${FAIL}" -ne 0 ]]; then
  echo "one or more inference shards failed; see ${OUTDIR}" >&2
  exit 1
fi

MPRC_N_JOBS="${MPRC_N_JOBS:-12}" "${PY}" scripts/score_mprc.py \
  --annotations "${ANNOTATIONS}" \
  --predictions "${OUTDIR}"/predictions_shard*.jsonl \
  --outdir "${OUTDIR}/scored" \
  --max-k 5 \
  --selector "${MPRC_SELECTOR:-original}" \
  --selector-jitter-pp "${MPRC_SELECTOR_JITTER_PP:-0}" \
  --seed "${MPRC_SEED:-20260523}"
