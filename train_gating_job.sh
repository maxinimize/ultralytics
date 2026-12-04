#!/usr/bin/env bash
#SBATCH --job-name=train_gating
#SBATCH --time=0-5:59
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:h100:1
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Model, defense, and dataset defaults
MODEL="${MODEL:-yolo12l.pt}"
FGD_WEIGHTS="${FGD_WEIGHTS:-fgd_yolo12l.pt}"
STN_WEIGHTS="${STN_WEIGHTS:-runs/detect/runs/train_stn/stn_train_yolo12l_coco_train_traffic5k_ep50_b8_k10_deg30.0_tr0.10/weights/best.pt}"
ATTACK_WEIGHTS="${ATTACK_WEIGHTS:-}"
DATA="${DATA:-coco_train_traffic5k.yaml}"
CLASSES="${CLASSES:-0 1 2 3 5 6 7 9 11 12}"

# Split & Stage settings
STAGE="${STAGE:-all}"
CACHE="${CACHE:-}"
TRAIN_IMAGE_LIST="${TRAIN_IMAGE_LIST:-}"
VAL_IMAGE_LIST="${VAL_IMAGE_LIST:-}"
TEST_IMAGE_LIST="${TEST_IMAGE_LIST:-}"
VAL_RATIO="${VAL_RATIO:-0.2}"

# Gating MLP hyperparameters
EPOCHS="${EPOCHS:-50}"
GATING_BATCH="${GATING_BATCH:-256}"
LR="${LR:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
PATIENCE="${PATIENCE:-10}"
TEMPERATURE="${TEMPERATURE:-0.2}"
QUALITY_CONF="${QUALITY_CONF:-0.25}"
QUALITY_IOU="${QUALITY_IOU:-0.5}"
RESUME="${RESUME:-}"

# Attack configuration (consistent with local script)
ATTACKS="${ATTACKS:-all}"
PGD_EPS="${PGD_EPS:-0.031372549}"
PGD_LR="${PGD_LR:-0.007843137}"
PGD_ITERS="${PGD_ITERS:-5}"
BIM_EPS="${BIM_EPS:-0.031372549}"
BIM_LR="${BIM_LR:-0.007843137}"
BIM_ITERS="${BIM_ITERS:-5}"
MIM_EPS="${MIM_EPS:-0.031372549}"
MIM_LR="${MIM_LR:-0.007843137}"
MIM_ITERS="${MIM_ITERS:-5}"
MIM_DECAY="${MIM_DECAY:-1.0}"
WORSTK_K="${WORSTK_K:-10}"
DEGREES="${DEGREES:-30.0}"
TRANSLATE="${TRANSLATE:-0.10}"

# Runtime settings
BATCH="${BATCH:-16}"
IMGSZ="${IMGSZ:-640}"
DEVICE="${DEVICE:-0}"
WORKERS="${WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-4} - 1 ))}"
if [ "$WORKERS" -lt 1 ]; then WORKERS=1; fi
CONF="${CONF:-0.001}"
NMS_IOU="${NMS_IOU:-0.6}"
MAX_DET="${MAX_DET:-300}"
SEED="${SEED:-42}"
PROJECT="${PROJECT:-runs/train_gating}"

MODEL_TAG="${MODEL##*/}"
MODEL_TAG="${MODEL_TAG%.pt}"
DATA_TAG="${DATA##*/}"
DATA_TAG="${DATA_TAG%.yaml}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
NAME="${NAME:-${SLURM_JOB_NAME:-train_gating}_${MODEL_TAG}_${DATA_TAG}_${SLURM_JOB_ID:-local}_${TIMESTAMP}}"

mkdir -p "$ROOT/logs"
LOG_FILE="$ROOT/logs/${NAME}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== SHARCNET V4 Reliability Gating Network Training: $NAME ==="
echo "Model: $MODEL | FGD: $FGD_WEIGHTS | STN: $STN_WEIGHTS"
echo "Stage: $STAGE | Epochs: $EPOCHS | Gating Batch: $GATING_BATCH | Attacks: $ATTACKS"
echo "Log file: $LOG_FILE | Start: $(date)"

if command -v module &>/dev/null; then
  module load StdEnv/2023 || true
  module load gcc/12.3 || true
  module load python/3.11 || true
  module load cuda/12.2 || true
  module load opencv/4.11.0 || true
fi

if [[ -f "$ROOT/.yolo_env/bin/activate" ]]; then
  source "$ROOT/.yolo_env/bin/activate"
fi

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
export PYTHONUNBUFFERED=1

# Optional SHARCNET local SSD staging when DATASET_TAR is provided or exists
DATA_ARG="${DATA}"
DATASET_TAR="${DATASET_TAR:-}"
if [[ -z "$DATASET_TAR" && -n "${SCRATCH:-}" && -f "${SCRATCH}/datasets/coco_traffic5k.tar" ]]; then
  DATASET_TAR="${SCRATCH}/datasets/coco_traffic5k.tar"
fi

if [[ -n "${SLURM_TMPDIR:-}" && -n "${DATASET_TAR}" && -f "${DATASET_TAR}" ]]; then
  echo "==> Staging dataset to local SSD: $SLURM_TMPDIR..."
  LOCAL_DATA_DIR="${SLURM_TMPDIR}/datasets/coco"
  mkdir -p "${LOCAL_DATA_DIR}"
  tar -xf "${DATASET_TAR}" -C "${LOCAL_DATA_DIR}"

  ORIGINAL_YAML="$ROOT/ultralytics/cfg/datasets/${DATA}"
  if [[ ! -f "${ORIGINAL_YAML}" ]]; then
    ORIGINAL_YAML="${DATA}"
  fi
  if [[ -f "${ORIGINAL_YAML}" ]]; then
    TMP_DATA_YAML="${SLURM_TMPDIR}/local_${DATA_TAG}.yaml"
    sed "s|^path:.*|path: ${LOCAL_DATA_DIR}|g" "${ORIGINAL_YAML}" > "${TMP_DATA_YAML}"
    DATA_ARG="${TMP_DATA_YAML}"
    echo "==> Using staged dataset YAML: ${DATA_ARG}"
  fi
fi

read -r -a CLASS_ARR <<< "$CLASSES"
read -r -a ATTACK_ARR <<< "$ATTACKS"

TRAIN_ARGS=(
  --weights "$MODEL"
  --fgd_weights "$FGD_WEIGHTS"
  --stn_weights "$STN_WEIGHTS"
  --data "$DATA_ARG"
  --classes "${CLASS_ARR[@]}"
  --attacks "${ATTACK_ARR[@]}"
  --stage "$STAGE"
  --val_ratio "$VAL_RATIO"
  --epochs "$EPOCHS"
  --gating_batch "$GATING_BATCH"
  --lr "$LR"
  --weight_decay "$WEIGHT_DECAY"
  --patience "$PATIENCE"
  --temperature "$TEMPERATURE"
  --quality_conf "$QUALITY_CONF"
  --quality_iou "$QUALITY_IOU"
  --pgd_eps "$PGD_EPS"
  --pgd_lr "$PGD_LR"
  --pgd_iters "$PGD_ITERS"
  --bim_eps "$BIM_EPS"
  --bim_lr "$BIM_LR"
  --bim_iters "$BIM_ITERS"
  --mim_eps "$MIM_EPS"
  --mim_lr "$MIM_LR"
  --mim_iters "$MIM_ITERS"
  --mim_decay "$MIM_DECAY"
  --worstk_k "$WORSTK_K"
  --degrees "$DEGREES"
  --translate "$TRANSLATE"
  --batch "$BATCH"
  --imgsz "$IMGSZ"
  --device "$DEVICE"
  --workers "$WORKERS"
  --conf "$CONF"
  --iou "$NMS_IOU"
  --max_det "$MAX_DET"
  --seed "$SEED"
  --project "$PROJECT"
  --name "$NAME"
)

if [[ -n "$ATTACK_WEIGHTS" ]]; then TRAIN_ARGS+=(--attack_weights "$ATTACK_WEIGHTS"); fi
if [[ -n "$CACHE" ]]; then TRAIN_ARGS+=(--cache "$CACHE"); fi
if [[ -n "$TRAIN_IMAGE_LIST" ]]; then TRAIN_ARGS+=(--train_image_list "$TRAIN_IMAGE_LIST"); fi
if [[ -n "$VAL_IMAGE_LIST" ]]; then TRAIN_ARGS+=(--val_image_list "$VAL_IMAGE_LIST"); fi
if [[ -n "$TEST_IMAGE_LIST" ]]; then TRAIN_ARGS+=(--test_image_list "$TEST_IMAGE_LIST"); fi
if [[ -n "$RESUME" ]]; then TRAIN_ARGS+=(--resume "$RESUME"); fi

printf 'Command: python -u train_gating_run.py'; printf ' %q' "${TRAIN_ARGS[@]}"; echo
python -u train_gating_run.py "${TRAIN_ARGS[@]}"
echo "=== SHARCNET Gating Training Finished at: $(date) ==="

