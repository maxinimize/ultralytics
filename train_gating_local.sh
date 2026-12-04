#!/usr/bin/env bash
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

# Attack configuration (consistent across local and job scripts)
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
BATCH="${BATCH:-8}"
IMGSZ="${IMGSZ:-640}"
DEVICE="${DEVICE:-0}"
WORKERS="${WORKERS:-4}"
CONF="${CONF:-0.001}"
NMS_IOU="${NMS_IOU:-0.6}"
MAX_DET="${MAX_DET:-300}"
SEED="${SEED:-42}"
PROJECT="${PROJECT:-runs/train_gating}"
BASE_NAME="${NAME:-exp}"

NAME="$BASE_NAME"
if [[ -d "$PROJECT/$NAME" ]]; then
  i=2
  while [[ -d "$PROJECT/${BASE_NAME}${i}" ]]; do
    ((i++))
  done
  NAME="${BASE_NAME}${i}"
fi

mkdir -p "$ROOT/logs"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$ROOT/logs/train_gating_local_${NAME}_${TIMESTAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== V4 Reliability Gating Network Training (Local) ==="
echo "Log file: $LOG_FILE"
echo "Start time: $(date)"

if [[ -f "$ROOT/.yolo_env/bin/activate" ]]; then
  source "$ROOT/.yolo_env/bin/activate"
fi

read -r -a CLASS_ARR <<< "$CLASSES"
read -r -a ATTACK_ARR <<< "$ATTACKS"

TRAIN_ARGS=(
  --weights "$MODEL"
  --fgd_weights "$FGD_WEIGHTS"
  --stn_weights "$STN_WEIGHTS"
  --data "$DATA"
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
echo "=== Gating Training Finished at: $(date) ==="

