#!/usr/bin/env bash
# Local Ubuntu single GPU (RTX 5090 32GB) launch script: FGD and STN joint defense training
set -euo pipefail

# Get script root directory
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ ! -f "$ROOT/train_fgd_stn_joint_run.py" || ! -f "$ROOT/.yolo_env/bin/activate" ]]; then
  echo "Error: Please run this script from the project root and ensure the .yolo_env virtual environment exists." >&2
  exit 1
fi
source "$ROOT/.yolo_env/bin/activate"

# Capture whether runtime parameters were explicitly set before applying defaults
USER_DEVICE_SET=0; [[ -v DEVICE ]] && USER_DEVICE_SET=1
USER_WORKERS_SET=0; [[ -v WORKERS ]] && USER_WORKERS_SET=1
USER_EPOCHS_SET=0; [[ -v EPOCHS ]] && USER_EPOCHS_SET=1
USER_BATCH_SET=0; [[ -v BATCH ]] && USER_BATCH_SET=1
USER_SEED_SET=0; [[ -v SEED ]] && USER_SEED_SET=1
USER_DEVICE="${DEVICE:-}"
USER_WORKERS="${WORKERS:-}"
USER_EPOCHS="${EPOCHS:-}"
USER_BATCH="${BATCH:-}"
USER_SEED="${SEED:-}"

RESUME="${RESUME:-}"
if [[ "${1:-}" == "--resume" && -n "${2:-}" ]]; then
  RESUME="$2"
elif [[ "${1:-}" =~ ^--resume=(.+) ]]; then
  RESUME="${BASH_REMATCH[1]}"
fi

# Thread and GPU memory environment variables
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OMP_THREAD_LIMIT="${OMP_THREAD_LIMIT:-4}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.8}"

# Verify CUDA status and GPU info
python - <<'PY'
import torch
print('PyTorch Version:', torch.__version__, '| CUDA Support:', torch.version.cuda)
assert torch.cuda.is_available(), 'Error: CUDA is not available in current virtual environment!'
print('GPU Device:', torch.cuda.get_device_name(0), '| BF16 Support:', torch.cuda.is_bf16_supported())
PY

# Direct resume branch: use dataset/model from checkpoint, forward only explicitly set runtime options
if [[ -n "$RESUME" ]]; then
  if [[ ! -f "$RESUME" ]]; then
    echo "Error: Resume checkpoint not found: $RESUME" >&2
    exit 1
  fi

  PROJECT="${PROJECT:-$ROOT/runs/train_fgd_stn_joint}"
  JOB_NAME="${JOB_NAME:-local_fgd_stn_joint}"
  LOG_NAME="${NAME:-${JOB_NAME}_resume_$(basename "$RESUME" .pt)}"
  mkdir -p "$ROOT/logs" "$PROJECT"
  TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
  LOG_FILE="$ROOT/logs/${LOG_NAME}-${TIMESTAMP}.log"
  exec > >(tee -a "$LOG_FILE") 2>&1

  echo "=================================================================="
  echo "=== Local Ubuntu FGD + STN Joint Training Resume: $LOG_NAME ==="
  echo "=================================================================="
  echo "Start Time: $(date -Is)"
  echo "Project Path: $ROOT"
  echo "Log File: $LOG_FILE"
  echo "Resume Checkpoint: $RESUME"
  echo "=================================================================="

  ARGS=(--resume "$RESUME")
  if (( USER_DEVICE_SET )) && [[ -n "$USER_DEVICE" ]]; then ARGS+=(--device "$USER_DEVICE"); fi
  if (( USER_WORKERS_SET )) && [[ -n "$USER_WORKERS" ]]; then ARGS+=(--workers "$USER_WORKERS"); fi
  if (( USER_EPOCHS_SET )) && [[ -n "$USER_EPOCHS" ]]; then ARGS+=(--epochs "$USER_EPOCHS"); fi
  if (( USER_BATCH_SET )) && [[ -n "$USER_BATCH" ]]; then ARGS+=(--batch "$USER_BATCH"); fi
  if (( USER_SEED_SET )) && [[ -n "$USER_SEED" ]]; then ARGS+=(--seed "$USER_SEED"); fi

  printf 'Executing resume training command: python -u train_fgd_stn_joint_run.py'; printf ' %q' "${ARGS[@]}"; echo
  python -u train_fgd_stn_joint_run.py "${ARGS[@]}"
  echo "Training finished normally: $(date -Is)"
  exit 0
fi

# Configuration parameters and environment variables for new training
PREPROCESS_MODE="${PREPROCESS_MODE:-${1:-stn_fgd}}"
INIT="${INIT:-${2:-scratch}}"
FGD_WEIGHTS="${FGD_WEIGHTS:-none}"
STN_WEIGHTS="${STN_WEIGHTS:-none}"
# INIT="${INIT:-${2:-pretrained}}"
# FGD_WEIGHTS="${FGD_WEIGHTS:-fgd_yolo12l.pt}"
# STN_WEIGHTS="${STN_WEIGHTS:-runs/detect/runs/train_stn/stn_train_yolo12l_coco_train_traffic5k_ep50_b8_k10_deg30.0_tr0.10/weights/best.pt}"
MODEL="${MODEL:-runs/local_adv_adaptive_current_coco_train_traffic5k_ep100_pgd_bim_mim_worstk_0.18_0.17_0.15_0.10/weights/best.pt}"
DATA="${DATA:-coco_train_traffic5k.yaml}"
CLASSES="${CLASSES:-0 1 2 3 5 6 7 9 11 12}"
EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-8}"
IMGSZ="${IMGSZ:-640}"
DEVICE="${DEVICE:-0}"
WORKERS="${WORKERS:-4}"
CACHE="${CACHE:-True}"
AMP="${AMP:-fp32}"
ATTACK_THROUGH_PREPROCESS="${ATTACK_THROUGH_PREPROCESS:-false}"
ATTACK_WEIGHTS="${ATTACK_WEIGHTS:-current}"
P_CLEAN="${P_CLEAN:-0.25}"
ATTACK_NAMES="${ATTACK_NAMES:-pgd bim mim worstk}"
ATTACK_RATIOS="${ATTACK_RATIOS:-0.15 0.15 0.15 0.30}"
WORSTK_K="${WORSTK_K:-10}"
DEGREES="${DEGREES:-30.0}"
TRANSLATE="${TRANSLATE:-0.10}"
LR_FGD="${LR_FGD:-0.00005}"
LR_STN="${LR_STN:-0.0005}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.00001}"
LAMBDA_FGD="${LAMBDA_FGD:-1.0}"
LAMBDA_GEOM="${LAMBDA_GEOM:-1.5}"
LAMBDA_RECON="${LAMBDA_RECON:-0.2}"
LAMBDA_DET="${LAMBDA_DET:-0.0}"
LAMBDA_IDENTITY="${LAMBDA_IDENTITY:-0.1}"
VAL_INTERVAL="${VAL_INTERVAL:-5}"
PROJECT="${PROJECT:-$ROOT/runs/train_fgd_stn_joint}"
JOB_NAME="${JOB_NAME:-local_fgd_stn_joint}"
RESUME="${RESUME:-}"
# Reproducibility seed (leave unset to inherit default cfg.seed; set explicitly e.g. SEED=0 to override)
SEED="${SEED:-}"

# Thread and GPU memory environment variables
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OMP_THREAD_LIMIT="${OMP_THREAD_LIMIT:-4}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.8}"

# Resolve dataset configuration path
if [[ -f "$DATA" ]]; then
  DATA_ARG="$(realpath "$DATA")"
elif [[ -f "$ROOT/ultralytics/cfg/datasets/$DATA" ]]; then
  DATA_ARG="$ROOT/ultralytics/cfg/datasets/$DATA"
else
  echo "Error: Dataset configuration file not found: $DATA" >&2
  exit 1
fi

read -r -a ATTACK_NAME_ARR <<< "$ATTACK_NAMES"
read -r -a ATTACK_RATIO_ARR <<< "$ATTACK_RATIOS"
read -r -a CLASS_IDS <<< "$CLASSES"

WEIGHTS_TAG="$(basename "$MODEL" .pt)"
DATA_TAG="$(basename "$DATA" .yaml)"
NAME="${NAME:-${JOB_NAME}_${PREPROCESS_MODE}_${INIT}_${WEIGHTS_TAG}_${DATA_TAG}_ep${EPOCHS}_b${BATCH}}"

mkdir -p "$ROOT/logs" "$PROJECT"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$ROOT/logs/${NAME}-${TIMESTAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=================================================================="
echo "=== Local Ubuntu FGD + STN Joint Defense Training: $NAME ==="
echo "=================================================================="
echo "Start Time: $(date -Is)"
echo "Project Path: $ROOT"
echo "Log File: $LOG_FILE"
echo "Defense Order: $PREPROCESS_MODE | Init Mode: $INIT"
echo "Model Config: YOLO=$MODEL | FGD=$FGD_WEIGHTS | STN=$STN_WEIGHTS"
echo "Hardware: GPU=$DEVICE | Batch Size=$BATCH | Workers=$WORKERS | AMP=$AMP | Cache=$CACHE"
echo "Sample Split: Clean Ratio=$P_CLEAN | Attack Names=$ATTACK_NAMES | Attack Ratios=$ATTACK_RATIOS"
echo "Learning Rate: FGD=$LR_FGD, STN=$LR_STN | Weight Decay=$WEIGHT_DECAY"
echo "Loss Weights: fgd=$LAMBDA_FGD, geom=$LAMBDA_GEOM, recon=$LAMBDA_RECON, det=$LAMBDA_DET, identity=$LAMBDA_IDENTITY"
echo "Attack Through Preprocess: $ATTACK_THROUGH_PREPROCESS"
echo "=================================================================="

# Verify CUDA status and GPU info
python - <<'PY'
import torch
print('PyTorch Version:', torch.__version__, '| CUDA Support:', torch.version.cuda)
assert torch.cuda.is_available(), 'Error: CUDA is not available in current virtual environment!'
print('GPU Device:', torch.cuda.get_device_name(0), '| BF16 Support:', torch.cuda.is_bf16_supported())
PY

ARGS=(
  --model "$MODEL"
  --data "$DATA_ARG"
  --preprocess_mode "$PREPROCESS_MODE"
  --init "$INIT"
  --attack_through_preprocess "$ATTACK_THROUGH_PREPROCESS"
  --attack_weights "$ATTACK_WEIGHTS"
  --p_clean "$P_CLEAN"
  --attack_name "${ATTACK_NAME_ARR[@]}"
  --attack_ratio "${ATTACK_RATIO_ARR[@]}"
  --worstk_k "$WORSTK_K"
  --degrees "$DEGREES"
  --translate "$TRANSLATE"
  --lambda_fgd "$LAMBDA_FGD"
  --lambda_geom "$LAMBDA_GEOM"
  --lambda_recon "$LAMBDA_RECON"
  --lambda_det "$LAMBDA_DET"
  --lambda_identity "$LAMBDA_IDENTITY"
  --lr_fgd "$LR_FGD"
  --lr_stn "$LR_STN"
  --weight_decay "$WEIGHT_DECAY"
  --epochs "$EPOCHS"
  --batch "$BATCH"
  --imgsz "$IMGSZ"
  --device "$DEVICE"
  --workers "$WORKERS"
  --cache "$CACHE"
  --amp "$AMP"
  --val_interval "$VAL_INTERVAL"
  --project "$PROJECT"
  --name "$NAME"
)

if [[ -n "${SEED:-}" ]]; then
  ARGS+=(--seed "$SEED")
fi

if [[ "$INIT" == "pretrained" ]]; then
  ARGS+=(--fgd_weights "$FGD_WEIGHTS" --stn_weights "$STN_WEIGHTS")
fi

if (( ${#CLASS_IDS[@]} > 0 )); then
  ARGS+=(--classes "${CLASS_IDS[@]}")
fi

if [[ -n "$RESUME" ]]; then
  ARGS+=(--resume "$RESUME")
fi

printf 'Executing training command: python -u train_fgd_stn_joint_run.py'; printf ' %q' "${ARGS[@]}"; echo
python -u train_fgd_stn_joint_run.py "${ARGS[@]}"
echo "Training finished normally: $(date -Is)"

