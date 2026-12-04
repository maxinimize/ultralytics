#!/usr/bin/env bash
#SBATCH --job-name=val_ensemble
#SBATCH --time=0-3:59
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
DATA="${DATA:-coco_train_traffic5k_test.yaml}"
SPLIT="${SPLIT:-val}"
IMAGE_LIST="${IMAGE_LIST:-}"
CLASSES="${CLASSES:-0 1 2 3 5 6 7 9 11 12}"

# Modes & Fusion settings
MODES="${MODES:-fusion_only}"
# Ensemble branch selection
# Supported: none, fgd, stn, fgd_stn, stn_fgd, all
ENSEMBLE_BRANCHES="${ENSEMBLE_BRANCHES:-none fgd stn}"
FUSION="${FUSION:-nms}"
FUSION_WEIGHTS="${FUSION_WEIGHTS:-}"
FUSION_NMS_IOU="${FUSION_NMS_IOU:-0.6}"
FUSION_WBF_IOU="${FUSION_WBF_IOU:-0.55}"
WBF_SKIP_BOX_THR="${WBF_SKIP_BOX_THR:-0.001}"
WBF_CONF_TYPE="${WBF_CONF_TYPE:-avg}"
CONFIDENCE_STRATEGY="${CONFIDENCE_STRATEGY:-mean}"
CONFIDENCE_TOPK="${CONFIDENCE_TOPK:-10}"
CONFIDENCE_THRESHOLD="${CONFIDENCE_THRESHOLD:-0.25}"
TEMPERATURE="${TEMPERATURE:-}"
GATING_WEIGHTS="${GATING_WEIGHTS:-}"
SAVE_BRANCH_PREDS="${SAVE_BRANCH_PREDS:-false}"
SAVE_FUSION_WEIGHTS="${SAVE_FUSION_WEIGHTS:-true}"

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

# Evaluation runtime parameters
BATCH="${BATCH:-16}"
IMGSZ="${IMGSZ:-640}"
DEVICE="${DEVICE:-0}"
WORKERS="${WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-4} - 1 ))}"
if [ "$WORKERS" -lt 1 ]; then WORKERS=1; fi
CONF="${CONF:-0.001}"
NMS_IOU="${NMS_IOU:-0.6}"
MAX_DET="${MAX_DET:-300}"
SEED="${SEED:-42}"
PROJECT="${PROJECT:-runs/val_ensemble}"

MODEL_TAG="${MODEL##*/}"
MODEL_TAG="${MODEL_TAG%.pt}"
DATA_TAG="${DATA##*/}"
DATA_TAG="${DATA_TAG%.yaml}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
NAME="${NAME:-${SLURM_JOB_NAME:-val_ensemble}_${MODEL_TAG}_${DATA_TAG}_${SLURM_JOB_ID:-local}_${TIMESTAMP}}"

mkdir -p "$ROOT/logs"
LOG_FILE="$ROOT/logs/${NAME}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== SHARCNET Multi-Branch Adaptive Adversarial Defense Validation: $NAME ==="
echo "Model: $MODEL | FGD: $FGD_WEIGHTS | STN: $STN_WEIGHTS"
echo "Fusion: $FUSION | Branches: $ENSEMBLE_BRANCHES | Modes: $MODES | Attacks: $ATTACKS"
echo "WBF Conf Types: $WBF_CONF_TYPE | Confidence Strategy: $CONFIDENCE_STRATEGY (topk=$CONFIDENCE_TOPK, thr=$CONFIDENCE_THRESHOLD)"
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
read -r -a MODE_ARR <<< "$MODES"
read -r -a ENSEMBLE_BRANCHES_ARR <<< "$ENSEMBLE_BRANCHES"
read -r -a FUSION_ARR <<< "$FUSION"
read -r -a WBF_CONF_TYPE_ARR <<< "$WBF_CONF_TYPE"
read -r -a CONFIDENCE_STRATEGY_ARR <<< "$CONFIDENCE_STRATEGY"
read -r -a ATTACK_ARR <<< "$ATTACKS"

VAL_ARGS=(
  --weights "$MODEL"
  --fgd_weights "$FGD_WEIGHTS"
  --stn_weights "$STN_WEIGHTS"
  --data "$DATA_ARG"
  --split "$SPLIT"
  --classes "${CLASS_ARR[@]}"
  --modes "${MODE_ARR[@]}"
  --fusion "${FUSION_ARR[@]}"
  --fusion_nms_iou "$FUSION_NMS_IOU"
  --fusion_wbf_iou "$FUSION_WBF_IOU"
  --wbf_skip_box_thr "$WBF_SKIP_BOX_THR"
  --wbf_conf_type "${WBF_CONF_TYPE_ARR[@]}"
  --confidence_strategy "${CONFIDENCE_STRATEGY_ARR[@]}"
  --confidence_topk "$CONFIDENCE_TOPK"
  --confidence_threshold "$CONFIDENCE_THRESHOLD"
  --save_fusion_weights "$SAVE_FUSION_WEIGHTS"
  --attacks "${ATTACK_ARR[@]}"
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
  --project "$PROJECT"
  --name "$NAME"
)

if [[ ${#ENSEMBLE_BRANCHES_ARR[@]} -gt 0 ]]; then
  VAL_ARGS+=(--ensemble_branches "${ENSEMBLE_BRANCHES_ARR[@]}")
else
  VAL_ARGS+=(--ensemble_branches "")
fi
if [[ -n "${FUSION_WEIGHTS// }" ]]; then
  read -r -a FUSION_W_ARR <<< "$FUSION_WEIGHTS"
  VAL_ARGS+=(--fusion_weights "${FUSION_W_ARR[@]}")
fi
if [[ -n "$SEED" ]]; then VAL_ARGS+=(--seed "$SEED"); fi
if [[ -n "$ATTACK_WEIGHTS" ]]; then VAL_ARGS+=(--attack_weights "$ATTACK_WEIGHTS"); fi
if [[ -n "$IMAGE_LIST" ]]; then VAL_ARGS+=(--image_list "$IMAGE_LIST"); fi
if [[ -n "$TEMPERATURE" ]]; then VAL_ARGS+=(--temperature "$TEMPERATURE"); fi
if [[ -n "$GATING_WEIGHTS" ]]; then VAL_ARGS+=(--gating_weights "$GATING_WEIGHTS"); fi
if [[ "$SAVE_BRANCH_PREDS" == "true" || "$SAVE_BRANCH_PREDS" == "1" ]]; then
  VAL_ARGS+=(--save_branch_preds)
fi

printf 'Command: python -u val_ensemble_run.py'; printf ' %q' "${VAL_ARGS[@]}"; echo
python -u val_ensemble_run.py "${VAL_ARGS[@]}"
echo "=== SHARCNET Validation Finished at: $(date) ==="

