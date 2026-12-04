# Multi-Branch Adaptive Adversarial Defense (V1–V4)

## Overview

The Multi-Branch Adaptive Adversarial Defense framework runs a single input image through three preprocessing branches sharing one frozen YOLO detector instance and weights:

- Branch 1 (`none`): Original input image → YOLO → Boxes A
- Branch 2 (`fgd`): FGD residual denoiser → YOLO → Boxes B
- Branch 3 (`stn`): STN geometric rectification → YOLO → Boxes C → `FGDSTNPipeline.unwarp_predictions()` back onto the attacked image canvas

All three branches map their detections onto the exact same attacked input canvas (`[N, 6]` in `x1, y1, x2, y2, confidence, class_id`) before fusion.

### Fusion Modes (V1–V4 / E6–E9)

| Version | Output ID | CLI `--fusion` | Method | Training Required |
|---|---|---|---|---|
| V1 | `E6` | `nms` | Class-aware NMS (`torchvision.ops.batched_nms`) | No |
| V2 | `E7` | `wbf` | Fixed-weight Weighted Boxes Fusion (`ensemble_boxes`) | No |
| V3 | `E8` | `confidence_wbf` | Per-image confidence softmax adaptive WBF | No |
| V4 | `E9` | `gating_wbf` | 30-dim feature MLP (`GatingNetwork`) + softmax adaptive WBF | Yes (`train_gating_run.py`) |

Existing `E1`–`E5` baselines (`none`, `fgd`, `stn`, `fgd_stn`, `stn_fgd`) remain unchanged. When evaluating both `E1`–`E5` and `V1`–`V4` (`MODES=all`), `E1`–`E3` reuse the shared three-branch predictions without redundant YOLO forward passes.

## Dependencies

- Base environment (`.yolo_env`): PyTorch, torchvision, Ultralytics, and ART dependencies.
- Optional dependency for WBF modes (`wbf`, `confidence_wbf`, `gating_wbf`):

```bash
python -m pip install ensemble-boxes
```

`ensemble-boxes` is imported lazily inside `ultralytics.defenses.detection_fusion.fuse_wbf` so standard YOLO workflows and V1 (`nms`) work even when `ensemble-boxes` is not installed.

## CLI and Shell Parameters

### Validation (`val_ensemble_run.py`)

Reuses all model, dataset, and attack arguments from `val_fgd_stn_run.py`, plus:

- `--modes`: E1–E5 baselines to include in `results.csv`/`results.json` (`fusion_only` / `none_only_fusion` by default, `all`, or any subset of `none fgd stn fgd_stn stn_fgd`). The three ensemble branches always execute whenever fusion is enabled.
- `--fusion`: `nms`, `wbf`, `confidence_wbf`, `gating_wbf`, `all`, or `none` (default: `nms`).
- `--fusion_weights W_NONE W_FGD W_STN`: Positive fixed WBF weights in branch order `[Original, FGD, STN]` (default: `1 1 1`).
- `--fusion_nms_iou`: Class-aware NMS IoU threshold for V1 (default: `0.6`).
- `--fusion_wbf_iou`: WBF IoU threshold for V2–V4 (default: `0.55`).
- `--wbf_skip_box_thr`: Minimum score passed to WBF prefiltering (default: `0.001`).
- `--wbf_conf_type`: Official WBF confidence aggregation (`avg`, `max`, `box_and_model_avg`, `absent_model_aware_avg`; default: `avg`).
- `--temperature`: Softmax temperature (`0.2` default for V3; V4 reads checkpoint `temperature` unless explicitly overridden via `--temperature`).
- `--gating_weights`: Path to trained V4 gating checkpoint (`weights/best.pt`). Required before attack generation if `gating_wbf` is enabled.
- `--save_branch_preds`: Save raw per-image branch detections (`branch_preds.pt`).
- `--save_fusion_weights`: Save `fusion_weights.csv` and `fusion_weights_summary.json` (default: `True`).
- `--image_list`: Optional `.txt` list or directory overriding YAML `--split`.

### Gating Network Training (`train_gating_run.py`)

- `--stage`: `all` (collect + fit), `collect` (cache only), or `fit` (train from existing compatible cache).
- `--cache`: Cache directory or `.npz` path (default: `<project>/<name>/cache`).
- `--train_image_list`, `--val_image_list`, `--test_image_list`, `--val_ratio` (default `0.2`): Explicit source image lists and identity-grouped splitting with strict overlap checks.
- `--epochs` (`50`), `--batch` (`8` for YOLO collection), `--gating_batch` (`256` for MLP training), `--lr` (`0.001`), `--weight_decay` (`0.0001`), `--patience` (`10`), `--temperature` (`0.2`), `--quality_conf` (`0.25`), `--quality_iou` (`0.5`), `--seed` (`42`), `--resume`.

## Usage Examples

### Running V1–V3 (Local)

```bash
# V1: Class-aware NMS
MODEL=yolo12l.pt FGD_WEIGHTS=fgd_yolo12l.pt STN_WEIGHTS=/path/to/stn_best.pt \
FUSION=nms bash val_ensemble_local.sh

# V2: Fixed-weight WBF
FUSION=wbf FUSION_WEIGHTS="1 1 1" bash val_ensemble_local.sh

# V3: Confidence-based Adaptive WBF
FUSION=confidence_wbf TEMPERATURE=0.2 bash val_ensemble_local.sh

# V1–V3 together
FUSION="nms wbf confidence_wbf" bash val_ensemble_local.sh
```

### Training V4 Gating Network (Collect + Fit)

```bash
MODEL=yolo12l.pt FGD_WEIGHTS=fgd_yolo12l.pt STN_WEIGHTS=/path/to/stn_best.pt \
DATA=coco_train_traffic5k.yaml EPOCHS=50 GATING_BATCH=256 SEED=42 \
bash train_gating_local.sh
```

To separate feature collection and MLP training:

```bash
STAGE=collect CACHE=runs/train_gating/shared_cache bash train_gating_local.sh
STAGE=fit CACHE=runs/train_gating/shared_cache EPOCHS=50 bash train_gating_local.sh
```

### Evaluating V4 and E1–E9 Together

```bash
# V4 only
FUSION=gating_wbf GATING_WEIGHTS=runs/train_gating/exp/weights/best.pt \
bash val_ensemble_local.sh

# All baselines E1-E5 and fusion modes V1-V4 (E6-E9)
FUSION=all MODES=all GATING_WEIGHTS=runs/train_gating/exp/weights/best.pt \
bash val_ensemble_local.sh
```

### Running on SHARCNET (SLURM)

```bash
FUSION="nms wbf confidence_wbf" sbatch val_ensemble_job.sh
EPOCHS=50 GATING_BATCH=256 sbatch train_gating_job.sh
FUSION=all MODES=all GATING_WEIGHTS=runs/train_gating/exp/weights/best.pt sbatch val_ensemble_job.sh
```

On SHARCNET, set `DATASET_TAR` (or place `coco_traffic5k.tar` under `$SCRATCH/datasets/`) to stage the dataset to `$SLURM_TMPDIR`.

## Data Isolation and Leakage Prevention

In `ultralytics/cfg/datasets/coco_train_traffic5k_test.yaml`, `val` points to `test2017_traffic5000.txt` (the final held-out evaluation set). To prevent data leakage:

1. Never use `test2017_traffic5000.txt` for gating training, feature standardization (`mean`/`std`), early stopping, WBF tuning, or temperature tuning.
2. When `--val_image_list` is omitted during `train_gating_run.py`, the script groups `train_image_list` by unique source image identity (so all five attack views Clean/PGD/BIM/MIM/Worst-of-K for an image stay in the same split) and performs a deterministic 80%/20% split.
3. Alternatively, pass `--val_image_list val2017_traffic5000.txt` and `--test_image_list test2017_traffic5000.txt` explicitly.
4. `verify_split_disjointness` raises an error if any source image appears in more than one of `{train, val, test}`.
5. `mean` and `std` for the 30-dim features are computed exclusively from the training subset and saved in the gating checkpoint (`stn_affine_convention = normalized_affine_grid_P_inv_M_P`).

## Outputs and Evaluation Protocol

Validation writes to `runs/val_ensemble/<name>/`:

- `results.csv` / `results.json`: E1–E9 mAP50 and mAP50-95 per attack, plus `robust_avg_mAP50` and `worst_case_mAP50` (computed only when all four attacks `pgd`, `bim`, `mim`, `worstk` are present; otherwise marked `incomplete`).
- `branch_metrics.csv`: Standalone metrics for the three shared branches (`none`, `fgd`, `stn`).
- `fusion_weights.csv` / `fusion_weights_summary.json`: Per-image quality scores and weights (`quality_*` left blank for V2 fixed WBF).
- `attack_diagnostics.json`: `seen`, `generated`, `skipped_no_target`, `failed`, plus explicit surrogate protocol note.
- `runtime_metrics.json`: CUDA-synchronized attack time (excluded from defense latency), per-branch preprocessing/YOLO time, fusion time, gating time, shared runtime, standalone estimated runtime per fusion mode, and peak GPU memory.
- `config.json`: Full configuration and SHA-256 checkpoint fingerprints.

### Evaluation Protocol Note & Limitations

- When `--attack_weights` matches the evaluated YOLO detector (or is unset), attacks are generated against an undefended YOLO surrogate and transferred to the multi-branch defense system; this should not be described as a cross-architecture black-box attack or a full adaptive white-box attack against the ensemble.
- Running all three branches sequentially trades ~3x detector forward latency (plus FGD/STN preprocessing and fusion overhead) for single-model memory footprint.

## References

1. Solovyev et al., *Weighted Boxes Fusion: Ensembling boxes from different object detection models*, [arXiv:1910.13302](https://arxiv.org/abs/1910.13302), [Weighted-Boxes-Fusion](https://github.com/ZFTurbo/Weighted-Boxes-Fusion)
2. Mees et al., *Choosing Smartly: Adaptive Multimodal Fusion for Object Detection in Changing Environments*, [arXiv:1707.05733](https://arxiv.org/abs/1707.05733), [deep_adaptive_fusion](https://github.com/mees/deep_adaptive_fusion)
3. *OBBStacking*, [arXiv:2209.13369](https://arxiv.org/abs/2209.13369), [obbstacking](https://github.com/Haoning724/obbstacking)
4. *FUSE: Robust Object Detection Fusion Against Deception*, [git-disl/FUSE](https://github.com/git-disl/FUSE)

