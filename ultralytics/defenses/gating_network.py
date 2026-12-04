# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Reliability Gating Network, 30-dim feature extraction, quality targets, and checkpoint utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from ultralytics.defenses.detection_fusion import BRANCH_ORDER, sanitize_predictions
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.patches import torch_load

FEATURE_SCHEMA_VERSION = "v1.0"
STN_AFFINE_CONVENTION = "normalized_affine_grid_P_inv_M_P"
GATING_INPUT_DIM = 30
GATING_HIDDEN_DIMS: tuple[int, int] = (64, 32)
GATING_OUTPUT_DIM = 3

FEATURE_NAMES: tuple[str, ...] = (
    # A. Detection statistics (18 dims: 6 stats x 3 branches in BRANCH_ORDER)
    "det_count_none",
    "det_count_fgd",
    "det_count_stn",
    "mean_conf_none",
    "mean_conf_fgd",
    "mean_conf_stn",
    "max_conf_none",
    "max_conf_fgd",
    "max_conf_stn",
    "std_conf_none",
    "std_conf_fgd",
    "std_conf_stn",
    "top10_conf_none",
    "top10_conf_fgd",
    "top10_conf_stn",
    "high_conf_ratio_none",
    "high_conf_ratio_fgd",
    "high_conf_ratio_stn",
    # B. Pairwise branch agreement (3 dims)
    "agreement_none_fgd",
    "agreement_none_stn",
    "agreement_fgd_stn",
    # C. FGD residual statistics (3 dims)
    "fgd_res_mean_abs",
    "fgd_res_std_abs",
    "fgd_res_rms",
    # D. STN affine parameters in normalized [-1, 1] coordinates (6 dims)
    "stn_m00",
    "stn_m01",
    "stn_m02",
    "stn_m10",
    "stn_m11",
    "stn_m12",
)


def compute_file_fingerprint(path: str | Path) -> dict[str, Any]:
    """Compute a deterministic SHA-256 fingerprint and metadata for a checkpoint file."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Checkpoint file not found for fingerprinting: {resolved}")

    h = hashlib.sha256()
    with open(resolved, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)

    return {
        "name": resolved.name,
        "path": str(resolved),
        "size": resolved.stat().st_size,
        "sha256": h.hexdigest(),
    }


def _resolve_branch_predictions(
    branch_predictions: Sequence[torch.Tensor] | Mapping[str, torch.Tensor],
) -> list[torch.Tensor]:
    """Normalize sequence or branch-keyed mapping into [none, fgd, stn] order."""
    if isinstance(branch_predictions, Mapping):
        missing = [b for b in BRANCH_ORDER if b not in branch_predictions]
        if missing:
            raise KeyError(f"Missing branch predictions for {missing}; expected keys {BRANCH_ORDER}")
        return [branch_predictions[b] for b in BRANCH_ORDER]
    if len(branch_predictions) != len(BRANCH_ORDER):
        raise ValueError(
            f"Expected {len(BRANCH_ORDER)} branch prediction tensors ({BRANCH_ORDER}), got {len(branch_predictions)}"
        )
    return list(branch_predictions)


def greedy_class_aware_iou_f1(
    boxes_a: torch.Tensor,
    cls_a: torch.Tensor,
    boxes_b: torch.Tensor,
    cls_b: torch.Tensor,
    iou_thr: float = 0.5,
) -> float:
    """Compute localization-aware F1 score using deterministic greedy class-aware IoU matching.

    Formula:
        2 * sum(matched_IoUs) / (N_a + N_b)

    Edge cases:
        - N_a == 0 and N_b == 0 -> 1.0
        - N_a == 0 or N_b == 0  -> 0.0
    """
    n_a = int(boxes_a.shape[0])
    n_b = int(boxes_b.shape[0])
    if n_a == 0 and n_b == 0:
        return 1.0
    if n_a == 0 or n_b == 0:
        return 0.0

    iou_mat = box_iou(boxes_a.float(), boxes_b.float())
    same_cls = cls_a.long().unsqueeze(1) == cls_b.long().unsqueeze(0)
    valid = same_cls & (iou_mat >= float(iou_thr))

    pairs = torch.nonzero(valid, as_tuple=False)
    if pairs.numel() == 0:
        return 0.0

    pair_ious = iou_mat[pairs[:, 0], pairs[:, 1]]
    # Deterministic sort: descending IoU, ascending row index, ascending col index
    candidates = sorted(
        ((float(pair_ious[k].item()), int(pairs[k, 0].item()), int(pairs[k, 1].item())) for k in range(pairs.shape[0])),
        key=lambda x: (-x[0], x[1], x[2]),
    )

    used_a = set()
    used_b = set()
    matched_iou_sum = 0.0
    for iou_val, ia, ib in candidates:
        if ia in used_a or ib in used_b:
            continue
        used_a.add(ia)
        used_b.add(ib)
        matched_iou_sum += iou_val

    return float((2.0 * matched_iou_sum) / float(n_a + n_b))


def compute_pairwise_agreement(
    preds_a: torch.Tensor,
    preds_b: torch.Tensor,
    iou_thr: float = 0.5,
) -> float:
    """Compute class-aware pairwise agreement between two branch prediction tensors."""
    clean_a = sanitize_predictions(preds_a, sort_desc=False)
    clean_b = sanitize_predictions(preds_b, sort_desc=False)
    return greedy_class_aware_iou_f1(
        clean_a[:, :4],
        clean_a[:, 5].long(),
        clean_b[:, :4],
        clean_b[:, 5].long(),
        iou_thr=iou_thr,
    )


def compute_quality_score(
    pred: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_cls: torch.Tensor,
    quality_conf: float = 0.25,
    quality_iou: float = 0.5,
) -> float:
    """Compute Localization-aware F1 Quality Score for one branch against ground truth."""
    clean_p = sanitize_predictions(pred, conf_thres=float(quality_conf), sort_desc=True)
    if gt_boxes.numel() == 0:
        gt_b = gt_boxes.reshape(0, 4).float()
        gt_c = gt_cls.reshape(0).long()
    else:
        gt_b = gt_boxes.float()
        gt_c = gt_cls.reshape(-1).long()
    return greedy_class_aware_iou_f1(
        clean_p[:, :4],
        clean_p[:, 5].long(),
        gt_b,
        gt_c,
        iou_thr=float(quality_iou),
    )


def compute_quality_targets(
    branch_predictions: Sequence[torch.Tensor] | Mapping[str, torch.Tensor],
    gt_boxes: torch.Tensor,
    gt_cls: torch.Tensor,
    quality_conf: float = 0.25,
    quality_iou: float = 0.5,
) -> torch.Tensor:
    """Compute [3] ground-truth quality targets [q_none, q_fgd, q_stn] in [0, 1]."""
    preds = _resolve_branch_predictions(branch_predictions)
    scores = [
        compute_quality_score(
            p,
            gt_boxes=gt_boxes,
            gt_cls=gt_cls,
            quality_conf=quality_conf,
            quality_iou=quality_iou,
        )
        for p in preds
    ]
    return torch.tensor(scores, dtype=torch.float32)


def matrix_to_normalized_affine(
    pred_matrix: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Convert pixel-space [3, 3] STN forward matrix M_fwd to normalized [-1, 1] affine parameters.

    Coordinate convention (matching ``spatial_transformer.matrix_to_grid``):
        Pixel coordinates (x, y) and normalized coordinates (u, v) in [-1, 1] satisfy
        [x, y, 1]^T = P @ [u, v, 1]^T with
            P = [[W/2, 0, (W-1)/2],
                 [0, H/2, (H-1)/2],
                 [0,   0,       1]].
        Thus theta_h = P^{-1} @ M_fwd @ P maps normalized rectified coordinates to normalized
        attacked coordinates, and its top two rows [m00, m01, m02, m10, m11, m12] are scale-invariant.
    """
    if pred_matrix is None:
        raise ValueError("pred_matrix is required to extract STN affine features.")
    if pred_matrix.shape != (3, 3):
        raise ValueError(f"Expected pred_matrix of shape (3, 3), got {tuple(pred_matrix.shape)}")
    if not torch.isfinite(pred_matrix).all():
        raise ValueError("pred_matrix contains non-finite values.")

    w_f = float(width)
    h_f = float(height)
    device = pred_matrix.device
    p = torch.tensor(
        [
            [w_f / 2.0, 0.0, (w_f - 1.0) / 2.0],
            [0.0, h_f / 2.0, (h_f - 1.0) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        device=device,
        dtype=torch.float32,
    )
    p_inv = torch.linalg.inv(p)
    theta_h = p_inv @ pred_matrix.float() @ p
    return theta_h[:2, :].reshape(6).cpu()


def extract_gating_features(
    branch_predictions: Sequence[torch.Tensor] | Mapping[str, torch.Tensor],
    attacked_image: torch.Tensor,
    fgd_image: torch.Tensor,
    pred_matrix: torch.Tensor,
    height: int | None = None,
    width: int | None = None,
    agreement_iou: float = 0.5,
) -> torch.Tensor:
    """Extract fixed-order 30-dimensional gating features for a single image.

    Note:
        ``attacked_image`` MUST be the current (clean or adversarial) input image passed to the
        three defense branches, NEVER the pre-attack clean image under attack evaluation.
    """
    if attacked_image.ndim == 4:
        if attacked_image.shape[0] != 1:
            raise ValueError(f"extract_gating_features expects [3, H, W] image, got {tuple(attacked_image.shape)}")
        attacked_image = attacked_image.squeeze(0)
    if fgd_image.ndim == 4:
        if fgd_image.shape[0] != 1:
            raise ValueError(f"extract_gating_features expects [3, H, W] fgd_image, got {tuple(fgd_image.shape)}")
        fgd_image = fgd_image.squeeze(0)
    if pred_matrix.ndim == 3:
        if pred_matrix.shape[0] != 1:
            raise ValueError(f"extract_gating_features expects [3, 3] pred_matrix, got {tuple(pred_matrix.shape)}")
        pred_matrix = pred_matrix.squeeze(0)

    if attacked_image.shape != fgd_image.shape or attacked_image.ndim != 3:
        raise ValueError(
            f"attacked_image {tuple(attacked_image.shape)} and fgd_image {tuple(fgd_image.shape)} must match [C, H, W]"
        )
    if not (torch.isfinite(attacked_image).all() and torch.isfinite(fgd_image).all()):
        raise ValueError("attacked_image or fgd_image contains non-finite values.")

    _, img_h, img_w = attacked_image.shape
    h = int(height if height is not None else img_h)
    w = int(width if width is not None else img_w)

    preds = _resolve_branch_predictions(branch_predictions)
    cleaned = [sanitize_predictions(p, height=h, width=w, sort_desc=True) for p in preds]

    # A. Detection Statistics (18 dims, grouped in FEATURE_NAMES order)
    det_counts: list[float] = []
    mean_confs: list[float] = []
    max_confs: list[float] = []
    std_confs: list[float] = []
    top10_confs: list[float] = []
    high_conf_ratios: list[float] = []

    for p in cleaned:
        n = p.shape[0]
        if n == 0:
            det_counts.append(0.0)
            mean_confs.append(0.0)
            max_confs.append(0.0)
            std_confs.append(0.0)
            top10_confs.append(0.0)
            high_conf_ratios.append(0.0)
        else:
            confs = p[:, 4].float()
            det_counts.append(float(n))
            mean_confs.append(float(confs.mean().item()))
            max_confs.append(float(confs.max().item()))
            std_confs.append(float(confs.std(unbiased=False).item()))
            top_k = min(10, n)
            top10_confs.append(float(torch.topk(confs, k=top_k).values.mean().item()))
            high_conf_ratios.append(float((confs >= 0.5).float().mean().item()))

    # B. Pairwise Branch Agreement (3 dims)
    agreements = [
        compute_pairwise_agreement(cleaned[0], cleaned[1], iou_thr=agreement_iou),
        compute_pairwise_agreement(cleaned[0], cleaned[2], iou_thr=agreement_iou),
        compute_pairwise_agreement(cleaned[1], cleaned[2], iou_thr=agreement_iou),
    ]

    # C. FGD Residual Statistics (3 dims)
    residual = fgd_image.float() - attacked_image.float()
    abs_res = residual.abs()
    res_mean_abs = float(abs_res.mean().item())
    res_std_abs = float(abs_res.std(unbiased=False).item())
    res_rms = float(torch.sqrt((residual * residual).mean()).item())

    # D. STN Affine Parameters (6 dims)
    affine_params = matrix_to_normalized_affine(pred_matrix, height=h, width=w).tolist()

    feat_vec = (
        det_counts
        + mean_confs
        + max_confs
        + std_confs
        + top10_confs
        + high_conf_ratios
        + agreements
        + [res_mean_abs, res_std_abs, res_rms]
        + affine_params
    )
    features = torch.tensor(feat_vec, dtype=torch.float32)
    if features.shape != (GATING_INPUT_DIM,):
        raise RuntimeError(f"Expected {GATING_INPUT_DIM}-dim gating features, got {tuple(features.shape)}")
    if not torch.isfinite(features).all():
        raise ValueError(f"Extracted gating features contain non-finite values: {features}")
    return features


def extract_batch_gating_features(
    branch_predictions: Mapping[str, Sequence[torch.Tensor]],
    attacked_images: torch.Tensor,
    fgd_images: torch.Tensor,
    pred_matrices: torch.Tensor,
    agreement_iou: float = 0.5,
) -> torch.Tensor:
    """Extract [B, 30] gating features for a batch using ``extract_gating_features`` per image."""
    b_size, _, h, w = attacked_images.shape
    feats = [
        extract_gating_features(
            [branch_predictions[b][i] for b in BRANCH_ORDER],
            attacked_image=attacked_images[i],
            fgd_image=fgd_images[i],
            pred_matrix=pred_matrices[i],
            height=h,
            width=w,
            agreement_iou=agreement_iou,
        )
        for i in range(b_size)
    ]
    return torch.stack(feats, dim=0)


def compute_feature_stats(features: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute training-subset feature mean and stabilized population std."""
    if features.ndim != 2 or features.shape[1] != GATING_INPUT_DIM:
        raise ValueError(f"Expected features of shape [N, {GATING_INPUT_DIM}], got {tuple(features.shape)}")
    if features.shape[0] == 0:
        raise ValueError("Cannot compute feature normalization stats from 0 samples.")
    if not torch.isfinite(features).all():
        raise ValueError("Training features contain non-finite values.")

    f32 = features.float()
    mean = f32.mean(dim=0)
    std = f32.std(dim=0, unbiased=False)
    std = torch.where(std < float(eps), torch.ones_like(std), std)
    if not (torch.isfinite(mean).all() and torch.isfinite(std).all()):
        raise ValueError("Computed feature mean/std contain non-finite values.")
    return mean, std


def normalize_features(
    features: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply saved standardization ``(features - mean) / std`` with zero-variance protection."""
    f32 = features.float()
    m = mean.to(device=f32.device, dtype=torch.float32)
    s = std.to(device=f32.device, dtype=torch.float32)
    safe_s = torch.where(s < float(eps), torch.ones_like(s), s)
    normed = (f32 - m) / safe_s
    if not torch.isfinite(normed).all():
        raise ValueError("Normalized gating features contain non-finite values.")
    return normed


class GatingNetwork(nn.Module):
    """Lightweight MLP predicting per-branch detection quality scores in [0, 1]."""

    def __init__(self, input_dim: int = GATING_INPUT_DIM) -> None:
        """Initialize 30 -> 64 -> 32 -> 3 GatingNetwork."""
        super().__init__()
        self.input_dim = int(input_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict [B, 3] or [3] branch quality scores in [0, 1]."""
        return self.net(features)


def save_gating_checkpoint(
    path: str | Path,
    model: GatingNetwork,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    best_val_loss: float,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
    temperature: float,
    quality_conf: float,
    quality_iou: float,
    training_config: dict[str, Any],
    checkpoint_fingerprints: dict[str, Any],
) -> Path:
    """Save GatingNetwork checkpoint with schema, normalization stats, and branch fingerprints."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "input_dim": int(model.input_dim),
        "hidden_dimensions": list(GATING_HIDDEN_DIMS),
        "output_dim": GATING_OUTPUT_DIM,
        "feature_names": list(FEATURE_NAMES),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "stn_affine_convention": STN_AFFINE_CONVENTION,
        "feature_mean": feature_mean.detach().cpu().float(),
        "feature_std": feature_std.detach().cpu().float(),
        "branch_order": list(BRANCH_ORDER),
        "temperature": float(temperature),
        "quality_conf": float(quality_conf),
        "quality_iou": float(quality_iou),
        "training_config": dict(training_config),
        "checkpoint_fingerprints": dict(checkpoint_fingerprints),
    }
    torch.save(payload, out_path)
    return out_path


def validate_gating_checkpoint_compatibility(
    ckpt: Mapping[str, Any],
    expected_fingerprints: Mapping[str, Any] | None = None,
    check_fingerprints: bool = True,
) -> None:
    """Validate gating checkpoint architecture, feature schema, and branch checkpoint fingerprints."""
    required_keys = (
        "model_state_dict",
        "input_dim",
        "hidden_dimensions",
        "feature_names",
        "feature_schema_version",
        "feature_mean",
        "feature_std",
        "branch_order",
    )
    missing = [k for k in required_keys if k not in ckpt]
    if missing:
        raise ValueError(f"Invalid gating checkpoint: missing required metadata keys {missing}")

    if int(ckpt["input_dim"]) != GATING_INPUT_DIM:
        raise ValueError(f"Gating input_dim mismatch: expected {GATING_INPUT_DIM}, got {ckpt['input_dim']}")
    if list(ckpt["hidden_dimensions"]) != list(GATING_HIDDEN_DIMS):
        raise ValueError(
            f"Gating hidden_dimensions mismatch: expected {list(GATING_HIDDEN_DIMS)}, got {ckpt['hidden_dimensions']}"
        )
    if ckpt["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"Gating feature_schema_version mismatch: expected {FEATURE_SCHEMA_VERSION}, "
            f"got {ckpt['feature_schema_version']}"
        )
    if list(ckpt["feature_names"]) != list(FEATURE_NAMES):
        raise ValueError("Gating feature_names order/definition does not match current implementation.")
    if list(ckpt["branch_order"]) != list(BRANCH_ORDER):
        raise ValueError(f"Gating branch_order mismatch: expected {list(BRANCH_ORDER)}, got {ckpt['branch_order']}")

    mean = torch.as_tensor(ckpt["feature_mean"], dtype=torch.float32)
    std = torch.as_tensor(ckpt["feature_std"], dtype=torch.float32)
    if mean.shape != (GATING_INPUT_DIM,) or std.shape != (GATING_INPUT_DIM,):
        raise ValueError(f"Invalid normalization stat shapes: mean={tuple(mean.shape)}, std={tuple(std.shape)}")
    if not (torch.isfinite(mean).all() and torch.isfinite(std).all()):
        raise ValueError("Gating checkpoint normalization stats contain non-finite values.")

    if check_fingerprints and expected_fingerprints:
        saved_fps = ckpt.get("checkpoint_fingerprints", {})
        for key in ("yolo", "fgd", "stn"):
            exp_fp = expected_fingerprints.get(key)
            if exp_fp is None:
                continue
            saved_fp = saved_fps.get(key)
            if saved_fp is None:
                raise ValueError(
                    f"Gating checkpoint is missing fingerprint for '{key}'; cannot verify branch compatibility."
                )
            exp_sha = exp_fp.get("sha256") if isinstance(exp_fp, Mapping) else exp_fp
            saved_sha = saved_fp.get("sha256") if isinstance(saved_fp, Mapping) else saved_fp
            if exp_sha != saved_sha:
                raise ValueError(
                    f"Gating checkpoint incompatibility for '{key}': checkpoint was trained with "
                    f"sha256={saved_sha}, but current model has sha256={exp_sha}."
                )


def load_gating_checkpoint(
    weights_path: str | Path,
    device: torch.device | None = None,
    expected_fingerprints: Mapping[str, Any] | None = None,
    check_fingerprints: bool = True,
) -> tuple[GatingNetwork, dict[str, Any]]:
    """Load and validate a trained GatingNetwork checkpoint for evaluation."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Gating checkpoint not found: {path}")
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt = torch_load(path, map_location=device)
    if not isinstance(ckpt, Mapping):
        raise TypeError(f"Unrecognized gating checkpoint format in {path}")

    validate_gating_checkpoint_compatibility(
        ckpt,
        expected_fingerprints=expected_fingerprints,
        check_fingerprints=check_fingerprints,
    )

    model = GatingNetwork(input_dim=int(ckpt["input_dim"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().requires_grad_(False)
    return model, dict(ckpt)


__all__ = [
    "FEATURE_NAMES",
    "FEATURE_SCHEMA_VERSION",
    "GATING_HIDDEN_DIMS",
    "GATING_INPUT_DIM",
    "GATING_OUTPUT_DIM",
    "STN_AFFINE_CONVENTION",
    "GatingNetwork",
    "compute_feature_stats",
    "compute_file_fingerprint",
    "compute_pairwise_agreement",
    "compute_quality_score",
    "compute_quality_targets",
    "extract_batch_gating_features",
    "extract_gating_features",
    "greedy_class_aware_iou_f1",
    "load_gating_checkpoint",
    "matrix_to_normalized_affine",
    "normalize_features",
    "save_gating_checkpoint",
    "validate_gating_checkpoint_compatibility",
]
