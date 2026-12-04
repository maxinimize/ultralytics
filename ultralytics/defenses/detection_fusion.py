# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Multi-branch detection fusion methods (V1 NMS, V2 Fixed WBF, V3 Confidence WBF, V4 Gating WBF)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
from torchvision.ops import batched_nms

BRANCH_ORDER: tuple[str, ...] = ("none", "fgd", "stn")

VALID_FUSION_MODES: tuple[str, ...] = ("nms", "wbf", "confidence_wbf", "gating_wbf")

FUSION_ALIASES: dict[str, str] = {
    "v1": "nms",
    "e6": "nms",
    "nms_fusion": "nms",
    "v2": "wbf",
    "e7": "wbf",
    "fixed_wbf": "wbf",
    "v3": "confidence_wbf",
    "e8": "confidence_wbf",
    "conf_wbf": "confidence_wbf",
    "confidence": "confidence_wbf",
    "v4": "gating_wbf",
    "e9": "gating_wbf",
    "gating": "gating_wbf",
}

FUSION_DESCRIPTIONS: dict[str, str] = {
    "nms": "E6: Multi-Branch NMS",
    "wbf": "E7: Multi-Branch Fixed WBF",
    "confidence_wbf": "E8: Confidence-based Adaptive WBF",
    "gating_wbf": "E9: Gating Network Adaptive WBF",
}

WBF_CONF_TYPES: tuple[str, ...] = (
    "avg",
    "max",
    "box_and_model_avg",
    "absent_model_aware_avg",
)


def canonicalize_fusion_mode(mode: str) -> str:
    """Normalize a fusion mode string or alias to one of VALID_FUSION_MODES."""
    key = str(mode).strip().lower().replace("-", "_")
    if key in VALID_FUSION_MODES:
        return key
    if key in FUSION_ALIASES:
        return FUSION_ALIASES[key]
    raise ValueError(f"Unknown fusion mode '{mode}'. Supported modes are: {list(VALID_FUSION_MODES)}")


def _empty_detections(
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return an empty [0, 6] detection tensor."""
    return torch.zeros((0, 6), device=device, dtype=dtype)


def _infer_device_and_dtype(predictions: Sequence[torch.Tensor]) -> tuple[torch.device, torch.dtype]:
    """Infer target device and floating dtype from a sequence of branch prediction tensors."""
    for p in predictions:
        if torch.is_tensor(p):
            dtype = p.dtype if p.is_floating_point() else torch.float32
            return p.device, dtype
    return torch.device("cpu"), torch.float32


def sanitize_predictions(
    pred: torch.Tensor | None,
    height: int | None = None,
    width: int | None = None,
    conf_thres: float | None = None,
    sort_desc: bool = True,
) -> torch.Tensor:
    """Return a clean, non-aliased [N, 6] detection tensor without mutating the input.

    Filters out non-finite values, clamps coordinates to image bounds when (height, width)
    are supplied, removes degenerate boxes (width <= 0 or height <= 0), and optionally
    filters by confidence threshold and sorts descending by confidence.
    """
    if pred is None:
        return _empty_detections()

    if pred.ndim != 2 or pred.shape[1] < 6:
        raise ValueError(f"Expected prediction tensor of shape [N, >=6], got {tuple(pred.shape)}")

    p = pred[:, :6].clone()
    if p.shape[0] == 0:
        return p

    finite_mask = torch.isfinite(p).all(dim=1)
    p = p[finite_mask]
    if p.shape[0] == 0:
        return p

    if height is not None and width is not None:
        if height <= 0 or width <= 0:
            raise ValueError(f"Image dimensions must be positive, got height={height}, width={width}")
        p[:, 0] = p[:, 0].clamp(0.0, float(width))
        p[:, 2] = p[:, 2].clamp(0.0, float(width))
        p[:, 1] = p[:, 1].clamp(0.0, float(height))
        p[:, 3] = p[:, 3].clamp(0.0, float(height))

    valid_geom = (p[:, 2] > p[:, 0]) & (p[:, 3] > p[:, 1])
    if conf_thres is not None:
        valid_geom = valid_geom & (p[:, 4] >= float(conf_thres))
    p = p[valid_geom]
    if p.shape[0] == 0:
        return p

    if sort_desc and p.shape[0] > 1:
        order = torch.argsort(p[:, 4], descending=True)
        p = p[order]
    return p


def _validate_positive_weights(weights: Sequence[float], expected_len: int) -> list[float]:
    """Validate branch weights are finite, strictly positive, and match branch count."""
    if len(weights) != expected_len:
        raise ValueError(f"Expected {expected_len} fusion weights, got {len(weights)}: {list(weights)}")
    out: list[float] = []
    for w in weights:
        wf = float(w)
        if not math.isfinite(wf) or wf <= 0.0:
            raise ValueError(f"All fusion weights must be finite and strictly positive, got {weights}")
        out.append(wf)
    return out


def _validate_temperature(temperature: float) -> float:
    """Validate softmax temperature is finite and strictly positive."""
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"Temperature must be finite and strictly positive, got {temperature}")
    return temp


def compute_weights_from_quality(quality: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Compute strictly positive normalized fusion weights from branch quality scores via softmax."""
    temp = _validate_temperature(temperature)
    if not torch.is_tensor(quality):
        quality = torch.as_tensor(quality, dtype=torch.float32)
    if not torch.isfinite(quality).all():
        raise ValueError(f"Branch quality scores contain non-finite values: {quality}")

    weights = torch.softmax(quality.float() / temp, dim=-1)
    if (weights <= 0.0).any():
        weights = weights.clamp(min=1e-12)
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights


def compute_confidence_weights(
    predictions: Sequence[torch.Tensor],
    temperature: float = 0.2,
    *,
    return_quality: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute per-image V3 adaptive branch weights from mean branch detection confidences.

    Args:
        predictions (Sequence[torch.Tensor]): Per-branch [N_i, 6] tensors on the same image canvas.
        temperature (float): Positive softmax temperature (default: 0.2).
        return_quality (bool): If True, return (weights, quality) tuple.

    Returns:
        torch.Tensor | Tuple[torch.Tensor, torch.Tensor]: Normalized weights of shape [num_branches],
            optionally paired with raw branch quality scores [num_branches].
    """
    temp = _validate_temperature(temperature)
    if len(predictions) == 0:
        raise ValueError("predictions must contain at least one branch tensor")

    device, _ = _infer_device_and_dtype(predictions)
    qualities: list[torch.Tensor] = []
    all_empty = True
    for p in predictions:
        clean_p = sanitize_predictions(p, sort_desc=False)
        if clean_p.shape[0] > 0:
            all_empty = False
            qualities.append(clean_p[:, 4].float().mean().to(device))
        else:
            qualities.append(torch.tensor(0.0, device=device, dtype=torch.float32))

    quality = torch.stack(qualities, dim=0)
    if all_empty:
        weights = torch.full((len(predictions),), 1.0 / len(predictions), device=device, dtype=torch.float32)
    else:
        weights = compute_weights_from_quality(quality, temperature=temp)

    if return_quality:
        return weights, quality
    return weights


def fuse_nms(
    predictions: Sequence[torch.Tensor],
    iou_thr: float = 0.6,
    max_det: int = 300,
    conf_thres: float = 0.0,
    height: int | None = None,
    width: int | None = None,
) -> torch.Tensor:
    """V1: Class-aware NMS Fusion across multiple detection branches.

    Args:
        predictions (Sequence[torch.Tensor]): Per-branch [N_i, 6] tensors
            [x1, y1, x2, y2, confidence, class_id] in a unified image canvas coordinate frame.
        iou_thr (float): NMS IoU threshold in [0, 1] (default: 0.6).
        max_det (int): Maximum number of detections to return (default: 300).
        conf_thres (float): Minimum confidence filter before NMS (default: 0.0).
        height (int, optional): Image height for optional boundary clipping.
        width (int, optional): Image width for optional boundary clipping.

    Returns:
        torch.Tensor: Fused detections of shape [M, 6] sorted descending by confidence.
    """
    if not (0.0 <= float(iou_thr) <= 1.0):
        raise ValueError(f"iou_thr must be in [0, 1], got {iou_thr}")
    if int(max_det) < 0:
        raise ValueError(f"max_det must be non-negative, got {max_det}")

    device, dtype = _infer_device_and_dtype(predictions)
    cleaned = [
        sanitize_predictions(
            p,
            height=height,
            width=width,
            conf_thres=conf_thres if conf_thres > 0.0 else None,
            sort_desc=False,
        ).to(device=device, dtype=dtype)
        for p in predictions
    ]

    non_empty = [p for p in cleaned if p.shape[0] > 0]
    if not non_empty or int(max_det) == 0:
        return _empty_detections(device=device, dtype=dtype)

    merged = torch.cat(non_empty, dim=0)
    keep = batched_nms(
        merged[:, :4].float(),
        merged[:, 4].float(),
        merged[:, 5].long(),
        float(iou_thr),
    )
    selected = merged[keep[: int(max_det)]]
    if selected.shape[0] > 1:
        selected = selected[torch.argsort(selected[:, 4], descending=True)]
    return selected


def fuse_wbf(
    predictions: Sequence[torch.Tensor],
    height: int,
    width: int,
    weights: Sequence[float] = (1.0, 1.0, 1.0),
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
    conf_type: str = "avg",
    max_det: int = 300,
    conf_thres: float | None = None,
) -> torch.Tensor:
    """V2: Weighted Boxes Fusion using official ensemble_boxes.weighted_boxes_fusion.

    Args:
        predictions (Sequence[torch.Tensor]): Per-branch [N_i, 6] tensors
            [x1, y1, x2, y2, confidence, class_id] in pixel coordinates of the unified canvas.
        height (int): Unified image canvas height in pixels.
        width (int): Unified image canvas width in pixels.
        weights (Sequence[float]): Strictly positive branch weights (default: (1.0, 1.0, 1.0)).
        iou_thr (float): WBF IoU threshold in [0, 1] (default: 0.55).
        skip_box_thr (float): Minimum input score for WBF prefiltering (default: 0.001).
        conf_type (str): Official WBF confidence aggregation mode:
            'avg', 'max', 'box_and_model_avg', or 'absent_model_aware_avg'.
        max_det (int): Maximum number of detections to return (default: 300).
        conf_thres (float, optional): Optional final confidence filter after WBF aggregation.

    Returns:
        torch.Tensor: Fused detections of shape [M, 6] in pixel coordinates, sorted descending by confidence.
    """
    if int(height) <= 0 or int(width) <= 0:
        raise ValueError(f"height and width must be positive, got height={height}, width={width}")
    if not (0.0 <= float(iou_thr) <= 1.0):
        raise ValueError(f"iou_thr must be in [0, 1], got {iou_thr}")
    if not (0.0 <= float(skip_box_thr) <= 1.0):
        raise ValueError(f"skip_box_thr must be in [0, 1], got {skip_box_thr}")
    if int(max_det) < 0:
        raise ValueError(f"max_det must be non-negative, got {max_det}")
    if conf_type not in WBF_CONF_TYPES:
        raise ValueError(f"Invalid WBF conf_type '{conf_type}'. Supported: {list(WBF_CONF_TYPES)}")

    w_list = _validate_positive_weights(weights, expected_len=len(predictions))

    try:
        from ensemble_boxes import weighted_boxes_fusion
    except ImportError as exc:
        raise ImportError(
            "Weighted Boxes Fusion (V2/V3/V4) requires the optional 'ensemble-boxes' package. "
            "Install it with: python -m pip install ensemble-boxes"
        ) from exc

    device, dtype = _infer_device_and_dtype(predictions)
    if int(max_det) == 0 or len(predictions) == 0:
        return _empty_detections(device=device, dtype=dtype)

    h_f = float(height)
    w_f = float(width)

    boxes_list: list[list[list[float]]] = []
    scores_list: list[list[float]] = []
    labels_list: list[list[int]] = []
    has_any_box = False

    for p in predictions:
        clean_p = sanitize_predictions(
            p,
            height=height,
            width=width,
            conf_thres=float(skip_box_thr),
            sort_desc=False,
        )
        if clean_p.shape[0] == 0:
            boxes_list.append([])
            scores_list.append([])
            labels_list.append([])
            continue

        norm_boxes = clean_p[:, :4].detach().cpu().float().clone()
        norm_boxes[:, [0, 2]] = (norm_boxes[:, [0, 2]] / w_f).clamp(0.0, 1.0)
        norm_boxes[:, [1, 3]] = (norm_boxes[:, [1, 3]] / h_f).clamp(0.0, 1.0)

        # Drop any box whose normalized area collapses to 0 so prefilter_boxes does not warn
        valid_norm = (norm_boxes[:, 2] > norm_boxes[:, 0]) & (norm_boxes[:, 3] > norm_boxes[:, 1])
        if not valid_norm.any():
            boxes_list.append([])
            scores_list.append([])
            labels_list.append([])
            continue

        norm_boxes = norm_boxes[valid_norm]
        scores_t = clean_p[valid_norm, 4].detach().cpu().float()
        labels_t = clean_p[valid_norm, 5].detach().cpu().long()

        has_any_box = True
        boxes_list.append(norm_boxes.tolist())
        scores_list.append(scores_t.tolist())
        labels_list.append(labels_t.tolist())

    if not has_any_box:
        return _empty_detections(device=device, dtype=dtype)

    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        boxes_list,
        scores_list,
        labels_list,
        weights=w_list,
        iou_thr=float(iou_thr),
        skip_box_thr=float(skip_box_thr),
        conf_type=conf_type,
    )

    if len(fused_boxes) == 0:
        return _empty_detections(device=device, dtype=dtype)

    boxes_np = np.asarray(fused_boxes, dtype=np.float32).copy()
    boxes_np[:, [0, 2]] *= w_f
    boxes_np[:, [1, 3]] *= h_f
    scores_np = np.asarray(fused_scores, dtype=np.float32).reshape(-1, 1)
    labels_np = np.asarray(fused_labels, dtype=np.float32).reshape(-1, 1)

    fused_arr = np.concatenate([boxes_np, scores_np, labels_np], axis=1)
    fused_tensor = torch.from_numpy(fused_arr).to(device=device, dtype=dtype)
    fused_tensor = sanitize_predictions(
        fused_tensor,
        height=height,
        width=width,
        conf_thres=conf_thres,
        sort_desc=True,
    )
    return fused_tensor[: int(max_det)]


def fuse_confidence_wbf(
    predictions: Sequence[torch.Tensor],
    height: int,
    width: int,
    temperature: float = 0.2,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
    conf_type: str = "avg",
    max_det: int = 300,
    conf_thres: float | None = None,
    *,
    return_details: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """V3: Confidence-based Adaptive Weighted Boxes Fusion for a single image."""
    weights, quality = compute_confidence_weights(predictions, temperature=temperature, return_quality=True)
    fused = fuse_wbf(
        predictions,
        height=height,
        width=width,
        weights=weights.detach().cpu().tolist(),
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr,
        conf_type=conf_type,
        max_det=max_det,
        conf_thres=conf_thres,
    )
    if return_details:
        return fused, quality, weights
    return fused


def fuse_gating_wbf(
    predictions: Sequence[torch.Tensor],
    quality: torch.Tensor,
    height: int,
    width: int,
    temperature: float = 0.2,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
    conf_type: str = "avg",
    max_det: int = 300,
    conf_thres: float | None = None,
    *,
    return_details: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """V4: Gating Network Adaptive Weighted Boxes Fusion from predicted quality scores."""
    weights = compute_weights_from_quality(quality.view(-1), temperature=temperature)
    fused = fuse_wbf(
        predictions,
        height=height,
        width=width,
        weights=weights.detach().cpu().tolist(),
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr,
        conf_type=conf_type,
        max_det=max_det,
        conf_thres=conf_thres,
    )
    if return_details:
        return fused, quality.view(-1), weights
    return fused


__all__ = [
    "BRANCH_ORDER",
    "FUSION_ALIASES",
    "FUSION_DESCRIPTIONS",
    "VALID_FUSION_MODES",
    "WBF_CONF_TYPES",
    "canonicalize_fusion_mode",
    "compute_confidence_weights",
    "compute_weights_from_quality",
    "fuse_confidence_wbf",
    "fuse_gating_wbf",
    "fuse_nms",
    "fuse_wbf",
    "sanitize_predictions",
]
