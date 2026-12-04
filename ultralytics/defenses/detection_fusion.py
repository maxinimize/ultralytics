# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Multi-branch detection fusion methods (V1 NMS, V2 Fixed WBF, V3 Confidence WBF, V4 Gating WBF)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
from torchvision.ops import batched_nms

BRANCH_ORDER: tuple[str, ...] = ("none", "fgd", "stn")

VALID_ENSEMBLE_BRANCHES: tuple[str, ...] = ("none", "fgd", "stn", "fgd_stn", "stn_fgd")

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

VALID_CONFIDENCE_STRATEGIES: tuple[str, ...] = (
    "mean",
    "topk",
    "threshold",
    "topk_sum",
)


def canonicalize_wbf_conf_type(conf_type: str) -> str:
    """Normalize and validate an official WBF confidence aggregation method."""
    key = str(conf_type).strip().lower().replace("-", "_")
    if key in WBF_CONF_TYPES:
        return key
    raise ValueError(f"Invalid WBF conf_type '{conf_type}'. Supported: {list(WBF_CONF_TYPES)}")


def canonicalize_confidence_strategy(strategy: str) -> str:
    """Normalize and validate a V3 branch confidence weighting strategy."""
    key = str(strategy).strip().lower().replace("-", "_")
    if key in VALID_CONFIDENCE_STRATEGIES:
        return key
    raise ValueError(
        f"Invalid confidence strategy '{strategy}'. Supported strategies are: {list(VALID_CONFIDENCE_STRATEGIES)}"
    )


def resolve_wbf_conf_types(conf_types: Sequence[str] | str | None = "avg") -> list[str]:
    """Resolve WBF confidence type selection (supporting multi-select and 'all') with order-preserving deduplication."""
    if conf_types is None:
        return ["avg"]
    items = [conf_types] if isinstance(conf_types, str) else list(conf_types)
    if not items:
        raise ValueError(f"wbf_conf_type cannot be empty. Supported: {list(WBF_CONF_TYPES)} or 'all'")

    resolved: list[str] = []
    for item in items:
        tok = str(item).strip().lower().replace("-", "_")
        if tok == "all":
            resolved.extend(WBF_CONF_TYPES)
        else:
            resolved.append(canonicalize_wbf_conf_type(item))
    return list(dict.fromkeys(resolved))


def resolve_confidence_strategies(strategies: Sequence[str] | str | None = "mean") -> list[str]:
    """Resolve V3 confidence strategy selection (supporting multi-select and 'all') with deduplication."""
    if strategies is None:
        return ["mean"]
    items = [strategies] if isinstance(strategies, str) else list(strategies)
    if not items:
        raise ValueError(
            f"confidence_strategy cannot be empty. Supported: {list(VALID_CONFIDENCE_STRATEGIES)} or 'all'"
        )

    resolved: list[str] = []
    for item in items:
        tok = str(item).strip().lower().replace("-", "_")
        if tok == "all":
            resolved.extend(VALID_CONFIDENCE_STRATEGIES)
        else:
            resolved.append(canonicalize_confidence_strategy(item))
    return list(dict.fromkeys(resolved))


def validate_confidence_topk(topk: int) -> int:
    """Validate that confidence top-K is a positive integer."""
    if isinstance(topk, bool) or not isinstance(topk, (int, np.integer)) or int(topk) <= 0:
        raise ValueError(f"confidence_topk must be a positive integer, got {topk!r}")
    return int(topk)


def validate_confidence_threshold(confidence_threshold: float) -> float:
    """Validate that confidence threshold is a finite float in [0, 1]."""
    if isinstance(confidence_threshold, bool):
        raise TypeError(f"confidence_threshold must be a number, got bool ({confidence_threshold!r})")
    thr = float(confidence_threshold)
    if not math.isfinite(thr) or not (0.0 <= thr <= 1.0):
        raise ValueError(f"confidence_threshold must be finite and in [0, 1], got {confidence_threshold}")
    return thr


def resolve_ensemble_branches(branches: Sequence[str] | str | None = None) -> list[str]:
    """Resolve ensemble branch selection into an ordered list of 2-5 unique branch names.

    Args:
        branches (Sequence[str] | str, optional): Selected branches from VALID_ENSEMBLE_BRANCHES,
            or 'all' to expand all five branches. Defaults to ('none', 'fgd', 'stn').

    Returns:
        list[str]: Ordered list of 2-5 unique canonical branch names.

    Raises:
        ValueError: If branches is empty, contains invalid or duplicate names, mixes 'all'
            with other tokens, or resolves to fewer than 2 branches.
    """
    if branches is None:
        return list(BRANCH_ORDER)

    if isinstance(branches, str):
        items = [branches]
    else:
        items = list(branches)

    if not items:
        raise ValueError(
            f"ensemble_branches cannot be empty. Supported branches: {list(VALID_ENSEMBLE_BRANCHES)} or 'all'"
        )

    tokens = [str(item).strip().lower().replace("-", "_") for item in items]
    if any(tok == "all" for tok in tokens):
        if len(tokens) > 1:
            raise ValueError("'all' cannot be combined with other ensemble branches.")
        return list(VALID_ENSEMBLE_BRANCHES)

    resolved: list[str] = []
    seen: set[str] = set()
    for raw_item, tok in zip(items, tokens):
        if tok not in VALID_ENSEMBLE_BRANCHES:
            raise ValueError(
                f"Invalid ensemble branch '{raw_item}'. Supported branches: {list(VALID_ENSEMBLE_BRANCHES)} or 'all'"
            )
        if tok in seen:
            raise ValueError(f"Duplicate ensemble branch '{tok}' is not allowed; specify each branch at most once.")
        seen.add(tok)
        resolved.append(tok)

    if len(resolved) < 2:
        raise ValueError(f"Ensemble fusion requires at least 2 distinct branches, got {resolved}.")
    return resolved


def resolve_fusion_weights(
    weights: Sequence[float] | None,
    num_branches: int,
) -> tuple[float, ...]:
    """Resolve and validate fixed WBF branch weights, defaulting to equal weights when omitted.

    Args:
        weights (Sequence[float], optional): Explicit strictly positive branch weights, or None
            to auto-generate equal weights 1.0 for each selected branch.
        num_branches (int): Number of selected ensemble branches (must be >= 2).

    Returns:
        tuple[float, ...]: Validated finite strictly positive weights of length num_branches.
    """
    if isinstance(num_branches, bool) or int(num_branches) < 2:
        raise ValueError(f"num_branches must be an integer >= 2, got {num_branches!r}")
    n = int(num_branches)
    if weights is None:
        return tuple(1.0 for _ in range(n))
    if isinstance(weights, (str, bytes)):
        raise TypeError(f"fusion_weights must be a sequence of numbers, got {type(weights).__name__}")

    w_seq = list(weights)
    if len(w_seq) != n:
        raise ValueError(
            f"fusion_weights length ({len(w_seq)}) must match number of ensemble_branches ({n}): got {w_seq}"
        )
    out: list[float] = []
    for w in w_seq:
        if isinstance(w, bool):
            raise TypeError(f"fusion_weights must contain numeric values, got bool ({w!r})")
        wf = float(w)
        if not math.isfinite(wf) or wf <= 0.0:
            raise ValueError(f"All fusion_weights must be finite and strictly positive, got {w_seq}")
        out.append(wf)
    return tuple(out)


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
    if isinstance(temperature, bool):
        raise TypeError(f"Temperature must be a number, got bool ({temperature!r})")
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"Temperature must be finite and strictly positive, got {temperature}")
    return temp


def compute_weights_from_quality(quality: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Compute strictly positive normalized fusion weights from branch quality scores via stable softmax."""
    temp = _validate_temperature(temperature)
    if not torch.is_tensor(quality):
        quality = torch.as_tensor(quality, dtype=torch.float32)
    if quality.numel() == 0:
        raise ValueError("quality tensor must not be empty")
    if not torch.isfinite(quality).all():
        raise ValueError(f"Branch quality scores contain non-finite values: {quality}")

    q64 = quality.to(dtype=torch.float64)
    q_shifted = q64 - q64.max(dim=-1, keepdim=True).values
    logits = q_shifted / temp
    weights = torch.softmax(logits, dim=-1)
    if not torch.isfinite(weights).all():
        raise ValueError(f"Non-finite weights computed from quality={quality} and temperature={temp}")
    if (weights <= 0.0).any():
        weights = weights.clamp(min=1e-12)
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights.to(dtype=torch.float32)


def _compute_branch_quality(
    scores: torch.Tensor,
    strategy: str,
    topk: int,
    confidence_threshold: float,
    device: torch.device,
) -> torch.Tensor:
    """Compute scalar branch quality score on [0, 1] for a single branch's detection confidences."""
    if scores.numel() == 0:
        return torch.tensor(0.0, device=device, dtype=torch.float32)

    if strategy == "mean":
        q = scores.mean()
    elif strategy == "topk":
        k = min(topk, int(scores.numel()))
        q = scores.topk(k).values.mean()
    elif strategy == "threshold":
        valid_scores = scores[scores >= confidence_threshold]
        if valid_scores.numel() == 0:
            return torch.tensor(0.0, device=device, dtype=torch.float32)
        q = valid_scores.mean()
    elif strategy == "topk_sum":
        valid_scores = scores[scores >= confidence_threshold]
        k = min(topk, int(valid_scores.numel()))
        if k == 0:
            return torch.tensor(0.0, device=device, dtype=torch.float32)
        q = valid_scores.topk(k).values.sum() / float(topk)
    else:
        raise ValueError(
            f"Invalid confidence strategy '{strategy}'. Supported strategies are: {list(VALID_CONFIDENCE_STRATEGIES)}"
        )
    return q.to(device=device, dtype=torch.float32)


def compute_confidence_weights(
    predictions: Sequence[torch.Tensor],
    temperature: float = 0.2,
    strategy: str = "mean",
    topk: int = 10,
    confidence_threshold: float = 0.25,
    *,
    return_quality: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute per-image V3 adaptive branch weights from branch detection confidences.

    Args:
        predictions (Sequence[torch.Tensor]): Per-branch [N_i, 6] tensors on the same image canvas.
        temperature (float): Positive softmax temperature (default: 0.2).
        strategy (str): Quality estimation strategy ('mean', 'topk', 'threshold', or 'topk_sum').
        topk (int): Positive integer top-K limit for 'topk' and 'topk_sum' strategies (default: 10).
        confidence_threshold (float): Threshold in [0, 1] for 'threshold' and 'topk_sum' (default: 0.25).
        return_quality (bool): If True, return (weights, quality) tuple.

    Returns:
        torch.Tensor | Tuple[torch.Tensor, torch.Tensor]: Normalized weights of shape [num_branches],
            optionally paired with raw branch quality scores [num_branches].
    """
    temp = _validate_temperature(temperature)
    canon_strategy = canonicalize_confidence_strategy(strategy)
    topk_i = validate_confidence_topk(topk)
    thr_f = validate_confidence_threshold(confidence_threshold)
    if len(predictions) == 0:
        raise ValueError("predictions must contain at least one branch tensor")

    device, _ = _infer_device_and_dtype(predictions)
    qualities: list[torch.Tensor] = []
    all_empty = True
    for p in predictions:
        clean_p = sanitize_predictions(p, sort_desc=False)
        if clean_p.shape[0] > 0:
            all_empty = False
        q = _compute_branch_quality(clean_p[:, 4].float(), canon_strategy, topk_i, thr_f, device)
        qualities.append(q)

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
    weights: Sequence[float] | None = None,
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
        weights (Sequence[float], optional): Strictly positive branch weights matching predictions
            length (default: equal weights 1.0 per branch).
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

    w_list = (
        [1.0] * len(predictions)
        if weights is None
        else _validate_positive_weights(weights, expected_len=len(predictions))
    )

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
    strategy: str = "mean",
    topk: int = 10,
    confidence_threshold: float = 0.25,
    *,
    return_details: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """V3: Confidence-based Adaptive Weighted Boxes Fusion for a single image."""
    weights, quality = compute_confidence_weights(
        predictions,
        temperature=temperature,
        strategy=strategy,
        topk=topk,
        confidence_threshold=confidence_threshold,
        return_quality=True,
    )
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
    "VALID_CONFIDENCE_STRATEGIES",
    "VALID_ENSEMBLE_BRANCHES",
    "VALID_FUSION_MODES",
    "WBF_CONF_TYPES",
    "canonicalize_confidence_strategy",
    "canonicalize_fusion_mode",
    "canonicalize_wbf_conf_type",
    "compute_confidence_weights",
    "compute_weights_from_quality",
    "fuse_confidence_wbf",
    "fuse_gating_wbf",
    "fuse_nms",
    "fuse_wbf",
    "resolve_confidence_strategies",
    "resolve_ensemble_branches",
    "resolve_fusion_weights",
    "resolve_wbf_conf_types",
    "sanitize_predictions",
    "validate_confidence_threshold",
    "validate_confidence_topk",
]
