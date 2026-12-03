# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Unified FGD + STN Defense Pipeline combining feature-guided residual denoising and spatial rectification."""

from __future__ import annotations

from copy import copy, deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from ultralytics.defenses.hgd_fgd import ResidualDenoiser, apply_fgd, load_fgd_denoiser
from ultralytics.defenses.spatial_transformer import (
    SpatialTransformer,
    load_stn_checkpoint,
    transform_boxes,
)
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import autocast, unwrap_model


# Canonical defense preprocessing modes
VALID_MODES: Tuple[str, ...] = ("none", "fgd", "stn", "fgd_stn", "stn_fgd")

MODE_DESCRIPTIONS: Dict[str, str] = {
    "none": "E1: YOLO only (Baseline)",
    "fgd": "E2: FGD -> YOLO",
    "stn": "E3: STN -> YOLO",
    "fgd_stn": "E4: FGD -> STN -> YOLO",
    "stn_fgd": "E5: STN -> FGD -> YOLO",
}

MODE_ALIASES: Dict[str, str] = {
    "e1": "none",
    "baseline": "none",
    "raw": "none",
    "clean_baseline": "none",
    "yolo": "none",
    "e2": "fgd",
    "fgd_only": "fgd",
    "e3": "stn",
    "stn_only": "stn",
    "e4": "fgd_stn",
    "fgd-stn": "fgd_stn",
    "fgdstn": "fgd_stn",
    "e5": "stn_fgd",
    "stn-fgd": "stn_fgd",
    "stnfgd": "stn_fgd",
}


def canonicalize_mode(mode: str) -> str:
    """Normalize preprocessing mode string to one of the canonical 5 modes.

    Args:
        mode (str): Raw mode name or alias.

    Returns:
        str: Canonical mode name ('none', 'fgd', 'stn', 'fgd_stn', 'stn_fgd').

    Raises:
        ValueError: If mode is not recognized.
    """
    key = str(mode).strip().lower().replace("-", "_")
    if key in VALID_MODES:
        return key
    if key in MODE_ALIASES:
        return MODE_ALIASES[key]
    raise ValueError(f"Unknown preprocessing mode '{mode}'. Supported modes are: {list(VALID_MODES)}")


class FGDSTNPipeline(nn.Module):
    """Unified defense pipeline integrating FGD denoiser and STN spatial transformer.

    Supports five canonical preprocessing configurations:
    - none: YOLO only (raw image input, baseline)
    - fgd: FGD residual denoising followed by YOLO
    - stn: STN geometric rectification followed by YOLO
    - fgd_stn: FGD denoising -> STN rectification -> YOLO
    - stn_fgd: STN rectification -> FGD denoising -> YOLO
    """

    def __init__(
        self,
        denoiser: Optional[ResidualDenoiser] = None,
        stn: Optional[SpatialTransformer] = None,
        freeze_modules: bool = True,
    ) -> None:
        """Initialize defense pipeline."""
        super().__init__()
        self.denoiser = denoiser
        self.stn = stn

        # Freeze defense modules only when freeze_modules is True
        if freeze_modules:
            if self.denoiser is not None:
                self.denoiser.eval().requires_grad_(False)
            if self.stn is not None:
                self.stn.eval().requires_grad_(False)

    def set_trainable(self, mode: bool = True) -> None:
        """Set training state and gradient computation for defense modules."""
        if self.denoiser is not None:
            self.denoiser.train(mode).requires_grad_(mode)
        if self.stn is not None:
            self.stn.train(mode).requires_grad_(mode)

    @property
    def has_denoiser(self) -> bool:
        """Return True if an FGD denoiser is available."""
        return self.denoiser is not None

    @property
    def has_stn(self) -> bool:
        """Return True if an STN module is available."""
        return self.stn is not None

    def forward(
        self,
        images: torch.Tensor,
        mode: str = "none",
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Preprocess batch of images according to the selected mode.

        Args:
            images (torch.Tensor): Input batch tensor of shape [B, 3, H, W] in [0, 1].
            mode (str): One of ('none', 'fgd', 'stn', 'fgd_stn', 'stn_fgd').

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]:
                - Preprocessed images ready for YOLO detector.
                - STN forward transformation matrices of shape [B, 3, 3] if STN was used,
                  or None if no spatial transformation was applied.
        """
        c_mode = canonicalize_mode(mode)

        if c_mode == "none":
            return images, None

        if c_mode == "fgd":
            if self.denoiser is None:
                raise RuntimeError("FGD denoiser module is required for mode 'fgd' but was not loaded.")
            denoised = apply_fgd(self.denoiser, images)
            return denoised, None

        if c_mode == "stn":
            if self.stn is None:
                raise RuntimeError("STN module is required for mode 'stn' but was not loaded.")
            rect_img, pred_m = self.stn(images)
            return rect_img, pred_m

        if c_mode == "fgd_stn":
            if self.denoiser is None:
                raise RuntimeError("FGD denoiser module is required for mode 'fgd_stn' but was not loaded.")
            if self.stn is None:
                raise RuntimeError("STN module is required for mode 'fgd_stn' but was not loaded.")
            denoised = apply_fgd(self.denoiser, images)
            rect_img, pred_m = self.stn(denoised)
            return rect_img, pred_m

        if c_mode == "stn_fgd":
            if self.stn is None:
                raise RuntimeError("STN module is required for mode 'stn_fgd' but was not loaded.")
            if self.denoiser is None:
                raise RuntimeError("FGD denoiser module is required for mode 'stn_fgd' but was not loaded.")
            rect_img, pred_m = self.stn(images)
            denoised = apply_fgd(self.denoiser, rect_img)
            return denoised, pred_m

        raise ValueError(f"Unhandled mode: {c_mode}")

    @staticmethod
    def unwarp_predictions(
        preds: Sequence[torch.Tensor],
        pred_matrices: Optional[torch.Tensor],
        height: int,
        width: int,
        clip: bool = True,
    ) -> List[torch.Tensor]:
        """Map predicted bounding boxes back to the original image canvas if STN was applied.

        Args:
            preds (Sequence[torch.Tensor]): List of detection predictions per image,
                each of shape [N, >=6] containing [x1, y1, x2, y2, conf, cls, ...].
            pred_matrices (torch.Tensor, optional): Forward transformation matrices of shape [B, 3, 3]
                predicted by STN, mapping rectified coordinates to original coordinates.
            height (int): Canvas height in pixels.
            width (int): Canvas width in pixels.
            clip (bool): Whether to clamp mapped coordinates to image bounds [0, width] x [0, height].

        Returns:
            List[torch.Tensor]: Prediction tensors with boxes mapped back to original canvas coordinates.
        """
        if pred_matrices is None:
            return [p.clone() for p in preds]

        mapped_preds: List[torch.Tensor] = []
        for si, pred_si in enumerate(preds):
            if pred_si.shape[0] == 0:
                mapped_preds.append(pred_si.clone())
                continue

            m_si = pred_matrices[si]
            mapped_boxes = transform_boxes(pred_si[:, :4], m_si, height=height, width=width, clip=clip)

            # Filter degenerate bounding boxes (non-positive width or height)
            bw = mapped_boxes[:, 2] - mapped_boxes[:, 0]
            bh = mapped_boxes[:, 3] - mapped_boxes[:, 1]
            valid = (bw > 0.0) & (bh > 0.0)

            new_pred = torch.cat((mapped_boxes, pred_si[:, 4:]), dim=-1)[valid]
            mapped_preds.append(new_pred)

        return mapped_preds


def build_fgd_stn_pipeline(
    fgd_weights: Optional[Union[str, Path]] = None,
    stn_weights: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None,
    allow_identity_fallback: bool = True,
    max_degrees: float = 45.0,
    max_translate: float = 0.15,
    freeze_modules: bool = True,
) -> Tuple[FGDSTNPipeline, Dict[str, Any]]:
    """Build and initialize defense pipeline."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    metadata: Dict[str, Any] = {}

    # 1. Load or instantiate FGD denoiser
    denoiser: Optional[ResidualDenoiser] = None
    if fgd_weights and str(fgd_weights).strip().lower() not in {"", "none", "false"}:
        denoiser, fgd_meta = load_fgd_denoiser(fgd_weights, device=device)
        metadata["fgd_meta"] = fgd_meta
    elif allow_identity_fallback:
        LOGGER.info("No fgd_weights provided; initializing identity ResidualDenoiser.")
        denoiser = ResidualDenoiser().to(device)
        if freeze_modules:
            denoiser.eval().requires_grad_(False)
        metadata["fgd_meta"] = {"identity_fallback": True}

    # 2. Load or instantiate STN module
    stn: Optional[SpatialTransformer] = None
    if stn_weights and str(stn_weights).strip().lower() not in {"", "none", "false"}:
        stn, stn_meta = load_stn_checkpoint(stn_weights, device=device)
        metadata["stn_meta"] = stn_meta
    elif allow_identity_fallback:
        LOGGER.info("No stn_weights provided; initializing identity SpatialTransformer.")
        stn = SpatialTransformer(max_degrees=max_degrees, max_translate=max_translate).to(device)
        if freeze_modules:
            stn.eval().requires_grad_(False)
        metadata["stn_meta"] = {"identity_fallback": True}

    pipeline = FGDSTNPipeline(denoiser=denoiser, stn=stn, freeze_modules=freeze_modules)
    return pipeline, metadata


def clip_polygon_to_rect(poly: list[tuple[float, float]], width: float, height: float) -> list[tuple[float, float]]:
    """Clip a 2D convex polygon against an axis-aligned rectangle [0, width] x [0, height] via Sutherland-Hodgman."""
    if not poly:
        return []

    def clip_edge(p_in, inside_fn, intersect_fn):
        res = []
        n = len(p_in)
        if n == 0:
            return res
        for i in range(n):
            cur = p_in[i]
            prev = p_in[(i - 1) % n]
            cur_in = inside_fn(cur)
            prev_in = inside_fn(prev)
            if cur_in:
                if not prev_in:
                    res.append(intersect_fn(prev, cur))
                res.append(cur)
            elif prev_in:
                res.append(intersect_fn(prev, cur))
        return res

    # 1. x >= 0
    p = clip_edge(
        poly,
        lambda pt: pt[0] >= 0.0,
        lambda p1, p2: (0.0, p1[1] + (0.0 - p1[0]) * (p2[1] - p1[1]) / (p2[0] - p1[0] + 1e-9)),
    )
    # 2. x <= width
    p = clip_edge(
        p,
        lambda pt: pt[0] <= width,
        lambda p1, p2: (width, p1[1] + (width - p1[0]) * (p2[1] - p1[1]) / (p2[0] - p1[0] + 1e-9)),
    )
    # 3. y >= 0
    p = clip_edge(
        p,
        lambda pt: pt[1] >= 0.0,
        lambda p1, p2: (p1[0] + (0.0 - p1[1]) * (p2[0] - p1[0]) / (p2[1] - p1[1] + 1e-9), 0.0),
    )
    # 4. y <= height
    p = clip_edge(
        p,
        lambda pt: pt[1] <= height,
        lambda p1, p2: (p1[0] + (height - p1[1]) * (p2[0] - p1[0]) / (p2[1] - p1[1] + 1e-9), height),
    )
    return p


def transform_batch_bboxes_for_stn(
    batch: dict,
    pred_matrices: Optional[torch.Tensor],
    height: int,
    width: int,
    min_box_size: float = 1.0,
) -> dict:
    """Transform ground-truth bounding boxes into the STN rectified coordinate system.

    Given forward matrices M_pred of shape [B, 3, 3] mapping rectified coordinates
    to input coordinates (p_in = M_pred @ p_rect), ground-truth bounding boxes
    in pre-attack input coordinates are mapped to rectified coordinates via:
        p_rect = (M_pred)^(-1) @ A_attack @ p_clean

    For targets unclipped by the attack canvas, the combined affine transform is applied
    directly to the 4 corners, computing the Axis-Aligned Bounding Box (AABB) once.
    For targets clipped by the attack canvas boundary, the visible polygon is clipped
    to the attack canvas, mapped by (M_pred)^(-1), clipped to the rectified canvas,
    and enclosed in a single AABB, preventing lost areas from polluting supervision.

    Args:
        batch (dict): Batch dictionary containing 'bboxes' [M, 4] in normalized xywh format,
            optional 'pre_attack_bboxes' / 'clean_bboxes' [M, 4], 'attack_matrices' [B, 3, 3],
            'batch_idx' [M], 'cls' [M], etc.
        pred_matrices (torch.Tensor, optional): Forward transformation matrices of shape [B, 3, 3].
            If None, returns batch unmodified.
        height (int): Image canvas height in pixels.
        width (int): Image canvas width in pixels.
        min_box_size (float): Minimum width and height in pixels for valid bounding boxes.

    Returns:
        dict: Updated batch dictionary with 'bboxes' transformed into normalized xywh
            in the STN output coordinate system. Degenerate boxes are filtered.
    """
    if pred_matrices is None:
        return batch

    # Retrieve clean/pre-attack ground-truth targets if available
    has_pre_attack = "pre_attack_bboxes" in batch and batch["pre_attack_bboxes"] is not None
    if has_pre_attack:
        bboxes = batch["pre_attack_bboxes"]
        batch_idx = batch.get("pre_attack_batch_idx", batch.get("batch_idx"))
        cls = batch.get("pre_attack_cls", batch.get("cls"))
    elif "clean_bboxes" in batch and batch["clean_bboxes"] is not None:
        bboxes = batch["clean_bboxes"]
        batch_idx = batch.get("clean_batch_idx", batch.get("batch_idx"))
        cls = batch.get("clean_cls", batch.get("cls"))
    else:
        bboxes = batch.get("bboxes")
        batch_idx = batch.get("batch_idx")
        cls = batch.get("cls")

    if bboxes is None or bboxes.numel() == 0 or batch_idx is None or batch_idx.numel() == 0:
        return batch

    device = bboxes.device
    dtype = bboxes.dtype
    orig_bi_dim = batch_idx.dim()
    orig_cls_dim = cls.dim() if cls is not None else 1

    flat_bi = batch_idx.view(-1).long()
    num_boxes = bboxes.shape[0]

    # Compute affine coordinate geometry in FP32 outside AMP autocast so bmm/einsum
    # cannot downcast matrices or corners to bf16/fp16 (which loses precision and
    # causes scalar type mismatch against float32 mapped_xyxy).
    with autocast(False, device=device.type):
        # STN forward matrices [B, 3, 3] mapping rectified -> attack canvas
        if pred_matrices.ndim == 2:
            m_pred = pred_matrices.unsqueeze(0).to(device=device, dtype=torch.float32)
        else:
            m_pred = pred_matrices.to(device=device, dtype=torch.float32)
        b_size = m_pred.shape[0]

        # Compute inverse matrices mapping attack canvas -> rectified
        m_rect = torch.linalg.inv(m_pred)  # [B, 3, 3]

        # Retrieve attack forward matrices A_attack [B, 3, 3] mapping pre-attack -> attack canvas
        attack_m = batch.get("attack_matrices", batch.get("gt_matrix", None))
        if attack_m is None:
            a_attack = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0).expand(b_size, 3, 3)
        else:
            attack_m = attack_m.to(device=device, dtype=torch.float32)
            if attack_m.ndim == 2:
                a_attack = attack_m.unsqueeze(0).expand(b_size, 3, 3)
            elif attack_m.shape[0] != b_size and attack_m.shape[0] == 1:
                a_attack = attack_m.expand(b_size, 3, 3)
            else:
                a_attack = attack_m

        # Per-box matrices
        clamped_bi = flat_bi.clamp(0, b_size - 1)
        m_rect_box = m_rect[clamped_bi]  # [M, 3, 3]
        a_attack_box = a_attack[clamped_bi]  # [M, 3, 3]
        m_comb_box = torch.bmm(m_rect_box, a_attack_box)  # [M, 3, 3]

        # Convert clean normalized xywh to pixel coordinates
        xc = bboxes[:, 0].float() * float(width)
        yc = bboxes[:, 1].float() * float(height)
        bw = bboxes[:, 2].float() * float(width)
        bh = bboxes[:, 3].float() * float(height)
        x1 = xc - bw / 2.0
        y1 = yc - bh / 2.0
        x2 = xc + bw / 2.0
        y2 = yc + bh / 2.0
        ones = torch.ones_like(x1)

        # 4 corners in homogeneous coordinates: [M, 4, 3]
        corners = torch.stack(
            (
                torch.stack((x1, y1, ones), dim=-1),
                torch.stack((x2, y1, ones), dim=-1),
                torch.stack((x2, y2, ones), dim=-1),
                torch.stack((x1, y2, ones), dim=-1),
            ),
            dim=1,
        )

        # Transform corners to attack canvas by A_attack: [M, 4, 3]
        q = torch.einsum("nij,npj->npi", a_attack_box, corners)
        qx = q[..., 0]
        qy = q[..., 1]

        # Check whether targets are completely contained within the attack canvas
        eps = 1e-3
        unclipped_mask = (
            (qx >= -eps).all(dim=1)
            & (qx <= float(width) + eps).all(dim=1)
            & (qy >= -eps).all(dim=1)
            & (qy <= float(height) + eps).all(dim=1)
        )

        mapped_xyxy = torch.zeros((num_boxes, 4), device=device, dtype=torch.float32)
        valid_mask = torch.zeros(num_boxes, device=device, dtype=torch.bool)

        # 1. Unclipped targets: single AABB from combined transform (M_pred)^(-1) @ A_attack
        if unclipped_mask.any():
            idx_unc = torch.where(unclipped_mask)[0]
            r_unc = torch.einsum("nij,npj->npi", m_comb_box[idx_unc], corners[idx_unc])
            rx1 = r_unc[..., 0].amin(dim=1).clamp(0.0, float(width))
            ry1 = r_unc[..., 1].amin(dim=1).clamp(0.0, float(height))
            rx2 = r_unc[..., 0].amax(dim=1).clamp(0.0, float(width))
            ry2 = r_unc[..., 1].amax(dim=1).clamp(0.0, float(height))
            val_unc = ((rx2 - rx1) >= min_box_size) & ((ry2 - ry1) >= min_box_size)
            mapped_xyxy[idx_unc, 0] = rx1
            mapped_xyxy[idx_unc, 1] = ry1
            mapped_xyxy[idx_unc, 2] = rx2
            mapped_xyxy[idx_unc, 3] = ry2
            valid_mask[idx_unc] = val_unc

        # 2. Clipped targets: polygon clipped to canvas, then mapped by (M_pred)^(-1) and clipped to rectified canvas
        if (~unclipped_mask).any():
            idx_clip = torch.where(~unclipped_mask)[0]
            w_f, h_f = float(width), float(height)
            for i in idx_clip:
                poly_canvas = [(qx[i, k].item(), qy[i, k].item()) for k in range(4)]
                clipped_canvas = clip_polygon_to_rect(poly_canvas, w_f, h_f)
                if not clipped_canvas:
                    continue

                # Map visible canvas polygon vertices to rectified coordinates
                m_r = m_rect_box[i].cpu()
                rect_poly = []
                for pt in clipped_canvas:
                    v = torch.tensor([pt[0], pt[1], 1.0], dtype=torch.float32)
                    rv = m_r @ v
                    rect_poly.append((rv[0].item(), rv[1].item()))

                clipped_rect = clip_polygon_to_rect(rect_poly, w_f, h_f)
                if not clipped_rect:
                    continue

                rx1 = max(0.0, min(pt[0] for pt in clipped_rect))
                ry1 = max(0.0, min(pt[1] for pt in clipped_rect))
                rx2 = min(w_f, max(pt[0] for pt in clipped_rect))
                ry2 = min(h_f, max(pt[1] for pt in clipped_rect))

                if (rx2 - rx1) >= min_box_size and (ry2 - ry1) >= min_box_size:
                    mapped_xyxy[i, 0] = rx1
                    mapped_xyxy[i, 1] = ry1
                    mapped_xyxy[i, 2] = rx2
                    mapped_xyxy[i, 3] = ry2
                    valid_mask[i] = True

        mapped_xyxy = mapped_xyxy.to(dtype=dtype)

    # Filter invalid / degenerate targets
    if not valid_mask.all():
        mapped_xyxy = mapped_xyxy[valid_mask]
        flat_bi = flat_bi[valid_mask]
        if cls is not None:
            cls = cls[valid_mask]

        # Filter other optional keys if aligned with targets
        for k in ("masks", "keypoints", "segments", "obb"):
            if k in batch and isinstance(batch[k], torch.Tensor) and batch[k].shape[0] == num_boxes:
                batch[k] = batch[k][valid_mask]

    if mapped_xyxy.shape[0] == 0:
        # Empty targets after filtering
        batch["batch_idx"] = torch.zeros(0, dtype=torch.long, device=device)
        batch["cls"] = torch.zeros((0, 1) if orig_cls_dim > 1 else (0,), dtype=torch.float32, device=device)
        batch["bboxes"] = torch.zeros((0, 4), dtype=dtype, device=device)
        return batch

    # Convert back to normalized xywh
    new_xc = ((mapped_xyxy[:, 0] + mapped_xyxy[:, 2]) / (2.0 * float(width))).clamp(0.0, 1.0)
    new_yc = ((mapped_xyxy[:, 1] + mapped_xyxy[:, 3]) / (2.0 * float(height))).clamp(0.0, 1.0)
    new_wn = ((mapped_xyxy[:, 2] - mapped_xyxy[:, 0]) / float(width)).clamp(0.0, 1.0)
    new_hn = ((mapped_xyxy[:, 3] - mapped_xyxy[:, 1]) / float(height)).clamp(0.0, 1.0)
    new_bboxes = torch.stack((new_xc, new_yc, new_wn, new_hn), dim=-1)

    # Sort targets by batch_idx to maintain strictly non-decreasing order required by Ultralytics loss
    sort_idx = torch.argsort(flat_bi)
    flat_bi = flat_bi[sort_idx]
    new_bboxes = new_bboxes[sort_idx]
    if cls is not None:
        cls = cls[sort_idx]
        if orig_cls_dim > 1 and cls.ndim == 1:
            cls = cls.unsqueeze(-1)
        elif orig_cls_dim == 1 and cls.ndim > 1:
            cls = cls.squeeze(-1)
        batch["cls"] = cls

    if orig_bi_dim > 1 and flat_bi.dim() == 1:
        batch["batch_idx"] = flat_bi.unsqueeze(-1)
    else:
        batch["batch_idx"] = flat_bi

    batch["bboxes"] = new_bboxes
    return batch


class PreprocessDetectorWrapper(nn.Module):
    """Integrated defense wrapper combining FGD+STN pipeline with a YOLO detector.

    Enables adversarial attack generation (PGD, BIM, MIM, Worst-of-K) to pass through
    the selected preprocessing pipeline with gradients flowing through to inputs,
    while keeping the defense pipeline permanently frozen and in eval mode.
    """

    def __init__(
        self,
        pipeline: FGDSTNPipeline,
        detector: nn.Module,
        mode: str = "none",
        freeze_pipeline: bool = False,
    ) -> None:
        """Initialize wrapper with defense pipeline and detector.

        Args:
            pipeline (FGDSTNPipeline): Defense pipeline.
            detector (nn.Module): Detection model (trainable or frozen).
            mode (str): Preprocessing mode ('none', 'fgd', 'stn', 'fgd_stn', 'stn_fgd').
            freeze_pipeline (bool): Whether to permanently freeze pipeline parameters (default: False).
        """
        super().__init__()
        self.pipeline = pipeline
        self.detector = detector
        self.mode = canonicalize_mode(mode)
        self._training = detector.training
        self._last_pred_matrix: Optional[torch.Tensor] = None
        self._score_idx: int = 0
        self.current_paths: list = []

        # Ensure pipeline is in eval mode for attack generation without freezing training parameters
        self.pipeline.eval()
        if freeze_pipeline:
            self.pipeline.requires_grad_(False)

        # Delegate common attributes for compatibility with attackers and validators
        for attr in ("names", "nc", "stride", "pt_path", "yaml", "args"):
            if hasattr(detector, attr):
                setattr(self, attr, getattr(detector, attr))

    @property
    def training(self) -> bool:
        detector = self._modules.get("detector")
        return detector.training if detector is not None else self._training

    @training.setter
    def training(self, mode: bool) -> None:
        self._training = mode

    def train(self, mode: bool = True):
        """Allow existing attackers to switch detector mode while pipeline stays in eval."""
        super().train(mode)
        self.detector.train(mode)
        self.pipeline.eval()
        return self

    def forward(self, images: torch.Tensor, *args, **kwargs) -> Any:
        """Preprocess images through pipeline and run detector forward."""
        processed_img, pred_matrix = self.pipeline.forward(images, mode=self.mode)
        self._last_pred_matrix = pred_matrix
        self._score_idx = 0
        return self.detector(processed_img, *args, **kwargs)

    def loss(self, batch: dict, preds: Any = None) -> Any:
        """Compute detector loss with ground truth transformed into the preprocessed coordinate system."""
        unwrapped = unwrap_model(self.detector)
        if preds is None:
            batch_copy = {k: v.clone() if torch.is_tensor(v) else copy(v) for k, v in batch.items()}
            processed_img, pred_matrix = self.pipeline.forward(batch_copy["img"], mode=self.mode)
            batch_copy["img"] = processed_img
            _, _, h, w = processed_img.shape
            if pred_matrix is not None:
                batch_copy = transform_batch_bboxes_for_stn(batch_copy, pred_matrix, height=h, width=w)
            return unwrapped.loss(batch_copy, preds)

        # preds is already computed from forward(candidates)
        if self._last_pred_matrix is not None:
            _, _, h, w = batch["img"].shape
            b_size = batch["img"].shape[0]
            if self._last_pred_matrix.shape[0] >= self._score_idx + b_size:
                pred_m = self._last_pred_matrix[self._score_idx : self._score_idx + b_size]
                self._score_idx += b_size
            else:
                pred_m = self._last_pred_matrix[:b_size]
                self._score_idx = 0

            batch_copy = {k: v.clone() if torch.is_tensor(v) else copy(v) for k, v in batch.items()}
            batch_copy = transform_batch_bboxes_for_stn(batch_copy, pred_m, height=h, width=w)
            return unwrapped.loss(batch_copy, preds)

        return unwrapped.loss(batch, preds)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "detector" in self.__dict__:
                return getattr(self.detector, name)
            raise


__all__ = [
    "FGDSTNPipeline",
    "VALID_MODES",
    "MODE_DESCRIPTIONS",
    "MODE_ALIASES",
    "build_fgd_stn_pipeline",
    "canonicalize_mode",
    "clip_polygon_to_rect",
    "transform_batch_bboxes_for_stn",
    "PreprocessDetectorWrapper",
]
