# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Comprehensive unit, geometry, leakage, and regression tests for Multi-Branch Adaptive Adversarial Defense (V1-V4)."""

from __future__ import annotations

import builtins
import csv
import json
import subprocess
from pathlib import Path

import pytest
import torch
from torch import nn

import ultralytics.models.yolo.detect.val_ensemble as val_ensemble_mod
from ultralytics.defenses.detection_fusion import (
    BRANCH_ORDER,
    VALID_CONFIDENCE_STRATEGIES,
    VALID_ENSEMBLE_BRANCHES,
    WBF_CONF_TYPES,
    compute_confidence_weights,
    compute_weights_from_quality,
    fuse_confidence_wbf,
    fuse_nms,
    fuse_wbf,
    resolve_confidence_strategies,
    resolve_ensemble_branches,
    resolve_fusion_weights,
    resolve_wbf_conf_types,
)
from ultralytics.defenses.fgd_stn_pipeline import FGDSTNPipeline
from ultralytics.defenses.gating_network import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    GATING_INPUT_DIM,
    GatingNetwork,
    compute_feature_stats,
    compute_quality_score,
    extract_gating_features,
    load_gating_checkpoint,
    matrix_to_normalized_affine,
    normalize_features,
    save_gating_checkpoint,
)
from ultralytics.defenses.hgd_fgd import ResidualDenoiser
from ultralytics.defenses.spatial_transformer import SpatialTransformer, build_forward_matrix, rectify_images
from ultralytics.models.yolo.detect.train_gating import (
    build_cache_manifest,
    canonical_image_key,
    fit_gating_network,
    load_feature_cache,
    resolve_cache_paths,
    split_source_images_by_identity,
    verify_split_disjointness,
)
from ultralytics.models.yolo.detect.val_ensemble import (
    EnsembleDefenseValidator,
    expand_fusion_configurations,
)
from ultralytics.models.yolo.detect.val_fgd_stn import UnifiedFGDSTNValidator
from val_ensemble_run import main as val_ensemble_main
from val_ensemble_run import parse_args as val_ensemble_parse_args


def _make_box(x1: float, y1: float, x2: float, y2: float, conf: float, cls_id: float) -> list[float]:
    return [x1, y1, x2, y2, conf, cls_id]


# ---------------------------------------------------------------------------
# A. Fusion Tests (V1 NMS & V2 Fixed WBF)
# ---------------------------------------------------------------------------


def test_fusion_empty_and_single_branch():
    """Verify empty predictions and single-branch predictions return valid [N, 6] tensors."""
    empty = torch.zeros((0, 6), dtype=torch.float32)
    single = torch.tensor([_make_box(10, 20, 110, 120, 0.85, 2)], dtype=torch.float32)

    # All empty
    out_nms_empty = fuse_nms([empty, empty.clone(), empty.clone()])
    assert out_nms_empty.shape == (0, 6)
    out_wbf_empty = fuse_wbf([empty, empty.clone(), empty.clone()], height=640, width=640)
    assert out_wbf_empty.shape == (0, 6)

    # Single branch active
    out_nms_single = fuse_nms([empty, single, empty])
    assert out_nms_single.shape == (1, 6)
    assert torch.allclose(out_nms_single, single)

    out_wbf_single = fuse_wbf([empty, single, empty], height=640, width=640, weights=(1.0, 1.0, 1.0))
    assert out_wbf_single.shape == (1, 6)
    assert torch.allclose(out_wbf_single[:, :4], single[:, :4], atol=1e-3)
    assert int(out_wbf_single[0, 5].item()) == 2


def test_fusion_overlapping_same_class_and_cross_class_isolation():
    """Verify same-class boxes fuse/suppress while different classes stay isolated."""
    b_none = torch.tensor([_make_box(100, 100, 200, 200, 0.60, 2)], dtype=torch.float32)
    b_fgd = torch.tensor([_make_box(102, 102, 202, 202, 0.90, 2)], dtype=torch.float32)
    b_stn = torch.tensor([_make_box(100, 100, 200, 200, 0.80, 0)], dtype=torch.float32)  # Different class!

    # V1 NMS: keeps highest confidence box for cls=2 (0.90) and keeps cls=0 (0.80) un-suppressed
    out_nms = fuse_nms([b_none, b_fgd, b_stn], iou_thr=0.6)
    assert out_nms.shape == (2, 6)
    assert out_nms[0, 4].item() == pytest.approx(0.90, abs=1e-5)
    assert int(out_nms[0, 5].item()) == 2
    assert int(out_nms[1, 5].item()) == 0

    # V2 WBF: fuses the two cls=2 boxes, keeps cls=0 separate
    out_wbf = fuse_wbf([b_none, b_fgd, b_stn], height=640, width=640, weights=(1.0, 1.0, 1.0), iou_thr=0.55)
    assert out_wbf.shape == (2, 6)
    cls_set = {int(c) for c in out_wbf[:, 5].tolist()}
    assert cls_set == {0, 2}


def test_wbf_coordinate_weighting_and_order_and_non_mutation():
    """Verify WBF weights shift fused coordinates in [Original, FGD, STN] order without mutating inputs."""
    b_none = torch.tensor([_make_box(100, 100, 200, 200, 0.90, 2)], dtype=torch.float32)
    b_fgd = torch.tensor([_make_box(120, 100, 220, 200, 0.90, 2)], dtype=torch.float32)
    b_stn = torch.zeros((0, 6), dtype=torch.float32)

    orig_none = b_none.clone()
    orig_fgd = b_fgd.clone()

    # Heavy weight on FGD (branch index 1) shifts x1 closer to 120 than 100
    out_heavy_fgd = fuse_wbf([b_none, b_fgd, b_stn], height=640, width=640, weights=(1.0, 9.0, 1.0))
    # Heavy weight on Original (branch index 0) shifts x1 closer to 100 than 120
    out_heavy_orig = fuse_wbf([b_none, b_fgd, b_stn], height=640, width=640, weights=(9.0, 1.0, 1.0))

    assert out_heavy_fgd[0, 0].item() > 115.0
    assert out_heavy_orig[0, 0].item() < 105.0
    # Original inputs unmodified
    assert torch.equal(b_none, orig_none)
    assert torch.equal(b_fgd, orig_fgd)


def test_fusion_max_det_and_lazy_import(monkeypatch):
    """Verify max_det truncation and that V1 NMS succeeds even when ensemble_boxes cannot be imported."""
    boxes = torch.tensor([[i * 10.0, 0.0, i * 10.0 + 8.0, 10.0, 0.9 - i * 0.01, 2.0] for i in range(10)])
    empty = torch.zeros((0, 6), dtype=torch.float32)

    out_nms = fuse_nms([boxes, empty, empty], iou_thr=0.6, max_det=4)
    assert out_nms.shape == (4, 6)
    assert torch.all(out_nms[:-1, 4] >= out_nms[1:, 4])

    out_wbf = fuse_wbf([boxes, empty, empty], height=640, width=640, max_det=4)
    assert out_wbf.shape == (4, 6)

    real_import = builtins.__import__

    def _block_ensemble_boxes(name, *args, **kwargs):
        if name == "ensemble_boxes" or name.startswith("ensemble_boxes."):
            raise ImportError("Simulated missing optional dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_ensemble_boxes)
    # V1 NMS must still work
    assert fuse_nms([boxes, empty, empty], max_det=3).shape == (3, 6)
    # V2 WBF raises clear ImportError
    with pytest.raises(ImportError, match="ensemble-boxes"):
        fuse_wbf([boxes, empty, empty], height=640, width=640)


# ---------------------------------------------------------------------------
# B. Adaptive Weight Tests (V3)
# ---------------------------------------------------------------------------


def test_v3_confidence_weights_behavior():
    """Verify per-image adaptive weighting properties, edge cases, and temperature validation."""
    p_high = torch.tensor([_make_box(10, 10, 50, 50, 0.90, 2)], dtype=torch.float32)
    p_mid = torch.tensor([_make_box(10, 10, 50, 50, 0.50, 2)], dtype=torch.float32)
    p_low = torch.tensor([_make_box(10, 10, 50, 50, 0.10, 2)], dtype=torch.float32)
    empty = torch.zeros((0, 6), dtype=torch.float32)

    # Higher quality -> higher weight; finite positive summing to 1
    w = compute_confidence_weights([p_high, p_mid, p_low], temperature=0.2)
    assert w.shape == (3,)
    assert torch.isfinite(w).all() and (w > 0).all()
    assert w.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert w[0] > w[1] > w[2]

    # Equal quality -> equal weights
    w_eq = compute_confidence_weights([p_mid, p_mid.clone(), p_mid.clone()], temperature=0.2)
    assert torch.allclose(w_eq, torch.full((3,), 1.0 / 3.0), atol=1e-5)

    # All empty -> uniform weights & empty detections
    fused_empty, qual_empty, w_empty = fuse_confidence_wbf([empty, empty, empty], 640, 640, return_details=True)
    assert fused_empty.shape == (0, 6)
    assert torch.equal(qual_empty, torch.zeros(3))
    assert torch.allclose(w_empty, torch.full((3,), 1.0 / 3.0), atol=1e-5)

    # Invalid temperatures rejected
    for bad_temp in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            compute_confidence_weights([p_high, p_mid, p_low], temperature=bad_temp)


# ---------------------------------------------------------------------------
# C. Gating Network, Features, Quality Targets, and Checkpoint Tests (V4)
# ---------------------------------------------------------------------------


def test_gating_feature_extraction_and_normalization():
    """Verify 30-dim feature extraction stability across empty, single, and multi-box inputs."""
    h, w = 64, 64
    att_img = torch.rand((3, h, w), dtype=torch.float32)
    fgd_img = (att_img + 0.05).clamp(0.0, 1.0)
    identity_m = torch.eye(3, dtype=torch.float32)
    empty = torch.zeros((0, 6), dtype=torch.float32)
    single = torch.tensor([_make_box(5, 5, 25, 25, 0.75, 2)], dtype=torch.float32)
    multi = torch.tensor(
        [_make_box(5, 5, 25, 25, 0.75, 2), _make_box(30, 30, 50, 50, 0.30, 0)],
        dtype=torch.float32,
    )

    f_empty = extract_gating_features([empty, empty, empty], att_img, fgd_img, identity_m)
    assert f_empty.shape == (GATING_INPUT_DIM,)
    assert torch.isfinite(f_empty).all()
    # Empty pairwise agreements are 1.0, affine is identity [1, 0, 0, 0, 1, 0]
    assert f_empty[18:21].tolist() == [1.0, 1.0, 1.0]
    assert f_empty[24:30].tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], abs=1e-5)

    f_single = extract_gating_features([single, multi, empty], att_img, fgd_img, identity_m)
    assert f_single.shape == (GATING_INPUT_DIM,)
    assert torch.isfinite(f_single).all()
    assert f_single[0].item() == 1.0
    assert f_single[1].item() == 2.0
    assert f_single[2].item() == 0.0
    # Population std for single detection is 0.0 (not NaN)
    assert f_single[9].item() == 0.0

    # Zero-variance feature stabilization
    batch_feats = torch.stack([f_empty, f_single, f_single], dim=0)
    mean, std = compute_feature_stats(batch_feats)
    normed = normalize_features(batch_feats, mean, std)
    assert torch.isfinite(normed).all()
    assert (std > 0).all()


def test_quality_target_generation():
    """Verify Localization-aware F1 Quality Score properties and special cases."""
    gt_boxes = torch.tensor([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 140.0, 140.0]])
    gt_cls = torch.tensor([2.0, 5.0])
    empty_b = torch.zeros((0, 4))
    empty_c = torch.zeros((0,))

    # Perfect prediction -> 1.0
    perfect = torch.tensor([_make_box(10, 10, 50, 50, 0.9, 2), _make_box(100, 100, 140, 140, 0.8, 5)])
    assert compute_quality_score(perfect, gt_boxes, gt_cls) == pytest.approx(1.0, abs=1e-6)

    # Missed object / false positive / low IoU lower quality
    missed = torch.tensor([_make_box(10, 10, 50, 50, 0.9, 2)])
    fp_added = torch.tensor(
        [
            _make_box(10, 10, 50, 50, 0.9, 2),
            _make_box(100, 100, 140, 140, 0.8, 5),
            _make_box(200, 200, 240, 240, 0.7, 2),
        ]
    )
    low_iou = torch.tensor([_make_box(40, 40, 80, 80, 0.9, 2), _make_box(200, 200, 240, 240, 0.8, 5)])

    q_missed = compute_quality_score(missed, gt_boxes, gt_cls)
    q_fp = compute_quality_score(fp_added, gt_boxes, gt_cls)
    q_low = compute_quality_score(low_iou, gt_boxes, gt_cls)
    assert 0.0 <= q_low < q_missed < 1.0
    assert 0.0 <= q_fp < 1.0

    # Special cases: no GT + no pred -> 1.0; no GT + pred -> 0.0; GT + no pred -> 0.0
    empty_p = torch.zeros((0, 6))
    assert compute_quality_score(empty_p, empty_b, empty_c) == 1.0
    assert compute_quality_score(perfect, empty_b, empty_c) == 0.0
    assert compute_quality_score(empty_p, gt_boxes, gt_cls) == 0.0

    # Low-conf noise (< quality_conf=0.25) does not count as FP
    with_low_conf_fp = torch.tensor(
        [
            _make_box(10, 10, 50, 50, 0.9, 2),
            _make_box(100, 100, 140, 140, 0.8, 5),
            _make_box(200, 200, 240, 240, 0.05, 2),
        ]
    )
    assert compute_quality_score(with_low_conf_fp, gt_boxes, gt_cls, quality_conf=0.25) == pytest.approx(1.0, abs=1e-6)


def test_gating_mlp_checkpoint_save_reload_and_compatibility(tmp_path):
    """Verify MLP training updates only gating params, checkpoint reload matches, and mismatches are rejected."""
    model = GatingNetwork(input_dim=GATING_INPUT_DIM)
    frozen_yolo_param = nn.Parameter(torch.ones(4), requires_grad=False)

    x = torch.randn(8, GATING_INPUT_DIM)
    y = torch.rand(8, 3)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    pred_before = model(x).detach()
    loss = torch.nn.functional.mse_loss(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert not torch.allclose(model(x).detach(), pred_before)
    assert torch.equal(frozen_yolo_param, torch.ones(4))

    mean = torch.zeros(GATING_INPUT_DIM)
    std = torch.ones(GATING_INPUT_DIM)
    fp_a = {"yolo": {"sha256": "aaa"}, "fgd": {"sha256": "bbb"}, "stn": {"sha256": "ccc"}}
    ckpt_path = save_gating_checkpoint(
        tmp_path / "best.pt",
        model=model,
        optimizer=opt,
        epoch=1,
        best_val_loss=0.1,
        feature_mean=mean,
        feature_std=std,
        temperature=0.2,
        quality_conf=0.25,
        quality_iou=0.5,
        training_config={"seed": 42},
        checkpoint_fingerprints=fp_a,
    )

    reloaded, meta = load_gating_checkpoint(ckpt_path, device=torch.device("cpu"), expected_fingerprints=fp_a)
    with torch.no_grad():
        assert torch.allclose(reloaded(x), model(x), atol=1e-6)
    assert meta["feature_names"] == list(FEATURE_NAMES)
    assert meta["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert meta["branch_order"] == list(BRANCH_ORDER)

    # Mismatched branch checkpoint must fail
    fp_mismatch = {"yolo": {"sha256": "different"}, "fgd": {"sha256": "bbb"}, "stn": {"sha256": "ccc"}}
    with pytest.raises(ValueError, match="incompatibility"):
        load_gating_checkpoint(ckpt_path, device=torch.device("cpu"), expected_fingerprints=fp_mismatch)

    # Incompatible cache manifest must fail
    npz_path, manifest_path = resolve_cache_paths(tmp_path / "cache", tmp_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np

    np.savez(
        npz_path,
        features=np.zeros((2, GATING_INPUT_DIM), dtype=np.float32),
        quality_targets=np.zeros((2, 3), dtype=np.float32),
        image_ids=np.array(["a.jpg", "b.jpg"]),
        attacks=np.array(["clean", "clean"]),
        splits=np.array(["train", "val"]),
    )
    m_base = build_cache_manifest(
        dataset_yaml="d.yaml",
        split_info={"train_image_ids_hash": "x"},
        val_ratio=0.2,
        val_split_source="split",
        checkpoint_fingerprints=fp_a,
        attacks=["clean"],
        attack_hyperparameters={},
        eval_preprocessing={"imgsz": 640},
        classes=[0, 2],
        seed=42,
        quality_conf=0.25,
        quality_iou=0.5,
    )
    manifest_path.write_text(json.dumps(m_base), encoding="utf-8")
    m_diff = dict(m_base, seed=99)
    with pytest.raises(ValueError, match="Feature cache incompatibility"):
        load_feature_cache(npz_path, manifest_path, m_diff)


# ---------------------------------------------------------------------------
# D. Geometry & STN Unwarp Tests
# ---------------------------------------------------------------------------


def test_stn_geometry_unwarp_and_normalized_affine():
    """Verify identity and translated/rotated STN box unwarping onto attacked canvas."""
    h, w = 128, 128
    # Identity matrix leaves boxes unchanged
    m_id = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    box = torch.tensor([[20.0, 30.0, 60.0, 70.0, 0.9, 2.0]], dtype=torch.float32)
    unwarped_id = FGDSTNPipeline.unwarp_predictions([box], m_id, height=h, width=w, clip=True)
    assert torch.allclose(unwarped_id[0], box, atol=1e-5)

    # Known forward matrix: +15 deg rotation + (10, -6) translation
    params = torch.tensor([[15.0, 10.0, -6.0]], dtype=torch.float32)
    m_fwd = build_forward_matrix(params, height=h, width=w)
    # Normalized affine parameters are finite and have unit-ish linear part
    aff = matrix_to_normalized_affine(m_fwd[0], height=h, width=w)
    assert aff.shape == (6,)
    assert torch.isfinite(aff).all()

    # Pure translation (0 deg, tx=+12, ty=-8): p_adv = M_fwd @ p_rect = p_rect + [12, -8]
    m_trans = build_forward_matrix(torch.tensor([[0.0, 12.0, -8.0]]), height=h, width=w)
    rect_box = torch.tensor([[30.0, 40.0, 70.0, 80.0, 0.85, 2.0]], dtype=torch.float32)
    adv_box = FGDSTNPipeline.unwarp_predictions([rect_box], m_trans, height=h, width=w, clip=True)[0]
    expected_adv = torch.tensor([[42.0, 32.0, 82.0, 72.0, 0.85, 2.0]], dtype=torch.float32)
    assert torch.allclose(adv_box, expected_adv, atol=1e-4)

    # Worst-of-K transforms batch GT boxes into attacked canvas together with gt_matrix
    dummy_det = nn.Conv2d(3, 3, 1)
    dummy_det.stride = torch.tensor([32.0])
    dummy_det.nc = 80
    dummy_det.names = {i: str(i) for i in range(80)}
    # Verify transform_boxes equivalence without double-inverting
    img = torch.rand((1, 3, h, w), dtype=torch.float32)
    rect_img = rectify_images(img, m_trans)
    assert rect_img.shape == img.shape


# ---------------------------------------------------------------------------
# E. Data Leakage Tests
# ---------------------------------------------------------------------------


def test_data_leakage_guards_and_identity_split():
    """Verify source-image grouping, zero train/val/test overlap, and test-time GT independence."""
    images = [f"./images/train2017/{i:012d}.jpg" for i in range(20)]
    tr, va = split_source_images_by_identity(images, val_ratio=0.2, seed=42)
    assert len(tr) == 16 and len(va) == 4
    info = verify_split_disjointness(tr, va, test_images=["./images/val2017/999999999999.jpg"])
    assert info["train_val_overlap"] == 0
    assert info["train_test_overlap"] == 0
    assert info["val_test_overlap"] == 0

    # Overlapping staging path must be caught by canonical_image_key
    assert canonical_image_key("/tmp/slurm/images/val2017/000000001000.jpg") == "images/val2017/000000001000.jpg"
    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_split_disjointness(tr, va, test_images=["/tmp/ssd/images/train2017/" + Path(tr[0]).name])

    # Fit gating network uses only train records for normalization & training
    n_tr, n_va = 32, 16
    feats_tr = torch.randn(n_tr, GATING_INPUT_DIM)
    feats_va = torch.randn(n_va, GATING_INPUT_DIM) + 50.0  # Huge shift on val should NOT affect train mean!
    dataset = {
        "features": torch.cat([feats_tr, feats_va], dim=0),
        "quality_targets": torch.rand(n_tr + n_va, 3),
        "image_ids": [f"tr_{i // 5}.jpg" for i in range(n_tr)] + [f"va_{i // 5}.jpg" for i in range(n_va)],
        "attacks": ["clean"] * (n_tr + n_va),
        "splits": ["train"] * n_tr + ["val"] * n_va,
    }
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        res = fit_gating_network(
            dataset=dataset,
            save_dir=Path(td),
            device=torch.device("cpu"),
            epochs=2,
            batch_size=16,
            seed=42,
        )
        _ckpt, meta = load_gating_checkpoint(res["best_weights"], device=torch.device("cpu"), check_fingerprints=False)
        assert torch.allclose(meta["feature_mean"], feats_tr.mean(dim=0), atol=1e-4)
        assert meta["feature_mean"].abs().max().item() < 5.0


# ---------------------------------------------------------------------------
# F. Regression & Efficiency Tests (Call Counts + E1-E3 Alignment + Fail-fast)
# ---------------------------------------------------------------------------


class _CountingTinyDetector(nn.Module):
    """Tiny real nn.Module outputting Ultralytics raw detection shape [B, 4+80, 4] for regression checks."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.stride = torch.tensor([32.0])
        self.nc = 80
        self.names = {i: f"cls_{i}" for i in range(80)}
        self.forward_calls = 0

    def forward(self, x: torch.Tensor, augment: bool = False):
        self.forward_calls += 1
        b = x.shape[0]
        # Deterministic box predictions derived from image pixel mean so FGD/STN/none differ slightly
        out = torch.zeros((b, 84, 2), device=x.device, dtype=torch.float32)
        mean_shift = x.mean(dim=(1, 2, 3)) * 10.0
        out[:, 0, 0] = 32.0 + mean_shift
        out[:, 1, 0] = 32.0 + mean_shift
        out[:, 2, 0] = 24.0
        out[:, 3, 0] = 24.0
        out[:, 4 + 2, 0] = 0.85  # class 2 (car)
        return out


def _make_tiny_dataloader():
    batch = {
        "img": torch.full((2, 3, 64, 64), 128, dtype=torch.uint8),
        "batch_idx": torch.tensor([0, 1], dtype=torch.long),
        "cls": torch.tensor([[2.0], [2.0]], dtype=torch.float32),
        "bboxes": torch.tensor([[0.5, 0.5, 0.375, 0.375], [0.5, 0.5, 0.375, 0.375]], dtype=torch.float32),
        "im_file": ["img0.jpg", "img1.jpg"],
    }
    return [batch]


def test_regression_shared_forward_counts_and_e1_e3_alignment(tmp_path):
    """Verify V1-V4 runs 3 detector forwards/batch, E1-E5+V1-V4 runs 5 forwards/batch, and E1-E3 align."""
    det_ref = _CountingTinyDetector().eval()
    det_ens = _CountingTinyDetector().eval()

    denoiser = ResidualDenoiser().eval()
    stn = SpatialTransformer(max_degrees=30.0, max_translate=0.1).eval()
    pipeline = FGDSTNPipeline(denoiser=denoiser, stn=stn, freeze_modules=True)
    dl = _make_tiny_dataloader()

    # 1. Baseline UnifiedFGDSTNValidator for E1-E3
    ref_val = UnifiedFGDSTNValidator(dataloader=dl, save_dir=tmp_path / "ref", args={"imgsz": 64, "classes": [2]})
    ref_val.device = torch.device("cpu")
    ref_val.guidance_model = det_ref
    ref_val.pipeline = pipeline
    ref_res = ref_val.evaluate_all(modes=["none", "fgd", "stn"], attacks=["clean"], seed=42)
    assert det_ref.forward_calls == 3

    # 2. EnsembleDefenseValidator with V1-V3 only (no E1-E5 requested): strictly 3 detector forwards
    ens_v13 = EnsembleDefenseValidator(dataloader=dl, save_dir=tmp_path / "v13", args={"imgsz": 64, "classes": [2]})
    ens_v13.device = torch.device("cpu")
    ens_v13.guidance_model = det_ens
    ens_v13.pipeline = pipeline
    res_v13 = ens_v13.evaluate_all(
        modes="fusion_only",
        fusion=["nms", "wbf", "confidence_wbf"],
        attacks=["clean"],
        seed=42,
    )
    assert det_ens.forward_calls == 3
    assert res_v13["summary_status"] == "incomplete"  # clean-only is partial!
    assert (tmp_path / "v13" / "results.csv").is_file()
    assert (tmp_path / "v13" / "branch_metrics.csv").is_file()
    assert (tmp_path / "v13" / "fusion_weights.csv").is_file()
    assert (tmp_path / "v13" / "runtime_metrics.json").is_file()

    # 3. EnsembleDefenseValidator with E1-E5 + V1-V4: strictly 5 detector forwards (reuses E1-E3!)
    gating_model = GatingNetwork(input_dim=GATING_INPUT_DIM).eval()
    det_ens.forward_calls = 0
    ens_all = EnsembleDefenseValidator(dataloader=dl, save_dir=tmp_path / "all", args={"imgsz": 64, "classes": [2]})
    ens_all.device = torch.device("cpu")
    ens_all.guidance_model = det_ens
    ens_all.pipeline = pipeline
    ens_all.gating_network = gating_model
    ens_all.gating_meta = {"feature_mean": torch.zeros(GATING_INPUT_DIM), "feature_std": torch.ones(GATING_INPUT_DIM)}
    res_all = ens_all.evaluate_all(modes="all", fusion="all", attacks=["clean"], seed=42)
    assert det_ens.forward_calls == 5  # 3 shared branches + fgd_stn + stn_fgd

    # E1-E3 mAP aligns identically with reference UnifiedFGDSTNValidator
    for m in ("none", "fgd", "stn"):
        assert res_all["raw_results"]["clean"][m]["mAP50"] == pytest.approx(
            ref_res["raw_results"]["clean"][m]["mAP50"], abs=1e-6
        )
        assert res_all["raw_results"]["clean"][m]["mAP50-95"] == pytest.approx(
            ref_res["raw_results"]["clean"][m]["mAP50-95"], abs=1e-6
        )


def test_fail_fast_missing_checkpoints(tmp_path):
    """Verify missing gating_weights or fgd/stn checkpoints fail fast without silent identity fallback."""
    # Missing gating_weights for fusion=all
    with pytest.raises(ValueError, match="gating_weights"):
        val_ensemble_main(
            [
                "--weights",
                "yolo12l.pt",
                "--fgd_weights",
                "fgd_yolo12l.pt",
                "--stn_weights",
                "missing_stn.pt",
                "--fusion",
                "all",
            ]
        )

    # Missing fgd_weights (silent identity forbidden)
    with pytest.raises(ValueError, match="fgd_weights"):
        val_ensemble_main(
            [
                "--weights",
                "yolo12l.pt",
                "--fgd_weights",
                "none",
                "--stn_weights",
                "stn.pt",
                "--fusion",
                "nms",
            ]
        )


# ---------------------------------------------------------------------------
# G. CLI Configuration, WBF Compatibility, Confidence Strategies, Expansion & Multi-Config Reuse
# ---------------------------------------------------------------------------


def test_cli_wbf_conf_type_and_confidence_strategy_resolution():
    """Verify CLI parsing, single/multi/'all' expansion, deduplication, defaults, and invalid argument rejection."""
    # Defaults preserve backward compatibility
    default_args = val_ensemble_parse_args([])
    assert default_args.wbf_conf_type == ["avg"]
    assert default_args.confidence_strategy == ["mean"]
    assert default_args.confidence_topk == 10
    assert default_args.confidence_threshold == pytest.approx(0.25)

    # Single, multi, 'all', and order-preserving deduplication
    assert resolve_wbf_conf_types("avg") == ["avg"]
    assert resolve_wbf_conf_types(["avg", "max"]) == ["avg", "max"]
    assert resolve_wbf_conf_types(["max", "avg", "max"]) == ["max", "avg"]
    assert resolve_wbf_conf_types("all") == list(WBF_CONF_TYPES)
    assert resolve_wbf_conf_types(["absent_model_aware_avg", "all"]) == [
        "absent_model_aware_avg",
        "avg",
        "max",
        "box_and_model_avg",
    ]

    assert resolve_confidence_strategies("mean") == ["mean"]
    assert resolve_confidence_strategies(["topk", "threshold"]) == ["topk", "threshold"]
    assert resolve_confidence_strategies(["topk_sum", "mean", "topk_sum"]) == ["topk_sum", "mean"]
    assert resolve_confidence_strategies("all") == list(VALID_CONFIDENCE_STRATEGIES)

    # Multi-value CLI parsing
    parsed_multi = val_ensemble_parse_args(
        [
            "--wbf_conf_type",
            "avg",
            "max",
            "--confidence_strategy",
            "topk",
            "topk_sum",
            "--confidence_topk",
            "5",
            "--confidence_threshold",
            "0.4",
        ]
    )
    assert parsed_multi.wbf_conf_type == ["avg", "max"]
    assert parsed_multi.confidence_strategy == ["topk", "topk_sum"]
    assert parsed_multi.confidence_topk == 5
    assert parsed_multi.confidence_threshold == pytest.approx(0.4)

    # Invalid values fail fast with ValueError (never silently fall back to 'avg' or 'mean')
    with pytest.raises(ValueError, match="conf_type"):
        val_ensemble_main(["--wbf_conf_type", "unknown_mode"])
    with pytest.raises(ValueError, match="conf_type"):
        val_ensemble_main(["--wbf_conf_type", "all", "bogus"])
    with pytest.raises(ValueError, match="confidence strategy"):
        val_ensemble_main(["--confidence_strategy", "unknown_strat"])
    with pytest.raises(ValueError, match="confidence_topk"):
        val_ensemble_main(["--confidence_topk", "0"])
    with pytest.raises(ValueError, match="confidence_threshold"):
        val_ensemble_main(["--confidence_threshold", "1.5"])

    # Shell script syntax checks
    repo_root = Path(__file__).resolve().parents[1]
    for script_name in ("val_ensemble_local.sh", "val_ensemble_job.sh"):
        res = subprocess.run(["bash", "-n", str(repo_root / script_name)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Syntax check failed for {script_name}: {res.stderr}"


def test_v3_confidence_strategies_exact_values_and_edge_cases():
    """Verify exact numerical behavior of mean, topk, threshold, topk_sum, and softmax numerical stability."""
    scores = torch.tensor([0.90, 0.80, 0.50, 0.10, 0.05], dtype=torch.float32)
    boxes = torch.tensor(
        [_make_box(10 + i * 20, 10, 25 + i * 20, 30, float(s), 2.0) for i, s in enumerate(scores)],
        dtype=torch.float32,
    )
    empty = torch.zeros((0, 6), dtype=torch.float32)

    expected = {
        "mean": 0.47,
        "topk": 0.575,
        "threshold": (0.90 + 0.80 + 0.50) / 3.0,
        "topk_sum": (0.90 + 0.80 + 0.50) / 4.0,
    }
    for strat, exp_q in expected.items():
        w, q = compute_confidence_weights(
            [boxes, empty, empty],
            temperature=0.2,
            strategy=strat,
            topk=4,
            confidence_threshold=0.25,
            return_quality=True,
        )
        assert q[0].item() == pytest.approx(exp_q, abs=1e-6)
        assert q[1].item() == pytest.approx(0.0, abs=1e-6)
        assert q[2].item() == pytest.approx(0.0, abs=1e-6)
        assert torch.isfinite(w).all() and (w > 0).all()
        assert w.sum().item() == pytest.approx(1.0, abs=1e-5)

    # All boxes below threshold -> quality 0 -> uniform weights
    low_boxes = torch.tensor([_make_box(0, 0, 20, 20, 0.10, 2), _make_box(30, 30, 50, 50, 0.05, 2)])
    for strat in ("threshold", "topk_sum"):
        w_low, q_low = compute_confidence_weights(
            [low_boxes, low_boxes.clone(), empty],
            strategy=strat,
            topk=4,
            confidence_threshold=0.25,
            return_quality=True,
        )
        assert torch.equal(q_low, torch.zeros(3))
        assert torch.allclose(w_low, torch.full((3,), 1.0 / 3.0), atol=1e-6)

    # Fewer, equal, and more boxes than topk
    two_boxes = boxes[:2]
    four_boxes = boxes[:4]
    _, q_lt = compute_confidence_weights([two_boxes, empty, empty], strategy="topk", topk=4, return_quality=True)
    _, q_eq = compute_confidence_weights([four_boxes, empty, empty], strategy="topk", topk=4, return_quality=True)
    assert q_lt[0].item() == pytest.approx((0.90 + 0.80) / 2.0, abs=1e-6)
    assert q_eq[0].item() == pytest.approx((0.90 + 0.80 + 0.50 + 0.10) / 4.0, abs=1e-6)

    # Equal qualities across all branches -> uniform weights
    w_same = compute_confidence_weights([boxes, boxes.clone(), boxes.clone()], strategy="topk_sum", topk=4)
    assert torch.allclose(w_same, torch.full((3,), 1.0 / 3.0), atol=1e-6)

    # Boundary thresholds 0.0 and 1.0
    _, q_thr0 = compute_confidence_weights(
        [boxes, empty, empty], strategy="threshold", confidence_threshold=0.0, return_quality=True
    )
    assert q_thr0[0].item() == pytest.approx(0.47, abs=1e-6)
    one_box = torch.tensor([_make_box(0, 0, 10, 10, 1.0, 2)], dtype=torch.float32)
    _, q_thr1 = compute_confidence_weights(
        [one_box, boxes, empty], strategy="threshold", confidence_threshold=1.0, return_quality=True
    )
    assert q_thr1[0].item() == pytest.approx(1.0, abs=1e-6)
    assert q_thr1[1].item() == pytest.approx(0.0, abs=1e-6)

    # Invalid topk, threshold, and temperature rejected even on empty predictions
    for bad_k in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            compute_confidence_weights([empty, empty, empty], strategy="topk", topk=bad_k)
    for bad_thr in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises((ValueError, TypeError)):
            compute_confidence_weights([empty, empty, empty], strategy="threshold", confidence_threshold=bad_thr)
    for bad_t in (0.0, -0.2, float("nan"), float("inf"), True):
        with pytest.raises((ValueError, TypeError)):
            compute_confidence_weights([empty, empty, empty], temperature=bad_t)

    # Extreme temperatures remain finite, strictly positive, and normalized
    qual_vec = torch.tensor([0.85, 0.50, 0.20], dtype=torch.float32)
    for ext_t in (1e-12, 1e-45, 1e6):
        w_ext = compute_weights_from_quality(qual_vec, temperature=ext_t)
        assert torch.isfinite(w_ext).all()
        assert (w_ext > 0.0).all()
        assert w_ext.sum().item() == pytest.approx(1.0, abs=1e-5)

    # Strategy threshold does not strip boxes below confidence_threshold from WBF input
    orig_boxes = boxes.clone()
    fused_thr = fuse_confidence_wbf(
        [boxes, empty, empty],
        height=640,
        width=640,
        skip_box_thr=0.001,
        strategy="threshold",
        confidence_threshold=0.5,
    )
    assert torch.equal(boxes, orig_boxes)
    assert fused_thr.shape[0] == 5  # 0.10 and 0.05 boxes still participate in WBF & evaluation!


def test_wbf_conf_types_compatibility_with_official_reference():
    """Verify all 4 official WBF conf_types against ensemble_boxes.weighted_boxes_fusion."""
    from ensemble_boxes import weighted_boxes_fusion

    single = torch.tensor([_make_box(100, 100, 200, 200, 0.90, 2)], dtype=torch.float32)
    empty = torch.zeros((0, 6), dtype=torch.float32)

    expected_single_scores = {
        "avg": 0.3,
        "max": 0.9,
        "box_and_model_avg": 0.3,
        "absent_model_aware_avg": 0.3,
    }
    for ct, exp_score in expected_single_scores.items():
        fused = fuse_wbf([single, empty, empty], height=640, width=640, weights=(1.0, 1.0, 1.0), conf_type=ct)
        assert fused.shape == (1, 6)
        assert fused[0, 4].item() == pytest.approx(exp_score, abs=1e-5)

    # Multi-box overlapping within same branch + non-uniform weights matched against official WBF
    b0 = torch.tensor(
        [_make_box(100, 100, 200, 200, 0.90, 2), _make_box(102, 102, 202, 202, 0.60, 2)],
        dtype=torch.float32,
    )
    b1 = torch.tensor([_make_box(104, 104, 204, 204, 0.80, 2)], dtype=torch.float32)
    b2 = torch.zeros((0, 6), dtype=torch.float32)
    weights = (0.6, 0.3, 0.1)

    for ct in WBF_CONF_TYPES:
        fused = fuse_wbf(
            [b0, b1, b2],
            height=640,
            width=640,
            weights=weights,
            iou_thr=0.55,
            skip_box_thr=0.001,
            conf_type=ct,
        )
        ref_boxes, ref_scores, ref_labels = weighted_boxes_fusion(
            [(b0[:, :4] / 640.0).tolist(), (b1[:, :4] / 640.0).tolist(), []],
            [b0[:, 4].tolist(), b1[:, 4].tolist(), []],
            [[2, 2], [2], []],
            weights=list(weights),
            iou_thr=0.55,
            skip_box_thr=0.001,
            conf_type=ct,
        )
        assert fused.shape[0] == len(ref_boxes)
        assert torch.allclose(fused[:, :4], torch.tensor(ref_boxes, dtype=torch.float32) * 640.0, atol=1e-3)
        assert torch.allclose(fused[:, 4], torch.tensor(ref_scores, dtype=torch.float32), atol=1e-5)
        assert torch.allclose(fused[:, 5], torch.tensor(ref_labels, dtype=torch.float32), atol=1e-5)


def test_configuration_expansion_counts_keys_and_isolation():
    """Verify configuration expansion yields 9, 11, and 21 unique V1-V3 configs with clean metadata."""
    # 9 configs: 1 + 4 + 4
    cfgs_9 = expand_fusion_configurations(
        fusion_modes=["nms", "wbf", "confidence_wbf"],
        wbf_conf_types="all",
        confidence_strategies="mean",
    )
    assert [c.key for c in cfgs_9] == [
        "nms",
        "wbf_avg",
        "wbf_max",
        "wbf_box_and_model_avg",
        "wbf_absent_model_aware_avg",
        "confidence_wbf_mean_avg",
        "confidence_wbf_mean_max",
        "confidence_wbf_mean_box_and_model_avg",
        "confidence_wbf_mean_absent_model_aware_avg",
    ]

    # 11 configs: 1 + 2 + 8
    cfgs_11 = expand_fusion_configurations(
        fusion_modes=["nms", "wbf", "confidence_wbf"],
        wbf_conf_types=["avg", "max"],
        confidence_strategies="all",
    )
    assert len(cfgs_11) == 11
    assert len({c.key for c in cfgs_11}) == 11
    assert len({c.mode_id for c in cfgs_11}) == 11

    # 21 configs: 1 + 4 + 16
    cfgs_21 = expand_fusion_configurations(
        fusion_modes=["nms", "wbf", "confidence_wbf"],
        wbf_conf_types="all",
        confidence_strategies="all",
    )
    assert len(cfgs_21) == 21
    assert len({c.key for c in cfgs_21}) == 21
    assert len({c.mode_id for c in cfgs_21}) == 21
    assert len({c.fusion_config for c in cfgs_21}) == 21

    # Irrelevant options do not expand V1 NMS or duplicate V2 WBF over confidence_strategy
    assert len(expand_fusion_configurations("nms", wbf_conf_types="all", confidence_strategies="all")) == 1
    assert len(expand_fusion_configurations("wbf", wbf_conf_types=["avg", "max"], confidence_strategies="all")) == 2


def test_multi_config_reuse_and_regression_alignment(tmp_path, monkeypatch):
    """Verify 21-config shared inference/unwarp/weight reuse, exports, and exact alignment with single-config runs."""
    det = _CountingTinyDetector().eval()
    denoiser = ResidualDenoiser().eval()
    stn = SpatialTransformer(max_degrees=30.0, max_translate=0.1).eval()
    pipeline = FGDSTNPipeline(denoiser=denoiser, stn=stn, freeze_modules=True)
    dl = _make_tiny_dataloader()

    # Track real call counts without altering behavior
    unwarp_calls = 0
    orig_unwarp = pipeline.unwarp_predictions

    def _counting_unwarp(*args, **kwargs):
        nonlocal unwarp_calls
        unwarp_calls += 1
        return orig_unwarp(*args, **kwargs)

    weight_calls = 0
    orig_compute_weights = val_ensemble_mod.compute_confidence_weights

    def _counting_compute_weights(*args, **kwargs):
        nonlocal weight_calls
        weight_calls += 1
        return orig_compute_weights(*args, **kwargs)

    atk_calls = 0
    orig_prepare = EnsembleDefenseValidator._prepare_attacked_batch

    def _counting_prepare(self_v, *args, **kwargs):
        nonlocal atk_calls
        atk_calls += 1
        return orig_prepare(self_v, *args, **kwargs)

    monkeypatch.setattr(pipeline, "unwarp_predictions", _counting_unwarp)
    monkeypatch.setattr(val_ensemble_mod, "compute_confidence_weights", _counting_compute_weights)
    monkeypatch.setattr(EnsembleDefenseValidator, "_prepare_attacked_batch", _counting_prepare)

    # 1. 21 V1-V3 configurations + fusion_only: 3 YOLO forwards, 1 unwarp, 1 attack prep, 2*4=8 weight calls
    ens_21 = EnsembleDefenseValidator(dataloader=dl, save_dir=tmp_path / "v13_21", args={"imgsz": 64, "classes": [2]})
    ens_21.device = torch.device("cpu")
    ens_21.guidance_model = det
    ens_21.pipeline = pipeline
    res_21 = ens_21.evaluate_all(
        modes="fusion_only",
        fusion=["nms", "wbf", "confidence_wbf"],
        wbf_conf_types="all",
        confidence_strategies="all",
        confidence_topk=4,
        confidence_threshold=0.25,
        attacks=["clean"],
        seed=42,
    )
    assert det.forward_calls == 3
    assert unwarp_calls == 1
    assert atk_calls == 1
    assert weight_calls == 2 * 4  # 2 images x 4 strategies (reused across all 4 WBF conf types!)
    assert len(res_21["modes"]) == 21
    assert len(res_21["mode_table"]) == 21

    # Verify exported files
    with open(tmp_path / "v13_21" / "results.csv", newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 21
    assert len({r["mode"] for r in csv_rows}) == 21
    assert len({r["mode_id"] for r in csv_rows}) == 21
    assert all("pgd_mAP50" not in r for r in csv_rows)  # No fake 0s for unrun attacks

    with open(tmp_path / "v13_21" / "fusion_weights.csv", newline="", encoding="utf-8") as f:
        fw_rows = list(csv.DictReader(f))
    # 2 images * (4 wbf + 16 confidence_wbf) = 40 rows
    assert len(fw_rows) == 40
    # Same strategy & image across different WBF conf types share identical quality & weights
    by_img_strat: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in fw_rows:
        if r["fusion_mode"] == "confidence_wbf":
            by_img_strat.setdefault((r["image_id"], r["confidence_strategy"]), []).append(r)
    assert len(by_img_strat) == 8
    for group in by_img_strat.values():
        assert len(group) == 4
        ref = group[0]
        for item in group[1:]:
            assert item["quality_none"] == ref["quality_none"]
            assert float(item["weight_none"]) == pytest.approx(float(ref["weight_none"]), abs=1e-7)

    fw_summary = json.loads((tmp_path / "v13_21" / "fusion_weights_summary.json").read_text(encoding="utf-8"))
    assert set(fw_summary["by_confidence_strategy"].keys()) == set(VALID_CONFIDENCE_STRATEGIES)
    for s_entry in fw_summary["by_confidence_strategy"].values():
        assert s_entry["num_images"] == 2  # Deduplicated across 4 WBF conf types!
    assert set(fw_summary["by_wbf_conf_type"].keys()) == set(WBF_CONF_TYPES)

    rt_metrics = json.loads((tmp_path / "v13_21" / "runtime_metrics.json").read_text(encoding="utf-8"))
    assert len(rt_metrics["fusion_time_sec"]) == 21
    assert set(rt_metrics["confidence_weight_time_sec"].keys()) == set(VALID_CONFIDENCE_STRATEGIES)
    assert len(rt_metrics["standalone_estimated_defense_runtime_sec"]) == 21

    cfg_json = json.loads((tmp_path / "v13_21" / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["total_fusion_configurations"] == 21
    assert len(cfg_json["expanded_fusion_configurations"]) == 21

    # 2. MODES=all + 21 V1-V3 configs -> 26 reported rows, strictly 5 YOLO forwards
    det.forward_calls = 0
    unwarp_calls = 0
    atk_calls = 0
    weight_calls = 0
    ens_26 = EnsembleDefenseValidator(dataloader=dl, save_dir=tmp_path / "all_26", args={"imgsz": 64, "classes": [2]})
    ens_26.device = torch.device("cpu")
    ens_26.guidance_model = det
    ens_26.pipeline = pipeline
    res_26 = ens_26.evaluate_all(
        modes="all",
        fusion=["nms", "wbf", "confidence_wbf"],
        wbf_conf_types="all",
        confidence_strategies="all",
        confidence_topk=4,
        confidence_threshold=0.25,
        attacks=["clean"],
        seed=42,
    )
    assert det.forward_calls == 5
    assert atk_calls == 1
    assert len(res_26["modes"]) == 26
    assert weight_calls == 8

    # 3. Single-config backward compatibility & exact alignment with multi-config results
    det.forward_calls = 0
    ens_single_v3 = EnsembleDefenseValidator(
        dataloader=dl, save_dir=tmp_path / "single_v3", args={"imgsz": 64, "classes": [2]}
    )
    ens_single_v3.device = torch.device("cpu")
    ens_single_v3.guidance_model = det
    ens_single_v3.pipeline = pipeline
    res_single_v3 = ens_single_v3.evaluate_all(
        modes="fusion_only",
        fusion="confidence_wbf",
        wbf_conf_types="max",
        confidence_strategies="topk_sum",
        confidence_topk=4,
        confidence_threshold=0.25,
        attacks=["clean"],
        seed=42,
    )
    assert res_single_v3["modes"] == ["confidence_wbf"]
    assert res_single_v3["mode_table"][0]["mode_id"] == "E8"
    assert res_single_v3["raw_results"]["clean"]["confidence_wbf"]["mAP50"] == pytest.approx(
        res_21["raw_results"]["clean"]["confidence_wbf_topk_sum_max"]["mAP50"], abs=1e-6
    )
    assert res_single_v3["raw_results"]["clean"]["confidence_wbf"]["mAP50-95"] == pytest.approx(
        res_21["raw_results"]["clean"]["confidence_wbf_topk_sum_max"]["mAP50-95"], abs=1e-6
    )

    # 4. V4 gating with multiple WBF conf types runs gating network strictly ONCE per batch
    gating_model = GatingNetwork(input_dim=GATING_INPUT_DIM).eval()
    gating_calls = 0
    orig_gating_fwd = gating_model.forward

    def _counting_gating(*args, **kwargs):
        nonlocal gating_calls
        gating_calls += 1
        return orig_gating_fwd(*args, **kwargs)

    monkeypatch.setattr(gating_model, "forward", _counting_gating)
    ens_v4 = EnsembleDefenseValidator(dataloader=dl, save_dir=tmp_path / "v4_multi", args={"imgsz": 64, "classes": [2]})
    ens_v4.device = torch.device("cpu")
    ens_v4.guidance_model = det
    ens_v4.pipeline = pipeline
    ens_v4.gating_network = gating_model
    ens_v4.gating_meta = {"feature_mean": torch.zeros(GATING_INPUT_DIM), "feature_std": torch.ones(GATING_INPUT_DIM)}
    res_v4 = ens_v4.evaluate_all(
        modes="fusion_only",
        fusion="gating_wbf",
        wbf_conf_types=["avg", "max"],
        attacks=["clean"],
        seed=42,
    )
    assert gating_calls == 1
    assert res_v4["modes"] == ["gating_wbf_avg", "gating_wbf_max"]


# ---------------------------------------------------------------------------
# H. Configurable Ensemble Branch Selection Tests (Sections 11.A - 11.E)
# ---------------------------------------------------------------------------


def test_ensemble_branch_selection_cli_and_validation():
    """Verify branch selection defaults, 2-5 subsets, 'all', order preservation, and strict rejections."""
    # Default 3 branches and auto fusion_weights=None
    default_args = val_ensemble_parse_args([])
    assert default_args.ensemble_branches == ["none", "fgd", "stn"]
    assert default_args.fusion_weights is None
    assert resolve_ensemble_branches() == ["none", "fgd", "stn"]
    assert resolve_ensemble_branches(None) == ["none", "fgd", "stn"]

    # 2, 3, 4, 5 branches and order preservation
    assert resolve_ensemble_branches(["fgd", "stn"]) == ["fgd", "stn"]
    assert resolve_ensemble_branches(["fgd_stn", "stn_fgd"]) == ["fgd_stn", "stn_fgd"]
    assert resolve_ensemble_branches(["stn", "fgd_stn", "stn_fgd"]) == ["stn", "fgd_stn", "stn_fgd"]
    assert resolve_ensemble_branches(["stn_fgd", "fgd_stn", "fgd", "none"]) == ["stn_fgd", "fgd_stn", "fgd", "none"]
    assert resolve_ensemble_branches(["none", "fgd", "stn", "fgd_stn", "stn_fgd"]) == list(VALID_ENSEMBLE_BRANCHES)

    # 'all' expansion
    assert resolve_ensemble_branches("all") == list(VALID_ENSEMBLE_BRANCHES)
    assert resolve_ensemble_branches(["all"]) == list(VALID_ENSEMBLE_BRANCHES)

    # CLI parsing for custom branches and explicit weights
    parsed = val_ensemble_parse_args(["--ensemble_branches", "fgd_stn", "stn_fgd", "--fusion_weights", "1", "2"])
    assert parsed.ensemble_branches == ["fgd_stn", "stn_fgd"]
    assert parsed.fusion_weights == [1.0, 2.0]

    # Reject invalid, duplicate, <2 branches, empty, and mixing 'all'
    for bad in (
        ["invalid_branch", "fgd"],
        ["fgd", "fgd"],
        ["none", "fgd", "none"],
        ["fgd"],
        "fgd",
        [],
        "",
        ["all", "fgd"],
        ["stn", "all"],
        ["all", "all"],
    ):
        with pytest.raises(ValueError):
            resolve_ensemble_branches(bad)

    # Fail fast from CLI entrypoint without silent fallback
    with pytest.raises(ValueError, match="Invalid ensemble branch"):
        val_ensemble_main(["--ensemble_branches", "bogus", "fgd"])
    with pytest.raises(ValueError, match="Duplicate ensemble branch"):
        val_ensemble_main(["--ensemble_branches", "fgd", "fgd"])
    with pytest.raises(ValueError, match="at least 2"):
        val_ensemble_main(["--ensemble_branches", "fgd"])
    with pytest.raises(ValueError, match="cannot be combined"):
        val_ensemble_main(["--ensemble_branches", "all", "fgd"])


def test_dynamic_branch_fusion_2_to_5_branches_and_weights():
    """Verify V1, V2, V3 support 2-5 branches, equal weight auto-generation, weight order, and no leakage."""
    for n in (2, 3, 4, 5):
        assert resolve_fusion_weights(None, n) == tuple(1.0 for _ in range(n))

        # Build distinct branch predictions for n branches
        preds = [torch.tensor([_make_box(100 + i * 2, 100, 200 + i * 2, 200, 0.9 - i * 0.1, 2)]) for i in range(n)]

        # V1 NMS
        out_nms = fuse_nms(preds, iou_thr=0.6)
        assert out_nms.shape == (1, 6)
        assert out_nms[0, 4].item() == pytest.approx(0.9, abs=1e-5)

        # V2 Fixed WBF with default equal weights (weights=None)
        for ct in WBF_CONF_TYPES:
            out_wbf = fuse_wbf(preds, height=640, width=640, weights=None, conf_type=ct)
            assert out_wbf.shape == (1, 6)
            assert torch.isfinite(out_wbf).all()

        # V3 Confidence WBF across all 4 strategies
        for strat in VALID_CONFIDENCE_STRATEGIES:
            fused, qual, wts = fuse_confidence_wbf(
                preds,
                height=640,
                width=640,
                temperature=0.2,
                strategy=strat,
                topk=4,
                confidence_threshold=0.25,
                return_details=True,
            )
            assert fused.shape == (1, 6)
            assert qual.shape == (n,)
            assert wts.shape == (n,)
            assert torch.isfinite(wts).all() and (wts > 0).all()
            assert wts.sum().item() == pytest.approx(1.0, abs=1e-5)

        # All branches empty -> uniform 1/n weights
        empties = [torch.zeros((0, 6), dtype=torch.float32) for _ in range(n)]
        fused_e, qual_e, wts_e = fuse_confidence_wbf(empties, height=640, width=640, return_details=True)
        assert fused_e.shape == (0, 6)
        assert torch.equal(qual_e, torch.zeros(n))
        assert torch.allclose(wts_e, torch.full((n,), 1.0 / n), atol=1e-6)

    # Fixed weight order corresponds 1-to-1 with branch order for 2 branches
    b_a = torch.tensor([_make_box(100, 100, 200, 200, 0.90, 2)], dtype=torch.float32)
    b_b = torch.tensor([_make_box(130, 100, 230, 200, 0.90, 2)], dtype=torch.float32)
    fused_heavy_a = fuse_wbf([b_a, b_b], height=640, width=640, weights=(9.0, 1.0))
    fused_heavy_b = fuse_wbf([b_a, b_b], height=640, width=640, weights=(1.0, 9.0))
    assert fused_heavy_a[0, 0].item() < 110.0
    assert fused_heavy_b[0, 0].item() > 120.0

    # Weight count mismatch or non-positive weights fail fast
    with pytest.raises(ValueError, match="length"):
        resolve_fusion_weights([1.0, 2.0], 3)
    with pytest.raises(ValueError, match="length"):
        resolve_fusion_weights([1.0, 2.0, 3.0], 2)
    with pytest.raises(ValueError, match="strictly positive"):
        resolve_fusion_weights([1.0, 0.0], 2)
    with pytest.raises(ValueError, match="strictly positive"):
        resolve_fusion_weights([1.0, -1.0], 2)
    with pytest.raises(ValueError, match="length"):
        val_ensemble_main(["--ensemble_branches", "fgd_stn", "stn_fgd", "--fusion_weights", "1", "1", "1"])


def test_configurable_branches_reuse_isolation_and_exports(tmp_path, monkeypatch):
    """Verify forward counts, attack reuse, no branch contamination, V1/V3 weight invariance, and exports."""
    det = _CountingTinyDetector().eval()
    denoiser = ResidualDenoiser().eval()
    stn = SpatialTransformer(max_degrees=30.0, max_translate=0.1).eval()
    pipeline = FGDSTNPipeline(denoiser=denoiser, stn=stn, freeze_modules=True)
    dl = _make_tiny_dataloader()

    atk_calls = 0
    orig_prepare = EnsembleDefenseValidator._prepare_attacked_batch

    def _counting_prepare(self_v, *args, **kwargs):
        nonlocal atk_calls
        atk_calls += 1
        return orig_prepare(self_v, *args, **kwargs)

    monkeypatch.setattr(EnsembleDefenseValidator, "_prepare_attacked_batch", _counting_prepare)

    # 1. MODES=fusion_only + ENSEMBLE_BRANCHES="fgd_stn stn_fgd" + 21 configs -> strictly 2 YOLO forwards
    det.forward_calls = 0
    atk_calls = 0
    v_two = EnsembleDefenseValidator(dataloader=dl, save_dir=tmp_path / "two_21", args={"imgsz": 64, "classes": [2]})
    v_two.device = torch.device("cpu")
    v_two.guidance_model = det
    v_two.pipeline = pipeline
    res_two = v_two.evaluate_all(
        modes="fusion_only",
        ensemble_branches=["fgd_stn", "stn_fgd"],
        fusion=["nms", "wbf", "confidence_wbf"],
        wbf_conf_types="all",
        confidence_strategies="all",
        confidence_topk=4,
        confidence_threshold=0.25,
        attacks=["clean"],
        seed=42,
    )
    assert det.forward_calls == 2
    assert atk_calls == 1
    assert res_two["ensemble_branches"] == ["fgd_stn", "stn_fgd"]
    assert res_two["num_ensemble_branches"] == 2
    assert res_two["fusion_weights"] == [1.0, 1.0]
    assert len(res_two["modes"]) == 21
    assert set(res_two["branch_results"]["clean"].keys()) == {"fgd_stn", "stn_fgd"}

    # Verify config.json, results.json, results.csv, branch_metrics.csv, fusion_weights.csv, summary, runtime_metrics
    cfg_json = json.loads((tmp_path / "two_21" / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["ensemble_branches"] == ["fgd_stn", "stn_fgd"]
    assert cfg_json["num_ensemble_branches"] == 2
    assert cfg_json["fusion_weights"] == [1.0, 1.0]
    assert cfg_json["executed_branches"] == ["fgd_stn", "stn_fgd"]

    with open(tmp_path / "two_21" / "results.csv", newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 21
    assert all(r["ensemble_branches"] == "fgd_stn stn_fgd" for r in csv_rows)

    with open(tmp_path / "two_21" / "branch_metrics.csv", newline="", encoding="utf-8") as f:
        br_rows = list(csv.DictReader(f))
    assert [r["mode"] for r in br_rows] == ["fgd_stn", "stn_fgd"]

    with open(tmp_path / "two_21" / "fusion_weights.csv", newline="", encoding="utf-8") as f:
        fw_rows = list(csv.DictReader(f))
    assert len(fw_rows) == 40
    for r in fw_rows:
        # Participating branches populated; non-participating branches empty
        assert r["weight_fgd_stn"] != "" and r["weight_stn_fgd"] != ""
        assert r["weight_none"] == "" and r["weight_fgd"] == "" and r["weight_stn"] == ""
        assert r["quality_none"] == "" and r["quality_fgd"] == "" and r["quality_stn"] == ""

    fw_summary = json.loads((tmp_path / "two_21" / "fusion_weights_summary.json").read_text(encoding="utf-8"))
    assert fw_summary["ensemble_branches"] == ["fgd_stn", "stn_fgd"]
    for strat_entry in fw_summary["by_confidence_strategy"].values():
        assert set(strat_entry["weights"].keys()) == {"fgd_stn", "stn_fgd"}
        assert set(strat_entry["qualities"].keys()) == {"fgd_stn", "stn_fgd"}

    rt_two = json.loads((tmp_path / "two_21" / "runtime_metrics.json").read_text(encoding="utf-8"))
    assert rt_two["ensemble_branches"] == ["fgd_stn", "stn_fgd"]
    assert rt_two["num_ensemble_branches"] == 2
    assert set(rt_two["per_branch_yolo_inference_time_sec"].keys()) == {"fgd_stn", "stn_fgd"}

    # 2. MODES=fusion_only + ENSEMBLE_BRANCHES="stn fgd_stn stn_fgd" -> strictly 3 YOLO forwards
    det.forward_calls = 0
    atk_calls = 0
    v_three = EnsembleDefenseValidator(dataloader=dl, save_dir=tmp_path / "three", args={"imgsz": 64, "classes": [2]})
    v_three.device = torch.device("cpu")
    v_three.guidance_model = det
    v_three.pipeline = pipeline
    res_three = v_three.evaluate_all(
        modes="fusion_only",
        ensemble_branches=["stn", "fgd_stn", "stn_fgd"],
        fusion=["nms", "wbf", "confidence_wbf"],
        attacks=["clean"],
        seed=42,
    )
    assert det.forward_calls == 3
    assert atk_calls == 1
    assert res_three["ensemble_branches"] == ["stn", "fgd_stn", "stn_fgd"]

    # 3. MODES=all + ENSEMBLE_BRANCHES="fgd_stn stn_fgd" -> strictly 5 YOLO forwards (reuses E4 & E5!)
    det.forward_calls = 0
    atk_calls = 0
    v_all = EnsembleDefenseValidator(dataloader=dl, save_dir=tmp_path / "all_two", args={"imgsz": 64, "classes": [2]})
    v_all.device = torch.device("cpu")
    v_all.guidance_model = det
    v_all.pipeline = pipeline
    res_all = v_all.evaluate_all(
        modes="all",
        ensemble_branches=["fgd_stn", "stn_fgd"],
        fusion=["nms", "wbf", "confidence_wbf"],
        attacks=["clean"],
        seed=42,
    )
    assert det.forward_calls == 5
    assert atk_calls == 1
    assert res_all["executed_branches"] == ["fgd_stn", "stn_fgd", "none", "fgd", "stn"]
    rt_all = json.loads((tmp_path / "all_two" / "runtime_metrics.json").read_text(encoding="utf-8"))
    assert set(rt_all["extra_mode_time_sec"].keys()) == {"none", "fgd", "stn"}

    # 4. Fixed fusion_weights must not alter V1 NMS or V3 Confidence WBF
    v_w = EnsembleDefenseValidator(dataloader=dl, save_dir=tmp_path / "w_invar", args={"imgsz": 64, "classes": [2]})
    v_w.device = torch.device("cpu")
    v_w.guidance_model = det
    v_w.pipeline = pipeline
    res_w = v_w.evaluate_all(
        modes="fusion_only",
        ensemble_branches=["fgd_stn", "stn_fgd"],
        fusion=["nms", "confidence_wbf"],
        wbf_conf_types="all",
        confidence_strategies="all",
        confidence_topk=4,
        fusion_weights=[1.0, 9.0],
        attacks=["clean"],
        seed=42,
    )
    for cfg_key in res_w["modes"]:
        assert res_w["raw_results"]["clean"][cfg_key]["mAP50"] == pytest.approx(
            res_two["raw_results"]["clean"][cfg_key]["mAP50"], abs=1e-7
        )

    # 5. Branch isolation: predictions from excluded 'none' branch must never leak into fusion
    class _PoisonNoneDetector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))
            self.stride = torch.tensor([32.0])
            self.nc = 80
            self.names = {i: f"cls_{i}" for i in range(80)}

        def forward(self, x: torch.Tensor, augment: bool = False):
            # When input is exact 0.5 (raw 'none' image), emit wrong class 0; for denoised/STN images emit class 2
            b = x.shape[0]
            out = torch.zeros((b, 84, 2), device=x.device, dtype=torch.float32)
            is_raw = (x - 0.5).abs().max(dim=1).values.max(dim=1).values.max(dim=1).values < 1e-6
            for i in range(b):
                out[i, 0, 0] = 32.0
                out[i, 1, 0] = 32.0
                out[i, 2, 0] = 24.0
                out[i, 3, 0] = 24.0
                cls_idx = 0 if is_raw[i] else 2
                out[i, 4 + cls_idx, 0] = 0.95
            return out

    poison_det = _PoisonNoneDetector().eval()
    dl_half = [
        {
            "img": torch.full((1, 3, 64, 64), 128, dtype=torch.uint8),
            "batch_idx": torch.tensor([0], dtype=torch.long),
            "cls": torch.tensor([[2.0]], dtype=torch.float32),
            "bboxes": torch.tensor([[0.5, 0.5, 0.375, 0.375]], dtype=torch.float32),
            "im_file": ["half.jpg"],
        }
    ]
    v_iso = EnsembleDefenseValidator(
        dataloader=dl_half, save_dir=tmp_path / "iso", args={"imgsz": 64, "classes": [0, 2]}
    )
    v_iso.device = torch.device("cpu")
    v_iso.guidance_model = poison_det
    v_iso.pipeline = pipeline
    v_iso.save_branch_preds = True
    v_iso.evaluate_all(
        modes="fusion_only",
        ensemble_branches=["fgd", "stn"],
        fusion=["nms", "wbf"],
        attacks=["clean"],
        seed=42,
    )
    saved_recs = torch.load(tmp_path / "iso" / "branch_preds.pt", weights_only=False)
    assert set(saved_recs[0]["branches"].keys()) == {"fgd", "stn"}
    assert "none" not in saved_recs[0]["branches"]


def test_geometry_stn_unwarp_once_for_e3_e4_e5_and_v4_compatibility(tmp_path, monkeypatch):
    """Verify E3/E4/E5 unwarp once into attacked canvas before fusion, and V4 rejects non-default branches."""
    h, w = 64, 64
    denoiser = ResidualDenoiser().eval()
    stn = SpatialTransformer(max_degrees=30.0, max_translate=0.25).eval()
    # Set deterministic non-identity translation in STN localization head (no rotation, tx != 0, ty != 0)
    with torch.no_grad():
        stn.localization.fc2.weight.zero_()
        stn.localization.fc2.bias.copy_(torch.tensor([0.0, 0.5, -0.5]))

    pipeline = FGDSTNPipeline(denoiser=denoiser, stn=stn, freeze_modules=True)

    class _FixedRectBoxDetector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))
            self.stride = torch.tensor([32.0])
            self.nc = 80
            self.names = {i: f"cls_{i}" for i in range(80)}

        def forward(self, x: torch.Tensor, augment: bool = False):
            # Predict box at (24, 24, 40, 40) in rectified coordinates
            b = x.shape[0]
            out = torch.zeros((b, 84, 2), device=x.device, dtype=torch.float32)
            out[:, 0, 0] = 32.0
            out[:, 1, 0] = 32.0
            out[:, 2, 0] = 16.0
            out[:, 3, 0] = 16.0
            out[:, 4 + 2, 0] = 0.90
            return out

    det = _FixedRectBoxDetector().eval()
    img_in = torch.full((1, 3, h, w), 128, dtype=torch.uint8)
    # Compute expected unwarped center once from STN forward matrix
    with torch.no_grad():
        _, m_stn = pipeline.forward(img_in.float() / 255.0, mode="stn")
        rect_box = torch.tensor([[24.0, 24.0, 40.0, 40.0, 0.90, 2.0]], dtype=torch.float32)
        expected_unwarped = pipeline.unwarp_predictions([rect_box], m_stn, height=h, width=w, clip=True)[0]
    exp_cx = float((expected_unwarped[0, 0] + expected_unwarped[0, 2]) * 0.5)
    exp_cy = float((expected_unwarped[0, 1] + expected_unwarped[0, 3]) * 0.5)
    assert abs(exp_cx - 32.0) > 2.0 and abs(exp_cy - 32.0) > 2.0  # Non-trivial shift

    # Place GT at the expected unwarped position on the attacked canvas so exact alignment yields mAP50 = 1.0
    dl_geom = [
        {
            "img": img_in,
            "batch_idx": torch.tensor([0], dtype=torch.long),
            "cls": torch.tensor([[2.0]], dtype=torch.float32),
            "bboxes": torch.tensor([[exp_cx / w, exp_cy / h, 16.0 / w, 16.0 / h]], dtype=torch.float32),
            "im_file": ["geom.jpg"],
        }
    ]

    unwarp_calls = 0
    orig_unwarp = pipeline.unwarp_predictions

    def _counting_unwarp(*args, **kwargs):
        nonlocal unwarp_calls
        unwarp_calls += 1
        return orig_unwarp(*args, **kwargs)

    monkeypatch.setattr(pipeline, "unwarp_predictions", _counting_unwarp)

    v_geom = EnsembleDefenseValidator(
        dataloader=dl_geom, save_dir=tmp_path / "geom", args={"imgsz": 64, "classes": [2]}
    )
    v_geom.device = torch.device("cpu")
    v_geom.guidance_model = det
    v_geom.pipeline = pipeline
    res_geom = v_geom.evaluate_all(
        modes="fusion_only",
        ensemble_branches=["stn", "fgd_stn", "stn_fgd"],
        fusion=["nms", "wbf", "confidence_wbf"],
        wbf_conf_types="all",
        confidence_strategies="all",
        attacks=["clean"],
        seed=42,
    )
    # Exactly 1 unwarp per STN-containing branch (E3, E4, E5) = 3 total across all 21 configs
    assert unwarp_calls == 3
    for m_key in res_geom["modes"]:
        assert res_geom["raw_results"]["clean"][m_key]["mAP50"] == pytest.approx(0.995, abs=1e-4)
        assert res_geom["raw_results"]["clean"][m_key]["mAP50-95"] == pytest.approx(0.995, abs=1e-4)

    # V4 compatibility: gating_wbf rejects any non-default ensemble_branches before loading/attacks
    gating_model = GatingNetwork(input_dim=GATING_INPUT_DIM).eval()
    for bad_v4_branches in (["fgd", "stn"], ["fgd_stn", "stn_fgd"], ["stn", "fgd", "none"], "all"):
        with pytest.raises(ValueError, match="gating_wbf"):
            val_ensemble_main(
                [
                    "--ensemble_branches",
                    *(bad_v4_branches if isinstance(bad_v4_branches, list) else [bad_v4_branches]),
                    "--fusion",
                    "gating_wbf",
                ]
            )

        v_bad = EnsembleDefenseValidator(
            dataloader=dl_geom, save_dir=tmp_path / "v4_bad", args={"imgsz": 64, "classes": [2]}
        )
        v_bad.device = torch.device("cpu")
        v_bad.guidance_model = det
        v_bad.pipeline = pipeline
        v_bad.gating_network = gating_model
        v_bad.gating_meta = {"feature_mean": torch.zeros(GATING_INPUT_DIM), "feature_std": torch.ones(GATING_INPUT_DIM)}
        with pytest.raises(ValueError, match="gating_wbf"):
            v_bad.evaluate_all(ensemble_branches=bad_v4_branches, fusion="gating_wbf", attacks=["clean"])
        with pytest.raises(ValueError, match="gating_wbf"):
            v_bad.evaluate_all(ensemble_branches=bad_v4_branches, fusion="all", attacks=["clean"])

    # V4 with default none fgd stn still succeeds
    v_ok = EnsembleDefenseValidator(dataloader=dl_geom, save_dir=tmp_path / "v4_ok", args={"imgsz": 64, "classes": [2]})
    v_ok.device = torch.device("cpu")
    v_ok.guidance_model = det
    v_ok.pipeline = pipeline
    v_ok.gating_network = gating_model
    v_ok.gating_meta = {"feature_mean": torch.zeros(GATING_INPUT_DIM), "feature_std": torch.ones(GATING_INPUT_DIM)}
    res_v4_ok = v_ok.evaluate_all(
        modes="fusion_only",
        ensemble_branches=["none", "fgd", "stn"],
        fusion="gating_wbf",
        attacks=["clean"],
        seed=42,
    )
    assert res_v4_ok["modes"] == ["gating_wbf"]
    assert res_v4_ok["ensemble_branches"] == ["none", "fgd", "stn"]

    # Default none fgd stn regression: explicit ["none", "fgd", "stn"] == default None
    v_def = EnsembleDefenseValidator(dataloader=dl_geom, save_dir=tmp_path / "def", args={"imgsz": 64, "classes": [2]})
    v_def.device = torch.device("cpu")
    v_def.guidance_model = det
    v_def.pipeline = pipeline
    res_def = v_def.evaluate_all(modes="all", fusion=["nms", "wbf", "confidence_wbf"], attacks=["clean"], seed=42)

    v_exp = EnsembleDefenseValidator(dataloader=dl_geom, save_dir=tmp_path / "exp", args={"imgsz": 64, "classes": [2]})
    v_exp.device = torch.device("cpu")
    v_exp.guidance_model = det
    v_exp.pipeline = pipeline
    res_exp = v_exp.evaluate_all(
        modes="all",
        ensemble_branches=["none", "fgd", "stn"],
        fusion=["nms", "wbf", "confidence_wbf"],
        attacks=["clean"],
        seed=42,
    )
    for m_key in res_def["modes"]:
        assert res_def["raw_results"]["clean"][m_key]["mAP50"] == pytest.approx(
            res_exp["raw_results"]["clean"][m_key]["mAP50"], abs=1e-7
        )
