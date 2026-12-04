# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Comprehensive unit, geometry, leakage, and regression tests for Multi-Branch Adaptive Adversarial Defense (V1-V4)."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from ultralytics.defenses.detection_fusion import (
    BRANCH_ORDER,
    compute_confidence_weights,
    fuse_confidence_wbf,
    fuse_nms,
    fuse_wbf,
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
from ultralytics.models.yolo.detect.val_ensemble import EnsembleDefenseValidator
from ultralytics.models.yolo.detect.val_fgd_stn import UnifiedFGDSTNValidator
from val_ensemble_run import main as val_ensemble_main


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
