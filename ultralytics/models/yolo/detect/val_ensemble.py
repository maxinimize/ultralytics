# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Multi-Branch Adaptive Adversarial Defense Validator (E1-E9: E1-E5 baselines + V1-V4 fusion)."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ultralytics.attacks.attack_utils import isolate_rng
from ultralytics.defenses.detection_fusion import (
    BRANCH_ORDER,
    FUSION_DESCRIPTIONS,
    VALID_FUSION_MODES,
    canonicalize_fusion_mode,
    compute_weights_from_quality,
    fuse_confidence_wbf,
    fuse_gating_wbf,
    fuse_nms,
    fuse_wbf,
    sanitize_predictions,
)
from ultralytics.defenses.fgd_stn_pipeline import (
    MODE_DESCRIPTIONS,
    VALID_MODES,
    canonicalize_mode,
)
from ultralytics.defenses.gating_network import (
    GatingNetwork,
    extract_batch_gating_features,
    normalize_features,
)
from ultralytics.defenses.spatial_transformer import (
    compute_control_points_loss,
    compute_masked_recon_loss,
    compute_validity_mask,
)
from ultralytics.models.yolo.detect.val_fgd_stn import (
    SUPPORTED_ATTACKS,
    UnifiedFGDSTNValidator,
    canonicalize_attack,
)
from ultralytics.utils import LOGGER

ALL_MODE_LABELS: dict[str, str] = {
    "none": "E1",
    "fgd": "E2",
    "stn": "E3",
    "fgd_stn": "E4",
    "stn_fgd": "E5",
    "nms": "E6",
    "wbf": "E7",
    "confidence_wbf": "E8",
    "gating_wbf": "E9",
}

ALL_MODE_DESCRIPTIONS: dict[str, str] = {
    **MODE_DESCRIPTIONS,
    **FUSION_DESCRIPTIONS,
}

COMPLETE_ROBUST_ATTACKS: tuple[str, ...] = ("pgd", "bim", "mim", "worstk")
FUSION_ONLY_TOKENS = {"fusion_only", "none_only_fusion", "only_fusion", "off"}


def resolve_eval_modes(modes: Sequence[str] | str | None) -> list[str]:
    """Resolve --modes selection into canonical E1-E5 preprocessing modes (possibly empty)."""
    if modes is None:
        return []
    if isinstance(modes, str):
        tok = modes.strip().lower().replace("-", "_")
        if tok in FUSION_ONLY_TOKENS or tok == "":
            return []
        if tok == "all":
            return list(VALID_MODES)
        return [canonicalize_mode(modes)]

    resolved: list[str] = []
    for m in modes:
        tok = str(m).strip().lower().replace("-", "_")
        if tok in FUSION_ONLY_TOKENS:
            return []
        if tok == "all":
            return list(VALID_MODES)
        resolved.append(canonicalize_mode(m))
    return list(dict.fromkeys(resolved))


def resolve_fusion_modes(fusion: Sequence[str] | str | None) -> list[str]:
    """Resolve --fusion selection into canonical V1-V4 fusion mode names."""
    if fusion is None:
        return []
    if isinstance(fusion, str):
        tok = fusion.strip().lower().replace("-", "_")
        if tok in {"none", "off", ""}:
            return []
        if tok == "all":
            return list(VALID_FUSION_MODES)
        return [canonicalize_fusion_mode(fusion)]

    resolved: list[str] = []
    for f_m in fusion:
        tok = str(f_m).strip().lower().replace("-", "_")
        if tok in {"none", "off", ""}:
            return []
        if tok == "all":
            return list(VALID_FUSION_MODES)
        resolved.append(canonicalize_fusion_mode(f_m))
    return list(dict.fromkeys(resolved))


def resolve_attacks(attacks: Sequence[str] | str) -> list[str]:
    """Resolve --attacks selection into canonical attack identifiers."""
    if isinstance(attacks, str):
        if attacks.strip().lower() == "all":
            return list(SUPPORTED_ATTACKS)
        return [canonicalize_attack(attacks)]

    resolved: list[str] = []
    for a in attacks:
        if str(a).strip().lower() == "all":
            return list(SUPPORTED_ATTACKS)
        resolved.append(canonicalize_attack(a))
    return list(dict.fromkeys(resolved))


def _sync_cuda(device: torch.device | None) -> None:
    """Synchronize CUDA device if active for accurate wall-clock latency measurement."""
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


class EnsembleDefenseValidator(UnifiedFGDSTNValidator):
    """Multi-Branch Adaptive Adversarial Defense Validator supporting E1-E5 and V1-V4 (E6-E9).

    Executes the three shared ensemble branches (none, fgd, stn) sequentially once per batch
    on identical attacked inputs, reuses E1-E3 branch predictions without duplicate detector
    forward passes, and evaluates V1 (NMS), V2 (Fixed WBF), V3 (Confidence WBF), and
    V4 (Gating Network WBF).
    """

    def __init__(
        self,
        dataloader=None,
        save_dir: Path | None = None,
        args: dict | None = None,
        _callbacks: dict | None = None,
    ) -> None:
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.gating_network: GatingNetwork | None = None
        self.gating_meta: dict[str, Any] = {}

        # Fusion settings (overridden by CLI or caller)
        self.fusion_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self.fusion_nms_iou: float = 0.6
        self.fusion_wbf_iou: float = 0.55
        self.wbf_skip_box_thr: float = 0.001
        self.wbf_conf_type: str = "avg"
        self.temperature: float = 0.2
        self.gating_temperature: float = 0.2
        self.save_branch_preds: bool = False
        self.save_fusion_weights: bool = True
        self.run_config_metadata: dict[str, Any] = {}

        # Per-run state
        self._active_eval_modes: list[str] = []
        self._active_fusion_modes: list[str] = []
        self._active_reported_modes: list[str] = []
        self._active_stat_modes: list[str] = []
        self._current_attack: str = "clean"
        self._fusion_weight_rows: list[dict[str, Any]] = []
        self._saved_branch_records: list[dict[str, Any]] = []
        self._runtime_stats: dict[str, Any] = {}

    def _init_runtime_stats(self) -> None:
        """Reset synchronized runtime tracking accumulators."""
        self._runtime_stats = {
            "attack_generation_time_sec": 0.0,
            "fgd_preprocessing_time_sec": 0.0,
            "stn_preprocessing_time_sec": 0.0,
            "stn_unwarp_time_sec": 0.0,
            "per_branch_yolo_inference_time_sec": {b: 0.0 for b in BRANCH_ORDER},
            "extra_mode_time_sec": {"fgd_stn": 0.0, "stn_fgd": 0.0},
            "fusion_time_sec": {m: 0.0 for m in VALID_FUSION_MODES},
            "gating_feature_extraction_time_sec": 0.0,
            "gating_network_inference_time_sec": 0.0,
            "num_images_evaluated": {},
            "peak_gpu_memory_bytes": 0,
            "peak_gpu_memory_mb": 0.0,
        }

    def _timed_call(self, fn):
        """Measure elapsed wall-clock seconds with CUDA synchronization when on GPU."""
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        out = fn()
        _sync_cuda(self.device)
        dt = time.perf_counter() - t0
        return out, dt

    def _validate_requirements(self, eval_modes: Sequence[str], fusion_modes: Sequence[str]) -> None:
        """Fail fast before any attack generation if required modules or checkpoints are missing."""
        if not eval_modes and not fusion_modes:
            raise ValueError("Nothing to evaluate: both --modes and --fusion resolved to empty.")

        if self.pipeline is None:
            raise RuntimeError("FGDSTNPipeline must be initialized before EnsembleDefenseValidator evaluation.")
        if self.guidance_model is None:
            raise RuntimeError("guidance_model must be initialized before EnsembleDefenseValidator evaluation.")

        needs_fgd = bool(fusion_modes) or any(m in {"fgd", "fgd_stn", "stn_fgd"} for m in eval_modes)
        needs_stn = bool(fusion_modes) or any(m in {"stn", "fgd_stn", "stn_fgd"} for m in eval_modes)

        if needs_fgd and self.pipeline.denoiser is None:
            raise RuntimeError("FGD checkpoint/denoiser is required for the requested modes but is missing.")
        if needs_stn and self.pipeline.stn is None:
            raise RuntimeError("STN checkpoint/module is required for the requested modes but is missing.")

        if "gating_wbf" in fusion_modes:
            if self.gating_network is None:
                raise ValueError(
                    "Fusion mode 'gating_wbf' (V4) requires a valid trained gating checkpoint (--gating_weights). "
                    "Provide --gating_weights or run without 'gating_wbf' (e.g. --fusion nms wbf confidence_wbf)."
                )
            if "feature_mean" not in self.gating_meta or "feature_std" not in self.gating_meta:
                raise ValueError("Loaded gating metadata is missing feature_mean or feature_std.")

        if len(self.fusion_weights) != len(BRANCH_ORDER):
            raise ValueError(f"fusion_weights must have length {len(BRANCH_ORDER)}, got {self.fusion_weights}")
        for w in self.fusion_weights:
            if not math.isfinite(float(w)) or float(w) <= 0.0:
                raise ValueError(f"All fusion_weights must be finite and strictly positive, got {self.fusion_weights}")

        if not math.isfinite(float(self.temperature)) or float(self.temperature) <= 0.0:
            raise ValueError(f"temperature must be finite and strictly positive, got {self.temperature}")
        if not math.isfinite(float(self.gating_temperature)) or float(self.gating_temperature) <= 0.0:
            raise ValueError(f"gating_temperature must be finite and strictly positive, got {self.gating_temperature}")

    def _prepare_attacked_batch(
        self, attack: str, raw_batch: dict, batch_i: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Measure attack generation latency separately from defense inference latency."""
        (batch, att_batch), dt = self._timed_call(
            lambda: super(EnsembleDefenseValidator, self)._prepare_attacked_batch(attack, raw_batch, batch_i)
        )
        self._runtime_stats["attack_generation_time_sec"] += dt
        self._runtime_stats["num_images_evaluated"][attack] = self._runtime_stats["num_images_evaluated"].get(
            attack, 0
        ) + int(batch["img"].shape[0])
        return batch, att_batch

    def _run_three_branches(
        self,
        att_batch: dict,
        clean_img: torch.Tensor,
    ) -> tuple[dict[str, list[torch.Tensor]], torch.Tensor, torch.Tensor]:
        """Run the three shared branches ('none', 'fgd', 'stn') sequentially once per batch."""
        _, _, h, w = att_batch["img"].shape
        gt_matrix = att_batch.get("gt_matrix")
        att_img = att_batch["img"]

        raw_branch_preds: dict[str, list[torch.Tensor]] = {}
        fgd_images: torch.Tensor | None = None
        stn_pred_matrices: torch.Tensor | None = None

        with torch.no_grad():
            for branch in BRANCH_ORDER:
                img_in = att_img.clone()

                if branch == "none":
                    processed_img, pred_matrix = img_in, None
                elif branch == "fgd":
                    (processed_img, pred_matrix), dt_prep = self._timed_call(
                        lambda inp=img_in: self.pipeline.forward(inp, mode="fgd")
                    )
                    self._runtime_stats["fgd_preprocessing_time_sec"] += dt_prep
                    fgd_images = processed_img
                elif branch == "stn":
                    (processed_img, pred_matrix), dt_prep = self._timed_call(
                        lambda inp=img_in: self.pipeline.forward(inp, mode="stn")
                    )
                    self._runtime_stats["stn_preprocessing_time_sec"] += dt_prep
                    stn_pred_matrices = pred_matrix
                else:
                    raise ValueError(f"Unexpected ensemble branch: {branch}")

                def _infer_and_postprocess(inp=processed_img):
                    raw_out = self.guidance_model(inp, augment=False)
                    return self.postprocess(raw_out)

                preds, dt_yolo = self._timed_call(_infer_and_postprocess)
                self._runtime_stats["per_branch_yolo_inference_time_sec"][branch] += dt_yolo

                if pred_matrix is not None:
                    preds, dt_unwarp = self._timed_call(
                        lambda p=preds, m=pred_matrix: self.pipeline.unwarp_predictions(
                            p, m, height=h, width=w, clip=True
                        )
                    )
                    self._runtime_stats["stn_unwarp_time_sec"] += dt_unwarp

                    if gt_matrix is not None and "stn" in self.mode_diagnostics:
                        g_err = compute_control_points_loss(pred_matrix, gt_matrix, height=h, width=w)
                        self.mode_diagnostics["stn"]["geom_error"].append(g_err.item())

                        mask = compute_validity_mask(gt_matrix, pred_matrix, height=h, width=w)
                        r_loss = compute_masked_recon_loss(processed_img, clean_img, mask)
                        self.mode_diagnostics["stn"]["masked_recon"].append(r_loss.item())

                raw_branch_preds[branch] = preds

        assert fgd_images is not None and stn_pred_matrices is not None
        return raw_branch_preds, fgd_images, stn_pred_matrices

    def _record_fusion_weight_row(
        self,
        image_id: str,
        attack: str,
        fusion_mode: str,
        quality: Sequence[float] | None,
        weights: Sequence[float],
    ) -> None:
        """Append per-image fusion weight metadata for CSV and summary export."""
        if not self.save_fusion_weights:
            return
        q_vals = ["", "", ""] if quality is None else [f"{float(v):.6f}" for v in quality]
        self._fusion_weight_rows.append(
            {
                "image_id": image_id,
                "attack": attack,
                "fusion_mode": fusion_mode,
                "quality_none": q_vals[0],
                "quality_fgd": q_vals[1],
                "quality_stn": q_vals[2],
                "weight_none": float(weights[0]),
                "weight_fgd": float(weights[1]),
                "weight_stn": float(weights[2]),
            }
        )

    def _evaluate_batch_modes(
        self,
        attack: str,
        modes: Sequence[str],
        batch: dict,
        att_batch: dict,
    ) -> None:
        """Evaluate shared ensemble branches, optional E1-E5 modes, and V1-V4 fusion modes."""
        b_size, _, h, w = att_batch["img"].shape
        im_files = batch.get("im_file")
        image_ids = [
            str(im_files[i]) if isinstance(im_files, (list, tuple)) and i < len(im_files) else f"img_{i}"
            for i in range(b_size)
        ]

        # 1. Run shared three branches if any fusion mode is active
        raw_branch_preds: dict[str, list[torch.Tensor]] = {}
        fgd_images: torch.Tensor | None = None
        stn_pred_matrices: torch.Tensor | None = None

        if self._active_fusion_modes:
            raw_branch_preds, fgd_images, stn_pred_matrices = self._run_three_branches(att_batch, batch["clean_img"])
            for branch in BRANCH_ORDER:
                self.update_mode_metrics(branch, raw_branch_preds[branch], att_batch)

            if self.save_branch_preds:
                for si in range(b_size):
                    self._saved_branch_records.append(
                        {
                            "image_id": image_ids[si],
                            "attack": attack,
                            "branches": {b: raw_branch_preds[b][si].detach().cpu() for b in BRANCH_ORDER},
                        }
                    )

        # 2. Evaluate requested E1-E5 modes, reusing E1-E3 from shared branches when already run
        for e_mode in self._active_eval_modes:
            if e_mode in raw_branch_preds:
                continue  # Already evaluated & metrics updated via shared three-branch pass
            preds, dt_extra = self._timed_call(
                lambda m=e_mode: self._evaluate_single_branch_mode(m, att_batch, batch["clean_img"])[0]
            )
            if e_mode in self._runtime_stats["extra_mode_time_sec"]:
                self._runtime_stats["extra_mode_time_sec"][e_mode] += dt_extra
            self.update_mode_metrics(e_mode, preds, att_batch)

        if not self._active_fusion_modes:
            return

        # 3. Sanitize non-mutating copies for ensemble fusion & gating feature extraction
        clean_branch_preds: dict[str, list[torch.Tensor]] = {
            b: [
                sanitize_predictions(raw_branch_preds[b][si], height=h, width=w, sort_desc=True) for si in range(b_size)
            ]
            for b in BRANCH_ORDER
        }
        conf_thres = float(getattr(self.args, "conf", 0.001))
        max_det = int(getattr(self.args, "max_det", 300))

        # 4. Precompute V4 gating qualities if gating_wbf is requested
        gating_qualities: torch.Tensor | None = None
        gating_weights_batch: torch.Tensor | None = None
        if "gating_wbf" in self._active_fusion_modes:
            assert fgd_images is not None and stn_pred_matrices is not None
            assert self.gating_network is not None
            features, dt_feat = self._timed_call(
                lambda: extract_batch_gating_features(
                    clean_branch_preds,
                    attacked_images=att_batch["img"],
                    fgd_images=fgd_images,
                    pred_matrices=stn_pred_matrices,
                )
            )
            self._runtime_stats["gating_feature_extraction_time_sec"] += dt_feat

            feat_mean = torch.as_tensor(self.gating_meta["feature_mean"], dtype=torch.float32)
            feat_std = torch.as_tensor(self.gating_meta["feature_std"], dtype=torch.float32)

            def _run_gating():
                with torch.no_grad():
                    normed = normalize_features(features.to(self.device), feat_mean, feat_std)
                    qual = self.gating_network(normed)
                    wts = compute_weights_from_quality(qual, temperature=self.gating_temperature)
                    return qual, wts

            (gating_qualities, gating_weights_batch), dt_mlp = self._timed_call(_run_gating)
            self._runtime_stats["gating_network_inference_time_sec"] += dt_mlp

        # 5. Execute requested fusion modes on clean branch predictions
        v2_weight_sum = sum(float(w) for w in self.fusion_weights)
        v2_norm_weights = [float(w) / v2_weight_sum for w in self.fusion_weights]

        for f_mode in self._active_fusion_modes:

            def _fuse_batch(mode_name=f_mode):
                out_preds: list[torch.Tensor] = []
                for si in range(b_size):
                    per_img_preds = [clean_branch_preds[b][si] for b in BRANCH_ORDER]
                    if mode_name == "nms":
                        fused = fuse_nms(
                            per_img_preds,
                            iou_thr=self.fusion_nms_iou,
                            max_det=max_det,
                            conf_thres=0.0,
                            height=h,
                            width=w,
                        )
                    elif mode_name == "wbf":
                        fused = fuse_wbf(
                            per_img_preds,
                            height=h,
                            width=w,
                            weights=self.fusion_weights,
                            iou_thr=self.fusion_wbf_iou,
                            skip_box_thr=self.wbf_skip_box_thr,
                            conf_type=self.wbf_conf_type,
                            max_det=max_det,
                            conf_thres=conf_thres,
                        )
                        self._record_fusion_weight_row(image_ids[si], attack, "wbf", None, v2_norm_weights)
                    elif mode_name == "confidence_wbf":
                        fused, qual, wts = fuse_confidence_wbf(
                            per_img_preds,
                            height=h,
                            width=w,
                            temperature=self.temperature,
                            iou_thr=self.fusion_wbf_iou,
                            skip_box_thr=self.wbf_skip_box_thr,
                            conf_type=self.wbf_conf_type,
                            max_det=max_det,
                            conf_thres=conf_thres,
                            return_details=True,
                        )
                        self._record_fusion_weight_row(
                            image_ids[si],
                            attack,
                            "confidence_wbf",
                            qual.detach().cpu().tolist(),
                            wts.detach().cpu().tolist(),
                        )
                    elif mode_name == "gating_wbf":
                        assert gating_qualities is not None and gating_weights_batch is not None
                        qual_si = gating_qualities[si]
                        wts_si = gating_weights_batch[si]
                        fused = fuse_gating_wbf(
                            per_img_preds,
                            quality=qual_si,
                            height=h,
                            width=w,
                            temperature=self.gating_temperature,
                            iou_thr=self.fusion_wbf_iou,
                            skip_box_thr=self.wbf_skip_box_thr,
                            conf_type=self.wbf_conf_type,
                            max_det=max_det,
                            conf_thres=conf_thres,
                        )
                        self._record_fusion_weight_row(
                            image_ids[si],
                            attack,
                            "gating_wbf",
                            qual_si.detach().cpu().tolist(),
                            wts_si.detach().cpu().tolist(),
                        )
                    else:
                        raise ValueError(f"Unsupported fusion mode: {mode_name}")
                    out_preds.append(fused)
                return out_preds

            fused_batch, dt_fuse = self._timed_call(_fuse_batch)
            self._runtime_stats["fusion_time_sec"][f_mode] += dt_fuse
            self.update_mode_metrics(f_mode, fused_batch, att_batch)

    def evaluate_all(
        self,
        modes: Sequence[str] | str = "fusion_only",
        attacks: Sequence[str] | str = "all",
        seed: int = 0,
        fusion: Sequence[str] | str = "nms",
    ) -> dict[str, Any]:
        """Run multi-branch evaluation across selected E1-E5 and V1-V4 fusion modes."""
        atks = []
        if hasattr(self, "attackers") and isinstance(self.attackers, dict):
            atks.extend(self.attackers.values())
        if getattr(self, "attacker", None) is not None:
            atks.append(self.attacker)
        dl = getattr(self, "dataloader", None)

        with isolate_rng(seed=int(seed), attackers=atks, dataloader=dl):
            return self._execute_ensemble_evaluate_all(
                modes=modes,
                fusion=fusion,
                attacks=attacks,
                seed=int(seed),
            )

    def _execute_ensemble_evaluate_all(
        self,
        modes: Sequence[str] | str = "fusion_only",
        fusion: Sequence[str] | str = "nms",
        attacks: Sequence[str] | str = "all",
        seed: int = 0,
    ) -> dict[str, Any]:
        eval_modes = resolve_eval_modes(modes)
        fusion_modes = resolve_fusion_modes(fusion)
        sel_attacks = resolve_attacks(attacks)

        self._validate_requirements(eval_modes, fusion_modes)

        self._active_eval_modes = eval_modes
        self._active_fusion_modes = fusion_modes
        self._active_reported_modes = list(dict.fromkeys([*eval_modes, *fusion_modes]))
        if fusion_modes:
            self._active_stat_modes = list(dict.fromkeys([*BRANCH_ORDER, *eval_modes, *fusion_modes]))
        else:
            self._active_stat_modes = list(eval_modes)

        self._fusion_weight_rows = []
        self._saved_branch_records = []
        self._init_runtime_stats()

        LOGGER.info("Starting Multi-Branch Adaptive Adversarial Defense Evaluation")
        LOGGER.info(f"Reported E1-E5 Modes: {eval_modes if eval_modes else 'none (fusion_only)'}")
        LOGGER.info(f"Fusion Modes (V1-V4): {fusion_modes if fusion_modes else 'none'}")
        LOGGER.info(f"Selected Attacks: {sel_attacks} | Seed: {seed}")

        self.guidance_model.eval().requires_grad_(False)
        if self.pipeline.denoiser is not None:
            self.pipeline.denoiser.eval().requires_grad_(False)
        if self.pipeline.stn is not None:
            self.pipeline.stn.eval().requires_grad_(False)
        if self.gating_network is not None:
            self.gating_network.eval().requires_grad_(False)

        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        all_raw_results: dict[str, dict[str, dict[str, float]]] = {}
        for attack in sel_attacks:
            self._current_attack = attack
            LOGGER.info(f"\n{'=' * 70}\nRunning Attack Suite: {attack.upper()}\n{'=' * 70}")
            att_res = self._execute_run_eval_for_attack(attack, self._active_stat_modes, seed=seed)
            all_raw_results[attack] = att_res

        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            peak_bytes = int(torch.cuda.max_memory_allocated(self.device))
            self._runtime_stats["peak_gpu_memory_bytes"] = peak_bytes
            self._runtime_stats["peak_gpu_memory_mb"] = round(peak_bytes / (1024.0 * 1024.0), 3)

        self._finalize_runtime_metrics()

        reported_raw = {a: {m: all_raw_results[a][m] for m in self._active_reported_modes} for a in sel_attacks}
        branch_raw = {a: {b: all_raw_results[a][b] for b in BRANCH_ORDER} for a in sel_attacks} if fusion_modes else {}

        summary = self.build_ensemble_summary(
            reported_raw,
            modes=self._active_reported_modes,
            attacks=sel_attacks,
            branch_results=branch_raw,
        )

        if self.save_dir:
            self.save_dir = Path(self.save_dir)
            self.save_dir.mkdir(parents=True, exist_ok=True)
            self.export_results(summary)

        self.print_summary_table(summary)
        return summary

    def _finalize_runtime_metrics(self) -> None:
        """Compute shared, per-fusion, standalone estimated, and total defense runtime metrics."""
        rt = self._runtime_stats
        shared_branch = (
            float(rt["fgd_preprocessing_time_sec"])
            + float(rt["stn_preprocessing_time_sec"])
            + float(rt["stn_unwarp_time_sec"])
            + sum(float(v) for v in rt["per_branch_yolo_inference_time_sec"].values())
        )
        indiv: dict[str, float] = {}
        standalone: dict[str, float] = {}
        for m in self._active_fusion_modes:
            alg_t = float(rt["fusion_time_sec"].get(m, 0.0))
            if m == "gating_wbf":
                alg_t += float(rt["gating_feature_extraction_time_sec"]) + float(
                    rt["gating_network_inference_time_sec"]
                )
            indiv[m] = alg_t
            standalone[m] = shared_branch + alg_t

        total_defense = shared_branch + sum(indiv.values())
        rt["shared_inference_runtime_sec"] = shared_branch
        rt["individual_fusion_algorithm_runtime_sec"] = indiv
        rt["standalone_estimated_defense_runtime_sec"] = standalone
        rt["total_defense_inference_time_sec"] = total_defense

    def _build_mode_table(
        self,
        raw_results: dict[str, dict[str, dict[str, float]]],
        modes: Sequence[str],
        attacks: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Build mode summary rows with complete-only Robust Average and Worst-case mAP."""
        is_complete = all(a in attacks for a in COMPLETE_ROBUST_ATTACKS)
        rows: list[dict[str, Any]] = []
        for m in modes:
            row: dict[str, Any] = {
                "mode_id": ALL_MODE_LABELS.get(m, m),
                "mode": m,
                "description": ALL_MODE_DESCRIPTIONS.get(m, m),
                "summary_status": "complete" if is_complete else "incomplete",
            }
            for a in attacks:
                m_res = raw_results.get(a, {}).get(m, {})
                row[f"{a}_mAP50"] = m_res.get("mAP50", 0.0)
                row[f"{a}_mAP50_95"] = m_res.get("mAP50-95", 0.0)
                for extra_k in ("geom_error", "masked_recon"):
                    if extra_k in m_res:
                        row[f"{a}_{extra_k}"] = m_res[extra_k]

            if is_complete:
                r50 = [raw_results[a][m]["mAP50"] for a in COMPLETE_ROBUST_ATTACKS]
                r95 = [raw_results[a][m]["mAP50-95"] for a in COMPLETE_ROBUST_ATTACKS]
                row["robust_avg_mAP50"] = float(sum(r50) / len(r50))
                row["robust_avg_mAP50_95"] = float(sum(r95) / len(r95))
                row["worst_case_mAP50"] = float(min(r50))
                row["worst_case_mAP50_95"] = float(min(r95))
            else:
                row["robust_avg_mAP50"] = None
                row["robust_avg_mAP50_95"] = None
                row["worst_case_mAP50"] = None
                row["worst_case_mAP50_95"] = None
            rows.append(row)
        return rows

    def _compute_fusion_weights_summary(self) -> dict[str, dict[str, Any]]:
        """Aggregate per-attack and per-fusion-mode branch weight statistics."""
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in self._fusion_weight_rows:
            grouped.setdefault((r["attack"], r["fusion_mode"]), []).append(r)

        summary: dict[str, dict[str, Any]] = {}
        for (attack, f_mode), rows in grouped.items():
            atk_dict = summary.setdefault(attack, {})
            w_arr = np.array([[r["weight_none"], r["weight_fgd"], r["weight_stn"]] for r in rows], dtype=np.float64)
            entry: dict[str, Any] = {
                "num_images": len(rows),
                "weights": {},
            }
            for idx, b in enumerate(BRANCH_ORDER):
                col = w_arr[:, idx]
                entry["weights"][b] = {
                    "mean": float(col.mean()),
                    "std": float(col.std(ddof=0)),
                    "min": float(col.min()),
                    "max": float(col.max()),
                }

            if rows[0]["quality_none"] != "":
                q_arr = np.array(
                    [[float(r["quality_none"]), float(r["quality_fgd"]), float(r["quality_stn"])] for r in rows],
                    dtype=np.float64,
                )
                entry["qualities"] = {}
                for idx, b in enumerate(BRANCH_ORDER):
                    col = q_arr[:, idx]
                    entry["qualities"][b] = {
                        "mean": float(col.mean()),
                        "std": float(col.std(ddof=0)),
                        "min": float(col.min()),
                        "max": float(col.max()),
                    }
            atk_dict[f_mode] = entry
        return summary

    def build_ensemble_summary(
        self,
        raw_results: dict[str, dict[str, dict[str, float]]],
        modes: list[str],
        attacks: list[str],
        branch_results: dict[str, dict[str, dict[str, float]]] | None = None,
    ) -> dict[str, Any]:
        """Build consolidated E1-E9 summary with robust averages, branch metrics, weights, and runtime."""
        mode_table = self._build_mode_table(raw_results, modes, attacks)
        branch_table = self._build_mode_table(branch_results, list(BRANCH_ORDER), attacks) if branch_results else []

        flat_results: dict[str, float] = {}
        for a in attacks:
            for m in modes:
                m_res = raw_results.get(a, {}).get(m, {})
                flat_results[f"{a}/{m}/mAP50"] = m_res.get("mAP50", 0.0)
                flat_results[f"{a}/{m}/mAP50-95"] = m_res.get("mAP50-95", 0.0)

        return {
            "modes": modes,
            "attacks": attacks,
            "summary_status": "complete" if all(a in attacks for a in COMPLETE_ROBUST_ATTACKS) else "incomplete",
            "raw_results": raw_results,
            "mode_table": mode_table,
            "branch_results": branch_results or {},
            "branch_table": branch_table,
            "flat_results": flat_results,
            "attack_diagnostics": getattr(self, "attack_diagnostics", {}),
            "fusion_weights_summary": self._compute_fusion_weights_summary(),
            "runtime_metrics": self._runtime_stats,
            "config": self.run_config_metadata,
        }

    def print_summary_table(self, summary: dict[str, Any]) -> None:
        """Log formatted E1-E9 ASCII comparison table."""
        modes = summary["modes"]
        attacks = summary["attacks"]
        raw = summary["raw_results"]
        table_rows = {r["mode"]: r for r in summary.get("mode_table", [])}

        LOGGER.info("\n" + "=" * 115)
        LOGGER.info("MULTI-BRANCH ADAPTIVE ADVERSARIAL DEFENSE RESULTS (mAP50 / mAP50-95)")
        LOGGER.info("=" * 115)

        col_w = 17
        cols = [a.upper() for a in attacks] + ["ROBUST AVG", "WORST CASE"]
        header = f"{'ID':<4} | {'Mode':<15} | {'Description':<32} | " + " | ".join(f"{c:^{col_w}}" for c in cols)
        LOGGER.info(header)
        LOGGER.info("-" * len(header))

        for m in modes:
            mid = ALL_MODE_LABELS.get(m, "-")
            desc = ALL_MODE_DESCRIPTIONS.get(m, m)
            cells = []
            for a in attacks:
                res = raw.get(a, {}).get(m, {})
                val_str = f"{res.get('mAP50', 0.0):.4f} / {res.get('mAP50-95', 0.0):.4f}"
                cells.append(f"{val_str:^{col_w}}")

            row = table_rows.get(m, {})
            if row.get("summary_status") == "complete":
                ra_str = f"{row['robust_avg_mAP50']:.4f} / {row['robust_avg_mAP50_95']:.4f}"
                wc_str = f"{row['worst_case_mAP50']:.4f} / {row['worst_case_mAP50_95']:.4f}"
            else:
                ra_str = "incomplete"
                wc_str = "incomplete"
            cells.append(f"{ra_str:^{col_w}}")
            cells.append(f"{wc_str:^{col_w}}")

            LOGGER.info(f"{mid:<4} | {m:<15} | {desc:<32} | " + " | ".join(cells))

        LOGGER.info("=" * 115 + "\n")

    @staticmethod
    def _write_table_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        fieldnames: list[str] = []
        for row in rows:
            for k in row:
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: ("" if v is None else v) for k, v in row.items()})

    def export_results(self, summary: dict[str, Any]) -> None:
        """Export all validation outputs (CSV, JSON, branch metrics, weights, runtime, config)."""
        save_dir = Path(self.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # 1. results.json and results.csv
        with open(save_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        self._write_table_csv(save_dir / "results.csv", summary.get("mode_table", []))

        # 2. branch_metrics.csv
        if summary.get("branch_table"):
            self._write_table_csv(save_dir / "branch_metrics.csv", summary["branch_table"])

        # 3. fusion_weights.csv and fusion_weights_summary.json
        if self.save_fusion_weights:
            weight_fields = [
                "image_id",
                "attack",
                "fusion_mode",
                "quality_none",
                "quality_fgd",
                "quality_stn",
                "weight_none",
                "weight_fgd",
                "weight_stn",
            ]
            with open(save_dir / "fusion_weights.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=weight_fields)
                writer.writeheader()
                for row in self._fusion_weight_rows:
                    writer.writerow(row)

            with open(save_dir / "fusion_weights_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary.get("fusion_weights_summary", {}), f, indent=2)

        # 4. attack_diagnostics.json
        attack_diag_payload = {
            "diagnostics": summary.get("attack_diagnostics", {}),
            "attack_evaluation_protocol": self.run_config_metadata.get("attack_evaluation_protocol", {}),
        }
        with open(save_dir / "attack_diagnostics.json", "w", encoding="utf-8") as f:
            json.dump(attack_diag_payload, f, indent=2)

        # 5. runtime_metrics.json
        with open(save_dir / "runtime_metrics.json", "w", encoding="utf-8") as f:
            json.dump(summary.get("runtime_metrics", {}), f, indent=2)

        # 6. config.json
        with open(save_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(summary.get("config", {}), f, indent=2)

        # 7. Optional per-image branch predictions
        if self.save_branch_preds and self._saved_branch_records:
            torch.save(self._saved_branch_records, save_dir / "branch_preds.pt")

        LOGGER.info(f"Exported ensemble validation outputs to {save_dir}")

    def __call__(
        self,
        trainer=None,
        modes: Sequence[str] | str = "fusion_only",
        attacks: Sequence[str] | str = "all",
        seed: int | None = None,
        fusion: Sequence[str] | str = "nms",
    ) -> dict[str, Any]:
        if seed is None:
            if trainer is not None and getattr(getattr(trainer, "args", None), "seed", None) is not None:
                seed = int(trainer.args.seed)
            elif hasattr(self, "args") and getattr(self.args, "seed", None) is not None:
                seed = int(self.args.seed)
            else:
                seed = 0
        return self.evaluate_all(modes=modes, attacks=attacks, seed=int(seed), fusion=fusion)


__all__ = [
    "ALL_MODE_DESCRIPTIONS",
    "ALL_MODE_LABELS",
    "COMPLETE_ROBUST_ATTACKS",
    "EnsembleDefenseValidator",
    "resolve_attacks",
    "resolve_eval_modes",
    "resolve_fusion_modes",
]
