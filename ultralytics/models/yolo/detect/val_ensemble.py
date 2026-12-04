# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Multi-Branch Adaptive Adversarial Defense Validator (E1-E9: E1-E5 baselines + V1-V4 fusion)."""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ultralytics.attacks.attack_utils import isolate_rng
from ultralytics.defenses.detection_fusion import (
    BRANCH_ORDER,
    FUSION_DESCRIPTIONS,
    VALID_ENSEMBLE_BRANCHES,
    VALID_FUSION_MODES,
    canonicalize_fusion_mode,
    compute_confidence_weights,
    compute_weights_from_quality,
    fuse_nms,
    fuse_wbf,
    resolve_confidence_strategies,
    resolve_ensemble_branches,
    resolve_fusion_weights,
    resolve_wbf_conf_types,
    sanitize_predictions,
    validate_confidence_threshold,
    validate_confidence_topk,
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


@dataclass(frozen=True)
class FusionConfig:
    """Descriptor for an individual fusion evaluation configuration."""

    key: str
    mode_id: str
    fusion_mode: str
    fusion_config: str
    wbf_conf_type: str | None = None
    confidence_strategy: str | None = None
    confidence_topk: int | None = None
    confidence_threshold: float | None = None
    temperature: float | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize descriptor to a JSON-compatible dictionary."""
        return asdict(self)


def expand_fusion_configurations(
    fusion_modes: Sequence[str] | str | None,
    wbf_conf_types: Sequence[str] | str | None = "avg",
    confidence_strategies: Sequence[str] | str | None = "mean",
    confidence_topk: int = 10,
    confidence_threshold: float = 0.25,
    temperature: float = 0.2,
    gating_temperature: float = 0.2,
) -> list[FusionConfig]:
    """Expand selected V1-V4 fusion modes across WBF conf types and V3 confidence strategies."""
    resolved_fusion = resolve_fusion_modes(fusion_modes)
    resolved_conf_types = resolve_wbf_conf_types(wbf_conf_types)
    resolved_strategies = resolve_confidence_strategies(confidence_strategies)
    topk_i = validate_confidence_topk(confidence_topk)
    thr_f = validate_confidence_threshold(confidence_threshold)

    v3_temp = float(temperature)
    if isinstance(temperature, bool) or not math.isfinite(v3_temp) or v3_temp <= 0.0:
        raise ValueError(f"temperature must be finite and strictly positive, got {temperature}")
    v4_temp = float(gating_temperature)
    if isinstance(gating_temperature, bool) or not math.isfinite(v4_temp) or v4_temp <= 0.0:
        raise ValueError(f"gating_temperature must be finite and strictly positive, got {gating_temperature}")

    if not resolved_fusion:
        return []

    configs: list[FusionConfig] = []
    for f_mode in resolved_fusion:
        if f_mode == "nms":
            configs.append(
                FusionConfig(
                    key="nms",
                    mode_id="E6",
                    fusion_mode="nms",
                    fusion_config="nms",
                    description=FUSION_DESCRIPTIONS["nms"],
                )
            )
        elif f_mode == "wbf":
            n_v2 = len(resolved_conf_types)
            for idx, ct in enumerate(resolved_conf_types, start=1):
                canonical = f"wbf_{ct}"
                key = "wbf" if n_v2 == 1 else canonical
                mode_id = "E7" if n_v2 == 1 else f"E7.{idx}"
                desc = (
                    FUSION_DESCRIPTIONS["wbf"]
                    if (n_v2 == 1 and ct == "avg")
                    else f"{FUSION_DESCRIPTIONS['wbf']} ({ct})"
                )
                configs.append(
                    FusionConfig(
                        key=key,
                        mode_id=mode_id,
                        fusion_mode="wbf",
                        fusion_config=canonical,
                        wbf_conf_type=ct,
                        description=desc,
                    )
                )
        elif f_mode == "confidence_wbf":
            n_v3 = len(resolved_strategies) * len(resolved_conf_types)
            idx = 0
            for strat in resolved_strategies:
                eff_topk = topk_i if strat in {"topk", "topk_sum"} else None
                eff_thr = thr_f if strat in {"threshold", "topk_sum"} else None
                for ct in resolved_conf_types:
                    idx += 1
                    canonical = f"confidence_wbf_{strat}_{ct}"
                    key = "confidence_wbf" if n_v3 == 1 else canonical
                    mode_id = "E8" if n_v3 == 1 else f"E8.{idx}"
                    desc = (
                        FUSION_DESCRIPTIONS["confidence_wbf"]
                        if (n_v3 == 1 and strat == "mean" and ct == "avg")
                        else f"{FUSION_DESCRIPTIONS['confidence_wbf']} ({strat}, {ct})"
                    )
                    configs.append(
                        FusionConfig(
                            key=key,
                            mode_id=mode_id,
                            fusion_mode="confidence_wbf",
                            fusion_config=canonical,
                            wbf_conf_type=ct,
                            confidence_strategy=strat,
                            confidence_topk=eff_topk,
                            confidence_threshold=eff_thr,
                            temperature=v3_temp,
                            description=desc,
                        )
                    )
        elif f_mode == "gating_wbf":
            n_v4 = len(resolved_conf_types)
            for idx, ct in enumerate(resolved_conf_types, start=1):
                canonical = f"gating_wbf_{ct}"
                key = "gating_wbf" if n_v4 == 1 else canonical
                mode_id = "E9" if n_v4 == 1 else f"E9.{idx}"
                desc = (
                    FUSION_DESCRIPTIONS["gating_wbf"]
                    if (n_v4 == 1 and ct == "avg")
                    else f"{FUSION_DESCRIPTIONS['gating_wbf']} ({ct})"
                )
                configs.append(
                    FusionConfig(
                        key=key,
                        mode_id=mode_id,
                        fusion_mode="gating_wbf",
                        fusion_config=canonical,
                        wbf_conf_type=ct,
                        temperature=v4_temp,
                        description=desc,
                    )
                )
        else:
            raise ValueError(f"Unsupported fusion mode: {f_mode}")

    # Guarantee unique identifiers across all expanded configurations
    if len({c.key for c in configs}) != len(configs):
        raise RuntimeError(f"Duplicate fusion configuration keys detected: {[c.key for c in configs]}")
    if len({c.mode_id for c in configs}) != len(configs):
        raise RuntimeError(f"Duplicate fusion mode_ids detected: {[c.mode_id for c in configs]}")
    return configs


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

    Executes the selected ensemble branches sequentially once per batch on identical attacked
    inputs, reuses shared branch predictions across E1-E5 evaluation and V1-V4 fusion without
    duplicate detector forward passes, and evaluates V1 (NMS), V2 (Fixed WBF),
    V3 (Confidence WBF), and V4 (Gating Network WBF).
    """

    def __init__(
        self,
        dataloader=None,
        save_dir: Path | None = None,
        args: dict | None = None,
        _callbacks: dict | None = None,
    ) -> None:
        """Initialize EnsembleDefenseValidator with default V1-V4 fusion parameters."""
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.gating_network: GatingNetwork | None = None
        self.gating_meta: dict[str, Any] = {}

        # Fusion settings (overridden by CLI or caller)
        self.ensemble_branches: Sequence[str] | str | None = None
        self.fusion_weights: Sequence[float] | None = None
        self.fusion_nms_iou: float = 0.6
        self.fusion_wbf_iou: float = 0.55
        self.wbf_skip_box_thr: float = 0.001
        self.wbf_conf_type: str = "avg"
        self.wbf_conf_types: list[str] | str | None = None
        self.confidence_strategy: str = "mean"
        self.confidence_strategies: list[str] | str | None = None
        self.confidence_topk: int = 10
        self.confidence_threshold: float = 0.25
        self.temperature: float = 0.2
        self.gating_temperature: float = 0.2
        self.save_branch_preds: bool = False
        self.save_fusion_weights: bool = True
        self.run_config_metadata: dict[str, Any] = {}

        # Per-run state
        self._active_eval_modes: list[str] = []
        self._active_ensemble_branches: list[str] = list(BRANCH_ORDER)
        self._active_fusion_weights: tuple[float, ...] = (1.0, 1.0, 1.0)
        self._active_executed_branches: list[str] = []
        self._active_fusion_modes: list[str] = []
        self._active_wbf_conf_types: list[str] = ["avg"]
        self._active_confidence_strategies: list[str] = ["mean"]
        self._active_confidence_topk: int = 10
        self._active_confidence_threshold: float = 0.25
        self._active_fusion_configs: list[FusionConfig] = []
        self._active_fusion_config_map: dict[str, FusionConfig] = {}
        self._active_reported_modes: list[str] = []
        self._active_stat_modes: list[str] = []
        self._current_attack: str = "clean"
        self._fusion_weight_rows: list[dict[str, Any]] = []
        self._saved_branch_records: list[dict[str, Any]] = []
        self._runtime_stats: dict[str, Any] = {}

    def _init_runtime_stats(self) -> None:
        """Reset synchronized runtime tracking accumulators."""
        active_v3_strats = list(
            dict.fromkeys(
                cfg.confidence_strategy
                for cfg in self._active_fusion_configs
                if cfg.fusion_mode == "confidence_wbf" and cfg.confidence_strategy is not None
            )
        )
        active_branches = list(self._active_ensemble_branches) if self._active_fusion_configs else []
        extra_modes = [m for m in self._active_eval_modes if m not in active_branches]
        self._runtime_stats = {
            "ensemble_branches": active_branches,
            "num_ensemble_branches": len(active_branches),
            "executed_branches": list(self._active_executed_branches),
            "attack_generation_time_sec": 0.0,
            "fgd_preprocessing_time_sec": 0.0,
            "stn_preprocessing_time_sec": 0.0,
            "stn_unwarp_time_sec": 0.0,
            "per_branch_preprocessing_time_sec": {b: 0.0 for b in active_branches},
            "per_branch_yolo_inference_time_sec": {b: 0.0 for b in active_branches},
            "per_branch_unwarp_time_sec": {b: 0.0 for b in active_branches},
            "per_branch_total_time_sec": {b: 0.0 for b in active_branches},
            "extra_mode_time_sec": {m: 0.0 for m in extra_modes},
            "confidence_weight_time_sec": {s: 0.0 for s in active_v3_strats},
            "fusion_time_sec": {cfg.key: 0.0 for cfg in self._active_fusion_configs},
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

    def _validate_requirements(
        self,
        eval_modes: Sequence[str],
        fusion_modes: Sequence[str],
        ensemble_branches: Sequence[str],
        fusion_weights: Sequence[float] | None,
    ) -> tuple[float, ...]:
        """Fail fast before any attack generation if required modules, weights, or checkpoints are invalid."""
        if not eval_modes and not fusion_modes:
            raise ValueError("Nothing to evaluate: both --modes and --fusion resolved to empty.")

        if self.pipeline is None:
            raise RuntimeError("FGDSTNPipeline must be initialized before EnsembleDefenseValidator evaluation.")
        if self.guidance_model is None:
            raise RuntimeError("guidance_model must be initialized before EnsembleDefenseValidator evaluation.")

        if "gating_wbf" in fusion_modes:
            if tuple(ensemble_branches) != BRANCH_ORDER:
                raise ValueError(
                    "V4 gating_wbf currently requires ensemble_branches to be exactly: "
                    f"{' '.join(BRANCH_ORDER)}, got {' '.join(ensemble_branches)}."
                )
            if self.gating_network is None:
                raise ValueError(
                    "Fusion mode 'gating_wbf' (V4) requires a valid trained gating checkpoint (--gating_weights). "
                    "Provide --gating_weights or run without 'gating_wbf' (e.g. --fusion nms wbf confidence_wbf)."
                )
            if "feature_mean" not in self.gating_meta or "feature_std" not in self.gating_meta:
                raise ValueError("Loaded gating metadata is missing feature_mean or feature_std.")

        resolved_weights = resolve_fusion_weights(fusion_weights, len(ensemble_branches))

        needed_modes = set(eval_modes) | (set(ensemble_branches) if fusion_modes else set())
        needs_fgd = any(m in {"fgd", "fgd_stn", "stn_fgd"} for m in needed_modes)
        needs_stn = any(m in {"stn", "fgd_stn", "stn_fgd"} for m in needed_modes)

        if needs_fgd and self.pipeline.denoiser is None:
            raise RuntimeError("FGD checkpoint/denoiser is required for the requested modes but is missing.")
        if needs_stn and self.pipeline.stn is None:
            raise RuntimeError("STN checkpoint/module is required for the requested modes but is missing.")

        if not math.isfinite(float(self.temperature)) or float(self.temperature) <= 0.0:
            raise ValueError(f"temperature must be finite and strictly positive, got {self.temperature}")
        if not math.isfinite(float(self.gating_temperature)) or float(self.gating_temperature) <= 0.0:
            raise ValueError(f"gating_temperature must be finite and strictly positive, got {self.gating_temperature}")

        return resolved_weights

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

    def _run_selected_branches(
        self,
        att_batch: dict,
        clean_img: torch.Tensor,
        branches: Sequence[str],
    ) -> tuple[dict[str, list[torch.Tensor]], torch.Tensor | None, torch.Tensor | None]:
        """Run selected ensemble branches sequentially once per batch on the shared attacked input."""
        _, _, h, w = att_batch["img"].shape
        gt_matrix = att_batch.get("gt_matrix")
        att_img = att_batch["img"]

        raw_branch_preds: dict[str, list[torch.Tensor]] = {}
        fgd_images: torch.Tensor | None = None
        stn_pred_matrices: torch.Tensor | None = None

        with torch.no_grad():
            for branch in branches:
                img_in = att_img.clone()
                dt_prep = 0.0
                dt_unwarp = 0.0

                if branch == "none":
                    processed_img, pred_matrix = img_in, None
                elif branch in {"fgd", "stn", "fgd_stn", "stn_fgd"}:
                    (processed_img, pred_matrix), dt_prep = self._timed_call(
                        lambda inp=img_in, m=branch: self.pipeline.forward(inp, mode=m)
                    )
                    if branch == "fgd":
                        self._runtime_stats["fgd_preprocessing_time_sec"] += dt_prep
                        fgd_images = processed_img
                    elif branch == "stn":
                        self._runtime_stats["stn_preprocessing_time_sec"] += dt_prep
                        stn_pred_matrices = pred_matrix
                else:
                    raise ValueError(f"Unexpected ensemble branch: {branch}")

                self._runtime_stats["per_branch_preprocessing_time_sec"][branch] += dt_prep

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
                    self._runtime_stats["per_branch_unwarp_time_sec"][branch] += dt_unwarp
                    if branch == "stn":
                        self._runtime_stats["stn_unwarp_time_sec"] += dt_unwarp

                    if gt_matrix is not None and branch in self.mode_diagnostics:
                        g_err = compute_control_points_loss(pred_matrix, gt_matrix, height=h, width=w)
                        self.mode_diagnostics[branch]["geom_error"].append(g_err.item())

                        mask = compute_validity_mask(gt_matrix, pred_matrix, height=h, width=w)
                        r_loss = compute_masked_recon_loss(processed_img, clean_img, mask)
                        self.mode_diagnostics[branch]["masked_recon"].append(r_loss.item())

                self._runtime_stats["per_branch_total_time_sec"][branch] += dt_prep + dt_yolo + dt_unwarp
                raw_branch_preds[branch] = preds

        return raw_branch_preds, fgd_images, stn_pred_matrices

    def _record_fusion_weight_row(
        self,
        image_id: str,
        attack: str,
        cfg: FusionConfig,
        quality: Sequence[float] | None,
        weights: Sequence[float],
        branches: Sequence[str] | None = None,
    ) -> None:
        """Append per-image fusion weight metadata for CSV and summary export."""
        if not self.save_fusion_weights:
            return
        active_branches = list(branches) if branches is not None else list(self._active_ensemble_branches)
        q_map = {b: ("" if quality is None else f"{float(quality[idx]):.6f}") for idx, b in enumerate(active_branches)}
        w_map = {b: float(weights[idx]) for idx, b in enumerate(active_branches)}
        row: dict[str, Any] = {
            "image_id": image_id,
            "attack": attack,
            "fusion_mode": cfg.fusion_mode,
            "fusion_config": cfg.fusion_config,
            "wbf_conf_type": cfg.wbf_conf_type or "",
            "confidence_strategy": cfg.confidence_strategy or "",
            "confidence_topk": "" if cfg.confidence_topk is None else cfg.confidence_topk,
            "confidence_threshold": "" if cfg.confidence_threshold is None else cfg.confidence_threshold,
            "temperature": "" if cfg.temperature is None else cfg.temperature,
            "_config_key": cfg.key,
        }
        for b in VALID_ENSEMBLE_BRANCHES:
            row[f"quality_{b}"] = q_map.get(b, "")
            row[f"weight_{b}"] = w_map.get(b, "")
        self._fusion_weight_rows.append(row)

    def _evaluate_batch_modes(
        self,
        attack: str,
        modes: Sequence[str],
        batch: dict,
        att_batch: dict,
    ) -> None:
        """Evaluate shared ensemble branches, optional E1-E5 modes, and V1-V4 fusion configurations."""
        b_size, _, h, w = att_batch["img"].shape
        im_files = batch.get("im_file")
        image_ids = [
            str(im_files[i]) if isinstance(im_files, (list, tuple)) and i < len(im_files) else f"img_{i}"
            for i in range(b_size)
        ]

        # 1. Run selected ensemble branches once if any fusion configuration is active
        raw_branch_preds: dict[str, list[torch.Tensor]] = {}
        fgd_images: torch.Tensor | None = None
        stn_pred_matrices: torch.Tensor | None = None
        active_branches = self._active_ensemble_branches

        if self._active_fusion_configs:
            raw_branch_preds, fgd_images, stn_pred_matrices = self._run_selected_branches(
                att_batch, batch["clean_img"], active_branches
            )
            for branch in active_branches:
                self.update_mode_metrics(branch, raw_branch_preds[branch], att_batch)

            if self.save_branch_preds:
                for si in range(b_size):
                    self._saved_branch_records.append(
                        {
                            "image_id": image_ids[si],
                            "attack": attack,
                            "branches": {b: raw_branch_preds[b][si].detach().cpu() for b in active_branches},
                        }
                    )

        # 2. Evaluate requested E1-E5 modes, reusing any mode already evaluated in shared branches
        for e_mode in self._active_eval_modes:
            if e_mode in raw_branch_preds:
                continue  # Already evaluated & metrics updated via shared branch pass
            preds, dt_extra = self._timed_call(
                lambda m=e_mode: self._evaluate_single_branch_mode(m, att_batch, batch["clean_img"])[0]
            )
            if e_mode in self._runtime_stats["extra_mode_time_sec"]:
                self._runtime_stats["extra_mode_time_sec"][e_mode] += dt_extra
            self.update_mode_metrics(e_mode, preds, att_batch)

        if not self._active_fusion_configs:
            return

        # 3. Sanitize non-mutating copies once for all fusion configurations & gating feature extraction
        clean_branch_preds: dict[str, list[torch.Tensor]] = {
            b: [
                sanitize_predictions(raw_branch_preds[b][si], height=h, width=w, sort_desc=True) for si in range(b_size)
            ]
            for b in active_branches
        }
        conf_thres = float(getattr(self.args, "conf", 0.001))
        max_det = int(getattr(self.args, "max_det", 300))

        # 4. Precompute V4 gating qualities once per batch if gating_wbf is requested
        gating_qualities: torch.Tensor | None = None
        gating_weights_batch: torch.Tensor | None = None
        if any(cfg.fusion_mode == "gating_wbf" for cfg in self._active_fusion_configs):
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

        # 5. Precompute and cache V3 quality scores and softmax weights once per strategy per image
        quality_cache: dict[str, list[torch.Tensor]] = {}
        weight_cache: dict[str, list[torch.Tensor]] = {}
        active_v3_strategies = list(
            dict.fromkeys(
                cfg.confidence_strategy
                for cfg in self._active_fusion_configs
                if cfg.fusion_mode == "confidence_wbf" and cfg.confidence_strategy is not None
            )
        )
        for strat in active_v3_strategies:

            def _compute_strategy_batch_weights(strategy_name=strat):
                q_list: list[torch.Tensor] = []
                w_list: list[torch.Tensor] = []
                for si in range(b_size):
                    per_img_preds = [clean_branch_preds[b][si] for b in active_branches]
                    wts, qual = compute_confidence_weights(
                        per_img_preds,
                        temperature=self.temperature,
                        strategy=strategy_name,
                        topk=self._active_confidence_topk,
                        confidence_threshold=self._active_confidence_threshold,
                        return_quality=True,
                    )
                    q_list.append(qual)
                    w_list.append(wts)
                return q_list, w_list

            (q_list, w_list), dt_wt = self._timed_call(_compute_strategy_batch_weights)
            self._runtime_stats["confidence_weight_time_sec"][strat] += dt_wt
            quality_cache[strat] = q_list
            weight_cache[strat] = w_list

        # 6. Execute every requested fusion configuration on shared clean branch predictions
        v2_weight_sum = sum(float(w) for w in self._active_fusion_weights)
        v2_norm_weights = [float(w) / v2_weight_sum for w in self._active_fusion_weights]

        for cfg in self._active_fusion_configs:

            def _fuse_batch(fusion_cfg: FusionConfig = cfg):
                out_preds: list[torch.Tensor] = []
                for si in range(b_size):
                    per_img_preds = [clean_branch_preds[b][si] for b in active_branches]
                    if fusion_cfg.fusion_mode == "nms":
                        fused = fuse_nms(
                            per_img_preds,
                            iou_thr=self.fusion_nms_iou,
                            max_det=max_det,
                            conf_thres=0.0,
                            height=h,
                            width=w,
                        )
                    elif fusion_cfg.fusion_mode == "wbf":
                        assert fusion_cfg.wbf_conf_type is not None
                        fused = fuse_wbf(
                            per_img_preds,
                            height=h,
                            width=w,
                            weights=self._active_fusion_weights,
                            iou_thr=self.fusion_wbf_iou,
                            skip_box_thr=self.wbf_skip_box_thr,
                            conf_type=fusion_cfg.wbf_conf_type,
                            max_det=max_det,
                            conf_thres=conf_thres,
                        )
                        self._record_fusion_weight_row(
                            image_ids[si], attack, fusion_cfg, None, v2_norm_weights, active_branches
                        )
                    elif fusion_cfg.fusion_mode == "confidence_wbf":
                        assert fusion_cfg.confidence_strategy is not None and fusion_cfg.wbf_conf_type is not None
                        qual = quality_cache[fusion_cfg.confidence_strategy][si]
                        wts = weight_cache[fusion_cfg.confidence_strategy][si]
                        fused = fuse_wbf(
                            per_img_preds,
                            height=h,
                            width=w,
                            weights=wts.detach().cpu().tolist(),
                            iou_thr=self.fusion_wbf_iou,
                            skip_box_thr=self.wbf_skip_box_thr,
                            conf_type=fusion_cfg.wbf_conf_type,
                            max_det=max_det,
                            conf_thres=conf_thres,
                        )
                        self._record_fusion_weight_row(
                            image_ids[si],
                            attack,
                            fusion_cfg,
                            qual.detach().cpu().tolist(),
                            wts.detach().cpu().tolist(),
                            active_branches,
                        )
                    elif fusion_cfg.fusion_mode == "gating_wbf":
                        assert gating_qualities is not None and gating_weights_batch is not None
                        assert fusion_cfg.wbf_conf_type is not None
                        qual_si = gating_qualities[si]
                        wts_si = gating_weights_batch[si]
                        fused = fuse_wbf(
                            per_img_preds,
                            height=h,
                            width=w,
                            weights=wts_si.detach().cpu().tolist(),
                            iou_thr=self.fusion_wbf_iou,
                            skip_box_thr=self.wbf_skip_box_thr,
                            conf_type=fusion_cfg.wbf_conf_type,
                            max_det=max_det,
                            conf_thres=conf_thres,
                        )
                        self._record_fusion_weight_row(
                            image_ids[si],
                            attack,
                            fusion_cfg,
                            qual_si.detach().cpu().tolist(),
                            wts_si.detach().cpu().tolist(),
                            active_branches,
                        )
                    else:
                        raise ValueError(f"Unsupported fusion mode: {fusion_cfg.fusion_mode}")
                    out_preds.append(fused)
                return out_preds

            fused_batch, dt_fuse = self._timed_call(_fuse_batch)
            self._runtime_stats["fusion_time_sec"][cfg.key] += dt_fuse
            self.update_mode_metrics(cfg.key, fused_batch, att_batch)

    def evaluate_all(
        self,
        modes: Sequence[str] | str = "fusion_only",
        attacks: Sequence[str] | str = "all",
        seed: int = 0,
        fusion: Sequence[str] | str = "nms",
        wbf_conf_types: Sequence[str] | str | None = None,
        confidence_strategies: Sequence[str] | str | None = None,
        confidence_topk: int | None = None,
        confidence_threshold: float | None = None,
        ensemble_branches: Sequence[str] | str | None = None,
        fusion_weights: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Run multi-branch evaluation across selected E1-E5 and V1-V4 fusion configurations."""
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
                wbf_conf_types=wbf_conf_types,
                confidence_strategies=confidence_strategies,
                confidence_topk=confidence_topk,
                confidence_threshold=confidence_threshold,
                ensemble_branches=ensemble_branches,
                fusion_weights=fusion_weights,
            )

    def _execute_ensemble_evaluate_all(
        self,
        modes: Sequence[str] | str = "fusion_only",
        fusion: Sequence[str] | str = "nms",
        attacks: Sequence[str] | str = "all",
        seed: int = 0,
        wbf_conf_types: Sequence[str] | str | None = None,
        confidence_strategies: Sequence[str] | str | None = None,
        confidence_topk: int | None = None,
        confidence_threshold: float | None = None,
        ensemble_branches: Sequence[str] | str | None = None,
        fusion_weights: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        eval_modes = resolve_eval_modes(modes)
        fusion_modes = resolve_fusion_modes(fusion)
        sel_attacks = resolve_attacks(attacks)
        raw_branches = self.ensemble_branches if ensemble_branches is None else ensemble_branches
        resolved_branches = resolve_ensemble_branches(raw_branches)
        raw_weights = self.fusion_weights if fusion_weights is None else fusion_weights

        raw_conf_types = (
            wbf_conf_types
            if wbf_conf_types is not None
            else (self.wbf_conf_types if self.wbf_conf_types is not None else self.wbf_conf_type)
        )
        raw_strategies = (
            confidence_strategies
            if confidence_strategies is not None
            else (self.confidence_strategies if self.confidence_strategies is not None else self.confidence_strategy)
        )
        eff_topk = self.confidence_topk if confidence_topk is None else confidence_topk
        eff_thr = self.confidence_threshold if confidence_threshold is None else confidence_threshold

        resolved_conf_types = resolve_wbf_conf_types(raw_conf_types)
        resolved_strategies = resolve_confidence_strategies(raw_strategies)
        eff_topk_i = validate_confidence_topk(eff_topk)
        eff_thr_f = validate_confidence_threshold(eff_thr)

        resolved_weights = self._validate_requirements(eval_modes, fusion_modes, resolved_branches, raw_weights)

        fusion_configs = expand_fusion_configurations(
            fusion_modes=fusion_modes,
            wbf_conf_types=resolved_conf_types,
            confidence_strategies=resolved_strategies,
            confidence_topk=eff_topk_i,
            confidence_threshold=eff_thr_f,
            temperature=self.temperature,
            gating_temperature=self.gating_temperature,
        )

        self._active_eval_modes = eval_modes
        self._active_ensemble_branches = resolved_branches if fusion_configs else []
        self._active_fusion_weights = resolved_weights
        self._active_executed_branches = list(dict.fromkeys([*self._active_ensemble_branches, *eval_modes]))
        self._active_fusion_modes = fusion_modes
        self._active_wbf_conf_types = resolved_conf_types
        self._active_confidence_strategies = resolved_strategies
        self._active_confidence_topk = eff_topk_i
        self._active_confidence_threshold = eff_thr_f
        self._active_fusion_configs = fusion_configs
        self._active_fusion_config_map = {cfg.key: cfg for cfg in fusion_configs}

        fusion_keys = [cfg.key for cfg in fusion_configs]
        self._active_reported_modes = list(dict.fromkeys([*eval_modes, *fusion_keys]))
        if fusion_configs:
            self._active_stat_modes = list(dict.fromkeys([*self._active_ensemble_branches, *eval_modes, *fusion_keys]))
        else:
            self._active_stat_modes = list(eval_modes)

        self._fusion_weight_rows = []
        self._saved_branch_records = []
        self._init_runtime_stats()

        LOGGER.info("Starting Multi-Branch Adaptive Adversarial Defense Evaluation")
        LOGGER.info(f"Reported E1-E5 Modes: {eval_modes if eval_modes else 'none (fusion_only)'}")
        LOGGER.info(
            f"Ensemble Branches: {self._active_ensemble_branches if self._active_ensemble_branches else 'none'} | "
            f"Executed Branches: {self._active_executed_branches}"
        )
        LOGGER.info(f"Fusion Modes (V1-V4): {fusion_modes if fusion_modes else 'none'}")
        if fusion_configs:
            LOGGER.info(
                f"Fixed Fusion Weights: {list(self._active_fusion_weights)} | "
                f"WBF Conf Types: {resolved_conf_types} | V3 Strategies: {resolved_strategies} "
                f"(topk={eff_topk_i}, thr={eff_thr_f}) | Expanded Fusion Configs: {len(fusion_configs)}"
            )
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
        branch_raw = (
            {a: {b: all_raw_results[a][b] for b in self._active_ensemble_branches} for a in sel_attacks}
            if fusion_configs
            else {}
        )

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
        shared_branch = sum(float(v) for v in rt["per_branch_total_time_sec"].values())
        indiv: dict[str, float] = {}
        standalone: dict[str, float] = {}
        gating_overhead = float(rt["gating_feature_extraction_time_sec"]) + float(
            rt["gating_network_inference_time_sec"]
        )
        for cfg in self._active_fusion_configs:
            wbf_t = float(rt["fusion_time_sec"].get(cfg.key, 0.0))
            weight_t = 0.0
            if cfg.fusion_mode == "confidence_wbf" and cfg.confidence_strategy is not None:
                weight_t = float(rt["confidence_weight_time_sec"].get(cfg.confidence_strategy, 0.0))
            elif cfg.fusion_mode == "gating_wbf":
                weight_t = gating_overhead
            alg_t = wbf_t + weight_t
            indiv[cfg.key] = alg_t
            standalone[cfg.key] = shared_branch + alg_t

        total_weight_overhead = sum(float(v) for v in rt["confidence_weight_time_sec"].values())
        if any(cfg.fusion_mode == "gating_wbf" for cfg in self._active_fusion_configs):
            total_weight_overhead += gating_overhead
        total_fusion_exec = sum(float(rt["fusion_time_sec"].get(cfg.key, 0.0)) for cfg in self._active_fusion_configs)
        total_defense = shared_branch + total_weight_overhead + total_fusion_exec

        rt["shared_inference_runtime_sec"] = shared_branch
        rt["individual_fusion_algorithm_runtime_sec"] = indiv
        rt["standalone_estimated_defense_runtime_sec"] = standalone
        rt["total_defense_inference_time_sec"] = total_defense

    def _build_mode_table(
        self,
        raw_results: dict[str, dict[str, dict[str, float]]],
        modes: Sequence[str],
        attacks: Sequence[str],
        config_map: dict[str, FusionConfig] | None = None,
    ) -> list[dict[str, Any]]:
        """Build mode summary rows with complete-only Robust Average and Worst-case mAP."""
        is_complete = all(a in attacks for a in COMPLETE_ROBUST_ATTACKS)
        rows: list[dict[str, Any]] = []
        for m in modes:
            cfg = config_map.get(m) if config_map else None
            if cfg is not None:
                row: dict[str, Any] = {
                    "mode_id": cfg.mode_id,
                    "mode": cfg.key,
                    "ensemble_branches": " ".join(self._active_ensemble_branches),
                    "fusion_mode": cfg.fusion_mode,
                    "fusion_config": cfg.fusion_config,
                    "wbf_conf_type": cfg.wbf_conf_type,
                    "confidence_strategy": cfg.confidence_strategy,
                    "confidence_topk": cfg.confidence_topk,
                    "confidence_threshold": cfg.confidence_threshold,
                    "temperature": cfg.temperature,
                    "description": cfg.description,
                    "summary_status": "complete" if is_complete else "incomplete",
                }
            else:
                row = {
                    "mode_id": ALL_MODE_LABELS.get(m, m),
                    "mode": m,
                    "ensemble_branches": None,
                    "fusion_mode": None,
                    "fusion_config": None,
                    "wbf_conf_type": None,
                    "confidence_strategy": None,
                    "confidence_topk": None,
                    "confidence_threshold": None,
                    "temperature": None,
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

    @staticmethod
    def _aggregate_weight_rows(rows: list[dict[str, Any]], branches: Sequence[str]) -> dict[str, Any]:
        """Compute mean, std, min, max weight (and optional quality) stats for active fusion branches."""
        active = list(branches)
        w_arr = np.array([[float(r[f"weight_{b}"]) for b in active] for r in rows], dtype=np.float64)
        entry: dict[str, Any] = {
            "num_images": len(rows),
            "weights": {
                b: {
                    "mean": float(w_arr[:, idx].mean()),
                    "std": float(w_arr[:, idx].std(ddof=0)),
                    "min": float(w_arr[:, idx].min()),
                    "max": float(w_arr[:, idx].max()),
                }
                for idx, b in enumerate(active)
            },
        }
        if active and rows[0][f"quality_{active[0]}"] != "":
            q_arr = np.array(
                [[float(r[f"quality_{b}"]) for b in active] for r in rows],
                dtype=np.float64,
            )
            entry["qualities"] = {
                b: {
                    "mean": float(q_arr[:, idx].mean()),
                    "std": float(q_arr[:, idx].std(ddof=0)),
                    "min": float(q_arr[:, idx].min()),
                    "max": float(q_arr[:, idx].max()),
                }
                for idx, b in enumerate(active)
            }
        return entry

    def _compute_fusion_weights_summary(self) -> dict[str, Any]:
        """Aggregate branch weight stats by attack, fusion config, confidence strategy, and WBF conf type."""
        if not self._fusion_weight_rows:
            return {
                "by_attack_and_config": {},
                "by_fusion_config": {},
                "by_confidence_strategy": {},
                "by_wbf_conf_type": {},
            }

        active_branches = list(self._active_ensemble_branches)
        by_attack_and_config: dict[str, dict[str, Any]] = {}
        grouped_ac: dict[tuple[str, str], list[dict[str, Any]]] = {}
        grouped_cfg: dict[str, list[dict[str, Any]]] = {}
        grouped_strat: dict[str, list[dict[str, Any]]] = {}
        grouped_ct: dict[tuple[str, str], list[dict[str, Any]]] = {}

        for r in self._fusion_weight_rows:
            cfg_key = r["_config_key"]
            grouped_ac.setdefault((r["attack"], cfg_key), []).append(r)
            grouped_cfg.setdefault(cfg_key, []).append(r)
            if r["confidence_strategy"]:
                grouped_strat.setdefault(r["confidence_strategy"], []).append(r)
            if r["wbf_conf_type"]:
                grouped_ct.setdefault((r["wbf_conf_type"], cfg_key), []).append(r)

        def _cfg_meta(sample_row: dict[str, Any]) -> dict[str, Any]:
            return {
                "fusion_mode": sample_row["fusion_mode"],
                "fusion_config": sample_row["fusion_config"],
                "wbf_conf_type": sample_row["wbf_conf_type"] or None,
                "confidence_strategy": sample_row["confidence_strategy"] or None,
                "confidence_topk": None if sample_row["confidence_topk"] == "" else sample_row["confidence_topk"],
                "confidence_threshold": (
                    None if sample_row["confidence_threshold"] == "" else sample_row["confidence_threshold"]
                ),
                "temperature": None if sample_row["temperature"] == "" else sample_row["temperature"],
            }

        for (attack, cfg_key), rows in grouped_ac.items():
            entry = {**_cfg_meta(rows[0]), **self._aggregate_weight_rows(rows, active_branches)}
            by_attack_and_config.setdefault(attack, {})[cfg_key] = entry

        by_fusion_config: dict[str, Any] = {}
        for cfg_key, rows in grouped_cfg.items():
            per_atk: dict[str, Any] = {}
            for r in rows:
                per_atk.setdefault(r["attack"], []).append(r)
            by_fusion_config[cfg_key] = {
                **_cfg_meta(rows[0]),
                **self._aggregate_weight_rows(rows, active_branches),
                "by_attack": {a: self._aggregate_weight_rows(arows, active_branches) for a, arows in per_atk.items()},
            }

        by_confidence_strategy: dict[str, Any] = {}
        for strat, rows in grouped_strat.items():
            # Deduplicate across WBF conf types (same strategy shares identical weights/qualities per image)
            first_ct = rows[0]["wbf_conf_type"]
            dedup_rows = [r for r in rows if r["wbf_conf_type"] == first_ct]
            per_atk_strat: dict[str, list[dict[str, Any]]] = {}
            for r in dedup_rows:
                per_atk_strat.setdefault(r["attack"], []).append(r)
            sample = dedup_rows[0]
            by_confidence_strategy[strat] = {
                "confidence_strategy": strat,
                "confidence_topk": None if sample["confidence_topk"] == "" else sample["confidence_topk"],
                "confidence_threshold": None
                if sample["confidence_threshold"] == ""
                else sample["confidence_threshold"],
                "temperature": None if sample["temperature"] == "" else sample["temperature"],
                **self._aggregate_weight_rows(dedup_rows, active_branches),
                "by_attack": {
                    a: self._aggregate_weight_rows(arows, active_branches) for a, arows in per_atk_strat.items()
                },
            }

        by_wbf_conf_type: dict[str, dict[str, Any]] = {}
        for (ct, cfg_key), rows in grouped_ct.items():
            per_atk_ct: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                per_atk_ct.setdefault(r["attack"], []).append(r)
            by_wbf_conf_type.setdefault(ct, {})[cfg_key] = {
                **_cfg_meta(rows[0]),
                **self._aggregate_weight_rows(rows, active_branches),
                "by_attack": {
                    a: self._aggregate_weight_rows(arows, active_branches) for a, arows in per_atk_ct.items()
                },
            }

        return {
            "ensemble_branches": active_branches,
            "by_attack_and_config": by_attack_and_config,
            "by_fusion_config": by_fusion_config,
            "by_confidence_strategy": by_confidence_strategy,
            "by_wbf_conf_type": by_wbf_conf_type,
        }

    def build_ensemble_summary(
        self,
        raw_results: dict[str, dict[str, dict[str, float]]],
        modes: list[str],
        attacks: list[str],
        branch_results: dict[str, dict[str, dict[str, float]]] | None = None,
    ) -> dict[str, Any]:
        """Build consolidated E1-E9 summary with robust averages, branch metrics, weights, and runtime."""
        mode_table = self._build_mode_table(raw_results, modes, attacks, config_map=self._active_fusion_config_map)
        branch_table = (
            self._build_mode_table(branch_results, list(self._active_ensemble_branches), attacks)
            if branch_results
            else []
        )

        flat_results: dict[str, float] = {}
        for a in attacks:
            for m in modes:
                m_res = raw_results.get(a, {}).get(m, {})
                flat_results[f"{a}/{m}/mAP50"] = m_res.get("mAP50", 0.0)
                flat_results[f"{a}/{m}/mAP50-95"] = m_res.get("mAP50-95", 0.0)

        config_payload = dict(self.run_config_metadata)
        config_payload.setdefault("eval_modes", list(self._active_eval_modes))
        config_payload["ensemble_branches"] = list(self._active_ensemble_branches)
        config_payload["num_ensemble_branches"] = len(self._active_ensemble_branches)
        config_payload["executed_branches"] = list(self._active_executed_branches)
        config_payload["fusion_weights"] = list(self._active_fusion_weights)
        config_payload.setdefault("fusion_modes", list(self._active_fusion_modes))
        config_payload["wbf_conf_types"] = list(self._active_wbf_conf_types)
        config_payload["confidence_strategies"] = list(self._active_confidence_strategies)
        config_payload["confidence_topk"] = int(self._active_confidence_topk)
        config_payload["confidence_threshold"] = float(self._active_confidence_threshold)
        config_payload["v3_temperature"] = float(self.temperature)
        config_payload["v4_temperature"] = float(self.gating_temperature)
        config_payload["expanded_fusion_configurations"] = [c.to_dict() for c in self._active_fusion_configs]
        config_payload["total_fusion_configurations"] = len(self._active_fusion_configs)
        config_payload["total_configurations"] = len(self._active_reported_modes)

        return {
            "modes": modes,
            "attacks": attacks,
            "ensemble_branches": list(self._active_ensemble_branches),
            "num_ensemble_branches": len(self._active_ensemble_branches),
            "executed_branches": list(self._active_executed_branches),
            "fusion_weights": list(self._active_fusion_weights),
            "summary_status": "complete" if all(a in attacks for a in COMPLETE_ROBUST_ATTACKS) else "incomplete",
            "raw_results": raw_results,
            "mode_table": mode_table,
            "branch_results": branch_results or {},
            "branch_table": branch_table,
            "flat_results": flat_results,
            "fusion_configurations": [c.to_dict() for c in self._active_fusion_configs],
            "attack_diagnostics": getattr(self, "attack_diagnostics", {}),
            "fusion_weights_summary": self._compute_fusion_weights_summary(),
            "runtime_metrics": self._runtime_stats,
            "config": config_payload,
        }

    def print_summary_table(self, summary: dict[str, Any]) -> None:
        """Log formatted E1-E9 ASCII comparison table."""
        modes = summary["modes"]
        attacks = summary["attacks"]
        raw = summary["raw_results"]
        table_rows = {r["mode"]: r for r in summary.get("mode_table", [])}

        id_w = max(4, max((len(str(r.get("mode_id", ""))) for r in table_rows.values()), default=4))
        mode_w = max(15, max((len(m) for m in modes), default=15))
        desc_w = max(32, max((len(str(r.get("description", ""))) for r in table_rows.values()), default=32))
        col_w = 17
        cols = [a.upper() for a in attacks] + ["ROBUST AVG", "WORST CASE"]
        header = f"{'ID':<{id_w}} | {'Mode':<{mode_w}} | {'Description':<{desc_w}} | " + " | ".join(
            f"{c:^{col_w}}" for c in cols
        )
        sep_w = max(115, len(header))

        LOGGER.info("\n" + "=" * sep_w)
        LOGGER.info("MULTI-BRANCH ADAPTIVE ADVERSARIAL DEFENSE RESULTS (mAP50 / mAP50-95)")
        LOGGER.info("=" * sep_w)
        LOGGER.info(header)
        LOGGER.info("-" * len(header))

        for m in modes:
            row = table_rows.get(m, {})
            mid = str(row.get("mode_id", ALL_MODE_LABELS.get(m, "-")))
            desc = str(row.get("description", ALL_MODE_DESCRIPTIONS.get(m, m)))
            cells = []
            for a in attacks:
                res = raw.get(a, {}).get(m, {})
                val_str = f"{res.get('mAP50', 0.0):.4f} / {res.get('mAP50-95', 0.0):.4f}"
                cells.append(f"{val_str:^{col_w}}")

            if row.get("summary_status") == "complete":
                ra_str = f"{row['robust_avg_mAP50']:.4f} / {row['robust_avg_mAP50_95']:.4f}"
                wc_str = f"{row['worst_case_mAP50']:.4f} / {row['worst_case_mAP50_95']:.4f}"
            else:
                ra_str = "incomplete"
                wc_str = "incomplete"
            cells.append(f"{ra_str:^{col_w}}")
            cells.append(f"{wc_str:^{col_w}}")

            LOGGER.info(f"{mid:<{id_w}} | {m:<{mode_w}} | {desc:<{desc_w}} | " + " | ".join(cells))

        LOGGER.info("=" * sep_w + "\n")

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
                "fusion_config",
                "wbf_conf_type",
                "confidence_strategy",
                "confidence_topk",
                "confidence_threshold",
                "temperature",
                *[f"quality_{b}" for b in VALID_ENSEMBLE_BRANCHES],
                *[f"weight_{b}" for b in VALID_ENSEMBLE_BRANCHES],
            ]
            with open(save_dir / "fusion_weights.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=weight_fields, extrasaction="ignore")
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
        wbf_conf_types: Sequence[str] | str | None = None,
        confidence_strategies: Sequence[str] | str | None = None,
        confidence_topk: int | None = None,
        confidence_threshold: float | None = None,
        ensemble_branches: Sequence[str] | str | None = None,
        fusion_weights: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Run multi-branch ensemble defense evaluation using trainer or validator seed."""
        if seed is None:
            if trainer is not None and getattr(getattr(trainer, "args", None), "seed", None) is not None:
                seed = int(trainer.args.seed)
            elif hasattr(self, "args") and getattr(self.args, "seed", None) is not None:
                seed = int(self.args.seed)
            else:
                seed = 0
        return self.evaluate_all(
            modes=modes,
            attacks=attacks,
            seed=int(seed),
            fusion=fusion,
            wbf_conf_types=wbf_conf_types,
            confidence_strategies=confidence_strategies,
            confidence_topk=confidence_topk,
            confidence_threshold=confidence_threshold,
            ensemble_branches=ensemble_branches,
            fusion_weights=fusion_weights,
        )


__all__ = [
    "ALL_MODE_DESCRIPTIONS",
    "ALL_MODE_LABELS",
    "COMPLETE_ROBUST_ATTACKS",
    "EnsembleDefenseValidator",
    "FusionConfig",
    "expand_fusion_configurations",
    "resolve_attacks",
    "resolve_confidence_strategies",
    "resolve_ensemble_branches",
    "resolve_eval_modes",
    "resolve_fusion_modes",
    "resolve_fusion_weights",
    "resolve_wbf_conf_types",
]
