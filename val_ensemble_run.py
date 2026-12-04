# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""CLI runner for Multi-Branch Adaptive Adversarial Defense Validation (E1-E5 + V1-V4)."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import torch

from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.defenses.detection_fusion import (
    BRANCH_ORDER,
    VALID_CONFIDENCE_STRATEGIES,
    VALID_ENSEMBLE_BRANCHES,
    WBF_CONF_TYPES,
    resolve_confidence_strategies,
    resolve_ensemble_branches,
    resolve_fusion_weights,
    resolve_wbf_conf_types,
    validate_confidence_threshold,
    validate_confidence_topk,
)
from ultralytics.defenses.gating_network import compute_file_fingerprint, load_gating_checkpoint
from ultralytics.models.yolo.detect.val_ensemble import (
    EnsembleDefenseValidator,
    expand_fusion_configurations,
    resolve_attacks,
    resolve_eval_modes,
    resolve_fusion_modes,
)
from ultralytics.utils import DEFAULT_CFG, LOGGER
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.torch_utils import select_device
from val_fgd_stn_run import (
    add_shared_eval_args,
    build_attackers_map,
    resolve_models_and_pipeline,
)


def _str_to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: '{value}'")


def parse_args(args=None):
    """Parse CLI options for Multi-Branch Adaptive Adversarial Defense validation."""
    parser = argparse.ArgumentParser(
        description="Multi-Branch Adaptive Adversarial Defense Validation (E1-E5 + V1-V4 Fusion)."
    )
    add_shared_eval_args(parser)

    parser.add_argument(
        "--data",
        default="coco_train_traffic5k_test.yaml",
        help="Dataset YAML file path (default: coco_train_traffic5k_test.yaml).",
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
        help="Dataset evaluation split from YAML (default: val).",
    )
    parser.add_argument(
        "--image_list",
        default=None,
        help="Optional explicit image list (.txt) or directory overriding YAML split for evaluation.",
    )
    parser.add_argument(
        "--modes",
        "--mode",
        nargs="+",
        default=["fusion_only"],
        help=(
            "E1-E5 single/sequential preprocessing modes to report: 'fusion_only' (or 'none_only_fusion', default), "
            "'all' (E1-E5), or any subset of ['none', 'fgd', 'stn', 'fgd_stn', 'stn_fgd']."
        ),
    )

    # Multi-Branch Fusion Settings (V1-V4)
    parser.add_argument(
        "--ensemble_branches",
        nargs="+",
        default=list(BRANCH_ORDER),
        help=(
            "2-5 distinct branches from "
            f"{list(VALID_ENSEMBLE_BRANCHES)} or 'all' for ensemble fusion "
            "(default: none fgd stn)."
        ),
    )
    parser.add_argument(
        "--fusion",
        nargs="+",
        default=["nms"],
        help=(
            "Fusion mode(s) to evaluate: 'all' (V1-V4), 'none' (disable fusion), or subset of "
            "['nms', 'wbf', 'confidence_wbf', 'gating_wbf'] (default: nms)."
        ),
    )
    parser.add_argument(
        "--fusion_weights",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Fixed positive WBF weights matching --ensemble_branches order "
            "(default: equal weights 1.0 for each selected branch)."
        ),
    )
    parser.add_argument(
        "--fusion_nms_iou",
        type=float,
        default=0.6,
        help="Class-aware NMS IoU threshold for V1 fusion (default: 0.6).",
    )
    parser.add_argument(
        "--fusion_wbf_iou",
        type=float,
        default=0.55,
        help="WBF IoU threshold for V2/V3/V4 fusion (default: 0.55).",
    )
    parser.add_argument(
        "--wbf_skip_box_thr",
        type=float,
        default=0.001,
        help="Minimum box score passed into WBF prefiltering (default: 0.001).",
    )
    parser.add_argument(
        "--wbf_conf_type",
        nargs="+",
        default=["avg"],
        help=(
            "Official WBF confidence aggregation method(s): 'all', or one or more of "
            f"{list(WBF_CONF_TYPES)} (default: avg)."
        ),
    )
    parser.add_argument(
        "--confidence_strategy",
        nargs="+",
        default=["mean"],
        help=(
            "V3 confidence weighting strategy/strategies: 'all', or one or more of "
            f"{list(VALID_CONFIDENCE_STRATEGIES)} (default: mean)."
        ),
    )
    parser.add_argument(
        "--confidence_topk",
        type=int,
        default=10,
        help="Positive Top-K detection count for V3 'topk' and 'topk_sum' strategies (default: 10).",
    )
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.25,
        help="Confidence threshold in [0, 1] for V3 'threshold' and 'topk_sum' strategies (default: 0.25).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Adaptive softmax temperature (default: 0.2 for V3; V4 reads checkpoint unless overridden).",
    )
    parser.add_argument(
        "--gating_weights",
        default=None,
        help="Path to trained V4 GatingNetwork checkpoint (weights/best.pt). Required when gating_wbf is enabled.",
    )
    parser.add_argument(
        "--save_branch_preds",
        action="store_true",
        default=False,
        help="Save per-image branch predictions to branch_preds.pt.",
    )
    parser.add_argument(
        "--save_fusion_weights",
        type=_str_to_bool,
        nargs="?",
        const=True,
        default=True,
        help="Save per-image fusion weights CSV and summary JSON (default: True).",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Reproducibility random seed for data sampling and attacks (default: inherited from cfg/default.yaml).",
    )
    parser.add_argument(
        "--project",
        default="runs/val_ensemble",
        help="Project directory for saving validation results (default: runs/val_ensemble).",
    )
    parser.add_argument("--name", default="exp", help="Experiment name (default: exp).")
    parser.add_argument(
        "--save_json",
        action="store_true",
        default=False,
        help="Save raw prediction detections to predictions.json.",
    )

    return parser.parse_args(args)


def _compute_branch_fingerprints(
    args,
    guidance_model: torch.nn.Module,
    attack_model: torch.nn.Module,
) -> dict[str, Any]:
    """Compute SHA-256 fingerprints for loaded detector, FGD, STN, and surrogate checkpoints."""
    fps: dict[str, Any] = {}
    yolo_path = getattr(guidance_model, "pt_path", None) or args.weights
    if yolo_path and Path(str(yolo_path)).is_file():
        fps["yolo"] = compute_file_fingerprint(str(yolo_path))
    if args.fgd_weights and str(args.fgd_weights).strip().lower() not in {"", "none", "false"}:
        fps["fgd"] = compute_file_fingerprint(args.fgd_weights)
    if args.stn_weights and str(args.stn_weights).strip().lower() not in {"", "none", "false"}:
        fps["stn"] = compute_file_fingerprint(args.stn_weights)

    atk_str = str(args.attack_weights).strip() if args.attack_weights is not None else ""
    if atk_str and atk_str.lower() not in {"", "none", "current", "baseline"} and Path(atk_str).is_file():
        fps["attack"] = compute_file_fingerprint(atk_str)
    elif "yolo" in fps:
        fps["attack"] = fps["yolo"]
    return fps


def main(cli_args=None):
    """Execute Multi-Branch Adaptive Adversarial Defense validation."""
    args = parse_args(cli_args)

    eval_modes = resolve_eval_modes(args.modes)
    ensemble_branches = resolve_ensemble_branches(args.ensemble_branches)
    resolved_fusion_weights = resolve_fusion_weights(args.fusion_weights, len(ensemble_branches))
    fusion_modes = resolve_fusion_modes(args.fusion)
    sel_attacks = resolve_attacks(args.attacks)
    wbf_conf_types = resolve_wbf_conf_types(args.wbf_conf_type)
    confidence_strategies = resolve_confidence_strategies(args.confidence_strategy)
    confidence_topk = validate_confidence_topk(args.confidence_topk)
    confidence_threshold = validate_confidence_threshold(args.confidence_threshold)

    if not eval_modes and not fusion_modes:
        raise ValueError("Nothing to evaluate: both --modes and --fusion resolved to empty.")

    if "gating_wbf" in fusion_modes and tuple(ensemble_branches) != BRANCH_ORDER:
        raise ValueError(
            "V4 gating_wbf currently requires ensemble_branches to be exactly: "
            f"{' '.join(BRANCH_ORDER)}, got {' '.join(ensemble_branches)}."
        )

    v3_temp = 0.2 if args.temperature is None else float(args.temperature)
    # Validate and expand fusion configurations up front before loading checkpoints or running attacks
    fusion_configs = expand_fusion_configurations(
        fusion_modes=fusion_modes,
        wbf_conf_types=wbf_conf_types,
        confidence_strategies=confidence_strategies,
        confidence_topk=confidence_topk,
        confidence_threshold=confidence_threshold,
        temperature=v3_temp,
        gating_temperature=v3_temp,
    )

    needed_modes = set(eval_modes) | (set(ensemble_branches) if fusion_modes else set())
    require_fgd = any(m in {"fgd", "fgd_stn", "stn_fgd"} for m in needed_modes)
    require_stn = any(m in {"stn", "fgd_stn", "stn_fgd"} for m in needed_modes)

    # Fail fast before loading dataset or running attacks if V4 gating checkpoint is missing
    if "gating_wbf" in fusion_modes:
        if not args.gating_weights or str(args.gating_weights).strip().lower() in {"", "none", "false"}:
            raise ValueError(
                "Fusion mode 'gating_wbf' (V4) requires --gating_weights. "
                "Provide a trained gating checkpoint or omit 'gating_wbf' (e.g. --fusion nms wbf confidence_wbf)."
            )
        if not Path(args.gating_weights).is_file():
            raise FileNotFoundError(f"Gating checkpoint not found: {args.gating_weights}")

    device = select_device(args.device)

    # 1. Load detector, surrogate, and FGD/STN pipeline (no silent identity fallback!)
    guidance_model, attack_model, pipeline = resolve_models_and_pipeline(
        args,
        device,
        allow_identity_fallback=False,
        require_fgd=require_fgd,
        require_stn=require_stn,
    )
    fingerprints = _compute_branch_fingerprints(args, guidance_model, attack_model)

    # 2. Load and validate V4 GatingNetwork compatibility against loaded branch checkpoints
    gating_network = None
    gating_meta: dict[str, Any] = {}
    if "gating_wbf" in fusion_modes:
        gating_network, gating_meta = load_gating_checkpoint(
            args.gating_weights,
            device=device,
            expected_fingerprints=fingerprints,
            check_fingerprints=True,
        )
        LOGGER.info(f"Loaded and verified V4 GatingNetwork from {args.gating_weights}")

    if "gating_wbf" in fusion_modes:
        v4_temp = float(gating_meta.get("temperature", 0.2)) if args.temperature is None else float(args.temperature)
    else:
        v4_temp = v3_temp

    fusion_configs = expand_fusion_configurations(
        fusion_modes=fusion_modes,
        wbf_conf_types=wbf_conf_types,
        confidence_strategies=confidence_strategies,
        confidence_topk=confidence_topk,
        confidence_threshold=confidence_threshold,
        temperature=v3_temp,
        gating_temperature=v4_temp,
    )

    # 3. Build dataset and dataloader
    data_dict = check_det_dataset(args.data)
    stride = max(int(guidance_model.stride.max()) if hasattr(guidance_model, "stride") else 32, 32)
    imgsz = check_imgsz(args.imgsz, stride=stride)

    dataset_cfg = copy.copy(DEFAULT_CFG)
    dataset_cfg.task = "detect"
    dataset_cfg.imgsz = imgsz
    dataset_cfg.classes = args.classes
    dataset_cfg.rect = False

    if args.image_list:
        candidate = Path(args.image_list)
        if not candidate.exists() and data_dict.get("path"):
            rel_candidate = Path(str(data_dict["path"])) / args.image_list
            if rel_candidate.exists():
                candidate = rel_candidate
        if not candidate.exists():
            raise FileNotFoundError(f"Evaluation image_list not found: {args.image_list}")
        img_path = str(candidate)
    else:
        img_path = data_dict.get(args.split)
        if not img_path:
            raise ValueError(f"Split '{args.split}' not found in dataset definition {args.data}")

    dataset = build_yolo_dataset(
        cfg=dataset_cfg,
        img_path=img_path,
        batch=args.batch,
        data=data_dict,
        mode="val",
        rect=False,
        stride=stride,
    )
    dataloader = build_dataloader(dataset, batch=args.batch, workers=args.workers, shuffle=False)

    # 4. Build attackers
    effective_seed = int(DEFAULT_CFG.seed) if args.seed is None else int(args.seed)
    attackers = build_attackers_map(args, attack_model, imgsz, seed=effective_seed)

    # 5. Prepare output directory and validator
    save_dir = Path(args.project) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    validator_args = {
        "task": "detect",
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "classes": args.classes,
        "imgsz": imgsz,
        "split": args.split,
        "data": args.data,
        "save_json": args.save_json,
    }
    validator = EnsembleDefenseValidator(
        dataloader=dataloader,
        save_dir=save_dir,
        args=validator_args,
    )
    validator.data = data_dict
    validator.device = device
    validator.guidance_model = guidance_model
    validator.attack_model = attack_model
    validator.pipeline = pipeline
    validator.attackers = attackers
    validator.gating_network = gating_network
    validator.gating_meta = gating_meta

    validator.ensemble_branches = tuple(ensemble_branches)
    validator.fusion_weights = resolved_fusion_weights
    validator.fusion_nms_iou = float(args.fusion_nms_iou)
    validator.fusion_wbf_iou = float(args.fusion_wbf_iou)
    validator.wbf_skip_box_thr = float(args.wbf_skip_box_thr)
    validator.wbf_conf_type = wbf_conf_types[0]
    validator.wbf_conf_types = wbf_conf_types
    validator.confidence_strategy = confidence_strategies[0]
    validator.confidence_strategies = confidence_strategies
    validator.confidence_topk = confidence_topk
    validator.confidence_threshold = confidence_threshold
    validator.temperature = v3_temp
    validator.gating_temperature = v4_temp
    validator.save_branch_preds = bool(args.save_branch_preds)
    validator.save_fusion_weights = bool(args.save_fusion_weights)

    atk_str = str(args.attack_weights).strip() if args.attack_weights is not None else ""
    same_surrogate = not atk_str or atk_str.lower() in {"", "none", "current", "baseline"}
    if not same_surrogate and "yolo" in fingerprints and "attack" in fingerprints:
        same_surrogate = fingerprints["yolo"].get("sha256") == fingerprints["attack"].get("sha256")

    active_ens_branches = ensemble_branches if fusion_modes else []
    executed_branches = list(dict.fromkeys([*active_ens_branches, *eval_modes]))

    validator.run_config_metadata = {
        "weights": str(getattr(guidance_model, "pt_path", args.weights)),
        "fgd_weights": str(args.fgd_weights),
        "stn_weights": str(args.stn_weights),
        "attack_weights": str(args.attack_weights),
        "gating_weights": str(args.gating_weights),
        "data": str(args.data),
        "split": str(args.split),
        "image_list": str(args.image_list) if args.image_list else None,
        "classes": args.classes,
        "eval_modes": eval_modes,
        "ensemble_branches": active_ens_branches,
        "num_ensemble_branches": len(active_ens_branches),
        "executed_branches": executed_branches,
        "fusion_modes": fusion_modes,
        "attacks": sel_attacks,
        "imgsz": imgsz,
        "batch": args.batch,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "seed": effective_seed,
        "fusion_weights": list(validator.fusion_weights),
        "fusion_nms_iou": validator.fusion_nms_iou,
        "fusion_wbf_iou": validator.fusion_wbf_iou,
        "wbf_skip_box_thr": validator.wbf_skip_box_thr,
        "wbf_conf_type": wbf_conf_types[0] if len(wbf_conf_types) == 1 else wbf_conf_types,
        "wbf_conf_types": wbf_conf_types,
        "confidence_strategies": confidence_strategies,
        "confidence_topk": confidence_topk,
        "confidence_threshold": confidence_threshold,
        "v3_temperature": v3_temp,
        "v4_temperature": v4_temp,
        "expanded_fusion_configurations": [c.to_dict() for c in fusion_configs],
        "total_fusion_configurations": len(fusion_configs),
        "total_configurations": len(eval_modes) + len(fusion_configs),
        "checkpoint_fingerprints": fingerprints,
        "attack_evaluation_protocol": {
            "surrogate_same_as_guidance": same_surrogate,
            "protocol_description": (
                "Attacks generated against undefended YOLO surrogate matching detector weights and transferred to "
                "the multi-branch defense system (not a cross-architecture black-box attack and not a full adaptive "
                "white-box attack against the ensemble)."
                if same_surrogate
                else "Attacks generated against separately specified surrogate checkpoint and transferred to the "
                "multi-branch defense system (not a full adaptive white-box attack against the ensemble)."
            ),
            "attack_hyperparameters": {
                "worstk": {"k": args.worstk_k, "degrees": args.degrees, "translate": args.translate},
                "pgd": {"eps": args.pgd_eps, "lr": args.pgd_lr, "iters": args.pgd_iters},
                "bim": {"eps": args.bim_eps, "lr": args.bim_lr, "iters": args.bim_iters},
                "mim": {"eps": args.mim_eps, "lr": args.mim_lr, "iters": args.mim_iters, "decay": args.mim_decay},
            },
        },
    }

    return validator.evaluate_all(
        modes=args.modes,
        attacks=args.attacks,
        seed=effective_seed,
        fusion=args.fusion,
        wbf_conf_types=wbf_conf_types,
        confidence_strategies=confidence_strategies,
        confidence_topk=confidence_topk,
        confidence_threshold=confidence_threshold,
        ensemble_branches=ensemble_branches,
        fusion_weights=resolved_fusion_weights,
    )


if __name__ == "__main__":
    main()
