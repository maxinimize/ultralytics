# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""CLI runner for V4 Gating Network feature collection and training."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect.train_gating import (
    build_cache_manifest,
    collect_gating_dataset,
    fit_gating_network,
    load_feature_cache,
    resolve_cache_paths,
    resolve_image_list,
    split_source_images_by_identity,
    verify_split_disjointness,
)
from ultralytics.models.yolo.detect.val_ensemble import resolve_attacks
from ultralytics.utils import DEFAULT_CFG, LOGGER
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.torch_utils import select_device
from val_ensemble_run import _compute_branch_fingerprints
from val_fgd_stn_run import (
    add_shared_eval_args,
    build_attackers_map,
    resolve_models_and_pipeline,
)


def parse_args(args=None):
    """Parse CLI options for V4 Gating Network data collection and training."""
    parser = argparse.ArgumentParser(
        description="V4 Gating Network feature collection and training for Multi-Branch Adaptive Defense."
    )
    add_shared_eval_args(parser)

    parser.add_argument(
        "--data",
        default="coco_train_traffic5k.yaml",
        help="Dataset YAML file path (default: coco_train_traffic5k.yaml).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split, attack generation, and gating MLP training (default: 42).",
    )

    # Stage & Cache
    parser.add_argument(
        "--stage",
        choices=["all", "collect", "fit"],
        default="all",
        help="Execution stage: 'collect' features, 'fit' MLP from cache, or 'all' (default: all).",
    )
    parser.add_argument(
        "--cache",
        default=None,
        help="Feature cache directory or .npz file path (default: <project>/<name>/cache).",
    )

    # Leakage-free image split controls
    parser.add_argument(
        "--train_image_list",
        default=None,
        help="Explicit training image list (.txt) or directory. Defaults to YAML 'train' split.",
    )
    parser.add_argument(
        "--val_image_list",
        default=None,
        help="Explicit gating validation image list (.txt). If unset, splits training images by identity.",
    )
    parser.add_argument(
        "--test_image_list",
        default=None,
        help="Explicit final evaluation test image list (.txt) checked for zero overlap.",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="Validation split fraction by source image identity when --val_image_list is unset (default: 0.2).",
    )

    # MLP Training Hyperparameters
    parser.add_argument("--epochs", type=int, default=50, help="Gating MLP training epochs (default: 50).")
    parser.add_argument("--gating_batch", type=int, default=256, help="Gating MLP batch size (default: 256).")
    parser.add_argument("--lr", type=float, default=0.001, help="AdamW learning rate (default: 0.001).")
    parser.add_argument("--weight_decay", type=float, default=0.0001, help="AdamW weight decay (default: 0.0001).")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience in epochs (default: 10).")
    parser.add_argument(
        "--temperature", type=float, default=0.2, help="Default inference softmax temperature (default: 0.2)."
    )
    parser.add_argument(
        "--quality_conf",
        type=float,
        default=0.25,
        help="Confidence threshold for Localization-aware F1 quality targets (default: 0.25).",
    )
    parser.add_argument(
        "--quality_iou",
        type=float,
        default=0.5,
        help="IoU threshold for Localization-aware F1 quality targets (default: 0.5).",
    )
    parser.add_argument("--resume", default=None, help="Path to gating checkpoint to resume MLP training.")

    # Output
    parser.add_argument(
        "--project",
        default="runs/train_gating",
        help="Project directory for saving gating artifacts (default: runs/train_gating).",
    )
    parser.add_argument("--name", default="exp", help="Experiment name (default: exp).")

    return parser.parse_args(args)


def _resolve_splits(args, data_dict: dict[str, Any]) -> dict[str, Any]:
    """Resolve train, val, and protected test image lists with strict overlap verification."""
    train_source = args.train_image_list or data_dict.get("train")
    if not train_source:
        raise ValueError("No training image list provided and YAML does not define 'train'.")
    train_source_list = resolve_image_list(train_source, data_dict=data_dict)

    if args.val_image_list:
        train_images = train_source_list
        val_images = resolve_image_list(args.val_image_list, data_dict=data_dict)
        val_split_source = "explicit_val_image_list"
    else:
        train_images, val_images = split_source_images_by_identity(
            train_source_list,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        val_split_source = "split_from_train_by_identity"
        LOGGER.info(
            f"No separate --val_image_list provided; split {len(train_source_list)} training images by source image "
            f"identity (seed={args.seed}, val_ratio={args.val_ratio}) into {len(train_images)} train / {len(val_images)} val. "
            "Using gating validation split for early stopping and initial tuning."
        )

    protected_test_images: list[str] = []
    if args.test_image_list:
        protected_test_images.extend(resolve_image_list(args.test_image_list, data_dict=data_dict))
    else:
        yaml_val = data_dict.get("val")
        if yaml_val and "test" in Path(str(yaml_val)).name.lower():
            try:
                protected_test_images.extend(resolve_image_list(yaml_val, data_dict=data_dict))
            except FileNotFoundError:
                pass

    split_info = verify_split_disjointness(
        train_images,
        val_images,
        test_images=protected_test_images or None,
    )
    LOGGER.info(
        f"Verified zero overlap across splits: train={split_info['num_train_images']}, "
        f"val={split_info['num_val_images']}, protected_test={split_info['num_test_images']}."
    )
    return {
        "train_images": train_images,
        "val_images": val_images,
        "test_images": protected_test_images,
        "val_split_source": val_split_source,
        "split_info": split_info,
    }


def main(cli_args=None):
    """Execute V4 Gating Network feature collection and/or training."""
    args = parse_args(cli_args)
    device = select_device(args.device)
    sel_attacks = resolve_attacks(args.attacks)

    # 1. Load frozen detector, surrogate, and FGD/STN pipeline (no silent identity fallback)
    guidance_model, attack_model, pipeline = resolve_models_and_pipeline(
        args,
        device,
        allow_identity_fallback=False,
        require_fgd=True,
        require_stn=True,
    )
    fingerprints = _compute_branch_fingerprints(args, guidance_model, attack_model)

    # 2. Resolve dataset & verify train/val/test isolation
    data_dict = check_det_dataset(args.data)
    stride = max(int(guidance_model.stride.max()) if hasattr(guidance_model, "stride") else 32, 32)
    imgsz = check_imgsz(args.imgsz, stride=stride)
    splits_bundle = _resolve_splits(args, data_dict)

    save_dir = Path(args.project) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)
    npz_path, manifest_path = resolve_cache_paths(args.cache, save_dir)

    attack_hyperparams = {
        "worstk": {"k": args.worstk_k, "degrees": args.degrees, "translate": args.translate},
        "pgd": {"eps": args.pgd_eps, "lr": args.pgd_lr, "iters": args.pgd_iters},
        "bim": {"eps": args.bim_eps, "lr": args.bim_lr, "iters": args.bim_iters},
        "mim": {"eps": args.mim_eps, "lr": args.mim_lr, "iters": args.mim_iters, "decay": args.mim_decay},
    }
    eval_preprocessing = {
        "imgsz": imgsz,
        "rect": False,
        "conf": float(args.conf),
        "iou": float(args.iou),
        "max_det": int(args.max_det),
    }

    manifest = build_cache_manifest(
        dataset_yaml=str(args.data),
        split_info=splits_bundle["split_info"],
        val_ratio=args.val_ratio,
        val_split_source=splits_bundle["val_split_source"],
        checkpoint_fingerprints=fingerprints,
        attacks=sel_attacks,
        attack_hyperparameters=attack_hyperparams,
        eval_preprocessing=eval_preprocessing,
        classes=args.classes,
        seed=args.seed,
        quality_conf=args.quality_conf,
        quality_iou=args.quality_iou,
    )

    dataset_bundle = None
    if args.stage == "fit":
        dataset_bundle = load_feature_cache(npz_path, manifest_path, manifest)
        LOGGER.info(f"Loaded compatible gating feature cache from {npz_path}")
    elif args.stage == "all" and args.cache is not None and (npz_path.exists() or manifest_path.exists()):
        dataset_bundle = load_feature_cache(npz_path, manifest_path, manifest)
        LOGGER.info(f"Reusing compatible gating feature cache from {npz_path}")

    if dataset_bundle is None and args.stage in {"all", "collect"}:
        dataset_cfg = copy.copy(DEFAULT_CFG)
        dataset_cfg.task = "detect"
        dataset_cfg.imgsz = imgsz
        dataset_cfg.classes = args.classes
        dataset_cfg.rect = False

        splits_dir = save_dir / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)
        train_split_txt = splits_dir / "train_images.txt"
        val_split_txt = splits_dir / "val_images.txt"
        train_split_txt.write_text("\n".join(splits_bundle["train_images"]) + "\n", encoding="utf-8")
        val_split_txt.write_text("\n".join(splits_bundle["val_images"]) + "\n", encoding="utf-8")

        train_ds = build_yolo_dataset(
            cfg=dataset_cfg,
            img_path=str(train_split_txt),
            batch=args.batch,
            data=data_dict,
            mode="val",
            rect=False,
            stride=stride,
        )
        val_ds = build_yolo_dataset(
            cfg=dataset_cfg,
            img_path=str(val_split_txt),
            batch=args.batch,
            data=data_dict,
            mode="val",
            rect=False,
            stride=stride,
        )
        train_loader = build_dataloader(train_ds, batch=args.batch, workers=args.workers, shuffle=False)
        val_loader = build_dataloader(val_ds, batch=args.batch, workers=args.workers, shuffle=False)

        attackers = build_attackers_map(args, attack_model, imgsz, seed=int(args.seed))
        validator_args = {
            "task": "detect",
            "conf": args.conf,
            "iou": args.iou,
            "max_det": args.max_det,
            "classes": args.classes,
            "imgsz": imgsz,
            "data": args.data,
        }

        dataset_bundle = collect_gating_dataset(
            guidance_model=guidance_model,
            pipeline=pipeline,
            attack_model=attack_model,
            attackers=attackers,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            attacks=sel_attacks,
            device=device,
            args_cfg=validator_args,
            manifest=manifest,
            npz_path=npz_path,
            manifest_path=manifest_path,
            quality_conf=args.quality_conf,
            quality_iou=args.quality_iou,
            seed=int(args.seed),
        )

    if args.stage == "collect":
        return {"cache_npz": str(npz_path), "cache_manifest": str(manifest_path)}

    assert dataset_bundle is not None
    train_cfg = {
        "weights": str(getattr(guidance_model, "pt_path", args.weights)),
        "fgd_weights": str(args.fgd_weights),
        "stn_weights": str(args.stn_weights),
        "attack_weights": str(args.attack_weights),
        "data": str(args.data),
        "train_image_list": args.train_image_list,
        "val_image_list": args.val_image_list,
        "test_image_list": args.test_image_list,
        "val_ratio": args.val_ratio,
        "val_split_source": splits_bundle["val_split_source"],
        "split_info": splits_bundle["split_info"],
        "attacks": sel_attacks,
        "attack_hyperparameters": attack_hyperparams,
        "eval_preprocessing": eval_preprocessing,
        "classes": args.classes,
        "cache_npz": str(npz_path),
    }

    return fit_gating_network(
        dataset=dataset_bundle,
        save_dir=save_dir,
        device=device,
        epochs=args.epochs,
        batch_size=args.gating_batch,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        temperature=args.temperature,
        quality_conf=args.quality_conf,
        quality_iou=args.quality_iou,
        seed=int(args.seed),
        checkpoint_fingerprints=fingerprints,
        resume=args.resume,
        training_config=train_cfg,
    )


if __name__ == "__main__":
    main()
