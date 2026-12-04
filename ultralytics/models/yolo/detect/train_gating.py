# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Training data collection, cache validation, leakage guards, and MLP fitting for V4 Gating Network."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ultralytics.attacks.attack_bridge import validate_batch_annotations
from ultralytics.attacks.attack_utils import isolate_rng
from ultralytics.data.utils import IMG_FORMATS
from ultralytics.defenses.detection_fusion import BRANCH_ORDER, sanitize_predictions
from ultralytics.defenses.fgd_stn_pipeline import FGDSTNPipeline
from ultralytics.defenses.gating_network import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    GATING_HIDDEN_DIMS,
    GATING_INPUT_DIM,
    STN_AFFINE_CONVENTION,
    GatingNetwork,
    compute_feature_stats,
    compute_quality_targets,
    extract_gating_features,
    normalize_features,
    save_gating_checkpoint,
    validate_gating_checkpoint_compatibility,
)
from ultralytics.models.yolo.detect.val_fgd_stn import UnifiedFGDSTNValidator
from ultralytics.utils import LOGGER, TQDM, ops
from ultralytics.utils.patches import torch_load


def canonical_image_key(path_str: str) -> str:
    """Return a staging-invariant canonical image identifier for overlap checking and grouping."""
    norm = str(path_str).replace("\\", "/")
    marker = "/images/"
    if marker in norm:
        return "images/" + norm.split(marker, 1)[1]
    if norm.startswith("images/"):
        return norm
    if norm.startswith("./images/"):
        return norm[2:]
    return Path(path_str).expanduser().resolve().as_posix()


def hash_image_keys(keys: Iterable[str]) -> str:
    """Compute a deterministic SHA-256 digest over a sorted unique set of canonical image keys."""
    unique_sorted = sorted(set(keys))
    payload = "\n".join(unique_sorted).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve_image_list(
    source: str | Path | Sequence[str],
    data_dict: Mapping[str, Any] | None = None,
) -> list[str]:
    """Resolve a dataset split entry, .txt list, directory, or path sequence to unique sorted image paths."""
    if isinstance(source, (list, tuple)):
        raw_items = [str(x) for x in source]
        im_files = sorted(
            dict.fromkeys(str(Path(x)) for x in raw_items if x.rpartition(".")[-1].lower() in IMG_FORMATS)
        )
        if not im_files:
            raise FileNotFoundError(f"No valid image files found in provided list: {source}")
        return im_files

    src_path = Path(str(source))
    if not src_path.exists() and data_dict and data_dict.get("path"):
        candidate = Path(str(data_dict["path"])) / str(source)
        if candidate.exists():
            src_path = candidate

    if not src_path.exists():
        raise FileNotFoundError(f"Image list or directory not found: {source}")

    files: list[str] = []
    if src_path.is_dir():
        for root, _, names in os.walk(src_path):
            for name in names:
                if name.rpartition(".")[-1].lower() in IMG_FORMATS:
                    files.append(str(Path(root) / name))
    elif src_path.is_file():
        parent = str(src_path.parent) + os.sep
        with open(src_path, encoding="utf-8") as f:
            for line in f:
                entry = line.strip()
                if not entry:
                    continue
                if entry.startswith("./"):
                    entry = entry.replace("./", parent, 1)
                elif not Path(entry).is_absolute():
                    entry = str(src_path.parent / entry)
                if entry.rpartition(".")[-1].lower() in IMG_FORMATS:
                    files.append(entry.replace("/", os.sep))

    im_files = sorted(dict.fromkeys(files))
    if not im_files:
        raise FileNotFoundError(f"No images found in {src_path}")
    return im_files


def split_source_images_by_identity(
    image_paths: Sequence[str],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Deterministically split unique source images into train and val lists by image identity."""
    if not (0.0 < float(val_ratio) < 1.0):
        raise ValueError(f"val_ratio must be strictly in (0, 1), got {val_ratio}")

    by_key: dict[str, str] = {}
    for p in image_paths:
        key = canonical_image_key(p)
        by_key.setdefault(key, p)

    unique_keys = sorted(by_key.keys())
    n_total = len(unique_keys)
    if n_total < 2:
        raise ValueError(f"Need at least 2 unique source images to perform train/val split, got {n_total}")

    rng = random.Random(int(seed))
    rng.shuffle(unique_keys)

    n_val = max(1, round(n_total * float(val_ratio)))
    if n_val >= n_total:
        n_val = n_total - 1

    val_keys = set(unique_keys[:n_val])
    train_images = sorted(by_key[k] for k in unique_keys if k not in val_keys)
    val_images = sorted(by_key[k] for k in unique_keys if k in val_keys)
    return train_images, val_images


def verify_split_disjointness(
    train_images: Sequence[str],
    val_images: Sequence[str],
    test_images: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Assert zero source-image overlap across train, validation, and test splits."""
    train_keys = {canonical_image_key(p) for p in train_images}
    val_keys = {canonical_image_key(p) for p in val_images}
    test_keys = {canonical_image_key(p) for p in test_images} if test_images else set()

    tv_overlap = sorted(train_keys & val_keys)
    if tv_overlap:
        raise ValueError(
            f"Data leakage detected: {len(tv_overlap)} source image(s) overlap between gating train and val splits "
            f"(first few: {tv_overlap[:5]})."
        )

    tt_overlap = sorted(train_keys & test_keys)
    if tt_overlap:
        raise ValueError(
            f"Data leakage detected: {len(tt_overlap)} source image(s) overlap between gating train and test splits "
            f"(first few: {tt_overlap[:5]})."
        )

    vt_overlap = sorted(val_keys & test_keys)
    if vt_overlap:
        raise ValueError(
            f"Data leakage detected: {len(vt_overlap)} source image(s) overlap between gating val and test splits "
            f"(first few: {vt_overlap[:5]})."
        )

    return {
        "num_train_images": len(train_keys),
        "num_val_images": len(val_keys),
        "num_test_images": len(test_keys),
        "train_image_ids_hash": hash_image_keys(train_keys),
        "val_image_ids_hash": hash_image_keys(val_keys),
        "test_image_ids_hash": hash_image_keys(test_keys),
        "train_val_overlap": 0,
        "train_test_overlap": 0,
        "val_test_overlap": 0,
    }


def _extract_gt_for_image(
    att_batch: Mapping[str, Any],
    image_idx: int,
    height: int,
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract pixel-space [M, 4] xyxy GT boxes and [M] class IDs for one image in an attacked batch."""
    if (
        "cls" in att_batch
        and att_batch["cls"].shape[0] > 0
        and "batch_idx" in att_batch
        and att_batch["cls"].shape[0] == att_batch["batch_idx"].shape[0]
    ):
        bi = att_batch["batch_idx"].squeeze(-1) if att_batch["batch_idx"].ndim > 1 else att_batch["batch_idx"]
        mask = bi == image_idx
        cls = att_batch["cls"][mask]
        cls = cls.squeeze(-1) if cls.ndim > 1 else cls
        bboxes = att_batch["bboxes"][mask]
    else:
        return torch.zeros((0, 4), device=device, dtype=torch.float32), torch.zeros(
            (0,), device=device, dtype=torch.float32
        )

    if bboxes.numel() == 0:
        return torch.zeros((0, 4), device=device, dtype=torch.float32), torch.zeros(
            (0,), device=device, dtype=torch.float32
        )

    tbox = ops.xywh2xyxy(bboxes.float())
    scale = torch.tensor([float(width), float(height), float(width), float(height)], device=device, dtype=torch.float32)
    tbox = tbox * scale
    return tbox, cls.float()


def resolve_cache_paths(cache_arg: str | Path | None, save_dir: Path) -> tuple[Path, Path]:
    """Resolve cache (features.npz, manifest.json) file paths."""
    if cache_arg is None or str(cache_arg).strip() == "":
        cache_dir = save_dir / "cache"
        return cache_dir / "features.npz", cache_dir / "manifest.json"

    p = Path(cache_arg)
    if p.suffix == ".npz":
        return p, p.with_name("manifest.json")
    return p / "features.npz", p / "manifest.json"


def build_cache_manifest(
    *,
    dataset_yaml: str,
    split_info: Mapping[str, Any],
    val_ratio: float,
    val_split_source: str,
    checkpoint_fingerprints: Mapping[str, Any],
    attacks: Sequence[str],
    attack_hyperparameters: Mapping[str, Any],
    eval_preprocessing: Mapping[str, Any],
    classes: Sequence[int] | None,
    seed: int,
    quality_conf: float,
    quality_iou: float,
    collection_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compatibility manifest describing how the gating feature cache was generated."""
    return {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "branch_order": list(BRANCH_ORDER),
        "stn_affine_convention": STN_AFFINE_CONVENTION,
        "dataset_yaml": str(dataset_yaml),
        "split_info": dict(split_info),
        "val_ratio": float(val_ratio),
        "val_split_source": str(val_split_source),
        "checkpoint_fingerprints": dict(checkpoint_fingerprints),
        "attacks": list(attacks),
        "attack_hyperparameters": dict(attack_hyperparameters),
        "eval_preprocessing": dict(eval_preprocessing),
        "classes": list(classes) if classes is not None else None,
        "seed": int(seed),
        "quality_conf": float(quality_conf),
        "quality_iou": float(quality_iou),
        "collection_stats": dict(collection_stats or {}),
    }


def validate_cache_manifest(
    saved_manifest: Mapping[str, Any],
    expected_manifest: Mapping[str, Any],
) -> None:
    """Validate that a cached feature manifest exactly matches current models, data, and attack settings."""
    strict_keys = (
        "feature_schema_version",
        "feature_names",
        "branch_order",
        "stn_affine_convention",
        "split_info",
        "checkpoint_fingerprints",
        "attacks",
        "attack_hyperparameters",
        "eval_preprocessing",
        "classes",
        "seed",
        "quality_conf",
        "quality_iou",
    )
    for k in strict_keys:
        if saved_manifest.get(k) != expected_manifest.get(k):
            raise ValueError(
                f"Feature cache incompatibility on '{k}': cached={saved_manifest.get(k)!r}, "
                f"expected={expected_manifest.get(k)!r}. Refusing to reuse stale gating feature cache."
            )


def load_feature_cache(
    npz_path: Path,
    manifest_path: Path,
    expected_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Load and verify compatibility of a saved feature cache (.npz + manifest.json)."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Gating feature cache file not found: {npz_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Gating cache manifest not found: {manifest_path}")

    with open(manifest_path, encoding="utf-8") as f:
        saved_manifest = json.load(f)

    validate_cache_manifest(saved_manifest, expected_manifest)

    with np.load(npz_path, allow_pickle=False) as data:
        features = torch.from_numpy(data["features"].astype(np.float32))
        quality_targets = torch.from_numpy(data["quality_targets"].astype(np.float32))
        image_ids = data["image_ids"].tolist()
        attacks = data["attacks"].tolist()
        splits = data["splits"].tolist()

    if features.ndim != 2 or features.shape[1] != GATING_INPUT_DIM:
        raise ValueError(f"Corrupted cache features shape {tuple(features.shape)}, expected [N, {GATING_INPUT_DIM}]")
    if quality_targets.ndim != 2 or quality_targets.shape != (features.shape[0], 3):
        raise ValueError(f"Corrupted cache quality_targets shape {tuple(quality_targets.shape)}")
    if not (torch.isfinite(features).all() and torch.isfinite(quality_targets).all()):
        raise ValueError("Cached features or quality_targets contain non-finite values.")

    return {
        "features": features,
        "quality_targets": quality_targets,
        "image_ids": image_ids,
        "attacks": attacks,
        "splits": splits,
        "manifest": saved_manifest,
    }


def collect_gating_dataset(
    *,
    guidance_model: torch.nn.Module,
    pipeline: FGDSTNPipeline,
    attack_model: torch.nn.Module,
    attackers: Mapping[str, Any],
    train_dataloader: Any,
    val_dataloader: Any,
    attacks: Sequence[str],
    device: torch.device,
    args_cfg: Mapping[str, Any],
    manifest: dict[str, Any],
    npz_path: Path,
    manifest_path: Path,
    quality_conf: float = 0.25,
    quality_iou: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Collect 30-dim gating features and F1 quality targets across splits and attacks."""
    if pipeline.denoiser is None or pipeline.stn is None:
        raise RuntimeError("Both FGD denoiser and STN modules must be loaded to collect gating features.")

    guidance_model.eval().requires_grad_(False)
    pipeline.denoiser.eval().requires_grad_(False)
    pipeline.stn.eval().requires_grad_(False)

    helper_validator = UnifiedFGDSTNValidator(dataloader=train_dataloader, args=dict(args_cfg))
    helper_validator.device = device
    helper_validator.guidance_model = guidance_model
    helper_validator.attack_model = attack_model
    helper_validator.pipeline = pipeline
    helper_validator.attackers = dict(attackers)

    eval_classes = args_cfg.get("classes")

    all_features: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_image_ids: list[str] = []
    all_attacks: list[str] = []
    all_splits: list[str] = []
    collection_stats: dict[str, Any] = {"train": {}, "val": {}}

    for split_name, loader in (("train", train_dataloader), ("val", val_dataloader)):
        helper_validator.dataloader = loader
        for attack in attacks:
            atks = list(attackers.values())
            skipped_no_target = 0
            collected_count = 0
            seen_count = 0

            with isolate_rng(seed=int(seed), attackers=atks, dataloader=loader):
                helper_validator._verify_attack_ready(attack, seed=int(seed))
                bar = TQDM(loader, desc=f"Collecting [{split_name}/{attack.upper()}]", total=len(loader))

                for batch_i, raw_batch in enumerate(bar):
                    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in raw_batch.items()}
                    batch["img"] = batch["img"].float() / 255.0
                    batch["clean_img"] = batch["img"].clone()
                    b_size = int(batch["img"].shape[0])
                    seen_count += b_size

                    has_targets = validate_batch_annotations(batch, b_size, classes=eval_classes)
                    att_batch = helper_validator.generate_attacked_batch(
                        attack, batch, batch_i=batch_i, return_stats=False
                    )

                    _, _, h, w = att_batch["img"].shape
                    att_img = att_batch["img"]
                    im_files = batch.get("im_file")

                    with torch.no_grad():
                        # Branch 1: none
                        preds_none = helper_validator.postprocess(guidance_model(att_img.clone(), augment=False))

                        # Branch 2: fgd
                        fgd_imgs, _ = pipeline.forward(att_img.clone(), mode="fgd")
                        preds_fgd = helper_validator.postprocess(guidance_model(fgd_imgs, augment=False))

                        # Branch 3: stn + unwarp back to attacked canvas
                        stn_imgs, pred_matrices = pipeline.forward(att_img.clone(), mode="stn")
                        preds_stn_rect = helper_validator.postprocess(guidance_model(stn_imgs, augment=False))
                        preds_stn = pipeline.unwarp_predictions(
                            preds_stn_rect, pred_matrices, height=h, width=w, clip=True
                        )

                    assert pred_matrices is not None

                    for si in range(b_size):
                        if attack in {"pgd", "bim", "mim"} and not bool(has_targets[si].item()):
                            skipped_no_target += 1
                            continue

                        img_path_str = (
                            str(im_files[si])
                            if isinstance(im_files, (list, tuple)) and si < len(im_files)
                            else f"{split_name}_b{batch_i}_i{si}"
                        )
                        img_key = canonical_image_key(img_path_str)

                        per_img_preds = [
                            sanitize_predictions(preds_none[si], height=h, width=w, sort_desc=True),
                            sanitize_predictions(preds_fgd[si], height=h, width=w, sort_desc=True),
                            sanitize_predictions(preds_stn[si], height=h, width=w, sort_desc=True),
                        ]

                        feat = extract_gating_features(
                            per_img_preds,
                            attacked_image=att_img[si],
                            fgd_image=fgd_imgs[si],
                            pred_matrix=pred_matrices[si],
                            height=h,
                            width=w,
                        )
                        gt_boxes, gt_cls = _extract_gt_for_image(att_batch, si, height=h, width=w, device=device)
                        q_target = compute_quality_targets(
                            per_img_preds,
                            gt_boxes=gt_boxes,
                            gt_cls=gt_cls,
                            quality_conf=quality_conf,
                            quality_iou=quality_iou,
                        )

                        all_features.append(feat.cpu())
                        all_targets.append(q_target.cpu())
                        all_image_ids.append(img_key)
                        all_attacks.append(attack)
                        all_splits.append(split_name)
                        collected_count += 1

            collection_stats[split_name][attack] = {
                "seen": seen_count,
                "collected": collected_count,
                "skipped_no_target": skipped_no_target,
            }
            LOGGER.info(
                f"[Collect {split_name}/{attack.upper()}] seen={seen_count}, collected={collected_count}, "
                f"skipped_no_target={skipped_no_target}"
            )

    if not all_features:
        raise RuntimeError("Gating data collection produced 0 records.")

    features_tensor = torch.stack(all_features, dim=0).float()
    targets_tensor = torch.stack(all_targets, dim=0).float()

    # Final leakage verification on collected records
    train_rec_ids = {img_id for img_id, sp in zip(all_image_ids, all_splits) if sp == "train"}
    val_rec_ids = {img_id for img_id, sp in zip(all_image_ids, all_splits) if sp == "val"}
    if not train_rec_ids or not val_rec_ids:
        raise RuntimeError(
            f"Both train and val splits must be non-empty, got train={len(train_rec_ids)}, val={len(val_rec_ids)}"
        )
    if not train_rec_ids.isdisjoint(val_rec_ids):
        raise RuntimeError("Data leakage detected inside collected records between train and val!")

    manifest_out = dict(manifest)
    manifest_out["collection_stats"] = collection_stats

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        features=features_tensor.numpy(),
        quality_targets=targets_tensor.numpy(),
        image_ids=np.asarray(all_image_ids),
        attacks=np.asarray(all_attacks),
        splits=np.asarray(all_splits),
    )
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_out, f, indent=2)

    LOGGER.info(f"Saved gating feature cache ({len(all_features)} records) to {npz_path}")
    return {
        "features": features_tensor,
        "quality_targets": targets_tensor,
        "image_ids": all_image_ids,
        "attacks": all_attacks,
        "splits": all_splits,
        "manifest": manifest_out,
    }


def fit_gating_network(
    *,
    dataset: Mapping[str, Any],
    save_dir: Path,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 0.001,
    weight_decay: float = 0.0001,
    patience: int = 10,
    temperature: float = 0.2,
    quality_conf: float = 0.25,
    quality_iou: float = 0.5,
    seed: int = 42,
    checkpoint_fingerprints: Mapping[str, Any] | None = None,
    resume: str | Path | None = None,
    training_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train GatingNetwork on collected features with strict train-only normalization and early stopping."""
    features: torch.Tensor = dataset["features"]
    targets: torch.Tensor = dataset["quality_targets"]
    image_ids: Sequence[str] = dataset["image_ids"]
    splits: Sequence[str] = dataset["splits"]

    train_mask = torch.tensor([s == "train" for s in splits], dtype=torch.bool)
    val_mask = torch.tensor([s == "val" for s in splits], dtype=torch.bool)

    if not train_mask.any() or not val_mask.any():
        raise ValueError("Dataset must contain both 'train' and 'val' records.")

    train_ids = {img_id for img_id, is_tr in zip(image_ids, train_mask.tolist()) if is_tr}
    val_ids = {img_id for img_id, is_va in zip(image_ids, val_mask.tolist()) if is_va}
    if not train_ids.isdisjoint(val_ids):
        raise ValueError("Data leakage detected: overlapping image_ids between train and val records.")

    train_x_raw = features[train_mask]
    train_y = targets[train_mask]
    val_x_raw = features[val_mask]
    val_y = targets[val_mask]

    # Compute standardization statistics ONLY from training subset
    feature_mean, feature_std = compute_feature_stats(train_x_raw)

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    model = GatingNetwork(input_dim=GATING_INPUT_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0

    if resume is not None and str(resume).strip() != "":
        resume_path = Path(resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume gating checkpoint not found: {resume_path}")
        ckpt = torch_load(resume_path, map_location=device)
        validate_gating_checkpoint_compatibility(
            ckpt,
            expected_fingerprints=checkpoint_fingerprints,
            check_fingerprints=bool(checkpoint_fingerprints),
        )
        ckpt_mean = torch.as_tensor(ckpt["feature_mean"], dtype=torch.float32)
        ckpt_std = torch.as_tensor(ckpt["feature_std"], dtype=torch.float32)
        if not (
            torch.allclose(ckpt_mean, feature_mean, atol=1e-5) and torch.allclose(ckpt_std, feature_std, atol=1e-5)
        ):
            raise ValueError(
                "Resume checkpoint normalization statistics do not match current training split. "
                "Refusing to resume across incompatible splits."
            )
        model.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_epoch = int(ckpt.get("epoch", 0))
        LOGGER.info(f"Resumed gating training from {resume_path} at epoch {start_epoch}")

    train_x = normalize_features(train_x_raw, feature_mean, feature_std)
    val_x = normalize_features(val_x_raw, feature_mean, feature_std)

    gen = torch.Generator().manual_seed(int(seed))
    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=int(batch_size),
        shuffle=True,
        generator=gen,
    )
    val_loader = DataLoader(
        TensorDataset(val_x, val_y),
        batch_size=int(batch_size),
        shuffle=False,
    )

    save_dir = Path(save_dir)
    weights_dir = save_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_path = weights_dir / "best.pt"
    last_path = weights_dir / "last.pt"
    csv_path = save_dir / "results.csv"

    cfg_to_save = dict(training_config or {})
    cfg_to_save.update(
        {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(lr),
            "weight_decay": float(weight_decay),
            "optimizer": "AdamW",
            "loss": "MSE",
            "patience": int(patience),
            "temperature": float(temperature),
            "quality_conf": float(quality_conf),
            "quality_iou": float(quality_iou),
            "seed": int(seed),
            "input_dim": GATING_INPUT_DIM,
            "hidden_dimensions": list(GATING_HIDDEN_DIMS),
            "num_train_records": int(train_x.shape[0]),
            "num_val_records": int(val_x.shape[0]),
        }
    )

    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_to_save, f, indent=2)

    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "train_mae",
        "val_mae",
        "val_mae_none",
        "val_mae_fgd",
        "val_mae_stn",
        "learning_rate",
    ]
    write_header = not (resume and csv_path.exists())
    csv_mode = "a" if not write_header else "w"
    history: list[dict[str, float]] = []

    no_improve = 0
    fps = dict(checkpoint_fingerprints or {})

    with open(csv_path, csv_mode, newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for epoch in range(start_epoch, int(epochs) + 1):
            model.train()
            tr_loss_sum = 0.0
            tr_mae_sum = 0.0
            tr_n = 0
            for bx, by in train_loader:
                bx = bx.to(device)
                by = by.to(device)
                pred = model(bx)
                loss = F.mse_loss(pred, by)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                bs = bx.shape[0]
                tr_loss_sum += float(loss.item()) * bs
                tr_mae_sum += float((pred.detach() - by).abs().mean().item()) * bs
                tr_n += bs

            train_loss = tr_loss_sum / max(1, tr_n)
            train_mae = tr_mae_sum / max(1, tr_n)

            model.eval()
            val_loss_sum = 0.0
            val_abs_err_sum = torch.zeros(3, dtype=torch.float64)
            val_n = 0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx = bx.to(device)
                    by = by.to(device)
                    pred = model(bx)
                    loss = F.mse_loss(pred, by)
                    bs = bx.shape[0]
                    val_loss_sum += float(loss.item()) * bs
                    val_abs_err_sum += (pred - by).abs().sum(dim=0).cpu().double()
                    val_n += bs

            val_loss = val_loss_sum / max(1, val_n)
            per_branch_mae = (val_abs_err_sum / max(1, val_n)).tolist()
            val_mae = float(sum(per_branch_mae) / 3.0)
            current_lr = float(optimizer.param_groups[0]["lr"])

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_mae": train_mae,
                "val_mae": val_mae,
                "val_mae_none": float(per_branch_mae[0]),
                "val_mae_fgd": float(per_branch_mae[1]),
                "val_mae_stn": float(per_branch_mae[2]),
                "learning_rate": current_lr,
            }
            writer.writerow(row)
            f_csv.flush()
            history.append(row)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                no_improve = 0
                save_gating_checkpoint(
                    best_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_val_loss=best_val_loss,
                    feature_mean=feature_mean,
                    feature_std=feature_std,
                    temperature=temperature,
                    quality_conf=quality_conf,
                    quality_iou=quality_iou,
                    training_config=cfg_to_save,
                    checkpoint_fingerprints=fps,
                )
            else:
                no_improve += 1

            save_gating_checkpoint(
                last_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_val_loss=best_val_loss,
                feature_mean=feature_mean,
                feature_std=feature_std,
                temperature=temperature,
                quality_conf=quality_conf,
                quality_iou=quality_iou,
                training_config=cfg_to_save,
                checkpoint_fingerprints=fps,
            )

            LOGGER.info(
                f"Epoch {epoch:03d}/{epochs:03d} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | "
                f"val_mae={val_mae:.4f} (none={per_branch_mae[0]:.4f}, fgd={per_branch_mae[1]:.4f}, stn={per_branch_mae[2]:.4f})"
            )

            if int(patience) > 0 and no_improve >= int(patience):
                LOGGER.info(f"Early stopping triggered after {epoch} epochs (patience={patience}).")
                break

    return {
        "best_weights": str(best_path),
        "last_weights": str(last_path),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "history": history,
        "results_csv": str(csv_path),
    }


__all__ = [
    "build_cache_manifest",
    "canonical_image_key",
    "collect_gating_dataset",
    "fit_gating_network",
    "hash_image_keys",
    "load_feature_cache",
    "resolve_cache_paths",
    "resolve_image_list",
    "split_source_images_by_identity",
    "validate_cache_manifest",
    "verify_split_disjointness",
]
