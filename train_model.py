"""Train ImageNet-pretrained DenseNet121 on the Kaggle Chest X-Ray dataset."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import DenseNet121_Weights, densenet121

CLASS_NAMES = ["normal", "bacterial", "viral"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collect_kaggle_split(split_dir: Path) -> list[tuple[Path, int]]:
    """Collect (image_path, class_idx) from Kaggle NORMAL/ and PNEUMONIA/ folders."""
    samples: list[tuple[Path, int]] = []
    if not split_dir.exists():
        return samples

    # Support either 2-folder Kaggle layout (NORMAL, PNEUMONIA) or 3-folder layout
    normal_dir = split_dir / "NORMAL"
    pneumo_dir = split_dir / "PNEUMONIA"

    if normal_dir.exists():
        for p in sorted(normal_dir.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                samples.append((p, 0))  # normal

    if pneumo_dir.exists():
        for p in sorted(pneumo_dir.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            name_lower = p.name.lower()
            if "virus" in name_lower or "viral" in name_lower:
                samples.append((p, 2))  # viral
            else:
                samples.append((p, 1))  # bacterial

    return samples


class ChestXRayDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        return self.transform(rgb), label


def build_densenet121(num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    weights = DenseNet121_Weights.DEFAULT if pretrained else None
    model = densenet121(weights=weights)
    in_features = model.classifier.in_features  # 1024
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(in_features, num_classes),
    )
    return model


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    model.eval()
    total_loss = 0.0
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        probs = torch.softmax(logits, dim=1)

        total_loss += loss.item() * x.size(0)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(torch.argmax(probs, dim=1).cpu().numpy())
        all_targets.append(y.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    avg_loss = total_loss / max(len(y_true), 1)
    acc = float((y_pred == y_true).mean())
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    try:
        roc_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        roc_auc = 0.0

    return {
        "loss": round(avg_loss, 4),
        "accuracy": round(acc, 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(roc_auc, 4),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DenseNet121 on Kaggle Chest X-Ray Dataset")
    parser.add_argument("--data-dir", type=Path, default=Path("data/chest_xray"), help="Path to Kaggle chest_xray folder")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_dir = args.data_dir / "train"
    val_dir = args.data_dir / "val"
    test_dir = args.data_dir / "test"

    raw_train = collect_kaggle_split(train_dir)
    raw_val = collect_kaggle_split(val_dir)
    test_samples = collect_kaggle_split(test_dir)

    if not raw_train or not test_samples:
        raise FileNotFoundError(
            f"Real Kaggle Chest X-Ray dataset not found at '{args.data_dir.resolve()}'. "
            "Expected 'train/NORMAL', 'train/PNEUMONIA', and 'test/NORMAL', 'test/PNEUMONIA'. "
            "Synthetic dataset fallback has been disabled."
        )

    # Hold out 15% of train for validation (combined with Kaggle's small val folder), keeping test untouched
    train_labels = [lbl for _, lbl in raw_train]
    train_samples, split_val = train_test_split(
        raw_train,
        test_size=0.15,
        stratify=train_labels,
        random_state=args.seed,
    )
    val_samples = split_val + raw_val

    print(f"Dataset splits -> Train: {len(train_samples)} | Val: {len(val_samples)} | Test (held-out): {len(test_samples)}")

    # ImageNet normalization for pretrained DenseNet121 (224x224 RGB)
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomRotation(degrees=8),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    train_ds = ChestXRayDataset(train_samples, train_tf)
    val_ds = ChestXRayDataset(val_samples, eval_tf)
    test_ds = ChestXRayDataset(test_samples, eval_tf)

    num_workers = 4 if device.type == "cuda" else 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # Compute balanced class weights to handle Kaggle dataset imbalance
    y_train_arr = np.array([lbl for _, lbl in train_samples])
    weights_np = compute_class_weight(class_weight="balanced", classes=np.arange(len(CLASS_NAMES)), y=y_train_arr)
    class_weights = torch.tensor(weights_np, dtype=torch.float32, device=device)
    print("Balanced class weights:", {CLASS_NAMES[i]: round(float(w), 3) for i, w in enumerate(weights_np)})

    model = build_densenet121(num_classes=len(CLASS_NAMES), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = models_dir / "pneumonia_densenet.pth"
    metrics_path = models_dir / "metrics.json"

    best_val_auc = -1.0
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * x.size(0)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += x.size(0)

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_res = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_res['loss']:.4f} Acc: {val_res['accuracy']:.4f} "
            f"F1: {val_res['f1']:.4f} ROC-AUC: {val_res['roc_auc']:.4f}"
        )

        if val_res["roc_auc"] > best_val_auc:
            best_val_auc = val_res["roc_auc"]
            best_val_acc = val_res["accuracy"]
            torch.save(model.state_dict(), best_model_path)

    # Final evaluation on the untouched Kaggle test set
    print("\nLoading best checkpoint for final held-out TEST evaluation...")
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    test_res = evaluate(model, test_loader, criterion, device)

    cm = confusion_matrix(test_res["y_true"], test_res["y_pred"]).tolist()
    report_str = classification_report(test_res["y_true"], test_res["y_pred"], target_names=CLASS_NAMES, digits=4)
    print("\n=== Held-Out Test Set Results ===")
    print(report_str)
    print(f"Test Accuracy : {test_res['accuracy']:.4f}")
    print(f"Test Macro F1 : {test_res['f1']:.4f}")
    print(f"Test ROC-AUC  : {test_res['roc_auc']:.4f}")

    summary = {
        "architecture": "DenseNet121 (ImageNet Pretrained + Fine-Tuned)",
        "dataset": "Kaggle Chest X-Ray Images (Pneumonia)",
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "best_val_accuracy": best_val_acc,
        "best_val_roc_auc": best_val_auc,
        "test_accuracy": test_res["accuracy"],
        "test_precision": test_res["precision"],
        "test_recall": test_res["recall"],
        "test_f1": test_res["f1"],
        "test_roc_auc": test_res["roc_auc"],
        "confusion_matrix": cm,
        "class_names": CLASS_NAMES,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved best model to '{best_model_path}' and evaluation metrics to '{metrics_path}'.")


if __name__ == "__main__":
    main()
