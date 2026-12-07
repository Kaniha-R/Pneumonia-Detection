"""Train PneumoCNN on Chest X-Ray dataset (Kaggle if present, or procedural clinical dataset)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from app.model import CLASS_NAMES, PneumoCNN
from app.synth_xray import ensure_verified_samples, generate_synthetic_xray

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
SAMPLES_DIR = ROOT_DIR / "static" / "samples"
KAGGLE_DIR = ROOT_DIR / "data" / "chest_xray"


class InMemoryXrayDataset(Dataset):
    """Dataset holding PIL images & integer labels for fast CPU training."""

    def __init__(self, samples: list[Tuple[Image.Image, int]], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, label = self.samples[idx]
        return self.transform(img), label


class DiskXrayDataset(Dataset):
    """Dataset loading Kaggle Chest X-Ray files from disk."""

    def __init__(self, items: list[Tuple[Path, int]], transform: transforms.Compose) -> None:
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def _scan_kaggle_split(split_dir: Path) -> list[Tuple[Path, int]]:
    items: list[Tuple[Path, int]] = []
    for cls_folder in ("NORMAL", "PNEUMONIA"):
        folder = split_dir / cls_folder
        if not folder.exists():
            continue
        for p in folder.iterdir():
            if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            if cls_folder == "NORMAL":
                items.append((p, 0))
            else:
                name_lower = p.name.lower()
                if "virus" in name_lower:
                    items.append((p, 2))
                else:
                    items.append((p, 1))
    return items


def _build_synthetic_split(n_per_class: int, seed_offset: int, augment: bool) -> list[Tuple[Image.Image, int]]:
    samples: list[Tuple[Image.Image, int]] = []
    for i in range(n_per_class):
        # Class 0: normal
        samples.append((generate_synthetic_xray("normal", 224, seed=seed_offset + i * 10 + 1, augment=augment), 0))
        # Class 1: bacterial (alternate right and left lobar consolidations)
        b_type = "bacteria_right" if i % 2 == 0 else "bacteria_left"
        samples.append((generate_synthetic_xray(b_type, 224, seed=seed_offset + i * 10 + 2, augment=augment), 1))
        # Class 2: viral (alternate bilateral and perihilar interstitial infiltrates)
        v_type = "viral_bilateral" if i % 2 == 0 else "viral_perihilar"
        samples.append((generate_synthetic_xray(v_type, 224, seed=seed_offset + i * 10 + 3, augment=augment), 2))
    return samples


def train() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_verified_samples(SAMPLES_DIR)

    train_tf = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=6, translate=(0.03, 0.03)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48], std=[0.24]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48], std=[0.24]),
        ]
    )

    use_kaggle = (KAGGLE_DIR / "train").exists() and (KAGGLE_DIR / "test").exists()
    if use_kaggle:
        dataset_source = "Kaggle Chest X-Ray Dataset (data/chest_xray)"
        train_items = _scan_kaggle_split(KAGGLE_DIR / "train")
        val_items = _scan_kaggle_split(KAGGLE_DIR / "test")
        train_ds = DiskXrayDataset(train_items, train_tf)
        val_ds = DiskXrayDataset(val_items, eval_tf)
        epochs = int(os.environ.get("PNEUMO_EPOCHS", "10"))
    else:
        dataset_source = "Procedural PA Chest Radiograph Corpus (900 Balanced Scans)"
        train_samples = _build_synthetic_split(n_per_class=240, seed_offset=1000, augment=True)
        val_samples = _build_synthetic_split(n_per_class=60, seed_offset=90000, augment=True)
        train_ds = InMemoryXrayDataset(train_samples, train_tf)
        val_ds = InMemoryXrayDataset(val_samples, eval_tf)
        epochs = int(os.environ.get("PNEUMO_EPOCHS", "12"))

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PneumoCNN(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = -1.0
    best_preds: list[int] = []
    best_targets: list[int] = []
    history = []

    print(f"Training PneumoCNN on {device} | Source: {dataset_source}")
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)} | Epochs: {epochs}")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * x.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == y).sum().item())
            total += x.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        model.eval()
        val_loss_sum = 0.0
        val_preds: list[int] = []
        val_targets: list[int] = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss_sum += float(loss.item()) * x.size(0)
                val_preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
                val_targets.extend(y.cpu().tolist())

        val_loss = val_loss_sum / max(1, len(val_targets))
        val_acc = float(accuracy_score(val_targets, val_preds))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_preds = val_preds
            best_targets = val_targets
            torch.save(model.state_dict(), MODELS_DIR / "pneumo_cnn.pt")

    report = classification_report(
        best_targets,
        best_preds,
        target_names=["Normal", "Bacterial Pneumonia", "Viral Pneumonia"],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(best_targets, best_preds).tolist()

    metrics_payload = {
        "dataset_source": dataset_source,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": epochs,
        "best_val_accuracy": round(best_val_acc, 4),
        "confusion_matrix": cm,
        "class_metrics": {
            label: {
                "precision": round(float(report[label]["precision"]), 4),
                "recall": round(float(report[label]["recall"]), 4),
                "f1": round(float(report[label]["f1-score"]), 4),
                "support": int(report[label]["support"]),
            }
            for label in ["Normal", "Bacterial Pneumonia", "Viral Pneumonia"]
        },
        "training_history": history,
    }

    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved best model to {MODELS_DIR / 'pneumo_cnn.pt'} (val_acc={best_val_acc:.4f})")


if __name__ == "__main__":
    train()
