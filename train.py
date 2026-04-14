"""Training and distillation utilities for the HW3 experiment pipeline."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from ptflops import get_model_complexity_info
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from gradcam import NormalizationStats
from models.factory import build_model
from parameters import DataConfig, DistillationConfig, ExperimentConfig, TrainConfig


CIFAR10_STATS = NormalizationStats(
    mean=(0.4914, 0.4822, 0.4465),
    std=(0.2023, 0.1994, 0.2010),
)


def build_transforms(image_size: int, train: bool, use_augmix: bool = False) -> transforms.Compose:
    """Create the train/test transforms for CIFAR-10 fine-tuning."""

    ops: list[transforms.Transform] = []
    if train:
        ops.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ],
        )
        if use_augmix:
            ops.append(transforms.AugMix())
    ops.extend(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_STATS.mean, CIFAR10_STATS.std),
        ],
    )
    return transforms.Compose(ops)


def _build_subset(dataset: datasets.CIFAR10, max_items: int | None, seed: int) -> datasets.CIFAR10 | Subset:
    """Return a deterministic subset when a limit is provided."""

    if max_items is None or max_items >= len(dataset):
        return dataset
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    return Subset(dataset, indices[:max_items])


def get_cifar10_loaders(
    data_config: DataConfig,
    seed: int,
    use_augmix: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Build train and test loaders for CIFAR-10."""

    train_dataset = datasets.CIFAR10(
        root=str(data_config.data_dir),
        train=True,
        download=True,
        transform=build_transforms(data_config.image_size, train=True, use_augmix=use_augmix),
    )
    test_dataset = datasets.CIFAR10(
        root=str(data_config.data_dir),
        train=False,
        download=True,
        transform=build_transforms(data_config.image_size, train=False, use_augmix=False),
    )
    train_dataset = _build_subset(train_dataset, data_config.subset_train, seed)
    test_dataset = _build_subset(test_dataset, data_config.subset_test, seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=data_config.batch_size,
        shuffle=True,
        num_workers=data_config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=data_config.batch_size,
        shuffle=False,
        num_workers=data_config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


def _epoch_pass(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    log_interval: int,
) -> tuple[float, float]:
    """Run one train or validation pass."""

    train_mode = optimizer is not None
    model.train(mode=train_mode)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch_idx, (images, targets) in enumerate(loader, start=1):
        images = images.to(device)
        targets = targets.to(device)
        with torch.set_grad_enabled(train_mode):
            logits = model(images)
            loss = criterion(logits, targets)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        predictions = logits.argmax(dim=1)
        total_loss += loss.item() * images.size(0)
        total_correct += predictions.eq(targets).sum().item()
        total_samples += images.size(0)
        if train_mode and batch_idx % log_interval == 0:
            print(
                f"  batch {batch_idx:03d}/{len(loader):03d}"
                f" | loss={total_loss / total_samples:.4f}"
                f" | acc={total_correct / total_samples:.4f}",
            )
    return total_loss / total_samples, total_correct / total_samples


def _distillation_epoch(
    student: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    distill_config: DistillationConfig,
    log_interval: int,
) -> tuple[float, float]:
    """Run one epoch of knowledge distillation."""

    train_mode = optimizer is not None
    student.train(mode=train_mode)
    teacher.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch_idx, (images, targets) in enumerate(loader, start=1):
        images = images.to(device)
        targets = targets.to(device)
        with torch.no_grad():
            teacher_logits = teacher(images)
        with torch.set_grad_enabled(train_mode):
            student_logits = student(images)
            hard_loss = criterion(student_logits, targets)
            kd_loss = F.kl_div(
                F.log_softmax(student_logits / distill_config.temperature, dim=1),
                F.softmax(teacher_logits / distill_config.temperature, dim=1),
                reduction="batchmean",
            ) * (distill_config.temperature ** 2)
            loss = (1.0 - distill_config.alpha) * hard_loss + distill_config.alpha * kd_loss
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        predictions = student_logits.argmax(dim=1)
        total_loss += loss.item() * images.size(0)
        total_correct += predictions.eq(targets).sum().item()
        total_samples += images.size(0)
        if train_mode and batch_idx % log_interval == 0:
            print(
                f"  distill batch {batch_idx:03d}/{len(loader):03d}"
                f" | loss={total_loss / total_samples:.4f}"
                f" | acc={total_correct / total_samples:.4f}",
            )
    return total_loss / total_samples, total_correct / total_samples


def save_history(history: list[dict[str, float]], output_dir: Path, stem: str) -> None:
    """Save training history as CSV and a learning curve plot."""

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{stem}_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] for row in history]
    val_acc = [row["val_acc"] for row in history]

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_loss, label="Train")
    axes[0].plot(epochs, val_loss, label="Validation")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="Train")
    axes[1].plot(epochs, val_acc, label="Validation")
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_dir / f"{stem}_curves.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def profile_model(model: nn.Module, image_size: int) -> dict[str, float | int | str]:
    """Collect model complexity details for the later report table."""

    params_total = sum(parameter.numel() for parameter in model.parameters())
    params_trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    try:
        macs, _ = get_model_complexity_info(
            model,
            (3, image_size, image_size),
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False,
        )
        gmacs = float(macs) / 1e9
    except Exception:
        gmacs = -1.0
    return {
        "params_total": int(params_total),
        "params_trainable": int(params_trainable),
        "gmacs": gmacs,
        "image_size": image_size,
    }


def save_json(payload: dict[str, object], path: Path) -> None:
    """Save a JSON document with UTF-8 encoding."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def train_classifier(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_config: TrainConfig,
    device: torch.device,
    artifact_dir: Path,
) -> dict[str, object]:
    """Fine-tune a teacher model and save the best checkpoint."""

    artifact_dir.mkdir(parents=True, exist_ok=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=train_config.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_config.epochs)
    history: list[dict[str, float]] = []
    best_acc = -1.0
    checkpoint_path = artifact_dir / "best_model.pt"
    for epoch in range(1, train_config.epochs + 1):
        print(f"\n[{model_name}] epoch {epoch}/{train_config.epochs}")
        train_loss, train_acc = _epoch_pass(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            train_config.log_interval,
        )
        val_loss, val_acc = _epoch_pass(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            log_interval=train_config.log_interval,
        )
        scheduler.step()
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            },
        )
        print(
            f"  train_loss={train_loss:.4f} train_acc={train_acc:.4f}"
            f" | val_loss={val_loss:.4f} val_acc={val_acc:.4f}",
        )
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
    save_history(history, artifact_dir, "training")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return {
        "checkpoint_path": str(checkpoint_path),
        "best_val_acc": best_acc,
        "history": history,
    }


def distill_student(
    student_name: str,
    teacher: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    experiment_config: ExperimentConfig,
    device: torch.device,
    artifact_dir: Path,
) -> tuple[nn.Module, dict[str, object]]:
    """Train a student model by knowledge distillation."""

    artifact_dir.mkdir(parents=True, exist_ok=True)
    student = build_model(
        experiment_config.distill.student_arch,
        num_classes=10,
        pretrained=experiment_config.pretrained,
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=experiment_config.train.label_smoothing)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=experiment_config.train.learning_rate,
        weight_decay=experiment_config.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=experiment_config.distill.epochs,
    )
    history: list[dict[str, float]] = []
    best_acc = -1.0
    checkpoint_path = artifact_dir / "best_model.pt"
    for epoch in range(1, experiment_config.distill.epochs + 1):
        print(f"\n[{student_name}] distillation epoch {epoch}/{experiment_config.distill.epochs}")
        train_loss, train_acc = _distillation_epoch(
            student,
            teacher,
            train_loader,
            criterion,
            optimizer,
            device,
            experiment_config.distill,
            experiment_config.train.log_interval,
        )
        val_loss, val_acc = _distillation_epoch(
            student,
            teacher,
            val_loader,
            criterion,
            optimizer=None,
            device=device,
            distill_config=experiment_config.distill,
            log_interval=experiment_config.train.log_interval,
        )
        scheduler.step()
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            },
        )
        print(
            f"  distill_train_loss={train_loss:.4f} distill_train_acc={train_acc:.4f}"
            f" | val_loss={val_loss:.4f} val_acc={val_acc:.4f}",
        )
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(student.state_dict(), checkpoint_path)
    save_history(history, artifact_dir, "distillation")
    student.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return student, {
        "checkpoint_path": str(checkpoint_path),
        "best_val_acc": best_acc,
        "history": history,
    }
