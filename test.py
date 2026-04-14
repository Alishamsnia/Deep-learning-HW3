"""Evaluation utilities for robustness, adversarial analysis, and reporting."""

from __future__ import annotations

import csv
import json
import tarfile
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets

from gradcam import GradCAM, NormalizationStats, denormalize_batch, normalize_batch, overlay_heatmap, tensor_to_image
from models.factory import get_feature_layer, get_gradcam_layer
from parameters import AttackConfig, DataConfig
from train import CIFAR10_STATS, build_transforms


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

CIFAR10C_CORRUPTIONS = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    """Write a list of dictionaries to a CSV file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(payload: dict[str, object], path: Path) -> None:
    """Write a JSON report."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def get_test_loader(data_config: DataConfig, seed: int) -> DataLoader:
    """Return the clean CIFAR-10 test loader."""

    dataset: Dataset = datasets.CIFAR10(
        root=str(data_config.data_dir),
        train=False,
        download=True,
        transform=build_transforms(data_config.image_size, train=False, use_augmix=False),
    )
    if data_config.subset_test is not None and data_config.subset_test < len(dataset):
        dataset = Subset(dataset, list(range(data_config.subset_test)))
    return DataLoader(
        dataset,
        batch_size=data_config.batch_size,
        shuffle=False,
        num_workers=data_config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Compute average loss and accuracy on a dataloader."""

    criterion = nn.CrossEntropyLoss()
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        total_loss += loss.item() * images.size(0)
        total_correct += logits.argmax(dim=1).eq(targets).sum().item()
        total_samples += images.size(0)
    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "samples": float(total_samples),
    }


class CIFAR10CDataset(Dataset):
    """Load one corruption and severity slice from CIFAR-10-C."""

    def __init__(
        self,
        root: Path,
        corruption: str,
        severity: int,
        image_size: int,
        max_items: int | None = None,
    ) -> None:
        if severity < 1 or severity > 5:
            raise ValueError("Severity must be in [1, 5].")
        images = np.load(root / f"{corruption}.npy")
        labels = np.load(root / "labels.npy")
        start = (severity - 1) * 10000
        end = severity * 10000
        self.images = images[start:end]
        self.labels = labels[start:end]
        if max_items is not None:
            self.images = self.images[:max_items]
            self.labels = self.labels[:max_items]
        self.transform = build_transforms(image_size=image_size, train=False, use_augmix=False)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = self.images[index]
        label = int(self.labels[index])
        pil_image = Image.fromarray(image)
        return self.transform(pil_image), label


def ensure_cifar10c_downloaded(cifar10c_dir: Path) -> None:
    """Download and extract CIFAR-10-C if it is not already present."""

    if (cifar10c_dir / "labels.npy").exists():
        return
    cifar10c_dir.parent.mkdir(parents=True, exist_ok=True)
    archive_path = cifar10c_dir.parent / "CIFAR-10-C.tar"
    urls = [
        "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1",
        "https://zenodo.org/record/2535967/files/CIFAR-10-C.tar?download=1",
    ]
    last_error: Exception | None = None
    for url in urls:
        try:
            print(f"Downloading CIFAR-10-C from {url}")
            urllib.request.urlretrieve(url, archive_path)
            break
        except Exception as error:  # pragma: no cover - network fallback
            last_error = error
    else:  # pragma: no cover - network fallback
        raise RuntimeError(f"Unable to download CIFAR-10-C: {last_error}")
    with tarfile.open(archive_path) as tar:
        tar.extractall(path=cifar10c_dir.parent)


def evaluate_cifar10c(
    model: nn.Module,
    data_config: DataConfig,
    device: torch.device,
    output_dir: Path,
) -> dict[str, float]:
    """Evaluate the model on all CIFAR-10-C corruptions and severities."""

    ensure_cifar10c_downloaded(data_config.cifar10c_dir)
    rows: list[dict[str, object]] = []
    for corruption in CIFAR10C_CORRUPTIONS:
        for severity in range(1, 6):
            subset_size = data_config.subset_test
            loader = _build_cifar10c_loader(
                data_config,
                corruption=corruption,
                severity=severity,
                subset_size=subset_size,
            )
            metrics = evaluate_loader(model, loader, device)
            rows.append(
                {
                    "corruption": corruption,
                    "severity": severity,
                    "accuracy": metrics["accuracy"],
                    "loss": metrics["loss"],
                },
            )
    write_csv(rows, output_dir / "cifar10c_metrics.csv")
    _plot_cifar10c(rows, output_dir / "cifar10c_summary.png")
    mean_accuracy = float(np.mean([float(row["accuracy"]) for row in rows]))
    return {"cifar10c_mean_accuracy": mean_accuracy}


def _build_cifar10c_loader(
    data_config: DataConfig,
    corruption: str,
    severity: int,
    subset_size: int | None,
) -> DataLoader:
    """Create a dataloader for one CIFAR-10-C slice."""

    dataset = CIFAR10CDataset(
        root=data_config.cifar10c_dir,
        corruption=corruption,
        severity=severity,
        image_size=data_config.image_size,
        max_items=subset_size,
    )
    return DataLoader(
        dataset,
        batch_size=data_config.batch_size,
        shuffle=False,
        num_workers=data_config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def _plot_cifar10c(rows: list[dict[str, object]], path: Path) -> None:
    """Plot average corruption accuracy as a bar chart."""

    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["corruption"]), []).append(float(row["accuracy"]))
    labels = list(grouped.keys())
    values = [float(np.mean(grouped[label])) for label in labels]
    figure, axis = plt.subplots(figsize=(13, 5))
    axis.bar(labels, values, color="#1f77b4")
    axis.set_title("CIFAR-10-C Mean Accuracy by Corruption")
    axis.set_ylabel("Accuracy")
    axis.set_ylim(0.0, 1.0)
    axis.tick_params(axis="x", rotation=45, labelsize=9)
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def pgd_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    stats: NormalizationStats,
    steps: int,
    epsilon: float,
    step_size: float,
    norm: str,
) -> torch.Tensor:
    """Create adversarial examples with PGD in pixel space."""

    original_pixels = denormalize_batch(images, stats)
    if norm == "linf":
        delta = torch.empty_like(original_pixels).uniform_(-epsilon, epsilon)
    else:
        delta = torch.randn_like(original_pixels)
        flat = delta.view(delta.size(0), -1)
        delta = delta / (flat.norm(p=2, dim=1, keepdim=True).view(-1, 1, 1, 1) + 1e-12)
        delta = delta * epsilon
    adversarial = torch.clamp(original_pixels + delta, 0.0, 1.0).detach()

    for _ in range(steps):
        adversarial.requires_grad_(True)
        logits = model(normalize_batch(adversarial, stats))
        loss = F.cross_entropy(logits, labels)
        gradients = torch.autograd.grad(loss, adversarial)[0]

        if norm == "linf":
            adversarial = adversarial + step_size * gradients.sign()
            delta = torch.clamp(adversarial - original_pixels, min=-epsilon, max=epsilon)
        elif norm == "l2":
            grad_flat = gradients.view(gradients.size(0), -1)
            grad_norm = grad_flat.norm(p=2, dim=1, keepdim=True).view(-1, 1, 1, 1)
            adversarial = adversarial + step_size * gradients / (grad_norm + 1e-12)
            delta = adversarial - original_pixels
            delta_flat = delta.view(delta.size(0), -1)
            delta_norm = delta_flat.norm(p=2, dim=1, keepdim=True)
            factor = torch.minimum(torch.ones_like(delta_norm), epsilon / (delta_norm + 1e-12))
            delta = delta * factor.view(-1, 1, 1, 1)
        else:
            raise ValueError(f"Unsupported attack norm: {norm}")

        adversarial = torch.clamp(original_pixels + delta, 0.0, 1.0).detach()
    return normalize_batch(adversarial, stats).detach()


def evaluate_pgd(
    model: nn.Module,
    loader: DataLoader,
    attack_config: AttackConfig,
    device: torch.device,
    output_dir: Path,
) -> dict[str, float]:
    """Evaluate PGD robustness for both requested norms."""

    model.eval()
    results: dict[str, float] = {}
    rows: list[dict[str, object]] = []
    for norm, epsilon, step_size in [
        ("linf", attack_config.linf_epsilon, attack_config.linf_step_size),
        ("l2", attack_config.l2_epsilon, attack_config.l2_step_size),
    ]:
        total_correct = 0
        total_samples = 0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            adversarial = pgd_attack(
                model=model,
                images=images,
                labels=labels,
                stats=CIFAR10_STATS,
                steps=attack_config.steps,
                epsilon=epsilon,
                step_size=step_size,
                norm=norm,
            )
            logits = model(adversarial)
            predictions = logits.argmax(dim=1)
            total_correct += predictions.eq(labels).sum().item()
            total_samples += images.size(0)
        accuracy = total_correct / total_samples
        key = f"pgd_{norm}_accuracy"
        results[key] = accuracy
        rows.append(
            {
                "attack": key,
                "steps": attack_config.steps,
                "epsilon": epsilon,
                "step_size": step_size,
                "accuracy": accuracy,
            },
        )
    write_csv(rows, output_dir / "pgd_metrics.csv")
    return results


def save_gradcam_comparison(
    model: nn.Module,
    loader: DataLoader,
    attack_config: AttackConfig,
    device: torch.device,
    output_path: Path,
) -> None:
    """Save Grad-CAM visualizations for clean and adversarial images."""

    gradcam = GradCAM(model, get_gradcam_layer(model))
    saved = 0
    figure, axes = plt.subplots(attack_config.num_analysis_samples, 4, figsize=(14, 4 * attack_config.num_analysis_samples))
    if attack_config.num_analysis_samples == 1:
        axes = np.expand_dims(axes, axis=0)
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        adversarial = pgd_attack(
            model=model,
            images=images,
            labels=labels,
            stats=CIFAR10_STATS,
            steps=attack_config.steps,
            epsilon=attack_config.linf_epsilon,
            step_size=attack_config.linf_step_size,
            norm="linf",
        )
        clean_logits = model(images)
        adv_logits = model(adversarial)
        clean_predictions = clean_logits.argmax(dim=1)
        adv_predictions = adv_logits.argmax(dim=1)
        for index in range(images.size(0)):
            if clean_predictions[index] == labels[index] and adv_predictions[index] != labels[index]:
                clean_image = images[index : index + 1]
                adv_image = adversarial[index : index + 1]
                clean_cam = gradcam(clean_image, int(clean_predictions[index].item()))
                adv_cam = gradcam(adv_image, int(adv_predictions[index].item()))
                row_axes = axes[saved]
                row_axes[0].imshow(tensor_to_image(clean_image, CIFAR10_STATS))
                row_axes[0].set_title(f"Clean\nTrue={CIFAR10_CLASSES[int(labels[index])]}")
                row_axes[1].imshow(overlay_heatmap(tensor_to_image(clean_image, CIFAR10_STATS), clean_cam))
                row_axes[1].set_title(f"Clean Grad-CAM\nPred={CIFAR10_CLASSES[int(clean_predictions[index])]}")
                row_axes[2].imshow(tensor_to_image(adv_image, CIFAR10_STATS))
                row_axes[2].set_title("Adversarial")
                row_axes[3].imshow(overlay_heatmap(tensor_to_image(adv_image, CIFAR10_STATS), adv_cam))
                row_axes[3].set_title(f"Adv Grad-CAM\nPred={CIFAR10_CLASSES[int(adv_predictions[index])]}")
                for axis in row_axes:
                    axis.axis("off")
                saved += 1
                if saved >= attack_config.num_analysis_samples:
                    break
        if saved >= attack_config.num_analysis_samples:
            break
    gradcam.close()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def extract_embeddings(model: nn.Module, images: torch.Tensor) -> np.ndarray:
    """Extract pooled penultimate embeddings using a forward hook."""

    feature_layer = get_feature_layer(model)
    captured: list[torch.Tensor] = []

    def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        pooled = output.mean(dim=(2, 3))
        captured.append(pooled.detach().cpu())

    handle = feature_layer.register_forward_hook(hook)
    with torch.no_grad():
        _ = model(images)
    handle.remove()
    if not captured:
        raise RuntimeError("No embeddings were captured from the feature hook.")
    return captured[0].numpy()


def save_tsne_plot(
    model: nn.Module,
    loader: DataLoader,
    attack_config: AttackConfig,
    device: torch.device,
    output_path: Path,
) -> None:
    """Save a t-SNE plot comparing clean and adversarial embeddings."""

    clean_features: list[np.ndarray] = []
    adv_features: list[np.ndarray] = []
    clean_labels: list[int] = []
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        adversarial = pgd_attack(
            model=model,
            images=images,
            labels=labels,
            stats=CIFAR10_STATS,
            steps=attack_config.steps,
            epsilon=attack_config.linf_epsilon,
            step_size=attack_config.linf_step_size,
            norm="linf",
        )
        clean_features.append(extract_embeddings(model, images))
        adv_features.append(extract_embeddings(model, adversarial))
        clean_labels.extend(labels.cpu().tolist())
        if sum(item.shape[0] for item in clean_features) >= attack_config.tsne_samples:
            break
    clean_matrix = np.concatenate(clean_features, axis=0)[: attack_config.tsne_samples]
    adv_matrix = np.concatenate(adv_features, axis=0)[: attack_config.tsne_samples]
    labels_array = np.array(clean_labels[: attack_config.tsne_samples])
    stacked = np.concatenate([clean_matrix, adv_matrix], axis=0)
    perplexity = max(2, min(30, stacked.shape[0] - 1))
    projected = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity,
    ).fit_transform(stacked)
    clean_points = projected[: len(clean_matrix)]
    adv_points = projected[len(clean_matrix) :]

    figure, axis = plt.subplots(figsize=(8, 7))
    for class_index, class_name in enumerate(CIFAR10_CLASSES):
        mask = labels_array == class_index
        if np.any(mask):
            axis.scatter(
                clean_points[mask, 0],
                clean_points[mask, 1],
                label=f"{class_name} clean",
                s=18,
                alpha=0.55,
            )
            axis.scatter(
                adv_points[mask, 0],
                adv_points[mask, 1],
                marker="x",
                s=22,
                alpha=0.55,
            )
    axis.set_title("t-SNE of Clean vs Adversarial Embeddings")
    axis.set_xlabel("Component 1")
    axis.set_ylabel("Component 2")
    axis.grid(alpha=0.25)
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(handles[:10], labels[:10], loc="best", fontsize=8)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def evaluate_transferability(
    source_model: nn.Module,
    target_model: nn.Module,
    loader: DataLoader,
    attack_config: AttackConfig,
    device: torch.device,
) -> dict[str, float]:
    """Generate PGD adversarial examples on one model and test them on another."""

    source_model.eval()
    target_model.eval()
    total_correct = 0
    total_samples = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        adversarial = pgd_attack(
            model=source_model,
            images=images,
            labels=labels,
            stats=CIFAR10_STATS,
            steps=attack_config.steps,
            epsilon=attack_config.linf_epsilon,
            step_size=attack_config.linf_step_size,
            norm="linf",
        )
        predictions = target_model(adversarial).argmax(dim=1)
        total_correct += predictions.eq(labels).sum().item()
        total_samples += images.size(0)
    return {"transfer_pgd_linf_accuracy": total_correct / total_samples}
