"""Grad-CAM utilities used for adversarial analysis figures."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class NormalizationStats:
    """Per-channel normalization statistics."""

    mean: tuple[float, float, float]
    std: tuple[float, float, float]


class GradCAM:
    """Compute Grad-CAM heatmaps for a selected convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._forward_handle = self.target_layer.register_forward_hook(self._save_activations)
        self._backward_handle = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self.activations = output.detach()

    def _save_gradients(
        self,
        _module: nn.Module,
        _grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def __call__(self, inputs: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        """Return a normalized Grad-CAM heatmap for a single image tensor."""

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(inputs)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        logits[:, class_idx].sum().backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam

    def close(self) -> None:
        """Remove registered hooks."""

        self._forward_handle.remove()
        self._backward_handle.remove()


def denormalize_batch(batch: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
    """Convert normalized tensors back to pixel space in [0, 1]."""

    mean = torch.tensor(stats.mean, device=batch.device).view(1, -1, 1, 1)
    std = torch.tensor(stats.std, device=batch.device).view(1, -1, 1, 1)
    return torch.clamp(batch * std + mean, 0.0, 1.0)


def normalize_batch(batch: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
    """Normalize pixel-space tensors with the provided statistics."""

    mean = torch.tensor(stats.mean, device=batch.device).view(1, -1, 1, 1)
    std = torch.tensor(stats.std, device=batch.device).view(1, -1, 1, 1)
    return (batch - mean) / std


def tensor_to_image(batch: torch.Tensor, stats: NormalizationStats) -> np.ndarray:
    """Convert a single normalized tensor to an HWC NumPy image."""

    image = denormalize_batch(batch, stats).squeeze(0).detach().cpu()
    return np.transpose(image.numpy(), (1, 2, 0))


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Overlay a heatmap on a NumPy image."""

    color_map = cm.jet(heatmap)[..., :3]
    overlaid = np.clip((1.0 - alpha) * image + alpha * color_map, 0.0, 1.0)
    return (overlaid * 255).astype(np.uint8)
