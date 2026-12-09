"""Grad-CAM utilities for visualizing model attention on histopathology images."""

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Computes Grad-CAM heatmaps and overlays them on input images."""

    def __init__(self, model, target_layer):
        """Attach forward and backward hooks to the target convolutional layer."""
        self.model = model
        self._store = {}
        target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        """Save the layer output and register a hook to capture its gradient."""
        self._store["act"] = out
        out.register_hook(lambda g: self._store.__setitem__("grad", g))

    def compute_heatmap(self, size=(224, 224)):
        """Build a normalized 2D Grad-CAM heatmap from the last forward/backward pass."""
        act = self._store["act"][0].detach()
        grad = self._store["grad"][0]

        # Average gradients spatially to weight each feature map channel
        weights = grad.mean(dim=(1, 2))[:, None, None]
        cam = torch.relu((weights * act).sum(0))
        cam = cam / (cam.max() + 1e-8)

        # Resize heatmap to match the cropped input image
        cam = F.interpolate(
            cam[None, None], size=size, mode="bilinear", align_corners=False
        )[0, 0].numpy()
        return cam

    def make_overlay(self, img):
        """Blend the Grad-CAM heatmap onto the RGB image as a uint8 numpy array."""
        cam = self.compute_heatmap(size=img.size[::-1])
        heat = np.stack([cam, cam * 0.35, np.zeros_like(cam)], axis=-1) * 255
        overlay = (
            0.6 * np.array(img, dtype=np.float32) + 0.4 * heat
        ).clip(0, 255).astype(np.uint8)
        return overlay
