"""
gradcam.py
----------
Grad-CAM implementation for the DenseNet121 chest X-ray model.
Produces a heatmap overlay showing which image regions most influenced
the model's prediction.

This is a visualization/explainability aid only — it does NOT add new
diagnostic capability. It helps show *why* the model made a prediction,
which is useful for sanity-checking results and presenting to others.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as transforms

IMG_SIZE = 224


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handle = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output
            if output.requires_grad:
                output.register_hook(self._save_gradient)

        self.hook_handle = self.target_layer.register_forward_hook(forward_hook)

    def remove_hooks(self):
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None

    def _save_gradient(self, grad):
        self.gradients = grad.detach()

    def generate(self, input_tensor, class_idx):
        self.model.zero_grad()
        output = self.model(input_tensor)
        score = output[0, class_idx]
        score.backward()

        gradients = self.gradients[0]              # (C, H, W)
        activations = self.activations[0].detach()  # (C, H, W)

        weights = gradients.mean(dim=(1, 2))  # (C,)
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32,
                           device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.cpu().numpy()


def overlay_heatmap_on_image(image_path, cam, alpha=0.45):
    """
    image_path: path to original X-ray image
    cam: 2D numpy array (Grad-CAM output, values 0-1)
    Returns: PIL Image with heatmap overlay
    """
    original = Image.open(image_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    original_np = np.array(original)

    cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * cam_resized)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = (original_np * (1 - alpha) + heatmap_color * alpha).astype(np.uint8)
    return Image.fromarray(overlay)


def generate_gradcam_overlay(model, image_path, class_idx, device):
    """
    High-level helper: given a loaded model, image path, and target class index,
    returns a PIL Image with the Grad-CAM heatmap overlaid on the original X-ray.
    """
    # DenseNet121's last conv feature block before global pooling
    target_layer = model.features.norm5

    cam_extractor = GradCAM(model, target_layer)

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)

    try:
        cam = cam_extractor.generate(input_tensor, class_idx)
    finally:
        cam_extractor.remove_hooks()

    overlay_img = overlay_heatmap_on_image(image_path, cam)
    return overlay_img