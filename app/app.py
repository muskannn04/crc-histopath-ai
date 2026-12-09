"""Gradio web demo for colorectal histopathology image classification."""

import sys
from pathlib import Path

import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms

# Add project root to sys.path so `src` imports work when running `python app/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.gradcam import GradCAM

CLASSES = ["Adenocarcinoma", "High-grade IN", "Low-grade IN", "Normal", "Polyp"]
MODEL_PATH = ROOT_DIR / "v2b_effb0_allmag.pth"

# Load the trained EfficientNet-B0 classifier on CPU
model = models.efficientnet_b0(weights=None)
model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, len(CLASSES)))
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# Attach Grad-CAM to the final convolutional block
gradcam = GradCAM(model, model.features[-1])

# Preprocessing matching the training/validation pipeline
prep = transforms.Compose([transforms.Resize((256, 256)), transforms.CenterCrop(224)])
to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict(img):
    """Run class prediction and return class probabilities with a Grad-CAM overlay."""
    img = prep(img.convert("RGB"))
    x = to_tensor(img).unsqueeze(0)

    model.zero_grad()
    out = model(x)
    probs = torch.softmax(out, dim=1)[0].detach()

    # Backpropagate from the top predicted class to compute Grad-CAM
    out[0, out.argmax(1).item()].backward()
    overlay = gradcam.make_overlay(img)
    return {c: float(probs[i]) for i, c in enumerate(CLASSES)}, overlay


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Histopathology image (any magnification)"),
    outputs=[gr.Label(num_top_classes=5, label="Prediction"),
             gr.Image(label="Grad-CAM: where the model looked (red = most important)")],
    title="Colorectal Histopathology Classifier (V2)",
    description="Student research prototype. Not for medical use.",
)

if __name__ == "__main__":
    demo.launch()
