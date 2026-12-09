import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr
from pathlib import Path
from torchvision import models, transforms

CLASSES = ["Adenocarcinoma", "High-grade IN", "Low-grade IN", "Normal", "Polyp"]
MODEL_PATH = Path(__file__).resolve().parent.parent / "v2b_effb0_allmag.pth"

model = models.efficientnet_b0(weights=None)
model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, len(CLASSES)))
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

store = {}
layer = model.features[-1]
def fwd_hook(module, inp, out):
    store["act"] = out
    out.register_hook(lambda g: store.__setitem__("grad", g))
layer.register_forward_hook(fwd_hook)

prep = transforms.Compose([transforms.Resize((256, 256)), transforms.CenterCrop(224)])
to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def predict(img):
    img = prep(img.convert("RGB"))
    x = to_tensor(img).unsqueeze(0)
    model.zero_grad()
    out = model(x)
    probs = torch.softmax(out, dim=1)[0].detach()
    out[0, out.argmax(1).item()].backward()
    act, grad = store["act"][0].detach(), store["grad"][0]
    cam = torch.relu((grad.mean(dim=(1, 2))[:, None, None] * act).sum(0))
    cam = cam / (cam.max() + 1e-8)
    cam = F.interpolate(cam[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
    heat = np.stack([cam, cam * 0.35, np.zeros_like(cam)], axis=-1) * 255
    overlay = (0.6 * np.array(img, dtype=np.float32) + 0.4 * heat).clip(0, 255).astype(np.uint8)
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
