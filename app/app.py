import torch
import torch.nn as nn
import gradio as gr
from pathlib import Path
from torchvision import models, transforms

CLASSES = ["Adenocarcinoma", "High-grade IN", "Low-grade IN", "Normal", "Polyp"]
MODEL_PATH = Path(__file__).resolve().parent.parent / "resnet50_100x.pth"

model = models.resnet50(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, len(CLASSES)))
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def predict(img):
    x = tf(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    return {c: float(probs[i]) for i, c in enumerate(CLASSES)}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Histopathology image (100x)"),
    outputs=gr.Label(num_top_classes=5, label="Prediction"),
    title="Colorectal Histopathology Classifier (V1)",
    description="Student research prototype. Not for medical use.",
)

if __name__ == "__main__":
    demo.launch()
