import os
import io
import base64
import json
from typing import Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torchvision.models import ResNet
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from flask import Flask, render_template, request

# ---------------- CONFIGURATION ----------------
# Setting template_folder='.' allows index.html to sit in the same folder as app.py
app = Flask(__name__, template_folder='.', static_folder='.')

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "brain_tumor_resnet18.pth"
CLASSES_PATH = "classes.json"

# ---------------- INITIALIZATION ----------------
def load_resources():
    if not os.path.exists(CLASSES_PATH) or not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Missing model weights or classes.json in project folder.")

    with open(CLASSES_PATH, "r") as f:
        classes = json.load(f)

    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model, classes

model, CLASSES = load_resources()

# ---------------- GRAD-CAM LOGIC ----------------
class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self._save_act)
        self.target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, mod, inp, out): self.activations = out
    def _save_grad(self, mod, grad_in, grad_out): self.gradients = grad_out[0]

    def generate(self, x: torch.Tensor, idx: int) -> np.ndarray:
        self.model.zero_grad()
        output = self.model(x)
        output[:, idx].backward()
        
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1))[0].detach().cpu().numpy()
        cam -= cam.min()
        return cam / (cam.max() + 1e-8)

# Target the last convolutional block of ResNet18
gradcam = GradCAM(model, model.layer4[1].conv2)

# ---------------- UTILS ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

# ---------------- WEB ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if 'file' not in request.files: return "No file", 400
    
    file = request.files['file']
    original_pil = Image.open(file).convert("RGB")
    x = transform(original_pil).unsqueeze(0).to(DEVICE)

    # Model Inference
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        conf, idx = torch.max(probs, 1)
    
    label = CLASSES[idx.item()]
    confidence = conf.item() * 100

    # Grad-CAM Visual
    heatmap = gradcam.generate(x, idx.item())
    heatmap_rescaled = Image.fromarray(np.uint8(255 * heatmap)).resize(original_pil.size, resample=Image.BICUBIC)
    
    # Apply Color Map
    cmap = plt.get_cmap("jet")
    colored_heatmap = Image.fromarray((cmap(np.array(heatmap_rescaled) / 255.0)[..., :3] * 255).astype(np.uint8))
    
    # Create Overlay (60% original, 40% heatmap)
    overlay = Image.blend(original_pil, colored_heatmap, alpha=0.4)

    return render_template(
        "index.html",
        prediction=label,
        confidence=f"{confidence:.2f}",
        original_img=to_base64(original_pil),
        gradcam_img=to_base64(overlay)
    )

if __name__ == "__main__":
    app.run(debug=True)