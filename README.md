# NeuroScan-AI: Explainable Brain Tumor Detection

**NeuroScan-AI** is a deep learning web application that classifies Brain MRI scans into four categories: **Glioma, Meningioma, Pituitary Tumor,** and **No Tumor**.

Unlike "black-box" models, this project uses **Grad-CAM** (Gradient-weighted Class Activation Mapping) to highlight the specific regions of the MRI scan that influenced the model's decision, providing clinical transparency.



##  Features

* **Deep Learning:** Uses a fine-tuned ResNet-18 architecture.
* **Explainable AI (XAI):** Generates Grad-CAM heatmaps for visual evidence.
* **Interactive Web App:** User-friendly interface built with Flask, HTML, and CSS.
* **Instant Analysis:** Upload an MRI image and get results + heatmap in seconds.


##  Tech Stack

* **Backend:** Python, Flask, PyTorch
* **Computer Vision:** Torchvision, OpenCV, PIL
* **Frontend:** HTML5, CSS3


##  Project Structure

```text
classification/
│
├── app.py                      # Flask web server & inference logic
├── train.py                    # Script to train/fine-tune the model
├── brain_tumor_resnet18.pth    # Trained model weights
├── templates/
│   └── index.html              # Frontend layout
└── static/
    └── style.css               # Frontend styling

```


##  Installation & Usage

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/NeuroScan-AI.git
cd NeuroScan-AI

```

### 2. Install dependencies

```bash
pip install torch torchvision flask pillow numpy matplotlib

```

### 3. Run the App

```bash
python app.py

```

Open `http://127.0.0.1:5000` in your browser.


##  How it Works

1. **Preprocessing:** The uploaded image is resized to  and normalized.
2. **Classification:** The ResNet-18 model predicts the class with the highest probability.
3. **Visualization:** Grad-CAM extracts gradients from the final convolutional layer to create a heatmap, which is superimposed on the original MRI.


##  License

This project is open-source and available under the MIT License.

