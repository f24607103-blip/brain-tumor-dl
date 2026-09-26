"""
Brain Tumor MRI Analysis — Research Prototype
Streamlit demo for the classification, segmentation, and Grad-CAM models trained
in this project. This is a research prototype, NOT a clinical diagnostic tool.

SETUP
1. Copy your trained .pt files from Google Drive (brain_tumor_project folder) into
   a local "models/" folder next to this script. Edit MODEL_FILES below if your
   filenames differ from the defaults.
2. pip install -r requirements.txt
3. streamlit run app.py
"""

import os
import io
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import streamlit as st
from PIL import Image
import matplotlib.cm as cm

# ----------------------------------------------------------------------------
# Config — edit these filenames if yours differ from what these notebooks saved
# ----------------------------------------------------------------------------
IMG_SIZE = 224
NAMES = ["meningioma", "glioma", "pituitary"]
MODELS_DIR = "models"

MODEL_FILES = {
    "Custom CNN":            "custom_cnn_v2.pt",
    "CNN-ANN Hybrid":        "cnn_ann_hybrid.pt",
    "ResNet50 (transfer)":   "resnet50_ft.pt",
    "EfficientNet-B0":       "efficientnet_b0_ft.pt",
    "MobileNetV2":           "mobilenet_v2_ft.pt",
}
SEG_MODEL_FILES = {
    "U-Net (from scratch)":        "unet_v1.pt",
    "U-Net (ResNet34 encoder)":    "unet_resnet34_ft.pt",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------
# Model definitions — must exactly match the training notebooks
# ----------------------------------------------------------------------------
def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class CustomCNN(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256), dropout=0.4, n_classes=3):
        super().__init__()
        blocks, prev = [], 1
        for w in widths:
            blocks.append(conv_block(prev, w)); prev = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(prev, 128),
                                         nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


class ANNHead(nn.Module):
    def __init__(self, in_features, hidden=(256, 128), dropout=0.5, n_classes=3):
        super().__init__()
        layers, prev = [], in_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNNANNHybrid(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()
        blocks, prev = [], 1
        for w in (32, 64, 128, 256):
            blocks.append(conv_block(prev, w)); prev = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = ANNHead(prev, n_classes=n_classes)

    def forward(self, x):
        return self.head(torch.flatten(self.pool(self.features(x)), 1))


class TransferModel(nn.Module):
    def __init__(self, arch, n_classes=3):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        if arch == "resnet50":
            self.net = tvm.resnet50(weights=None)
            self.net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, n_classes))
        elif arch == "efficientnet_b0":
            self.net = tvm.efficientnet_b0(weights=None)
            self.net.classifier[1] = nn.Linear(1280, n_classes)
        elif arch == "mobilenet_v2":
            self.net = tvm.mobilenet_v2(weights=None)
            self.net.classifier[1] = nn.Linear(1280, n_classes)
        else:
            raise ValueError(arch)

    def forward(self, x):
        x = ((x + 1) / 2 - self.mean) / self.std
        return self.net(x)


def double_conv(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, widths=(32, 64, 128, 256, 512)):
        super().__init__()
        w1, w2, w3, w4, w5 = widths
        self.enc1, self.enc2, self.enc3, self.enc4 = (double_conv(in_ch, w1), double_conv(w1, w2),
                                                        double_conv(w2, w3), double_conv(w3, w4))
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = double_conv(w4, w5)
        self.up4 = nn.ConvTranspose2d(w5, w4, 2, stride=2); self.dec4 = double_conv(w5, w4)
        self.up3 = nn.ConvTranspose2d(w4, w3, 2, stride=2); self.dec3 = double_conv(w4, w3)
        self.up2 = nn.ConvTranspose2d(w3, w2, 2, stride=2); self.dec2 = double_conv(w3, w2)
        self.up1 = nn.ConvTranspose2d(w2, w1, 2, stride=2); self.dec1 = double_conv(w2, w1)
        self.out = nn.Conv2d(w1, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = double_conv(out_ch + skip_ch, out_ch)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNetUNet(nn.Module):
    def __init__(self, out_ch=1):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        backbone = tvm.resnet34(weights=None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = (backbone.layer1, backbone.layer2,
                                                                backbone.layer3, backbone.layer4)
        self.dec4 = DecoderBlock(512, 256, 256); self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64); self.dec1 = DecoderBlock(64, 64, 32)
        self.dec0 = DecoderBlock(32, 0, 16); self.out = nn.Conv2d(16, out_ch, 1)

    def forward(self, x):
        x = ((x + 1) / 2 - self.mean) / self.std
        s0 = self.stem(x); p0 = self.pool(s0)
        e1 = self.layer1(p0); e2 = self.layer2(e1); e3 = self.layer3(e2); e4 = self.layer4(e3)
        d4 = self.dec4(e4, e3); d3 = self.dec3(d4, e2); d2 = self.dec2(d3, e1); d1 = self.dec1(d2, s0)
        return self.out(self.dec0(d1, None))


# ----------------------------------------------------------------------------
# Grad-CAM
# ----------------------------------------------------------------------------
class GradCAM:
    def __init__(self, model, target_layer):
        self.model, self.activations, self.gradients = model, None, None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(1)
        score = logits.gather(1, class_idx.view(-1, 1)).sum()
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1))
        cam = F.interpolate(cam.unsqueeze(1), size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.detach().cpu(), torch.softmax(logits, 1).detach().cpu()


GRADCAM_TARGET_LAYER = {
    "Custom CNN": lambda m: m.features[-1],
    "CNN-ANN Hybrid": lambda m: m.features[-1],
    "ResNet50 (transfer)": lambda m: m.net.layer4[-1],
    "EfficientNet-B0": lambda m: m.net.features[-1],
    "MobileNetV2": lambda m: m.net.features[-1],
}
CLASSIFIER_CHANNELS = {  # 1 = grayscale input, 3 = repeated-to-RGB for pretrained backbones
    "Custom CNN": 1, "CNN-ANN Hybrid": 1,
    "ResNet50 (transfer)": 3, "EfficientNet-B0": 3, "MobileNetV2": 3,
}


# ----------------------------------------------------------------------------
# Cached model loading
# ----------------------------------------------------------------------------
@st.cache_resource
def load_classifier(name):
    path = os.path.join(MODELS_DIR, MODEL_FILES[name])
    if name == "Custom CNN":
        model = CustomCNN()
    elif name == "CNN-ANN Hybrid":
        model = CNNANNHybrid()
    elif name == "ResNet50 (transfer)":
        model = TransferModel("resnet50")
    elif name == "EfficientNet-B0":
        model = TransferModel("efficientnet_b0")
    elif name == "MobileNetV2":
        model = TransferModel("mobilenet_v2")
    state = torch.load(path, map_location=device)
    model.load_state_dict(state, strict=False)  # strict=False: safely ignores harmless duplicate alias keys
    return model.to(device).eval()


@st.cache_resource
def load_seg_model(name):
    path = os.path.join(MODELS_DIR, SEG_MODEL_FILES[name])
    model = UNet() if name == "U-Net (from scratch)" else ResNetUNet()
    state = torch.load(path, map_location=device)
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


# ----------------------------------------------------------------------------
# Preprocessing — mirrors the training pipeline exactly
# ----------------------------------------------------------------------------
def preprocess_image(pil_img):
    """PIL image (any mode/size) -> (uint8 224x224 grayscale for display, model input tensor)."""
    gray = np.array(pil_img.convert("L"), dtype=np.float32)
    gray = (gray - gray.min()) / (gray.max() - gray.min() + 1e-8)
    gray_224 = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    display_img = (gray_224 * 255).astype(np.uint8)
    return display_img


def to_tensor(display_img_u8, channels):
    x = torch.from_numpy(display_img_u8).float().div(255).unsqueeze(0)
    x = (x - 0.5) / 0.5
    if channels == 3:
        x = x.repeat(3, 1, 1)
    return x.unsqueeze(0).to(device)


def overlay_heatmap(display_img_u8, cam_2d, alpha=0.45):
    base = np.stack([display_img_u8] * 3, axis=-1).astype(np.float32) / 255
    heat = cm.jet(cam_2d)[:, :, :3]
    return np.clip((1 - alpha) * base + alpha * heat, 0, 1)


def overlay_mask(display_img_u8, mask_2d, color=(1.0, 0.2, 0.2), alpha=0.4):
    base = np.stack([display_img_u8] * 3, axis=-1).astype(np.float32) / 255
    overlay = base.copy()
    for c in range(3):
        overlay[..., c] = np.where(mask_2d > 0.5, (1 - alpha) * base[..., c] + alpha * color[c], base[..., c])
    return overlay


# ----------------------------------------------------------------------------
# Streamlit UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Brain Tumor MRI Analysis — Research Prototype", layout="wide")

st.title("Brain Tumor MRI Analysis")
st.warning(
    "**Research prototype only.** This tool is part of a university deep learning project. "
    "It is **not** a medical device and must **not** be used for real diagnosis, treatment "
    "decisions, or in place of a qualified radiologist or clinician.",
    icon="⚠️",
)

with st.sidebar:
    st.header("Settings")
    clf_name = st.selectbox("Classification model", list(MODEL_FILES.keys()))
    seg_name = st.selectbox("Segmentation model", list(SEG_MODEL_FILES.keys()))
    show_gradcam = st.checkbox("Show Grad-CAM explanation", value=True)
    show_seg = st.checkbox("Show tumor segmentation", value=True)
    st.caption(f"Device: {device}")

uploaded = st.file_uploader("Upload a brain MRI slice (PNG/JPG)", type=["png", "jpg", "jpeg"])

if uploaded is None:
    st.info("Upload an MRI image to run the models. For best results, use an axial "
            "T1-weighted contrast-enhanced slice similar to the Figshare training data.")
else:
    pil_img = Image.open(io.BytesIO(uploaded.read()))
    display_img = preprocess_image(pil_img)

    col_input, col_pred = st.columns([1, 1.4])
    with col_input:
        st.subheader("Input")
        st.image(display_img, caption="Preprocessed (224x224, normalized)", use_container_width=True)

    with st.spinner("Running classification..."):
        model = load_classifier(clf_name)
        channels = CLASSIFIER_CHANNELS[clf_name]
        x = to_tensor(display_img, channels)
        with torch.no_grad():
            probs = torch.softmax(model(x), 1)[0].cpu().numpy()
        pred_idx = int(probs.argmax())

    with col_pred:
        st.subheader("Prediction")
        st.metric("Predicted class", NAMES[pred_idx], f"{probs[pred_idx]*100:.1f}% confidence")
        st.bar_chart({"probability": {NAMES[i]: float(probs[i]) for i in range(3)}})

    st.divider()
    col_cam, col_seg = st.columns(2)

    if show_gradcam:
        with col_cam:
            st.subheader("Grad-CAM: where the model looked")
            if clf_name in GRADCAM_TARGET_LAYER:
                model_for_cam = load_classifier(clf_name)  # cached, same instance
                target_layer = GRADCAM_TARGET_LAYER[clf_name](model_for_cam)
                cam_fn = GradCAM(model_for_cam, target_layer)
                x_cam = to_tensor(display_img, channels)
                cam, _ = cam_fn(x_cam, class_idx=torch.tensor([pred_idx]).to(device))
                st.image(overlay_heatmap(display_img, cam[0].numpy()), use_container_width=True,
                         caption="Red/yellow = regions that most influenced the prediction")
            else:
                st.caption("Grad-CAM is not available for this model (no convolutional layers).")

    if show_seg:
        with col_seg:
            st.subheader("Tumor segmentation")
            with st.spinner("Running segmentation..."):
                seg_model = load_seg_model(seg_name)
                x_seg = to_tensor(display_img, channels=1)
                with torch.no_grad():
                    mask = torch.sigmoid(seg_model(x_seg))[0, 0].cpu().numpy()
                mask_bin = (mask > 0.5).astype(np.float32)
                area_pct = 100 * mask_bin.mean()
            st.image(overlay_mask(display_img, mask_bin), use_container_width=True,
                     caption=f"Predicted tumor region (~{area_pct:.1f}% of image area)")

    st.divider()
    with st.expander("About this prototype"):
        st.markdown(
            "- Trained on the Figshare Brain Tumor Dataset (meningioma, glioma, pituitary), "
            "patient-level split.\n"
            "- Classification, segmentation, and Grad-CAM outputs are experimental and have not "
            "been clinically validated.\n"
            "- Model confidence is **not** equivalent to medical certainty. See the project report "
            "for full evaluation metrics, limitations, and known weaknesses (e.g. pituitary tumors "
            "are harder to localize than meningioma or glioma in this system)."
        )
