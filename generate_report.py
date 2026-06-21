"""
generate_report.py
-------------------
Naya combined model (Indiana + NIH proxy) use karke X-ray report generate karta hai.
Classes: Emphysema, Normal, Other, Silicosis_Pattern

IMPORTANT: Silicosis_Pattern ek PROXY prediction hai (Fibrosis/Nodule patterns se
banaya gaya), confirmed silicosis diagnosis NAHI hai. Report mein hamesha
occupational history correlation ka disclaimer dikhega.
"""

import argparse
import json
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import os

import gradcam

MODEL_PATH = "xray_model.pth"
LABEL_MAP_PATH = "label_map.json"
DATA_CSV = "combined_data.csv"
IMG_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------
# Load label map
# ---------------------------------------------------------
with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)
idx_to_label = {v: k for k, v in label_map.items()}
classes = [idx_to_label[i] for i in range(len(idx_to_label))]

# ---------------------------------------------------------
# Load model
# ---------------------------------------------------------
print("Loading model...")
model = models.densenet121(weights=None)
num_features = model.classifier.in_features
model.classifier = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_features, len(classes))
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()
print(f"Model loaded | Classes: {classes}")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------
# Report text templates per class
# ---------------------------------------------------------
REPORT_TEMPLATES = {
    "Normal": {
        "summary": "No significant abnormality detected.",
        "recommendation": "Routine follow-up as clinically indicated.",
        "color": "green"
    },
    "Emphysema": {
        "summary": "Findings suggestive of hyperinflation / emphysematous changes.",
        "recommendation": "Clinical correlation recommended. Consider pulmonary function tests if symptomatic.",
        "color": "orange"
    },
    "Other": {
        "summary": "Non-specific abnormal finding detected, not matching a specific high-confidence category.",
        "recommendation": "Radiologist review recommended for precise characterization.",
        "color": "orange"
    },
    "Silicosis_Pattern": {
        "summary": ("Nodular and/or fibrotic opacities detected. This pattern can be seen in "
                     "silicosis as well as other fibrotic/granulomatous lung conditions."),
        "recommendation": ("THIS IS NOT A CONFIRMED SILICOSIS DIAGNOSIS. Correlate clinically with "
                            "occupational history (stone-cutting, mining, sandblasting, or other "
                            "silica-dust exposure). Refer to a pulmonologist/radiologist for "
                            "confirmatory evaluation (HRCT, PFTs, occupational history review)."),
        "color": "red"
    },
}

# ---------------------------------------------------------
# Similar cases lookup (only works for Indiana-sourced rows, which have real findings)
# ---------------------------------------------------------
def get_similar_cases(predicted_label, n=2):
    if not os.path.exists(DATA_CSV):
        return []
    df = pd.read_csv(DATA_CSV)
    matches = df[(df["label"] == predicted_label) & (df["source"] == "Indiana")]
    if len(matches) == 0:
        matches = df[df["label"] == predicted_label]
    if len(matches) == 0:
        return []
    sample = matches.sample(n=min(n, len(matches)), random_state=None)
    return sample[["filename", "findings"]].to_dict("records")

# ---------------------------------------------------------
# Main prediction + report function
# ---------------------------------------------------------
def predict_and_report(image_path):
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

    pred_idx = probs.argmax()
    pred_label = idx_to_label[pred_idx]
    confidence = probs[pred_idx] * 100

    print(f"\nProcessing image: {image_path}")
    print(f"Prediction: {pred_label} ({confidence:.1f}% confidence)\n")

    template = REPORT_TEMPLATES[pred_label]

    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("CHEST X-RAY AI SCREENING REPORT")
    report_lines.append("(Offline AI tool — Research/Screening use only)")
    report_lines.append("=" * 60)
    report_lines.append(f"\nImage: {os.path.basename(image_path)}")
    report_lines.append(f"\nAI Prediction: {pred_label}")
    report_lines.append(f"Confidence: {confidence:.1f}%")
    report_lines.append("\nProbability distribution:")
    for i, cls in enumerate(classes):
        bar = "#" * int(probs[i] * 30)
        report_lines.append(f"  {cls:20s}: {probs[i]*100:5.1f}% {bar}")

    report_lines.append(f"\nFindings Summary:\n  {template['summary']}")
    report_lines.append(f"\nRecommendation:\n  {template['recommendation']}")

    similar = get_similar_cases(pred_label)
    if similar:
        report_lines.append("\nSimilar cases from reference database:")
        for case in similar:
            report_lines.append(f"  - {case['filename']}: {case['findings'][:150]}...")

    report_lines.append("\n" + "=" * 60)
    report_lines.append("DISCLAIMER: This is an AI screening tool, NOT a diagnostic")
    report_lines.append("device. Silicosis_Pattern predictions are based on proxy")
    report_lines.append("radiological features (fibrosis/nodule patterns) and do NOT")
    report_lines.append("constitute a confirmed diagnosis. All findings must be")
    report_lines.append("reviewed by a qualified radiologist/pulmonologist along with")
    report_lines.append("clinical and occupational history.")
    report_lines.append("=" * 60)

    report_text = "\n".join(report_lines)
    print(report_text)
    return report_text, pred_label, confidence, probs, pred_idx


def generate_heatmap(image_path, pred_idx):
    """
    Generates a Grad-CAM heatmap overlay for the given image and predicted class.
    Returns a PIL Image. Caller is responsible for saving/displaying it.
    """
    return gradcam.generate_gradcam_overlay(model, image_path, pred_idx, device)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to X-ray image")
    parser.add_argument("--save", help="Path to save report as .txt")
    parser.add_argument("--heatmap", help="Path to save Grad-CAM heatmap image (e.g. heatmap.png)")
    args = parser.parse_args()

    report_text, pred_label, confidence, probs, pred_idx = predict_and_report(args.image)

    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            f.write(report_text)
        print(f"\nReport saved to: {args.save}")

    if args.heatmap:
        overlay = generate_heatmap(args.image, pred_idx)
        overlay.save(args.heatmap)
        print(f"Heatmap saved to: {args.heatmap}")