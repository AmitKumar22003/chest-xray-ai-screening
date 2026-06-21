"""
generate_confusion_matrix.py
------------------------------
Re-creates the same train/val/test split used in train_model.py (same
random_state, so the test set is identical), runs the trained model on
the test set, and saves a confusion matrix image + classification report
text file for presentation purposes.

Run: python generate_confusion_matrix.py
Outputs:
  confusion_matrix.png
  classification_report.txt
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image
import json
import matplotlib.pyplot as plt
import seaborn as sns

CSV_PATH = "combined_data.csv"
LABEL_MAP_PATH = "label_map.json"
MODEL_PATH = "xray_model.pth"
IMG_SIZE = 224
BATCH_SIZE = 16

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ── Load label map ──
with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)
idx_to_label = {v: k for k, v in label_map.items()}
classes = [idx_to_label[i] for i in range(len(idx_to_label))]
print("Classes:", classes)

# ── Recreate identical split (same random_state as train_model.py) ──
df = pd.read_csv(CSV_PATH)
df["label_idx"] = df["label"].map(label_map)

train_df, temp_df = train_test_split(
    df, test_size=0.3, stratify=df["label_idx"], random_state=42
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df["label_idx"], random_state=42
)
print(f"Test set size: {len(test_df)}")

# ── Dataset ──
class XrayDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["filepath"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, row["label_idx"]

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

test_dataset = XrayDataset(test_df, transform=eval_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ── Load model ──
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

# ── Run inference on test set ──
all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# ── Classification report ──
report_text = classification_report(all_labels, all_preds, target_names=classes)
print("\n=== Classification Report ===")
print(report_text)
with open("classification_report.txt", "w") as f:
    f.write("Chest X-Ray Model — Test Set Classification Report\n")
    f.write("=" * 55 + "\n\n")
    f.write(report_text)
print("Saved: classification_report.txt")

# ── Confusion matrix plot ──
cm = confusion_matrix(all_labels, all_preds)
cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
fig.suptitle("Chest X-Ray Model — Confusion Matrix (Test Set)", fontsize=14, fontweight="bold")

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes,
            ax=axes[0], cbar=False)
axes[0].set_title("Counts")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=classes, yticklabels=classes,
            ax=axes[1], cbar=False, vmin=0, vmax=1)
axes[1].set_title("Normalized (Recall per class)")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Saved: confusion_matrix.png")