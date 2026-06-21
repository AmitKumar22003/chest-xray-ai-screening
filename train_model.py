"""
train_model.py
--------------
Combined dataset (Indiana + NIH proxy) pe DenseNet121 train karta hai.
4 classes: Normal, Other, Silicosis_Pattern, Emphysema

IMPORTANT: "Silicosis_Pattern" ek PROXY label hai (Fibrosis + Nodule se
banaya gaya), real confirmed silicosis diagnosis nahi hai. Model output
hamesha "pattern suggestive of silicosis, correlate with occupational
history" jaisa likha jaana chahiye, kabhi "silicosis confirmed" nahi.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report
from PIL import Image
import json
import os
from tqdm import tqdm

# ---------------------------------------------------------
# Setup
# ---------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

CSV_PATH = "combined_data.csv"
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20
LR = 1e-4

# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------
df = pd.read_csv(CSV_PATH)
print(f"Total samples: {len(df)}")

classes = sorted(df["label"].unique().tolist())
label_map = {cls: i for i, cls in enumerate(classes)}
print("Classes:", classes)

with open("label_map.json", "w") as f:
    json.dump(label_map, f, indent=2)
print("Saved label_map.json")

df["label_idx"] = df["label"].map(label_map)

# ---------------------------------------------------------
# Train / Val / Test split (stratified)
# ---------------------------------------------------------
train_df, temp_df = train_test_split(
    df, test_size=0.3, stratify=df["label_idx"], random_state=42
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df["label_idx"], random_state=42
)
print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

# ---------------------------------------------------------
# Class weights (imbalance handle karne ke liye)
# ---------------------------------------------------------
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(classes)),
    y=train_df["label_idx"].values
)
print("\nClass weights:")
for cls, w in zip(classes, class_weights):
    print(f"  {cls:20s}: {w:.3f}")

class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)

# ---------------------------------------------------------
# Dataset class
# ---------------------------------------------------------
class XrayDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["filepath"]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = row["label_idx"]
        return image, label

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.4),
    transforms.RandomRotation(12),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.92, 1.08)),
    transforms.ColorJitter(brightness=0.25, contrast=0.25),
    transforms.RandomAutocontrast(p=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.08)),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_dataset = XrayDataset(train_df, transform=train_transform)
val_dataset = XrayDataset(val_df, transform=eval_transform)
test_dataset = XrayDataset(test_df, transform=eval_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ---------------------------------------------------------
# Model: DenseNet121, partial freeze (overfitting se bachne ke liye)
# ---------------------------------------------------------
print("\nLoading DenseNet121 with ImageNet pretrained weights...")
model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)

# Freeze sab layers
for param in model.parameters():
    param.requires_grad = False

# denseblock3 + denseblock4 + classifier unfreeze karo
for param in model.features.denseblock3.parameters():
    param.requires_grad = True
for param in model.features.denseblock4.parameters():
    param.requires_grad = True

num_features = model.classifier.in_features
model.classifier = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_features, len(classes))
)

model = model.to(device)
print(f"Model ready. Output classes: {len(classes)}")

# ---------------------------------------------------------
# Loss, optimizer, scheduler
# ---------------------------------------------------------
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=LR
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# ---------------------------------------------------------
# Training loop with early stopping
# ---------------------------------------------------------
best_val_loss = float("inf")
patience = 7
patience_counter = 0
history = []

for epoch in range(EPOCHS):
    model.train()
    train_loss, train_correct, train_total = 0, 0, 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        train_correct += (preds == labels).sum().item()
        train_total += labels.size(0)

    train_loss /= train_total
    train_acc = train_correct / train_total

    # Validation
    model.eval()
    val_loss, val_correct, val_total = 0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_loss /= val_total
    val_acc = val_correct / val_total

    scheduler.step()

    print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | "
          f"Train Acc: {train_acc*100:.1f}% | Val Loss: {val_loss:.4f} | "
          f"Val Acc: {val_acc*100:.1f}%")

    history.append({
        "epoch": epoch+1, "train_loss": train_loss, "train_acc": train_acc,
        "val_loss": val_loss, "val_acc": val_acc
    })

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), "xray_model.pth")
        print("  ✅ Best model saved!")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"  ⏹ Early stopping at epoch {epoch+1}")
            break

pd.DataFrame(history).to_csv("training_history.csv", index=False)

# ---------------------------------------------------------
# Final test evaluation
# ---------------------------------------------------------
print("\n=== Test Set Evaluation ===")
model.load_state_dict(torch.load("xray_model.pth"))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

print(classification_report(all_labels, all_preds, target_names=classes))
print("\nTraining complete. Model saved as xray_model.pth")
print("\nREMINDER: 'Silicosis_Pattern' predictions are PROXY-based (Fibrosis/Nodule).")
print("Report output must state: pattern suggestive of silicosis, correlate with")
print("occupational history. This is NOT a confirmed diagnosis.")