"""
combine_datasets.py
--------------------
Indiana dataset (data_prepared.csv) aur NIH proxy dataset (nih_prepared.csv)
ko ek single unified training CSV mein combine karta hai.

Indiana dataset ke labels ko NIH ke proxy categories ke saath align karta hai
taaki final model ek consistent label set pe train ho.
"""

import pandas as pd
import os

INDIANA_CSV = "data_prepared.csv"
NIH_CSV = "nih_prepared.csv"
OUTPUT_CSV = "combined_data.csv"

print("Loading datasets...")
indiana = pd.read_csv(INDIANA_CSV)
nih = pd.read_csv(NIH_CSV)

print(f"Indiana rows: {len(indiana)}")
print(f"NIH rows: {len(nih)}")
print()
print("Indiana columns:", indiana.columns.tolist())
print("NIH columns:", nih.columns.tolist())

# ---------------------------------------------------------
# Step 1: Indiana labels ko NIH proxy categories ke saath map karo
# ---------------------------------------------------------
def map_indiana_label(label):
    """
    Indiana dataset ke text labels ko NIH proxy label set ke saath align karta hai.
    """
    if label == "Normal":
        return "Normal"
    elif label in ["Nodule/Mass", "Interstitial Disease"]:
        # Interstitial disease + Nodule/Mass dono fibrotic/nodular pattern
        # ke close hain -> Silicosis_Pattern proxy mein daalte hain
        return "Silicosis_Pattern"
    elif label == "Emphysema":
        return "Emphysema"
    else:
        # Cardiomegaly, Calcification, Atelectasis, Pleural Effusion,
        # Scoliosis, Fracture, Pneumonia, etc. -> "Other"
        return "Other"

indiana["unified_label"] = indiana["label"].apply(map_indiana_label)

# Indiana ka image path banao (File column existing hai)
indiana["filepath"] = indiana["filename"].apply(
    lambda x: os.path.join("Data", "images", x)
)
indiana["source"] = "Indiana"

indiana_final = indiana[["filename", "filepath", "unified_label", "findings", "source"]].rename(
    columns={"unified_label": "label"}
)

# ---------------------------------------------------------
# Step 2: NIH side - "Mass" ko bhi "Other" mein daal sakte hain ya alag rakh sakte hain
# Filhal Mass ko Other ke saath merge karte hain taaki classes zyada na ho jaayein
# ---------------------------------------------------------
def map_nih_label(label):
    if label == "Mass":
        return "Other"
    return label

nih["unified_label"] = nih["label"].apply(map_nih_label)
nih_final = nih[["filename", "filepath", "unified_label", "findings", "source"]].rename(
    columns={"unified_label": "label"}
)

# ---------------------------------------------------------
# Step 3: Combine
# ---------------------------------------------------------
combined = pd.concat([indiana_final, nih_final], ignore_index=True)

# Verify all filepaths exist
print("\nVerifying file existence...")
exists_mask = combined["filepath"].apply(os.path.exists)
missing = (~exists_mask).sum()
print(f"Missing files: {missing}")
combined = combined[exists_mask].copy()

combined.to_csv(OUTPUT_CSV, index=False)

print("\n=== Final Combined Label Distribution ===")
print(combined["label"].value_counts())
print(f"\nTotal samples: {len(combined)}")
print(f"Saved: {OUTPUT_CSV}")