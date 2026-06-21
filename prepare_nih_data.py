"""
prepare_nih_data.py
--------------------
NIH ChestX-ray14 dataset se relevant images filter karta hai aur
silicosis-pattern proxy labels banata hai (Fibrosis + Nodule ko combine karke).

IMPORTANT DISCLAIMER (code aur reports dono mein reflect hona chahiye):
"Silicosis_Pattern" label ek PROXY hai, real silicosis diagnosis NAHI hai.
Silicosis ek occupational disease hai jiska confirm diagnosis occupational
history (stone/mine work exposure) ke bina sirf X-ray se nahi ho sakta.
Ye model sirf "fibrotic/nodular pattern jo silicosis mein dikhta hai" detect
karta hai — final report mein hamesha "occupational history se correlate
karein" likha jana chahiye.
"""

import pandas as pd
import os

NIH_DIR = "NIH_data"
IMAGES_DIR = os.path.join(NIH_DIR, "images")
CSV_PATH = os.path.join(NIH_DIR, "Data_Entry_2017.csv")
OUTPUT_CSV = "nih_prepared.csv"

print("Loading NIH CSV...")
df = pd.read_csv(CSV_PATH)

print("Checking which images are actually downloaded...")
downloaded = set(os.listdir(IMAGES_DIR))
df = df[df["Image Index"].isin(downloaded)].copy()
print(f"Matched images: {len(df)}")

# ---------------------------------------------------------
# Step 1: Label mapping logic
# ---------------------------------------------------------
def map_label(finding_labels):
    """
    Har image ko ek single category mein daalta hai, priority order ke saath.
    Multi-label cases mein, sabse clinically important label pehle check hota hai.
    """
    labels = finding_labels.split("|")

    has_fibrosis = "Fibrosis" in labels
    has_nodule = "Nodule" in labels
    has_mass = "Mass" in labels
    has_emphysema = "Emphysema" in labels
    has_normal = "No Finding" in labels

    # Silicosis-pattern proxy: Fibrosis OR Nodule (ya dono)
    if has_fibrosis or has_nodule:
        return "Silicosis_Pattern"
    elif has_mass:
        return "Mass"
    elif has_emphysema:
        return "Emphysema"
    elif has_normal:
        return "Normal"
    else:
        return "Other"


print("Mapping labels...")
df["proxy_label"] = df["Finding Labels"].apply(map_label)

# ---------------------------------------------------------
# Step 2: Keep only relevant categories
# ---------------------------------------------------------
keep_labels = ["Silicosis_Pattern", "Mass", "Emphysema", "Normal"]
df_filtered = df[df["proxy_label"].isin(keep_labels)].copy()

# Normal cases bahut zyada hain (31,161) — balance ke liye limit karte hain
# taaki dataset bahut Normal-heavy na ho jaaye
normal_cap = 3000
normal_rows = df_filtered[df_filtered["proxy_label"] == "Normal"]
if len(normal_rows) > normal_cap:
    normal_rows = normal_rows.sample(n=normal_cap, random_state=42)

non_normal_rows = df_filtered[df_filtered["proxy_label"] != "Normal"]

df_final = pd.concat([non_normal_rows, normal_rows], ignore_index=True)

# ---------------------------------------------------------
# Step 3: Build final columns (Indiana dataset format ke compatible)
# ---------------------------------------------------------
df_final["filepath"] = df_final["Image Index"].apply(
    lambda x: os.path.join(IMAGES_DIR, x)
)
df_final["source"] = "NIH"

# Findings/Impression text NIH dataset mein nahi hota (sirf labels hote hain)
# isliye hum proxy descriptive text generate karte hain, real radiologist text nahi
def generate_proxy_text(label):
    if label == "Silicosis_Pattern":
        return ("Nodular and/or fibrotic opacities noted, pattern consistent with "
                "silicosis-type changes. Correlate with occupational history "
                "(stone/mine dust exposure) for confirmation.")
    elif label == "Mass":
        return "Mass lesion noted in lung field. Further evaluation recommended."
    elif label == "Emphysema":
        return "Hyperinflation and emphysematous changes noted."
    elif label == "Normal":
        return "No significant abnormality detected."
    return "Finding noted, see label."

df_final["proxy_findings"] = df_final["proxy_label"].apply(generate_proxy_text)

final_cols = ["Image Index", "filepath", "proxy_label", "proxy_findings", "source"]
df_export = df_final[final_cols].rename(columns={
    "Image Index": "filename",
    "proxy_label": "label",
    "proxy_findings": "findings"
})

df_export.to_csv(OUTPUT_CSV, index=False)

# ---------------------------------------------------------
# Step 4: Summary
# ---------------------------------------------------------
print("\n=== Final Label Distribution (NIH proxy dataset) ===")
print(df_export["label"].value_counts())
print(f"\nTotal samples: {len(df_export)}")
print(f"Saved: {OUTPUT_CSV}")
print("\nNOTE: 'Silicosis_Pattern' is a PROXY label (Fibrosis + Nodule combined).")
print("It does NOT represent confirmed silicosis diagnosis.")