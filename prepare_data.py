"""
prepare_data.py
---------------
Step 1: Data preparation pipeline
- Merges indiana_projections.csv (image filenames) with indiana_reports.csv (findings + impression)
- Cleans and simplifies MeSH disease labels into usable categories
- Saves a clean merged CSV: data_prepared.csv
Run: python prepare_data.py
"""

import pandas as pd
import numpy as np
import os

# ─────────────────────────────────────────────
# 1. Load CSVs
# ─────────────────────────────────────────────
projections = pd.read_csv('Data/indiana_projections.csv')
reports     = pd.read_csv('Data/indiana_reports.csv')

print(f"Projections rows : {len(projections)}")
print(f"Reports rows     : {len(reports)}")

# ─────────────────────────────────────────────
# 2. Keep only FRONTAL images (lateral skip)
# ─────────────────────────────────────────────
frontal = projections[projections['projection'] == 'Frontal'].copy()
print(f"Frontal images   : {len(frontal)}")

# ─────────────────────────────────────────────
# 3. Merge on 'uid'
# ─────────────────────────────────────────────
df = frontal.merge(reports[['uid','MeSH','findings','impression']], on='uid', how='inner')
print(f"After merge      : {len(df)} rows")

# ─────────────────────────────────────────────
# 4. Drop rows where findings OR impression is missing
# ─────────────────────────────────────────────
df = df.dropna(subset=['findings', 'impression'])
print(f"After dropna     : {len(df)} rows")

# ─────────────────────────────────────────────
# 5. Verify images exist on disk
# ─────────────────────────────────────────────
IMG_FOLDER = 'Data/images'

def image_exists(fname):
    return os.path.exists(os.path.join(IMG_FOLDER, fname))

df['img_exists'] = df['filename'].apply(image_exists)
missing = df[~df['img_exists']]
if len(missing) > 0:
    print(f"WARNING: {len(missing)} image files missing from disk — removing them")
df = df[df['img_exists']].drop(columns=['img_exists'])
print(f"After image check: {len(df)} rows")

# ─────────────────────────────────────────────
# 6. Simplify MeSH labels into clean disease categories
#    MeSH looks like: "Cardiomegaly/borderline;Pulmonary Artery/enlarged"
#    We map these to simple English labels
# ─────────────────────────────────────────────

# Mapping: keyword (lowercase) → simplified label
LABEL_MAP = {
    'normal'                  : 'Normal',
    'no finding'              : 'Normal',
    'cardiomegaly'            : 'Cardiomegaly',
    'pleural effusion'        : 'Pleural Effusion',
    'effusion'                : 'Pleural Effusion',
    'pneumonia'               : 'Pneumonia',
    'pneumothorax'            : 'Pneumothorax',
    'atelectasis'             : 'Atelectasis',
    'nodule'                  : 'Nodule/Mass',
    'mass'                    : 'Nodule/Mass',
    'fibrosis'                : 'Fibrosis',
    'interstitial'            : 'Interstitial Disease',
    'emphysema'               : 'Emphysema',
    'edema'                   : 'Pulmonary Edema',
    'consolidation'           : 'Consolidation',
    'infiltrat'               : 'Infiltration',
    'tuberculosis'            : 'Tuberculosis',
    'fracture'                : 'Fracture',
    'scoliosis'               : 'Scoliosis',
    'hernia'                  : 'Hernia',
    'opacity'                 : 'Opacity',
    'chronic obstructive'     : 'COPD',
    'copd'                    : 'COPD',
    'bullous'                 : 'COPD',
    'pulmonary hypertension'  : 'Pulmonary Hypertension',
    'vascular'                : 'Vascular Abnormality',
    'aortic'                  : 'Aortic Abnormality',
    'pleural thickening'      : 'Pleural Thickening',
    'thickening'              : 'Pleural Thickening',
    'calcinosis'              : 'Calcification',
    'calcif'                  : 'Calcification',
    'silicosis'               : 'Silicosis',
    'pneumoconiosis'          : 'Silicosis',
}

def mesh_to_label(mesh_str):
    """
    Takes a MeSH string like 'Cardiomegaly/borderline;Effusion'
    Returns the first matched simplified label, or 'Other' if no match.
    """
    if pd.isna(mesh_str):
        return 'Other'
    
    mesh_lower = mesh_str.lower()
    
    # Check normal first
    if 'normal' in mesh_lower:
        return 'Normal'
    
    # Check each keyword
    for keyword, label in LABEL_MAP.items():
        if keyword in mesh_lower:
            return label
    
    return 'Other'

df['label'] = df['MeSH'].apply(mesh_to_label)

# ─────────────────────────────────────────────
# 7. Show label distribution
# ─────────────────────────────────────────────
print("\n=== Label Distribution ===")
dist = df['label'].value_counts()
print(dist.to_string())
print(f"\nTotal unique labels : {df['label'].nunique()}")
print(f"Total samples       : {len(df)}")

# ─────────────────────────────────────────────
# 8. Save clean CSV
# ─────────────────────────────────────────────
SAVE_COLS = ['uid', 'filename', 'label', 'findings', 'impression']
df[SAVE_COLS].to_csv('data_prepared.csv', index=False)
print("\n✅ Saved: data_prepared.csv")

# ─────────────────────────────────────────────
# 9. Quick sanity check — print 3 sample rows
# ─────────────────────────────────────────────
print("\n=== Sample rows ===")
for _, row in df[SAVE_COLS].head(3).iterrows():
    print(f"\nFile      : {row['filename']}")
    print(f"Label     : {row['label']}")
    print(f"Findings  : {row['findings'][:120]}...")
    print(f"Impression: {row['impression'][:100]}...")
    print("-" * 60)
