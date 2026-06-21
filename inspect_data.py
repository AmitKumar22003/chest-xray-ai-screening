""" import pandas as pd

projections = pd.read_csv('data/indiana_projections.csv')
reports = pd.read_csv('data/indiana_reports.csv')

print("=== indiana_projections.csv ===")
print("Columns:", projections.columns.tolist())
print(projections.head())
print("Total rows:", len(projections))

print("\n=== indiana_reports.csv ===")
print("Columns:", reports.columns.tolist())
print(reports.head())
print("Total rows:", len(reports)) """
# inspect_data.py mein ye add karo (neeche wala part replace karo)
import os

images_folder = 'Data/images'
all_images = os.listdir(images_folder)
print(f"Total images in folder: {len(all_images)}")
print("Sample filenames:", all_images[:5])

# Check: kya projections CSV ki filenames images folder se match karti hain?
import pandas as pd
projections = pd.read_csv('Data/indiana_projections.csv')
frontal = projections[projections['projection'] == 'Frontal']
print(f"\nFrontal images in CSV: {len(frontal)}")

# Check first few matches
found = 0
not_found = 0
for fname in frontal['filename'].head(20):
    path = os.path.join(images_folder, fname)
    if os.path.exists(path):
        found += 1
    else:
        not_found += 1
print(f"Found: {found}, Not found: {not_found} (out of first 20)")