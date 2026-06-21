# 🩻 RadioScan AI — Offline Chest X-Ray Screening System

An offline, AI-powered chest X-ray screening console that classifies X-rays
into 4 categories, generates structured radiology-style reports, visualizes
model attention via Grad-CAM, and exports professional PDF reports — all
running **100% locally**, with no internet connection or API key required.

---

## ⚠️ Disclaimer

> This is a **research / educational screening tool**, NOT a certified
> medical diagnostic device. It must never be the sole basis for any
> clinical decision. All predictions require review by a qualified
> radiologist or pulmonologist, along with the patient's clinical and
> occupational history.
>
> **`Silicosis_Pattern` is a proxy label**, not a confirmed silicosis
> diagnosis. It is built from NIH ChestX-ray14's "Fibrosis" + "Nodule"
> findings — radiological patterns that *can* appear in silicosis, but
> also in several other conditions. Confirming silicosis requires a
> documented history of silica-dust exposure, which cannot be determined
> from an image alone.

---

## 🧠 At a Glance

| | |
|---|---|
| **Model** | DenseNet121 (ImageNet pretrained, partially fine-tuned) |
| **Classes** | Normal · Emphysema · Other · Silicosis_Pattern |
| **Training data** | 13,144 images (Indiana + NIH ChestX-ray14 subset) |
| **Test accuracy** | 51% (4-class; random baseline = 25%) |
| **Hardware used** | NVIDIA RTX 3050 Laptop GPU |
| **Runtime mode** | Fully offline — no internet, no API key |
| **Interface** | Custom desktop GUI ("RadioScan-X1" console) |

---

## 🖥️ Application Features

```
┌──────────────────────────────┬──────────────────────────────────┐
│   IMAGING VIEWPORT            │   SCAN REPORT TERMINAL            │
│                               │                                    │
│   [ X-ray / Heatmap preview ] │   >> AI Prediction                │
│                               │   >> Probability distribution     │
│   ── PATIENT INFO ──          │   >> Findings summary             │
│    Name / Age / Gender /      │   >> Recommendation               │
│    Doctor                     │   >> Similar reference cases      │
│                               │   >> Disclaimer                   │
│   ── SCAN CONTROLS ──         │                                    │
│    Load X-Ray                │                                    │
│    Run Scan Analysis         │                                    │
│    Toggle Heatmap            │                                    │
│    Reset Console             │                                    │
│                               │                                    │
│   ── EXPORT ──                │                                    │
│    Export Report (.txt)      │                                    │
│    Export PDF Report         │                                    │
│                               │                                    │
│   ── MODEL INSIGHTS ──        │                                    │
│    View Training Graph       │                                    │
│    Model Evaluation          │                                    │
└──────────────────────────────┴──────────────────────────────────┘
```

| Feature | Description |
|---|---|
| 🔬 **AI Screening** | Classifies chest X-rays into 4 categories with confidence scores |
| 🔥 **Grad-CAM Heatmap** | Visualizes *where* the model is "looking" to make its decision |
| 🖨 **PDF Report Export** | Professional report — patient info, X-ray + heatmap, findings, disclaimer |
| 📈 **Training Graph** | Loss/accuracy curves from model training (reference, not per-scan) |
| 📊 **Model Evaluation** | Confusion matrix + full classification report (reference, not per-scan) |
| ⚠️ **Smart Alert** | Custom popup warning whenever `Silicosis_Pattern` is detected |
| 👤 **Patient Info Form** | Name / Age / Gender / Doctor — auto-included in PDF reports |

---

## 📊 Model Performance (Test Set, n=1972)

| Class | Precision | Recall | F1-score | Support |
|---|:---:|:---:|:---:|:---:|
| Emphysema | 0.33 | 0.74 | 0.45 | 169 |
| Normal | 0.51 | 0.68 | 0.59 | 631 |
| Other | 0.70 | 0.33 | 0.45 | 590 |
| **Silicosis_Pattern** | **0.55** | **0.45** | **0.50** | 582 |
| **Overall Accuracy** | | | **51%** | 1972 |

**Reading the confusion matrix:** the model's main weak point is
distinguishing `Silicosis_Pattern` from `Normal` (186 Silicosis_Pattern
cases were misclassified as Normal) — expected given the moderate dataset
size (13K images vs. 100K+ in large-scale studies) and the difficulty of
the proxy-label approach.

---

## 🧪 Methodology

### Datasets
1. **Indiana University Chest X-Ray Collection** (Open-I/NLM) — 3,301
   frontal X-rays with real radiologist-written findings/impressions.
2. **NIH ChestX-ray14** (subset, ~55,000 of 112,120 images) — used to
   build the proxy `Silicosis_Pattern` class from Fibrosis + Nodule
   labels, plus Normal, Mass, and Emphysema samples.

### Training
- **Architecture:** DenseNet121, ImageNet-pretrained, with `denseblock3`
  + `denseblock4` + classifier head fine-tuned (earlier layers frozen).
- **Loss:** Class-weighted Cross-Entropy (handles class imbalance).
- **Augmentation:** horizontal flip, rotation, affine zoom/shift, color
  jitter, autocontrast, random erasing.
- **Split:** 70% train / 15% validation / 15% test (stratified).
- **Early stopping:** patience = 7 epochs on validation loss.

### Explainability
- **Grad-CAM** on the final DenseNet feature block (`norm5`), producing
  a heatmap overlay showing which image regions most influenced the
  predicted class.

---

## 📁 Project Structure

```
xray_project/
├── Data/                       # Indiana dataset (images + CSVs)
├── NIH_data/                   # NIH ChestX-ray14 subset (images + CSV)
│
├── prepare_data.py             # Cleans/merges Indiana dataset
├── prepare_nih_data.py         # Filters NIH data, builds proxy labels
├── combine_datasets.py         # Merges Indiana + NIH → combined_data.csv
│
├── train_model.py              # Trains the DenseNet121 classifier
├── generate_confusion_matrix.py# Builds confusion_matrix.png + report
├── plot_training_history.py    # Builds training_curves.png
│
├── gradcam.py                  # Grad-CAM heatmap engine
├── pdf_report.py                # PDF report builder (reportlab)
├── generate_report.py          # CLI: image → AI report (+ heatmap)
├── app.py                      # Offline desktop GUI ("RadioScan-X1")
│
├── label_map.json              # Class index mapping
├── xray_model.pth               # Trained model weights
├── training_history.csv        # Per-epoch training metrics
├── confusion_matrix.png        # Generated evaluation visual
├── training_curves.png         # Generated training visual
└── requirements.txt
```

---

## 🆕 Fresh Setup (after cloning/downloading this repo)

If you're setting this up on a **new machine** (or re-downloading from
GitHub), follow these steps in order:

```bash
# 1. Go into the project folder
cd xray_project

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

# 3. Install PyTorch FIRST (separately — see requirements.txt for why)
# For NVIDIA GPU (check your CUDA version with `nvidia-smi` first):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
# For CPU-only (no GPU):
pip install torch torchvision torchaudio

# 4. Install all other dependencies
pip install -r requirements.txt

# 5. Verify GPU is detected (optional, skip if CPU-only)
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

### ⚠️ Files NOT included in this repo (must be provided separately)
These were excluded via `.gitignore` because they're too large for GitHub:

| Missing item | What to do |
|---|---|
| `Data/images/` | Re-download Indiana Chest X-Ray dataset images |
| `NIH_data/images/` | Re-download NIH ChestX-ray14 zip parts from Kaggle |
| `xray_model.pth` | Either retrain using `train_model.py`, or get the file separately (e.g. Google Drive link) and place it in the project root |
| `venv/` | Recreated fresh via the setup steps above — never copy this folder between machines |

### ✅ Quick health check
Once everything is in place, confirm the app launches cleanly:
```bash
python app.py
```
If `xray_model.pth` and `label_map.json` are present and all images/folders
match the structure in **Project Structure** above, the app should load the
model and be ready to scan within a few seconds.

---



```bash
# 1. Activate the virtual environment
venv\Scripts\activate

# 2. Generate model insight visuals (one-time, after training)
python plot_training_history.py
python generate_confusion_matrix.py

# 3a. CLI usage — single image report (+ optional heatmap)
python generate_report.py --image "Data/images/example.png" --heatmap heatmap.png

# 3b. GUI application (recommended)
python app.py
```

---

## 🔮 Future Improvements

| Idea | Why |
|---|---|
| Download more NIH zip parts (`images_006`–`012`) | More Silicosis_Pattern samples → better recall |
| Obtain IIT Jodhpur **Silicodata** dataset | Real (non-proxy) silicosis-labeled X-rays |
| Batch processing mode | Analyze a whole folder of X-rays at once |
| Low-confidence "ambiguous case" tagging | Flags close-probability predictions for manual review |
| 5th class: Fibrosis-dominant vs Nodule-dominant | Finer-grained screening within Silicosis_Pattern |

---

## 🙏 Credits

- **Indiana University Chest X-Ray Collection** — Open-I / National Library of Medicine
- **NIH ChestX-ray14** — National Institutes of Health Clinical Center
- **DenseNet121** — Huang et al., pretrained on ImageNet
- Built with: PyTorch, torchvision, Tkinter, OpenCV, ReportLab, Matplotlib, Seaborn
