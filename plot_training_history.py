"""
plot_training_history.py
-------------------------
Generates a professional training curve graph (Loss + Accuracy)
from training_history.csv, useful for presentations/reports.

Run: python plot_training_history.py
Output: training_curves.png
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

CSV_PATH = "training_history.csv"
OUTPUT_PATH = "training_curves.png"

df = pd.read_csv(CSV_PATH)

best_epoch = df.loc[df["val_loss"].idxmin(), "epoch"]
best_val_acc = df.loc[df["val_loss"].idxmin(), "val_acc"]

plt.style.use("seaborn-v0_8-darkgrid")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Chest X-Ray Model — Training Performance", fontsize=14, fontweight="bold")

# ── Loss curve ──
ax1 = axes[0]
ax1.plot(df["epoch"], df["train_loss"], label="Train Loss", color="#2563eb", linewidth=2)
ax1.plot(df["epoch"], df["val_loss"], label="Validation Loss", color="#dc2626", linewidth=2)
ax1.axvline(best_epoch, color="#16a34a", linestyle="--", linewidth=1.5,
            label=f"Best model (epoch {int(best_epoch)})")
ax1.set_title("Loss over Epochs")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax1.legend(loc="upper right", fontsize=9)

# ── Accuracy curve ──
ax2 = axes[1]
ax2.plot(df["epoch"], df["train_acc"] * 100, label="Train Accuracy", color="#2563eb", linewidth=2)
ax2.plot(df["epoch"], df["val_acc"] * 100, label="Validation Accuracy", color="#dc2626", linewidth=2)
ax2.axvline(best_epoch, color="#16a34a", linestyle="--", linewidth=1.5,
            label=f"Best model (epoch {int(best_epoch)})")
ax2.set_title("Accuracy over Epochs")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax2.legend(loc="lower right", fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
print(f"Saved: {OUTPUT_PATH}")
print(f"Best model was at epoch {int(best_epoch)} (validation accuracy: {best_val_acc*100:.1f}%)")