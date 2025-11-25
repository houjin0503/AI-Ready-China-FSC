#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
This script performs the following tasks:
    1. Read all .xlsx files in the specified directory (expected 8 files).
    2. Each file contains 20 sheets; each sheet represents one attribute.
    3. For each attribute, plot KDE curves from all files in a shared subplot.
    4. Arrange the 20 subplots in a 4×5 grid.
    5. Display only one global legend for clarity.
    6. Use SimSun for Chinese text and Times New Roman for English text.
    7. Save the output figure as a PNG with 300 DPI.
"""

import os
import glob
import time
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm


# =========================================================
# Configuration Parameters
# =========================================================
INPUT_DIR = r"G:\SampleRepo\KDE_Statistics"
OUTPUT_DIR = INPUT_DIR
OUTPUT_PNG = "combined_kde_plot.png"

FEATURES = [
    "Lon", "Lat", "Elev", "Aspect", "Slope", "Relief", "Roughness",
    "LC", "LST", "FTC", "DOY", "NDVI", "NDSI",
    "Red", "NIR", "Blue", "Green", "SWIR1", "SWIR2", "SWIR3"
]

X_LABELS = [
    "Lon", "Lat", "Elev", "Aspect", "Slope",
    "Relief", "Roughness", "LC", "LST", "FTC",
    "DOY", "NDVI", "NDSI",
    "Ref1", "Ref2", "Ref3", "Ref4", "Ref5", "Ref6", "Ref7"
]

N_ROWS, N_COLS = 4, 5
FIG_SIZE = (20, 14)
FIG_DPI = 300

COLORS = ["#38946A", "#E86106", "#405B92", "#E2327D"]
LINESTYLES = ["-", "--"]

FONT_ZH = "SimSun"
FONT_EN = "Times New Roman"


# =========================================================
# Utility Functions
# =========================================================
def load_excel_files(input_dir):
    """Return a sorted list of all .xlsx files in the directory."""
    paths = sorted(glob.glob(os.path.join(input_dir, "*.xlsx")))
    if not paths:
        raise FileNotFoundError(f"No .xlsx files found in: {input_dir}")
    return paths


def extract_legend_labels(paths):
    """
    Extract legend labels from filenames.
    A filename pattern like '01_Something.xlsx' results in label 'Something'.
    """
    labels = []
    for fp in paths:
        base = os.path.splitext(os.path.basename(fp))[0]
        parts = base.split("_")
        label = parts[1] if len(parts) > 1 else base
        labels.append(label)
    return labels


def configure_fonts():
    """Apply global matplotlib font settings."""
    plt.rcParams["font.sans-serif"] = [FONT_ZH]
    plt.rcParams["font.serif"] = [FONT_EN]
    plt.rcParams["axes.unicode_minus"] = False


# =========================================================
# Main Plotting Logic
# =========================================================
def plot_combined_kde():
    """Generate a combined KDE plot with 20 subplots from multiple Excel files."""
    configure_fonts()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    excel_files = load_excel_files(INPUT_DIR)
    legend_labels = extract_legend_labels(excel_files)

    print(f"Detected {len(excel_files)} Excel files.")
    print("Start rendering combined KDE figure...")

    start_time = time.time()
    fig, axes = plt.subplots(N_ROWS, N_COLS, figsize=FIG_SIZE, constrained_layout=True)
    axes = axes.flatten()

    # Loop through all 20 attributes
    for idx, feat in enumerate(tqdm(FEATURES, desc="Plotting KDE")):
        ax = axes[idx]

        for i, fp in enumerate(excel_files):
            color = COLORS[i // 2]          # two files share one color
            linestyle = LINESTYLES[i % 2]   # alternating line styles

            try:
                df = pd.read_excel(fp, sheet_name=feat)
            except Exception as exc:
                print(f"[Warning] Failed to read sheet '{feat}' from {fp}: {exc}")
                continue

            x_vals = df["x"].values
            y_vals = df["density"].values
            label = legend_labels[i]

            ax.plot(
                x_vals,
                y_vals,
                label=label,
                linewidth=2.0,
                color=color,
                linestyle=linestyle
            )

        ax.set_xlabel(X_LABELS[idx], fontfamily=FONT_EN, fontsize=20)
        ax.set_ylabel("Density", fontfamily=FONT_EN, fontsize=20)
        ax.tick_params(axis="both", labelsize=18)

    # Turn off empty subplots
    total_plots = N_ROWS * N_COLS
    for j in range(len(FEATURES), total_plots):
        axes[j].axis("off")

    # Extract legend handles from the first valid subplot
    handles = None
    for ax in axes:
        lines = ax.get_lines()
        if lines:
            handles = lines
            break

    # Global legend
    fig.legend(
        handles=handles,
        labels=legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        prop={"family": FONT_EN, "size": 24, "weight": "bold"},
        ncol=max(1, (len(legend_labels) + 1) // 2),
        frameon=False
    )

    plt.tight_layout()
    fig.subplots_adjust(bottom=0.14)

    out_path = os.path.join(OUTPUT_DIR, OUTPUT_PNG)
    fig.savefig(out_path, dpi=FIG_DPI, facecolor="white")
    plt.close(fig)

    elapsed = time.time() - start_time
    print(f"Saved combined KDE plot to: {out_path}")
    print(f"Total time: {elapsed:.2f} seconds.")


# =========================================================
# Entry Point
# =========================================================
if __name__ == "__main__":
    plot_combined_kde()
