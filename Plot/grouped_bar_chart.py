#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
    This script reads an Excel file that contains sample counts for four areas
    (e.g., XJ, NE-IM, QTP, Other) under label intervals 0–9, and draws a grouped
    bar chart showing the sample distribution across different FSC intervals.
"""

import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams


# ============================== Configurations ============================== #
INPUT_EXCEL_PATH = (
    r"G:\SampleRepo\Sample_fsc_label_count.xlsx"
)

OUTPUT_FIG_PATH = (
    r"G:\SampleRepo\Sample_fsc_label_grouped_bar.png"
)

SHEET_NAME = "label_count"

# Area ordering for plotting
AREA_ORDER = ["XJ-Raw", "NE-IM-Raw", "QTP-Raw", "Other-Raw"]

# Figure appearance
FIG_SIZE = (8, 6)
DPI = 300
BAR_WIDTH = 0.2

# FSC interval labels matching labels 0–9
INTERVAL_LABELS = [
    "[0%,10%]", "[10%,20%]", "[20%,30%]", "[30%,40%]",
    "[40%,50%]", "[50%,60%]", "[60%,70%]", "[70%,80%]",
    "[80%,90%]", "[90%,100%]"
]

# Custom pastel color palette (normalized to 0–1)
CUSTOM_COLORS = [
    (179/255, 226/255, 205/255),
    (253/255, 205/255, 172/255),
    (203/255, 213/255, 232/255),
    (244/255, 202/255, 228/255)
]
# ============================================================================ #


def main():
    """Main execution function."""
    start_time = time.time()
    print("Start time:", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_time)))

    # ----------------------------- Load Excel Data ----------------------------- #
    df = pd.read_excel(INPUT_EXCEL_PATH, sheet_name=SHEET_NAME, index_col=0)

    # Reorder rows according to predefined area order
    df = df.reindex(AREA_ORDER)

    # Ensure label columns are in ascending numeric order
    df = df[sorted(df.columns)]

    # Transpose: rows -> labels, columns -> areas
    df_t = df.T
    areas = df_t.columns

    # ----------------------------- Plot Settings ------------------------------ #
    rcParams["font.family"] = "Times New Roman"

    x_pos = np.arange(len(INTERVAL_LABELS))
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=DPI)

    # Draw grouped bars for each area
    for idx, area in enumerate(areas):
        ax.bar(
            x_pos + idx * BAR_WIDTH,
            df_t[area],
            width=BAR_WIDTH,
            label=area,
            color=CUSTOM_COLORS[idx],
            edgecolor="black",
            linewidth=0.2,
        )

    # ----------------------------- Axis & Labels ------------------------------ #
    ax.set_xticks(x_pos + BAR_WIDTH * (len(areas) - 1) / 2)
    ax.set_xticklabels(INTERVAL_LABELS, fontsize=14, rotation=30, ha="right")
    ax.tick_params(axis="y", labelsize=14)

    ax.set_xlabel("FSC Interval", fontsize=16, labelpad=10)
    ax.set_ylabel("Sample Size", fontsize=16, labelpad=10)

    ax.legend(fontsize=14)
    plt.tight_layout()

    # ----------------------------- Save Plot --------------------------------- #
    os.makedirs(os.path.dirname(OUTPUT_FIG_PATH), exist_ok=True)
    plt.savefig(OUTPUT_FIG_PATH, dpi=DPI)
    plt.close()

    end_time = time.time()
    print("End time:", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end_time)))
    print("Elapsed time: {:.2f} seconds".format(end_time - start_time))
    print("Grouped bar chart saved at:", OUTPUT_FIG_PATH)


if __name__ == "__main__":
    main()
