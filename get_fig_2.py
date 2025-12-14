#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Marcin Plodzien
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


FIGURES_ANALYSIS_DIR = "./final_figures/"
os.makedirs(FIGURES_ANALYSIS_DIR, exist_ok=True)


import matplotlib.pyplot as plt


plt.rcParams["font.size"] = 20
plt.rcParams["axes.titlesize"] = 20
plt.rcParams["axes.labelsize"] = 20
plt.rcParams["xtick.labelsize"] = 22
plt.rcParams["ytick.labelsize"] = 22
plt.rcParams["legend.fontsize"] = 24
plt.rcParams["figure.titlesize"] = 20


 
ANSATZ_STYLE_PARTITION = {
    # ===== Pure: GHZ_N6 =====
    "Global_pure": {
        "partition_label": "global",
        "linestyle": "-",
        "marker": "o",
    },
    "SNNS_3|3_pure": {
        "partition_label": "3|3",
        "linestyle": "--",
        "marker": "s",
    },
    "SNNS_2|4_pure": {
        "partition_label": "2|4",
        "linestyle": "--",
        "marker": "s",
    },
    "SNNS_5|1_pure": {
        "partition_label": "1|5",
        "linestyle": "--",
        "marker": "s",
    },
    "SNNS_1|5_pure": {
        "partition_label": "1|5",
        "linestyle": "--",
        "marker": "s",
    },
    "SNNS_1|1|1|1|1|1_pure": {
        "partition_label": "1|1|1|1|1|1",
        "linestyle": "--",
        "marker": "s",
    },
    "SNNS_2|2|2_pure": {
        "partition_label": "2|2|2",
        "linestyle": "--",
        "marker": "s",
    },
    
    # # ===== Mixed: GHZ_N6 =====
    "Global_mixed_ensemble": {
        "partition_label": "global",
        "linestyle": "-",
        "marker": "o",
    },
    "SNNS_3|3_mixed_ensemble": {
        "partition_label": "3|3",
        "linestyle": "--",
        "marker": "s",
    },
    "SNNS_2|4_mixed_ensemble": {
        "partition_label": "2|4",
        "linestyle": "--",
        "marker": "s",
    },
    "SNNS_5|1_mixed_ensemble": {
        "partition_label": "5|1",
        "linestyle": "--",
        "marker": "s",
    },
    "SNNS_2|2|2_mixed_ensemble": {
        "partition_label": "2|2",
        "linestyle": "--",
        "marker": "s",
    },
    "SNNS_1|1|1|1|1|1_mixed_ensemble": {
        "partition_label": "1|1|1|1|1|1",
        "linestyle": "--",
        "marker": "s",
    },

    # # ===== Prod_GHZ3_XYZ_plus_Dicke3... =====
    "Global": {
        "partition_label": "global",
        "linestyle": "-",
        "marker": "o",
    },
    "SNNS_4|4|3_pure": {
        "partition_label": "4|4|3",
        "linestyle": "--",
        "marker": "s",
    },
    "SNNS_4|7_pure": {
        "partition_label": "4|7",
        "linestyle": ":",
        "marker": "^",
    },
    "SNNS_3|1|3|1|3_pure": {
        "partition_label": "3|1|3|1|3",
        "linestyle": "-.",
        "marker": "D",
    },
    # New ones you just added:
    "SNNS_6|5_pure": {
        "partition_label": "6|5",
        "linestyle": "--",
        "marker": "v",
    },
    "SNNS_2|2|2|2|2|1_pure": {
        "partition_label": "2|2|2|2|2|1",
        "linestyle": ":",
        "marker": "x",
    },
    "SNNS_1|1|1|1|1|1|1|1|1|1|1_pure": {
        "partition_label": "1|1|1|1|1|1|1|1|1|1|1",
        "linestyle": "-.",
        "marker": "X",
    },
}


def plot_three_experiments_nll_vertical(
    pkl_paths,
    out_name="fig_2.png",
    legend_ncols=(1, 1, 2),
    ylim_list=(None, None, None),
    xlim_list=(None, None, None),

    # --- spacing controls (RBM-like)
    left=0.14, right=0.98, bottom=0.10, top=0.98, hspace=0.25,

    # --- panel letter style
    panel_letter_color="black",

    # --- saving controls (RBM-like)
    dpi=500,
    pad_inches=0.05,
    bbox_inches="tight",
):
    """
    3×1 vertical NLL plot, styled like your RBM multi-panel figures:
      - global rcParams font sizes
      - constrained_layout=False
      - fig.subplots_adjust(...)
      - save with dpi, bbox_inches="tight", pad_inches
    """
    SKIP_ANSATZ_NAMES = {
        "1|1|1|1|1|1|1|1|1|1",
    }

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 14.0),
        sharex=True,
        constrained_layout=False
    )
    panel_labels = ["(a)", "(b)", "(c)"]

    for panel_idx, (ax, pkl_path, panel_label) in enumerate(zip(axes, pkl_paths, panel_labels)):
        df = pd.read_pickle(pkl_path)

        global_last_loss = None
        snns33_last_loss = None

        for _, row in df.iterrows():
            ansatz_name = row["ansatz_name"]
            if ansatz_name in SKIP_ANSATZ_NAMES:
                continue

            steps = np.array(row["hist_steps"], dtype=float)
            loss  = np.array(row["hist_loss"], dtype=float)
            if steps.size == 0:
                continue

            style  = ANSATZ_STYLE_PARTITION.get(ansatz_name, {})
            label  = style.get("partition_label", ansatz_name)
            ls     = style.get("linestyle", "-")
            marker = style.get("marker", None)

            plot_kwargs = dict(linestyle=ls, linewidth=1.8, label=label)
            if marker is not None:
                plot_kwargs["marker"] = marker
                plot_kwargs["markevery"] = max(1, steps.size // 20)

            ax.plot(steps, loss, **plot_kwargs)

            if panel_idx == 0:
                if ansatz_name == "Global_pure":
                    global_last_loss = loss[-1]
                elif ansatz_name == "SNNS_3|3_pure":
                    snns33_last_loss = loss[-1]

        # Panel letter (RBM-like placement)
        ax.text(
            0.03, 0.95, panel_label,
            transform=ax.transAxes,
            fontsize=16, fontweight="bold",
            color=panel_letter_color,
            va="top", ha="left",
        )

        ax.set_ylabel("NLL")
        ax.grid(alpha=0.30)
        ax.tick_params(axis="both", which="both", direction="out")

        # Legend (bigger, RBM-like sizing)
        current_ncol = legend_ncols[panel_idx] if panel_idx < len(legend_ncols) else 1
        ax.legend(
            title="Partition",
            frameon=False,
            loc="best",
            ncol=current_ncol,
            fontsize=14,
            title_fontsize=14,
        )

        # Y / X limits
        if panel_idx < len(ylim_list) and ylim_list[panel_idx] is not None:
            ax.set_ylim(ylim_list[panel_idx])

        if panel_idx < len(xlim_list) and xlim_list[panel_idx] is not None:
            ax.set_xlim(xlim_list[panel_idx])

        # Top-panel annotation: NLL gap
        if panel_idx == 0 and global_last_loss is not None and snns33_last_loss is not None:
            y_low, y_high = sorted([global_last_loss, snns33_last_loss])
            x_min, x_max = ax.get_xlim()
            x_pos = x_max - 0.05 * (x_max - x_min)
            dx_text = 0.01 * (x_max - x_min)

            ax.annotate(
                "",
                xy=(x_pos, y_low),
                xytext=(x_pos, y_high),
                arrowprops=dict(arrowstyle="<->", linewidth=1),
            )
            ax.text(
                x_pos + dx_text,
                0.5 * (y_low + y_high),
                r"NLL gap $\Delta \mathcal{L}$",
                va="center", ha="left",
                fontsize=14,
            )

    axes[-1].set_xlabel("Training step")
    
    x0 = 4000
    y_min = 3.4
    y_max = 5.3
    axes[0].text(
        x0*1.02, y_max*0.85, r"$\Delta_{1|1|1|1|1|1}$",
        ha="left", va="bottom",
        fontsize = 22,
        color = "brown"
    )
    axes[0].vlines(x0, y_min, y_max, linestyles="--", linewidth=3, color = "brown") 

    ax = axes[0]
    # upper head (points upward)
    ax.annotate("", xy=(x0, y_max), xytext=(x0, y_max - 0.1),
                arrowprops=dict(arrowstyle="->", lw=1.5))
    
    # lower head (points downward)
    ax.annotate("", xy=(x0, y_min), xytext=(x0, y_min + 0.1),
                arrowprops=dict(arrowstyle="->", lw=1.5))
    # RBM-like layout control (instead of tight_layout)
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, hspace=hspace)

    out_path = os.path.join(FIGURES_ANALYSIS_DIR, out_name)
    fig.savefig(out_path, dpi=dpi, bbox_inches=bbox_inches, pad_inches=pad_inches, format="png")
    plt.show()
    print(f"[FIG] 3-panel vertical NLL figure saved to: {out_path}")


 

if __name__ == "__main__":
    base = "./results/"

    three_pkls = [
        os.path.join(base, "data_GHZ_N6_pure_GHZ_N6_pure.pkl"),
        os.path.join(base, "data__3Bell_N6_pure.pkl"),
        os.path.join(
            base,
            "data_Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_pure_Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_pure.pkl",
        ),
    ]


    plot_three_experiments_nll_vertical(
        three_pkls,
        out_name="fig_2.png",
        legend_ncols=[2, 2, 4],
        ylim_list=[(3, 6.5), None, None],
        xlim_list=[(0, 6000), (0, 6000), (0, 6000)],
        dpi=500,
        bbox_inches="tight",
        pad_inches=0.05,
        hspace=0.05,
    )
