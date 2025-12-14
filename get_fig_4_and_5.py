#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14  

@author: Marcin Plodzien
"""

"""
RBM STRUCTURE EXTRACTOR FOR NQS TOMOGRAPHY RESULTS
==================================================

This version builds  figures for three states:
  - one 3×2 figure for |J_ij| (amplitude vs phase),
  - one 3×2 figure for affinity A_ij (amplitude vs phase).

Columns = different target states (in the order of PKL_PATHS below),
rows    = amplitude RBM (top) / phase RBM (bottom).

All panels in a given figure share a single colour bar.
Qubits are labeled 1,2,3,... and axes are labeled "qubit index".
"""

import os
from typing import Any, Dict, List, Sequence
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx


import matplotlib.pyplot as plt


plt.rcParams["font.size"] = 16     
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["xtick.labelsize"] = 14
plt.rcParams["ytick.labelsize"] = 14
plt.rcParams["legend.fontsize"] = 14
plt.rcParams["figure.titlesize"] = 16


# -------------------------------------------------------------------
# Basic I/O utilities
# -------------------------------------------------------------------

def load_dataframe(pkl_path: str) -> pd.DataFrame:
    """Load the saved tomography results DataFrame from a .pkl file."""
    if not os.path.isfile(pkl_path):
        raise FileNotFoundError(f"No such file: {pkl_path}")
    df = pd.read_pickle(pkl_path)
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Pickle did not contain a pandas DataFrame.")
    return df


def select_row_by_ansatz(df: pd.DataFrame, ansatz_name: str) -> pd.Series:
    """
    Select a single row from df with the given ansatz_name.

    If multiple rows match, we warn and take the first. If none match,
    we list available ansatz_name values.
    """
    mask = (df["ansatz_name"] == ansatz_name)
    sub = df[mask]
    if len(sub) == 0:
        names = sorted(set(df["ansatz_name"].tolist()))
        raise ValueError(
            f"No row with ansatz_name={ansatz_name!r}. "
            f"Available ansatz_name values: {names}"
        )
    if len(sub) > 1:
        print(f"[WARN] Multiple rows with ansatz_name={ansatz_name!r}; using the first one.")
    return sub.iloc[0]


def auto_select_unconstrained_row(df: pd.DataFrame) -> pd.Series:
    """
    Try to automatically pick a "global unconstrained" row.

    Priority order of ansatz_name candidates:
        "unconstrained", "unrestricted", "Global_mixed_ensemble", "Global".
    If none found, fall back to the first row.
    """
    candidates = ["unconstrained", "unrestricted", "Global_mixed_ensemble", "Global"]
    for name in candidates:
        mask = (df["ansatz_name"] == name)
        if mask.any():
            print(f"[INFO] Auto-selected ansatz_name={name!r}")
            return df[mask].iloc[0]

    print("[WARN] Could not auto-find a standard 'unconstrained' ansatz_name.")
    print("       Available ansatz_name values:")
    for n in sorted(set(df["ansatz_name"].tolist())):
        print("         -", n)
    print("[INFO] Falling back to the first row.")
    return df.iloc[0]


def get_snapshot_params(row: pd.Series, snapshot_spec: Any) -> Dict[str, Any]:
    """
    Extract one parameter snapshot from 'hist_params' field of a row.

    snapshot_spec can be:
      - "last"  : last snapshot (typically best trained),
      - "first" : first snapshot,
      - integer or integer string: index in hist_params.
    """
    hist_params = row["hist_params"]
    if not isinstance(hist_params, (list, tuple)) or len(hist_params) == 0:
        raise ValueError("Row has empty or invalid 'hist_params'.")

    if snapshot_spec == "last":
        idx = -1
    elif snapshot_spec == "first":
        idx = 0
    else:
        idx = int(snapshot_spec)

    params = hist_params[idx]
    if not isinstance(params, dict):
        raise ValueError("Snapshot parameters are not a dict; unexpected format.")
    return params


def softmax_numpy(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax in NumPy."""
    x = np.asarray(x, dtype=float)
    x = x - np.max(x)
    e = np.exp(x)
    s = e.sum()
    if s <= 0:
        return np.ones_like(x) / len(x)
    return e / s


# -------------------------------------------------------------------
# Extracting RBM matrices from params
# -------------------------------------------------------------------

def extract_rbm_matrix_from_params(params: Dict[str, Any],
                                   which: str = "amp") -> np.ndarray:
    """
    Extract an effective RBM weight matrix of shape (N_visible, N_hidden)
    from a parameter dict.

    which:
      - "amp"   → use key "W"  (amplitude RBM),
      - "phase" → use key "U"  (phase RBM).

    Two cases are supported:

      1. Pure global NQS (no ensemble):
            params contains "W" and "U" directly.

      2. Global ensemble:
            params = {"weights": logits, "components": [comp1, comp2, ...]},
            each comp_k is itself a pure-params dict with its own "W"/"U".
            We return the *ensemble-averaged* matrix:

                W_eff = Σ_k softmax(weights)_k * W_k.
    """
    mat_key = "W" if which == "amp" else "U"

    # Case 1: pure / purification-like (no "components" field)
    if "components" not in params or "weights" not in params:
        if mat_key not in params:
            raise ValueError(f"Params do not contain key {mat_key!r}.")
        W = np.array(params[mat_key], dtype=float)
        if W.ndim != 2:
            raise ValueError(f"Expected {mat_key} to have shape (N,H), got {W.shape}.")
        return W

    # Case 2: ensemble mixture
    logits = np.array(params["weights"], dtype=float)
    weights = softmax_numpy(logits)  # mixture weights (K,)
    comps = params["components"]
    if not isinstance(comps, (list, tuple)) or len(comps) == 0:
        raise ValueError("Ensemble params have empty 'components' list.")

    W0 = np.array(comps[0][mat_key], dtype=float)
    if W0.ndim != 2:
        raise ValueError(f"Expected {mat_key} in components to have shape (N,H), got {W0.shape}.")
    W_eff = np.zeros_like(W0, dtype=float)
    for alpha, comp in zip(weights, comps):
        Wk = np.array(comp[mat_key], dtype=float)
        if Wk.shape != W_eff.shape:
            raise ValueError(
                f"Inconsistent shapes for {mat_key} in ensemble: expected {W_eff.shape}, got {Wk.shape}."
            )
        W_eff += alpha * Wk
    return W_eff


# -------------------------------------------------------------------
# From W to J_ij (effective couplings) and A_ij (affinity)
# -------------------------------------------------------------------

def compute_J_matrix(W: np.ndarray) -> (np.ndarray, np.ndarray):
    """
    Compute the effective visible–visible coupling matrix J from W:

        J_ij ∝ Σ_h W_{ih} W_{jh} = (W W^T)_{ij}.

    We return:
      - J_raw  : unnormalized J with J_ii = 0,
      - J_norm : J_raw divided by max|J_raw| (if nonzero) so that
                 |J_norm| ≤ 1, suitable for plotting.

    Note: The overall scale of J is arbitrary in the quadratic expansion,
    so only relative magnitudes matter.
    """
    W = np.asarray(W, dtype=float)
    J_raw = W @ W.T  # (N,N)
    np.fill_diagonal(J_raw, 0.0)
    max_abs = np.max(np.abs(J_raw))
    if max_abs > 0:
        J_norm = J_raw / max_abs
    else:
        J_norm = J_raw.copy()
    return J_raw, J_norm


def compute_affinity_from_rows(W: np.ndarray) -> np.ndarray:
    """
    Build an affinity matrix A_ij in [0,1] from the rows of W.

    Each visible qubit i has a row vector v_i in R^H.
    We define squared distances:

        d_ij^2 = ||v_i - v_j||^2,

    and then rescale to similarities:

        A_ij = 1 - d_ij^2 / max_{k,l} d_kl^2,  A_ii = 1.

    So:
      - A_ij ≈ 1  → i, j use almost identical RBM wiring.
      - A_ij ≈ 0  → i, j are as different as any pair in the matrix.
    """
    W = np.asarray(W, dtype=float)
    N, H = W.shape
    diff = W[:, None, :] - W[None, :, :]  # (N,N,H)
    d2 = np.sum(diff * diff, axis=-1)     # (N,N)
    max_d2 = np.max(d2)
    if max_d2 > 0:
        A = 1.0 - d2 / max_d2
    else:
        A = np.ones_like(d2)
    np.fill_diagonal(A, 1.0)
    return A


# -------------------------------------------------------------------
# Partition scoring & automatic partition from J
# (kept here for completeness, not used in the final figures)
# -------------------------------------------------------------------

def score_partition_from_J(J_raw: np.ndarray,
                           partition: Sequence[Sequence[int]]) -> Dict[str, float]:
    """
    Score a candidate SNNS partition using the raw J matrix.

    partition example: [[0,1], [2,3], [4,5]]

    We compute:
        within_mean = mean |J_ij| for i<j in same block
        across_mean = mean |J_ij| for i<j in different blocks
        score       = within_mean - across_mean

    Return dict with these three quantities.
    """
    J = np.asarray(J_raw, dtype=float)
    N = J.shape[0]
    block_of = {}
    for b_idx, block in enumerate(partition):
        for q in block:
            if q in block_of:
                raise ValueError(f"Qubit {q} appears in multiple blocks.")
            block_of[q] = b_idx
    for q in range(N):
        if q not in block_of:
            raise ValueError(f"Qubit {q} missing from partition.")

    within_vals, across_vals = [], []
    for i in range(N):
        for j in range(i + 1, N):
            val = abs(J[i, j])
            if block_of[i] == block_of[j]:
                within_vals.append(val)
            else:
                across_vals.append(val)

    def safe_mean(x):
        return float(np.mean(x)) if len(x) > 0 else float("nan")

    within_mean = safe_mean(within_vals)
    across_mean = safe_mean(across_vals)
    score = within_mean - across_mean

    return {
        "score": score,
        "within_mean": within_mean,
        "across_mean": across_mean,
    }


def auto_partition_from_J(J_raw: np.ndarray,
                          threshold: float = 0.5) -> List[List[int]]:
    """
    Build a simple partition from J by thresholding |J_ij| and
    taking connected components.
    """
    J = np.asarray(J_raw, dtype=float)
    N = J.shape[0]
    max_abs = np.max(np.abs(J))
    if max_abs <= 0:
        # No couplings → fully separable
        return [[i] for i in range(N)]

    thr_val = float(threshold) * max_abs

    G = nx.Graph()
    G.add_nodes_from(range(N))
    for i in range(N):
        for j in range(i + 1, N):
            if abs(J[i, j]) >= thr_val:
                G.add_edge(i, j, weight=J[i, j])

    components = [sorted(list(c)) for c in nx.connected_components(G)]
    components.sort(key=lambda block: block[0])
    return components


# -------------------------------------------------------------------
# MULTI-STATE FIGURE HELPERS
# -------------------------------------------------------------------

def analyze_single_state(pkl_path: str,
                         ansatz_name: str,
                         snapshot: Any) -> Dict[str, Any]:
    """
    Load one PKL file, select the unconstrained global NQS row, and
    compute J_amp, J_phase and affinity matrices for amplitude & phase.

    Returns a dictionary with:
        - 'title'        : short title for column (target_name or file stem),
        - 'N_vis'        : number of visible qubits,
        - 'J_amp_norm'   : normalized J_ij (amplitude),
        - 'J_phase_norm' : normalized J_ij (phase),
        - 'A_amp'        : affinity (amplitude),
        - 'A_phase'      : affinity (phase).
    """
    df = load_dataframe(pkl_path)

    if ansatz_name is None:
        row = auto_select_unconstrained_row(df)
    else:
        row = select_row_by_ansatz(df, ansatz_name)

    ansatz_type = str(row.get("ansatz_type", "")).lower()
    if ansatz_type != "global":
        print(f"[WARN] Selected ansatz_type={ansatz_type!r} is not 'global'.")

    params = get_snapshot_params(row, snapshot)

    # amplitude RBM
    W_amp = extract_rbm_matrix_from_params(params, which="amp")
    N_vis, _ = W_amp.shape

    # phase RBM may be absent
    try:
        W_phase = extract_rbm_matrix_from_params(params, which="phase")
        has_phase = True
    except Exception as e:
        print(f"[INFO] Could not extract phase RBM (U) for {pkl_path}: {e}")
        W_phase = np.zeros((N_vis, N_vis))
        has_phase = False

    # J matrices
    _, J_amp_norm = compute_J_matrix(W_amp)
    if has_phase:
        _, J_phase_norm = compute_J_matrix(W_phase)
    else:
        J_phase_norm = np.zeros_like(J_amp_norm)

    # Affinity matrices
    A_amp = compute_affinity_from_rows(W_amp)
    if has_phase:
        A_phase = compute_affinity_from_rows(W_phase)
    else:
        A_phase = np.ones_like(A_amp)

    # Derive a short title
    target = row.get("target_name", "")
    if not target:
        target = os.path.splitext(os.path.basename(pkl_path))[0]

    return {
        "title": str(target),
        "N_vis": int(N_vis),
        "J_amp_norm": np.abs(J_amp_norm),
        "J_phase_norm": np.abs(J_phase_norm),
        "J_amp": J_amp_norm,
        "J_phase": J_phase_norm,
        "A_amp": A_amp,
        "A_phase": A_phase,
    }

 

def plot_multi_J_figure(
    states: List[Dict[str, Any]],
    wspace: float = 0.30,
    hspace: float = 0.35,
    # --- colorbar controls
    cbar_box=(0.90, 0.15, 0.02, 0.70),     # (left, bottom, width, height) in figure coords
    cbar_label=r"$J_{ij}$",
    cbar_label_on_top: bool = True,        # True -> title on top (horizontal), False -> side label
    cbar_label_fontsize: float = 12,
    cbar_label_pad: float = 6,
    cbar_tick_fontsize: float = 10,        # tick numbers fontsize
    cbar_tick_pad: float = 2,
    # --- panel letter style
    panel_letter_color: str = "white",
    # --- saving
    savepath: str = "./final_figures/fig_4.png",
    dpi: int = 500,
    pad_inches: float = 0.05,              # avoid clipping when bbox_inches="tight"
    bbox_inches: str = "tight",
) -> None:
    """
    Build the 2×N figure for J_ij.

    Top row   : amplitude RBM
    Bottom row: phase RBM
    Columns   : different states

    Colorbar is placed using cbar_box (figure coordinates).
    """
    n_states = len(states)
   

    fig, axes = plt.subplots(2, n_states, figsize=(3.5 * n_states, 5),
                             constrained_layout=False)
    

    axes = np.array(axes).reshape(2, n_states)

    letters = [f"({chr(97+i)})" for i in range(2 * n_states)]

    cmap = "viridis"
    vmin, vmax = 0.0, 1.0

    ims = []
    
    
    for col, info in enumerate(states):
        N = info["N_vis"]
        xticks = np.arange(N)
        xticklabels = np.arange(1, N + 1)

        # --- amplitude row (row 0)
        ax = axes[0, col]
        im = ax.imshow(info["J_amp_norm"], origin="upper", vmin=vmin, vmax=vmax, cmap=cmap)
        ims.append(im)
        


        ax.set_xticks(xticks); ax.set_xticklabels(xticklabels)
        ax.set_yticks(xticks); ax.set_yticklabels(xticklabels)
        axes[0, col].set_xticks([])     
        # ax.set_xlabel("qubit index")
        ax.set_ylabel("qubit index" if col == 0 else "")

        ax.text(0.03, 0.95, letters[col],
                transform=ax.transAxes, fontweight="bold", color="white",
                va="top", ha="left")


        ax = axes[1, col]
        im = ax.imshow(info["J_phase"], origin="upper", vmin=vmin, vmax=vmax, cmap=cmap)
        ims.append(im)

        ax.set_xticks(xticks); ax.set_xticklabels(xticklabels)
        ax.set_yticks(xticks); ax.set_yticklabels(xticklabels)
        ax.set_xlabel("qubit index")
        ax.set_ylabel("qubit index" if col == 0 else "")

        ax.text(0.03, 0.95, letters[col + n_states],
                transform=ax.transAxes, fontweight="bold", color=panel_letter_color,
                va="top", ha="left")


    fig.subplots_adjust(left=0.08,
                        right=min(0.88, cbar_box[0] - 0.02),
                        bottom=0.08, top=0.93,
                        wspace=wspace, hspace=hspace)


    cax = fig.add_axes(cbar_box)
    cbar = fig.colorbar(ims[0], cax=cax)

    if cbar_label_on_top:
        cbar.ax.set_title(cbar_label, fontsize=cbar_label_fontsize, pad=cbar_label_pad)
    else:
        cbar.set_label(cbar_label, fontsize=cbar_label_fontsize, labelpad=cbar_label_pad)

    cbar.ax.tick_params(labelsize=cbar_tick_fontsize, pad=cbar_tick_pad)

    plt.savefig(savepath, dpi=dpi, bbox_inches=bbox_inches, pad_inches=pad_inches, format="png")
    plt.show()





 
def plot_multi_affinity_figure(
    states: List[Dict[str, Any]],
    wspace: float = 0.30,
    hspace: float = 0.35,
    # --- colorbar controls
    cbar_box=(0.90, 0.15, 0.02, 0.70),     # (left, bottom, width, height) in figure coords
    cbar_label=r"affinity $A_{ij}$",
    cbar_label_on_top: bool = True,        # True -> title on top (horizontal), False -> side label
    cbar_label_fontsize: float = 12,
    cbar_label_pad: float = 6,
    cbar_tick_fontsize: float = 10,        # tick numbers fontsize
    cbar_tick_pad: float = 2,
    # --- panel letter style
    panel_letter_color: str = "white",
    # --- saving
    savepath: str = "./final_figures/fig_5.png",
    dpi: int = 500,
    pad_inches: float = 0.05,              # avoid clipping when bbox_inches="tight"
    bbox_inches: str = "tight",
) -> None:
    """
    Build the 2×N figure for affinity matrices A_ij.

    Top row   : amplitude RBM
    Bottom row: phase RBM
    Columns   : different states

    Colorbar placed using cbar_box (figure coordinates).
    """
    n_states = len(states)

    fig, axes = plt.subplots(2, n_states, figsize=(3.5 * n_states, 5),
                             constrained_layout=False)

    # Ensure axes is always 2D (handles n_states == 1)
    axes = np.array(axes).reshape(2, n_states)

    # 2*n_states panel letters: (a), (b), ...
    letters = [f"({chr(97+i)})" for i in range(2 * n_states)]

    cmap = "viridis"
    vmin, vmax = 0.0, 1.0  # A_ij ∈ [0,1]

    ims = []
    for col, info in enumerate(states):
        N = info["N_vis"]
        xticks = np.arange(N)
        xticklabels = np.arange(1, N + 1)
        
        
        

        # --- amplitude row
        ax = axes[0, col]
        im = ax.imshow(info["A_amp"], origin="upper", vmin=vmin, vmax=vmax, cmap=cmap)
        ims.append(im)

        ax.set_xticks(xticks); ax.set_xticklabels(xticklabels)
        ax.set_yticks(xticks); ax.set_yticklabels(xticklabels)
        axes[0, col].set_xticks([]) 
        # ax.set_xlabel("qubit index")
        ax.set_ylabel("qubit index" if col == 0 else "")
        ax.text(0.03, 0.95, letters[col],
                transform=ax.transAxes, fontweight="bold",
                color=panel_letter_color, va="top", ha="left")

        # --- phase row
        ax = axes[1, col]
        im = ax.imshow(info["A_phase"], origin="upper", vmin=vmin, vmax=vmax, cmap=cmap)
        ims.append(im)

        ax.set_xticks(xticks); ax.set_xticklabels(xticklabels)
        ax.set_yticks(xticks); ax.set_yticklabels(xticklabels)
        ax.set_xlabel("qubit index")
        ax.set_ylabel("qubit index" if col == 0 else "")
        ax.text(0.03, 0.95, letters[col + n_states],
                transform=ax.transAxes, fontweight="bold",
                color=panel_letter_color, va="top", ha="left")

     
    fig.subplots_adjust(left=0.08,
                        right=min(0.88, cbar_box[0] - 0.02),
                        bottom=0.08, top=0.93,
                        wspace=wspace, hspace=hspace)

    # --- colorbar axis + colorbar
    cax = fig.add_axes(cbar_box)
    cbar = fig.colorbar(ims[0], cax=cax)

    if cbar_label_on_top:
        cbar.ax.set_title(cbar_label, fontsize=cbar_label_fontsize, pad=cbar_label_pad)
    else:
        cbar.set_label(cbar_label, fontsize=cbar_label_fontsize, labelpad=cbar_label_pad)

    cbar.ax.tick_params(labelsize=cbar_tick_fontsize, pad=cbar_tick_pad)

    plt.savefig(savepath, dpi=dpi, bbox_inches=bbox_inches, pad_inches=pad_inches, format="png")
    plt.show()




#%%
 
 
# Adjust these paths to your setup / filenames.
PKL_PATHS = [
    "./results/data_GHZ_N6_pure_GHZ_N6_pure.pkl",
    "./results/data__3Bell_N6_pure.pkl",
    "./results/"
    "data_Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_pure_"
    "Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_pure.pkl",
]

# Ansätze and snapshots (same for all three in your current use-case).
ANSATZ_NAME = "unconstrained"   # or None → auto-select
SNAPSHOT = "last"               # "last", "first" or integer index in hist_params
 
# ===============================================================
# ANALYZE EACH STATE
# ===============================================================

all_states: List[Dict[str, Any]] = []
for path in PKL_PATHS:
    print(f"\n[INFO] Analyzing file: {path}")
    info = analyze_single_state(path, ANSATZ_NAME, SNAPSHOT)
    print(f"[INFO]   → N_vis = {info['N_vis']}, title = {info['title']}")
    all_states.append(info)

# Sanity check: we expect 3 states for a 3×2 layout, but the plotting
# functions work for any n_states ≥ 1.
if len(all_states) == 0:
    raise RuntimeError("No states were analyzed; check PKL_PATHS.")

# ===============================================================
# BUILD FINAL FIGURES
# ===============================================================

# plot_multi_J_figure(all_states, wspace=0.1, hspace=0.12) # (left, bottom, width, height)
#%
plot_multi_J_figure(all_states,  
                    wspace=0.1, hspace=0.17,  
                    cbar_box=(0.75, 0.08, 0.02, 0.8), 
                    cbar_label=r"$|J_{ij}|$", 
                    panel_letter_color = "white",
                    cbar_label_fontsize=20, 
                    cbar_label_pad=10, 
                    cbar_tick_fontsize=14)

plot_multi_affinity_figure(
                            all_states,
                            wspace=0.1, hspace=0.17,
                            cbar_box=(0.75, 0.08, 0.02, 0.80),
                            panel_letter_color = "black",
                            cbar_label=r"$A_{ij}$",
                            cbar_label_fontsize=20, 
                            cbar_label_pad=10, 
                            cbar_tick_fontsize=14
                        )


print("\n[DONE] Global J-coupling and affinity figures created.")
