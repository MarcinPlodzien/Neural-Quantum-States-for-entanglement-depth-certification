#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Marcin Plodzien
===============================================================================
NQS / SNNS ANALYSIS SCRIPT
WITH PURITY, HS DISTANCE, TRACE DISTANCE, BURES DISTANCE &
PER-BLOCK PURITIES FOR SNNS
===============================================================================
"""

import argparse
import os
import sys
import io
import contextlib
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import jax
import jax.numpy as jnp
from jax import tree_util
 
FIGURES_ANALYSIS_DIR = "./figures_data_analysis"
os.makedirs(FIGURES_ANALYSIS_DIR, exist_ok=True)

# Threshold for when to compute heavy distances (trace / Uhlmann / Bures)
HS_FID_THRESHOLD_FOR_DIST = 0.5

# =============================================================================
# BASIC UTILITIES
# =============================================================================

def sanitize_filename(name: str) -> str:
    return (
        str(name)
        .replace("/", "_div_")
        .replace("\\", "_")
        .replace(":", "-")
        .replace(" ", "")
    )

def tree_to_jax(tree):
    return tree_util.tree_map(lambda x: jnp.asarray(x), tree)

def bin_to_spin(bin_array: jnp.ndarray) -> jnp.ndarray:
    return 2 * bin_array - 1

def get_all_configs(N: int) -> jnp.ndarray:
    ints = jnp.arange(2**N, dtype=jnp.int32)
    bits = (ints[:, None] >> jnp.arange(N)) & 1
    return bin_to_spin(bits)

def normalize_density(rho: np.ndarray, name: str = "rho") -> np.ndarray:
    rho = np.array(rho, dtype=np.complex128)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        print(f"[WARN] {name}: not a square matrix, skipping normalization.")
        return rho
    rho = 0.5 * (rho + rho.conj().T)
    tr = np.trace(rho)
    if not np.isfinite(tr) or abs(tr) < 1e-14:
        print(f"[WARN] {name}: trace={tr}, cannot normalize reliably.")
        return rho
    rho = rho / tr
    try:
        evals, evecs = np.linalg.eigh(rho)
    except np.linalg.LinalgError as e:
        print(f"[WARN] {name}: eigendecomposition failed in normalize_density: {e}")
        return rho
    evals_clipped = np.clip(evals, 0.0, None)
    rho_psd = (evecs * evals_clipped) @ evecs.conj().T
    tr2 = np.trace(rho_psd)
    if np.isfinite(tr2) and abs(tr2) > 1e-14:
        rho_psd = rho_psd / tr2
    else:
        print(f"[WARN] {name}: trace after PSD projection={tr2}, keeping unnormalized.")
    return rho_psd

def compute_trace_distance(rho1: np.ndarray, rho2: np.ndarray) -> float:
    delta = np.array(rho1, dtype=np.complex128) - np.array(rho2, dtype=np.complex128)
    delta = 0.5 * (delta + delta.conj().T)
    try:
        eigvals = np.linalg.eigvalsh(delta)
    except np.linalg.LinalgError as e:
        print(f"[WARN] Trace distance eigendecomposition failed: {e}")
        return np.nan
    return 0.5 * float(np.sum(np.abs(eigvals)))

def compute_hs_distance(rho1: np.ndarray, rho2: np.ndarray) -> float:
    delta = np.array(rho1, dtype=np.complex128) - np.array(rho2, dtype=np.complex128)
    return float(np.linalg.norm(delta, ord="fro"))

def compute_uhlmann_fidelity(rho1: np.ndarray, rho2: np.ndarray) -> float:
    rho1 = np.array(rho1, dtype=np.complex128)
    rho2 = np.array(rho2, dtype=np.complex128)
    rho1 = 0.5 * (rho1 + rho1.conj().T)
    rho2 = 0.5 * (rho2 + rho2.conj().T)
    try:
        evals1, evecs1 = np.linalg.eigh(rho1)
    except np.linalg.LinalgError as e:
        print(f"[WARN] Uhlmann fidelity eigendecomp(rho1) failed: {e}")
        return np.nan
    evals1_clipped = np.clip(evals1, 0.0, None)
    sqrt_evals1 = np.sqrt(evals1_clipped)
    sqrt_rho1 = (evecs1 * sqrt_evals1) @ evecs1.conj().T
    X = sqrt_rho1 @ rho2 @ sqrt_rho1
    X = 0.5 * (X + X.conj().T)
    try:
        evalsX = np.linalg.eigvalsh(X)
    except np.linalg.LinalgError as e:
        print(f"[WARN] Uhlmann fidelity eigendecomp(X) failed: {e}")
        return np.nan
    evalsX_clipped = np.clip(evalsX, 0.0, None)
    tr_sqrt = np.sum(np.sqrt(evalsX_clipped))
    F = float(np.real(tr_sqrt) ** 2)
    if not np.isfinite(F):
        return np.nan
    return max(0.0, min(1.0, F))

def compute_bures_distance(rho1: np.ndarray, rho2: np.ndarray) -> float:
    F = compute_uhlmann_fidelity(rho1, rho2)
    if not np.isfinite(F):
        return np.nan
    F_clipped = max(0.0, min(1.0, F))
    return float(np.sqrt(max(0.0, 2.0 * (1.0 - np.sqrt(F_clipped)))))

def target_type_from_purity(purity_target: float) -> str:
    return "pure" if abs(purity_target - 1.0) < 1e-6 else "mixed"

# =============================================================================
# PARTITIONS & BLOCK INFO FOR SNNS
# =============================================================================

def fully_separable_partitions(N: int) -> List[List[int]]:
    return [[i] for i in range(N)]

def build_partitions_from_groups(N: int, groups: List[List[int]]) -> List[List[int]]:
    used = set()
    parts: List[List[int]] = []
    for g in groups:
        g_sorted = sorted(set(int(i) for i in g))
        if any(i < 0 or i >= N for i in g_sorted):
            raise ValueError(f"Invalid index in group {g_sorted}")
        if any(i in used for i in g_sorted):
            raise ValueError(f"Qubit appears in multiple groups: {g_sorted}")
        used.update(g_sorted)
        parts.append(g_sorted)
    for i in range(N):
        if i not in used:
            parts.append([i])
    return parts

def validate_explicit_partitions(N: int, partitions: List[List[int]]) -> None:
    flat = sorted(int(i) for block in partitions for i in block)
    if flat != list(range(N)):
        raise ValueError(f"Explicit partitions must cover 0..{N-1} exactly once, got {flat}")

def resolve_snns_partitions(N: int, part_cfg: Dict[str, Any]) -> List[List[int]]:
    mode = part_cfg.get("partition_mode", "full_sep")
    if mode == "full_sep":
        return fully_separable_partitions(N)
    if mode == "groups":
        groups = part_cfg.get("groups", [])
        if not groups:
            raise ValueError("partition_mode='groups' requires 'groups'.")
        return build_partitions_from_groups(N, groups)
    if mode == "explicit":
        parts = part_cfg.get("partitions", [])
        if not parts:
            raise ValueError("partition_mode='explicit' requires 'partitions'.")
        validate_explicit_partitions(N, parts)
        return [[int(i) for i in block] for block in parts]
    raise ValueError(f"Unknown partition_mode: {mode}")

def build_blocks_info_for_purification(N: int, partitions: List[List[int]]) -> List[Dict[str, jnp.ndarray]]:
    dim_full = 2**N
    ints_full = jnp.arange(dim_full, dtype=jnp.int32)
    bits_full = (ints_full[:, None] >> jnp.arange(N)) & 1
    blocks_info: List[Dict[str, jnp.ndarray]] = []
    for block in partitions:
        qubits = jnp.array(block, dtype=jnp.int32)
        N_b = len(block)
        all_s_block = get_all_configs(N_b)
        weights = (1 << jnp.arange(N_b)).astype(jnp.int32)
        bits_b = bits_full[:, qubits]
        idx_map = jnp.sum(bits_b * weights[None, :], axis=1)
        blocks_info.append({
            "qubits": qubits,
            "all_s": all_s_block,
            "index_map": idx_map,
        })
    return blocks_info

# =============================================================================
# FORWARD PASSES
# =============================================================================

def nqs_forward_pure(params: Dict[str, jnp.ndarray], s: jnp.ndarray) -> jnp.ndarray:
    la = jnp.dot(s, params["a"]) + jnp.sum(
        jnp.log(2.0 * jnp.cosh(jnp.dot(s, params["W"]) + params["b"])), axis=-1,
    )
    ph = jnp.dot(s, params["c"]) + jnp.sum(
        (2.0 / jnp.pi) * jnp.arctan(jnp.tanh(jnp.dot(s, params["U"]) + params["d"])) + 0.5, axis=-1,
    )
    return jnp.exp(la + 1j * 2 * jnp.pi * ph)

def purification_forward(params: Dict[str, jnp.ndarray], s: jnp.ndarray) -> jnp.ndarray:
    bias = jnp.einsum("bi,di->bd", s, params["a"])
    W = jnp.einsum("bi,dih->bdh", s, params["W"])
    amp = jnp.exp(bias + jnp.sum(jnp.log(2.0 * jnp.cosh(params["b"][None, :, :] + W)), axis=-1))
    ph_lin = jnp.einsum("bi,di->bd", s, params["c"])
    ph_hidden = jnp.einsum("bi,dih->bdh", s, params["U"]) + params["d"][None, :, :]
    ph = ph_lin + jnp.sum((2.0 / jnp.pi) * jnp.arctan(jnp.tanh(ph_hidden)) + 0.5, axis=-1)
    return amp * jnp.exp(1j * 2 * jnp.pi * ph)

def snns_forward(params_blocks: List[Dict[str, jnp.ndarray]], partitions: List[List[int]], s: jnp.ndarray) -> jnp.ndarray:
    psi_total = jnp.ones(s.shape[0], dtype=jnp.complex64)
    for params_block, block in zip(params_blocks, partitions):
        s_block = s[:, block]
        psi_block = nqs_forward_pure(params_block, s_block)
        psi_total *= psi_block
    return psi_total

# =============================================================================
# REDUCED DENSITY MATRIX & RECONSTRUCTION
# =============================================================================

def reduced_density_matrix(rho: np.ndarray, N: int, subset: List[int]) -> np.ndarray:
    rho = np.array(rho, dtype=np.complex128)
    subset = sorted(int(i) for i in subset)
    N = int(N)
    all_q = list(range(N))
    traced = [q for q in all_q if q not in subset]
    dim_keep = 2 ** len(subset)
    dim_traced = 2 ** len(traced)
    rho_tsr = rho.reshape([2] * (2 * N))
    bra_order = subset + traced
    ket_order = [q + N for q in subset] + [q + N for q in traced]
    order = bra_order + ket_order
    rho_perm = np.transpose(rho_tsr, axes=order)
    rho_perm = rho_perm.reshape(dim_keep, dim_traced, dim_keep, dim_traced)
    rho_red = np.einsum("abcb->ac", rho_perm)
    return rho_red

def reconstruct_rho_from_params(row: pd.Series, params_snap: Any, all_s: jnp.ndarray) -> np.ndarray:
    N = int(row["N_actual"])
    ansatz_type = str(row["ansatz_type"]).lower()
    state_type = row["state_type"]
    mixed_method = row["mixed_method"] if pd.notna(row["mixed_method"]) else ""
    params = tree_to_jax(params_snap)

    if ansatz_type == "snns":
        part_cfg = {
            "partition_mode": row.get("partition_mode", "full_sep"),
            "partitions": row.get("partitions", None),
            "groups": row.get("groups", None),
        }
        partitions = resolve_snns_partitions(N, part_cfg)

        if state_type == "pure":
            psi = snns_forward(params, partitions, all_s)
            psi = psi / jnp.linalg.norm(psi)
            rho_est = jnp.outer(psi, psi.conj())
        elif state_type == "mixed" and mixed_method == "ensemble":
            w = jax.nn.softmax(params["weights"])
            d = all_s.shape[0]
            rho_est = jnp.zeros((d, d), dtype=jnp.complex64)
            for k_i in range(int(w.shape[0])):
                blocks_k = params["components"][k_i]
                psi = snns_forward(blocks_k, partitions, all_s)
                psi = psi / jnp.linalg.norm(psi)
                rho_est += w[k_i] * jnp.outer(psi, psi.conj())
        elif state_type == "mixed" and mixed_method == "purification":
            blocks_info = build_blocks_info_for_purification(N, partitions)
            dim_full = 2**N
            rho_est = jnp.ones((dim_full, dim_full), dtype=jnp.complex64)
            for params_block, info in zip(params, blocks_info):
                all_s_block = info["all_s"]
                idx_map = info["index_map"]
                A_b = purification_forward(params_block, all_s_block)
                A_b = A_b / jnp.sqrt(jnp.sum(jnp.abs(A_b) ** 2))
                rho_b = A_b @ A_b.conj().T
                rho_b_full = rho_b[idx_map[:, None], idx_map[None, :]]
                rho_est = rho_est * rho_b_full
        else:
            raise ValueError(f"Unsupported SNNS: {state_type}, {mixed_method}")
    else:
        # Global
        if state_type == "pure":
            psi = nqs_forward_pure(params, all_s)
            psi = psi / jnp.linalg.norm(psi)
            rho_est = jnp.outer(psi, psi.conj())
        elif state_type == "mixed" and mixed_method == "ensemble":
            w = jax.nn.softmax(params["weights"])
            d = all_s.shape[0]
            rho_est = jnp.zeros((d, d), dtype=jnp.complex64)
            for k_i in range(int(w.shape[0])):
                comp = params["components"][k_i]
                psi = nqs_forward_pure(comp, all_s)
                psi = psi / jnp.linalg.norm(psi)
                rho_est += w[k_i] * jnp.outer(psi, psi.conj())
        elif state_type == "mixed" and mixed_method == "purification":
            A = purification_forward(params, all_s)
            A = A / jnp.sqrt(jnp.sum(jnp.abs(A) ** 2))
            rho_est = A @ A.conj().T
        else:
            raise ValueError(f"Unsupported Global: {state_type}, {mixed_method}")

    return np.array(rho_est, dtype=np.complex128)

# =============================================================================
# PLOTTING
# =============================================================================

def plot_ansatz_figure(row, steps, loss, fid, purity, rho_target, rho_best, best_step, block_info, out_prefix):
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.3])

    ax_loss = fig.add_subplot(gs[0, 0])
    if steps.size > 0:
        ax_loss.plot(steps, loss, lw=2)
        ax_loss.axvline(best_step, linestyle="--", color="gray", alpha=0.7)
    ax_loss.set_title("NLL vs step")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("NLL")
    ax_loss.grid(alpha=0.3)

    ax_fid = fig.add_subplot(gs[0, 1])
    if steps.size > 0:
        ax_fid.plot(steps, fid, lw=2)
        ax_fid.axvline(best_step, linestyle="--", color="gray", alpha=0.7)
    ax_fid.set_title(f"Fidelity vs step (final={fid[-1]:.4f})" if fid.size > 0 else "Fidelity vs step")
    ax_fid.set_xlabel("Step")
    ax_fid.set_ylabel("Fidelity")
    ax_fid.set_ylim(0.0, 1.05)
    ax_fid.grid(alpha=0.3)

    pur_target = float(np.real(np.trace(rho_target @ rho_target)))
    ax_pur = fig.add_subplot(gs[0, 2])
    if steps.size > 0 and purity.size > 0:
        ax_pur.plot(steps, purity, lw=2, label="model")
        ax_pur.axvline(best_step, linestyle="--", color="gray", alpha=0.7)
    ax_pur.axhline(y=pur_target, linestyle="--", color="black", alpha=0.7, label="target")
    ax_pur.set_title("Purity Tr(ρ²) vs step")
    ax_pur.set_xlabel("Step")
    ax_pur.set_ylabel("Purity")
    ax_pur.set_ylim(0.0, 1.05)
    ax_pur.grid(alpha=0.3)
    ax_pur.legend(fontsize=8)

    fig.add_subplot(gs[0, 3]).axis("off")

    def hm(ax, mat, title):
        sns.heatmap(np.array(mat), ax=ax, cmap="RdBu_r", center=0, cbar=False, square=True)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    hm(fig.add_subplot(gs[1, 0]), np.real(rho_target), "Re[ρ_target]")
    hm(fig.add_subplot(gs[1, 1]), np.real(rho_best), "Re[ρ_best]")
    hm(fig.add_subplot(gs[1, 2]), np.imag(rho_target), "Im[ρ_target]")
    hm(fig.add_subplot(gs[1, 3]), np.imag(rho_best), "Im[ρ_best]")

    scenario_name = row.get("scenario_name", "")
    target_name = row.get("target_name", "")
    ansatz_name = row.get("ansatz_name", "")
    N = int(row["N_actual"])
    noise_model = row.get("noise_model", "unknown")
    p_noise = row.get("p_noise", 0.0)
    
    tt = target_type_from_purity(pur_target)
    title = (f"Scenario: {scenario_name} | Target: {target_name} (N={N}, {tt}, Tr(ρ_t²)={pur_target:.4f})\n"
             f"Ansatz: {ansatz_name} | Noise: {noise_model} (p={p_noise}) | best step: {best_step}")
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.96)

    if block_info is not None:
        lines = ["Block purities Tr(ρ_B²)  (target | best):"]
        for i, (blk, pt, pb) in enumerate(zip(block_info["partitions"], block_info["pur_target"], block_info["pur_best"])):
            lines.append(f"  B{i}: {blk}  →  {pt:.4f} | {pb:.4f}")
        fig.text(0.5, 0.01, "\n".join(lines), ha="center", va="bottom", fontsize=9)

    plt.tight_layout(rect=[0, 0.04, 1, 0.9])
    fname = f"{out_prefix}_ansatz_{sanitize_filename(ansatz_name)}.png"
    path = os.path.join(FIGURES_ANALYSIS_DIR, fname)
    plt.savefig(path, dpi=140)
    plt.show()
    print(f"    [FIG] Per-ansatz analysis plot saved to: {path}")

def plot_multi_from_df(df, rho_target, out_prefix):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax_loss, ax_fid, ax_pur = axes

    for _, row in df.iterrows():
        steps = np.array(row["hist_steps"], dtype=int)
        loss = np.array(row["hist_loss"], dtype=float)
        fid = np.array(row["hist_fid"], dtype=float)
        pur = np.array(row.get("hist_purity", []), dtype=float)
        if steps.size == 0: continue
        label = f"{row['ansatz_name']} (F_final={fid[-1]:.3f})" if fid.size > 0 else row['ansatz_name']
        ax_loss.plot(steps, loss, label=label)
        ax_fid.plot(steps, fid, label=label)
        if pur.size > 0: ax_pur.plot(steps, pur, label=row['ansatz_name'])

    ax_loss.set_title("NLL vs step"); ax_loss.grid(alpha=0.3)
    ax_fid.set_title("Fidelity vs step"); ax_fid.set_ylim(0, 1.05); ax_fid.grid(alpha=0.3); ax_fid.legend(fontsize=8)
    pur_target = float(np.real(np.trace(rho_target @ rho_target)))
    ax_pur.axhline(y=pur_target, linestyle="--", color="black", alpha=0.7)
    ax_pur.set_title("Purity vs step"); ax_pur.set_ylim(0, 1.05); ax_pur.grid(alpha=0.3); ax_pur.legend(fontsize=8)
    
    scenario = df["scenario_name"].iloc[0] if "scenario_name" in df.columns else ""
    target = df["target_name"].iloc[0] if "target_name" in df.columns else ""
    title = f"Multi-ansatz comparison | Scenario: {scenario} | Target: {target}"
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    
    fname = f"{out_prefix}_multi_curves.png"
    path = os.path.join(FIGURES_ANALYSIS_DIR, fname)
    plt.savefig(path, dpi=120)
    plt.show()
    print(f"    [FIG] Multi-ansatz comparison plot saved to: {path}")


def make_physical_rho(rho, eps=1e-10):
    # 1) Hermitize
    rho_h = 0.5 * (rho + rho.conj().T)

    # 2) Diagonalize
    evals, evecs = np.linalg.eigh(rho_h)

    # 3) Clip small negatives
    evals_clipped = np.clip(evals, eps, None)

    # 4) Renormalize trace
    evals_clipped /= np.sum(evals_clipped)

    # 5) Reconstruct
    rho_phys = (evecs * evals_clipped) @ evecs.conj().T
    return rho_phys


# =============================================================================
# MAIN ANALYSIS LOGIC
# =============================================================================

def analyze_file(pkl_path: str) -> None:
    print(f"\n=== Analyzing file: {pkl_path} ===")
    df: pd.DataFrame = pd.read_pickle(pkl_path)
    if df.empty:
        print("  [WARN] DataFrame is empty.")
        return

    row0 = df.iloc[0]
    N = int(row0["N_actual"])
    rho_target_raw = np.array(row0["rho_target"], dtype=np.complex128)
    rho_target = normalize_density(rho_target_raw, name="rho_target")
    purity_target = float(np.real(np.trace(rho_target @ rho_target)))
    all_s = get_all_configs(N)

    print(f"  Scenario: {row0.get('scenario_name', '')}")
    print(f"  Target  : {row0.get('target_name', '')}")
    print(f"  N       : {N}")
    print(f"  Target purity Tr(ρ_t²) = {purity_target:.6f}")

    summary_rows: List[Dict[str, Any]] = []

    for idx, row in df.iterrows():
        ansatz_name = row["ansatz_name"]
        print(f"\n  -> Ansatz {idx}: {ansatz_name}")
        steps = np.array(row["hist_steps"], dtype=int)
        loss = np.array(row["hist_loss"], dtype=float)
        fid = np.array(row["hist_fid"], dtype=float)
        purity_hist = np.array(row.get("hist_purity", []), dtype=float)

        if loss.size == 0:
            print("      [WARN] No loss history; skipping.")
            continue

        i_best = int(np.argmin(loss))
        best_step = int(steps[i_best])
        best_loss = float(loss[i_best])
        best_fid_hist = float(fid[i_best]) if fid.size > i_best else None
        best_pur_hist = float(purity_hist[i_best]) if purity_hist.size > i_best else None

        params_snap = row["hist_params"][i_best]
        rho_best_raw = reconstruct_rho_from_params(row, params_snap, all_s)
        
        rho_best_improved = make_physical_rho(rho_best_raw, eps = 1e-10)
        rho_best = normalize_density(rho_best_improved, name=f"rho_best({ansatz_name})")
        rho_best = make_physical_rho(rho_best, eps = 1e-10)
        rho_best = normalize_density(rho_best, name=f"rho_best({ansatz_name})")
        # Metrics
        if not np.all(np.isfinite(rho_best)):
            print("      [WARN] rho_best contains NaN/Inf; all distances/fidelities set to NaN.")
            overlap = hs_fid = hs_dist = trace_dist = uhl_fid = bures_dist = np.nan
            pur_best_from_rho = np.nan
        else:
            overlap = float(np.real(np.trace(rho_target @ rho_best)))
            pur_best_from_rho = float(np.real(np.trace(rho_best @ rho_best)))
            denom = np.sqrt(max(purity_target, 0.0) * max(pur_best_from_rho, 0.0) + 1e-16)
            hs_fid = overlap / denom if denom > 0 else np.nan
            if np.isfinite(hs_fid): hs_fid = float(min(max(hs_fid, 0.0), 1.0))
            hs_dist = compute_hs_distance(rho_target, rho_best)

            if np.isfinite(hs_fid) and hs_fid >= HS_FID_THRESHOLD_FOR_DIST:
                trace_dist = compute_trace_distance(rho_target, rho_best)
                uhl_fid = compute_uhlmann_fidelity(rho_target, rho_best)
                bures_dist = compute_bures_distance(rho_target, rho_best)
            else:
                trace_dist = uhl_fid = bures_dist = np.nan
                print("      HS fidelity too low or NaN; skipping heavy metrics.")

        print(f"      best_step (min NLL):          {best_step}")
        print(f"      loss_at_best:                 {best_loss:.6f}")
        print(f"      hs_fidelity_best:             {hs_fid:.6f}")
        print(f"      hs_distance_best:             {hs_dist:.6e}")
        # print(f"      trace_distance_best:          {trace_dist:.6e}")
        # print(f"      Uhlmann_fidelity_best:        {uhl_fid:.6f}")
        # print(f"      Bures_distance_best:          {bures_dist:.6e}")

        # SNNS Blocks
        block_partitions = None
        block_pur_t = None
        block_pur_b = None
        block_info_for_plot = None

        if str(row.get("ansatz_type", "global")).lower() == "snns":
            part_cfg = {
                "partition_mode": row.get("partition_mode", "full_sep"),
                "partitions": row.get("partitions", None),
                "groups": row.get("groups", None),
            }
            partitions = resolve_snns_partitions(N, part_cfg)
            block_partitions = partitions
            block_pur_t = []
            block_pur_b = []
            # print("      SNNS block purities (Tr(ρ_B²), target | best):")
            # for bi, block in enumerate(partitions):
            #     rho_t_B = reduced_density_matrix(rho_target, N, block)
            #     rho_b_B = reduced_density_matrix(rho_best,   N, block)
            #     pt = float(np.real(np.trace(rho_t_B @ rho_t_B)))
            #     pb = float(np.real(np.trace(rho_b_B @ rho_b_B)))
            #     block_pur_t.append(pt)
            #     block_pur_b.append(pb)
            #     # print(f"        Block B{bi}: {block}  →  {pt:.6f} | {pb:.6f}")
            
            # block_info_for_plot = {"partitions": partitions, "pur_target": block_pur_t, "pur_best": block_pur_b}

        # Per-ansatz plot
        base_name = os.path.splitext(os.path.basename(pkl_path))[0]
        out_prefix = f"{sanitize_filename(base_name)}_{sanitize_filename(ansatz_name)}"
        plot_ansatz_figure(row, steps, loss, fid, purity_hist, rho_target, rho_best, best_step, block_info_for_plot, out_prefix)

        summary_rows.append({
            "scenario_name": row0.get("scenario_name", ""),
            "target_name": row0.get("target_name", ""),
            "ansatz_name": ansatz_name,
            "ansatz_type": row.get("ansatz_type", ""),
            "state_type": row.get("state_type", ""),
            "mixed_method": row.get("mixed_method", ""),
            "rank": row.get("rank", None),
            # "block_rank": row.get("block_rank", None),
            "N": N,
            "noise_model": row.get("noise_model", ""),
            "p_noise": row.get("p_noise", 0.0),
            "purity_target": purity_target,
            "final_fid": row.get("final_fid", None),
            "final_purity": row.get("final_purity", None),
            "best_step_minNLL": best_step,
            "loss_at_best": best_loss,
            "fid_history_at_best": best_fid_hist,
            "purity_history_at_best": best_pur_hist,
            "fid_from_rho_at_best": overlap,
            "purity_from_rho_at_best": pur_best_from_rho,
            "hs_fidelity_best": hs_fid,
            "hs_distance_best": hs_dist,
            # "trace_distance_best": trace_dist,
            # "uhlmann_fidelity_best": uhl_fid,
            # "bures_distance_best": bures_dist,
            # "block_partitions": block_partitions,
            # "block_purities_target": block_pur_t,
            # "block_purities_best": block_pur_b,
        })

    # Multi plot
    base_name = os.path.splitext(os.path.basename(pkl_path))[0]
    plot_multi_from_df(df, rho_target, sanitize_filename(base_name))

    # --- SAVE SUMMARY WITH DUAL LOGGING ---
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_pkl = os.path.splitext(pkl_path)[0] + "_analysis.pkl"
        summary_csv = os.path.splitext(pkl_path)[0]  + "_analysis.txt"
        summary_txt = os.path.splitext(pkl_path)[0] + "_analysis.txt"

        # Open the specific summary TXT file
        with open(summary_txt, "w", encoding="utf-8") as f_txt:
            
            def log(msg):
                print(msg)            # Goes to Tee (Console + Big Log)
                f_txt.write(msg + "\n") # Goes to Small Summary Log

            # Calculate NLL gaps
            mask_global = summary_df["ansatz_type"].astype(str).str.lower() == "global"
            if mask_global.any():
                ref_loss = summary_df.loc[mask_global, "loss_at_best"].min()
                summary_df["nll_gap_vs_global"] = summary_df["loss_at_best"] - ref_loss
                log(f"\n  Reference global NQS loss_at_best = {ref_loss:.6f}")
            else:
                log("\n  [WARN] No global ansatz found; NLL gaps set to NaN.")
                summary_df["nll_gap_vs_global"] = np.nan

            log("\n=== Per‑ansatz NLL gaps vs global and distances ===")
            for _, r in summary_df.iterrows():
                line = (
                    f"  Target={r['target_name']}, "
                    f"Ansatz={r['ansatz_name']}, "
                    f"NLL_gap={r['nll_gap_vs_global']:.6f}, "
                    f"HS_Fid={r['hs_fidelity_best']:.6f}, "
                    f"HS_dist={r['hs_distance_best']:.6e}, "
                    # f"Trace_dist={r['trace_distance_best']:.6e}, "
                    # f"F_uhl={r['uhlmann_fidelity_best']:.6f}, "
                    # f"D_Bures={r['bures_distance_best']:.6e}"
                )
                log(line)

            # summary_df.to_pickle(summary_pkl)
            summary_df.to_csv(summary_csv, index=False)
            
            # log(f"\n  [IO] Summary DataFrame saved to: {summary_pkl}")
            log(f"  [IO] Summary CSV         saved to: {summary_csv}")
            log(f"  [IO] Summary TXT         saved to: {summary_txt}")
    else:
        print("  [WARN] No ansatz rows analyzed; no summary written.")

# =============================================================================
# OUTPUT LOGGING UTILITIES & MAIN EXECUTION
# =============================================================================

class Tee(io.TextIOBase):
    """Duplicates writes to multiple streams."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for stream in self.streams:
            try:
                stream.write(s)
                stream.flush()
            except Exception:
                pass
        return len(s)

    def flush(self):
        for stream in self.streams:
            try:
                stream.flush()
            except Exception:
                pass

if __name__ == "__main__":
    
    # 1. Define path
    path = "./results/"

    # 2. Define the batch runs: (Input PKL, Output TXT, Header String)
    # Pure state
    runs = [
        ("data__3Bell_N6_pure.pkl",
         "output_data__3Bell_N6_pure.txt",
         "pure A:"),

        ("data_GHZ_N6_pure_GHZ_N6_pure.pkl",
         "output_data_GHZ_N6_pure_GHZ_N6_pure.txt",
         "pure B:"),

        ("data_Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_pure_Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_pure.pkl",
         "output_data_Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_pure_Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_pure.txt",
         "pure C:"),
     
    
    # mixed_states, amplitude damping , p = 0.05
    # runs = [
       ("data_3Bell_mixed_ensemble_3Bell_N6_mixed.pkl",
        "output_data_3Bell_mixed_ensemble_3Bell_N6_mixed.txt",
        "mixed A:"),

       ("data_GHZ_N6_mixed_ensemble_GHZ_N6_mixed.pkl",
        "output_data_GHZ_N6_mixed_ensemble_GHZ_N6_mixed.txt",
        "mixed B:"),

       ("data_Prod_10Q_mixed_ensemble_Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_mixed.pkl",
        "output_data_Prod_10Q_mixed_ensemble_Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_mixed.txt",
        "mixed C:"),
    ]

    print(f"=== Starting Batch Analysis of {len(runs)} files ===\n")

    for pkl_name, txt_name, header in runs:
        filepath = os.path.join(path, pkl_name)
        output_txt_path = os.path.join(path, txt_name)

        # Open the master log file for this run
        with open(output_txt_path, "w", encoding="utf-8") as f_log:
            
            # Tee points to Console + Master Log
            tee_stream = Tee(sys.stdout, f_log)
            
            with contextlib.redirect_stdout(tee_stream):
                print("=" * 70)
                print(f"{header} processing {pkl_name}")
                print(f"Time: {pd.Timestamp.now()}")
                print(f"Reading from: {os.path.abspath(filepath)}")
                print(f"Master log to: {os.path.abspath(output_txt_path)}")
                print("-" * 70)
                
                if os.path.exists(filepath):
                    try:
                        analyze_file(filepath)
                    except Exception as e:
                        print(f"\n[CRITICAL ERROR] Failed to analyze {pkl_name}")
                        print(e)
                else:
                    print(f"[WARN] Input file not found: {filepath}")
                
                print("\n" + "=" * 70 + "\n")

    print("=== Batch Analysis Complete ===")
