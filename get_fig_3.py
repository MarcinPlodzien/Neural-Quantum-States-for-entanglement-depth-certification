#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Marcin Plodzien
 
states A, B, C BENCHMARK FIGURES and  MEYER–WALLACH Q

Conventions :
  - C_ij  : aggregated connected Pauli correlator strength
            C_ij = sqrt( sum_{a,b∈{x,y,z}}  (C^{ab}_{ij})^2 )
            
  - c_ij  : best global connected Pauli correlator channel matrix
            (chosen by off-diagonal Frobenius-energy)
 
  1) 2×3 figure: top row = C_ij, bottom row = Neg(i,j), columns A|B|C
     - two independent colorbars with explicit placement boxes
  2) optional separate 1×3 triptychs: C_ij only, Neg only, c_ij only

Also prints Meyer–Wallach global entanglement Q for each state (pure states):
  Q = 2 * (1 - (1/N) * sum_k Tr(rho_k^2))    [quant-ph/0108104]

 
"""

import os
import time
from functools import reduce, partial
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

USE_JIT = True          # JAX JIT for correlator tensor (first run compiles)

# Paper-like fonts (matches your RBM-style setup)
plt.rcParams["font.size"] = 16
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["xtick.labelsize"] = 14
plt.rcParams["ytick.labelsize"] = 14
plt.rcParams["legend.fontsize"] = 14
plt.rcParams["figure.titlesize"] = 16


# -----------------------------------------------------------------------------
# 1) Plotting helpers (paper style, no figure titles)
# -----------------------------------------------------------------------------
def _panel_letters(n: int) -> List[str]:
    return [f"({chr(97 + i)})" for i in range(n)]


def _style_qubit_axes(
    ax: plt.Axes,
    N: int,
    *,
    show_xticks: bool,
    show_yticks: bool,
    show_xlabel: bool,
    show_ylabel: bool,
) -> None:
    ticks = np.arange(N)
    labels = np.arange(1, N + 1)

    if show_xticks:
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
    else:
        ax.set_xticks([])

    if show_yticks:
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
    else:
        ax.set_yticks([])

    ax.set_xlabel("qubit index" if show_xlabel else "")
    ax.set_ylabel("qubit index" if show_ylabel else "")


def _ensure_interactive_backend_warning(show_figs: bool) -> None:
    if not show_figs:
        return
    backend = matplotlib.get_backend().lower()
    if ("agg" in backend) and ("qt" not in backend) and ("tk" not in backend):
        print(
            f"[warn] Matplotlib backend is '{matplotlib.get_backend()}'. "
            "To see figures in Spyder: Preferences -> IPython Console -> Graphics -> Backend: Automatic/Qt."
        )


def save_and_maybe_show(
    fig: plt.Figure,
    *,
    outdir: str,
    filename: str,
    show_figs: bool,
    close_after: bool,
    save_figs: bool,
    dpi: int,
    pad_inches: float,
    bbox_inches: str,
) -> str:
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, filename)

    if save_figs:
        fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches, pad_inches=pad_inches, format="png")
        print(f"[saved] {path}")

    _ensure_interactive_backend_warning(show_figs)
    if show_figs:
        plt.show(block=False)
        plt.pause(0.001)
        if close_after:
            plt.close(fig)
    else:
        plt.close(fig)

    return path


# -----------------------------------------------------------------------------
# 2) JAX quantum helpers (Paulis + applying local ops)
# -----------------------------------------------------------------------------
I2 = jnp.array([[1, 0], [0, 1]], dtype=jnp.complex128)
sx = jnp.array([[0, 1], [1, 0]], dtype=jnp.complex128)
sy = jnp.array([[0, -1j], [1j, 0]], dtype=jnp.complex128)
sz = jnp.array([[1, 0], [0, -1]], dtype=jnp.complex128)

PAULI_LABELS = ["x", "y", "z"]
PAULI = {"x": sx, "y": sy, "z": sz}


def kron_all(ops):
    return reduce(jnp.kron, ops)


# Rotations used in State C
R_X = (1 / jnp.sqrt(2)) * jnp.array([[1, 1], [1, -1]], dtype=jnp.complex128)  # H
R_Y = (1 / jnp.sqrt(2)) * jnp.array([[1, -1j], [1, 1j]], dtype=jnp.complex128)
R_Z = I2
ROT = {"X": R_X, "Y": R_Y, "Z": R_Z}


def apply_1q(op2, psi, i, N):
    psi_t = psi.reshape((2,) * N)
    psi_perm = jnp.moveaxis(psi_t, i, 0)
    psi_mat = psi_perm.reshape(2, -1)
    out_mat = op2 @ psi_mat
    out = out_mat.reshape((2,) + (2,) * (N - 1))
    out = jnp.moveaxis(out, 0, i)
    return out.reshape(-1)


def apply_2q(op_i, op_j, psi, i, j, N):
    if i == j:
        return apply_1q(op_i @ op_j, psi, i, N)

    if i > j:
        i, j = j, i
        op_i, op_j = op_j, op_i

    psi_t = psi.reshape((2,) * N)
    psi_perm = jnp.moveaxis(psi_t, (i, j), (0, 1))
    psi_mat = psi_perm.reshape(4, -1)

    op_ij = jnp.kron(op_i, op_j)
    out_mat = op_ij @ psi_mat

    out = out_mat.reshape((2, 2) + (2,) * (N - 2))
    out = jnp.moveaxis(out, (0, 1), (i, j))
    return out.reshape(-1)


# -----------------------------------------------------------------------------
# 3) Connected correlators: tensor, aggregated C_ij, best-channel c_ij
# -----------------------------------------------------------------------------
def _correlator_tensor_impl(psi, N):
    """
    corr[a,b,i,j] = <σ_i^a σ_j^b> - <σ_i^a><σ_j^b>, a,b∈{x,y,z}
    Returns REAL array shape (3,3,N,N)
    """
    psi = psi / jnp.linalg.norm(psi)

    single = jnp.zeros((3, N), dtype=jnp.complex128)
    corr = jnp.zeros((3, 3, N, N), dtype=jnp.complex128)

    # singles
    for a_idx, a_lab in enumerate(PAULI_LABELS):
        A = PAULI[a_lab]
        for i in range(N):
            Apsi = apply_1q(A, psi, i, N)
            single = single.at[a_idx, i].set(jnp.vdot(psi, Apsi))

    # connected correlators
    for a_idx, a_lab in enumerate(PAULI_LABELS):
        A = PAULI[a_lab]
        for b_idx, b_lab in enumerate(PAULI_LABELS):
            B = PAULI[b_lab]
            for i in range(N):
                for j in range(N):
                    ABpsi = apply_2q(A, B, psi, i, j, N)
                    two = jnp.vdot(psi, ABpsi)
                    corr = corr.at[a_idx, b_idx, i, j].set(two - single[a_idx, i] * single[b_idx, j])

    return jnp.real(corr)


correlator_tensor = (
    partial(jax.jit, static_argnums=(1,))(_correlator_tensor_impl)
    if USE_JIT else _correlator_tensor_impl
)


def aggregated_Cij(corr):
    """
    C_ij = sqrt( sum_{a,b} corr[a,b,i,j]^2 )
    with diagonal set to 0.
    """
    w2 = jnp.sum(corr ** 2, axis=(0, 1))
    C = jnp.sqrt(jnp.maximum(w2, 0.0))
    d = jnp.diag_indices(C.shape[0])
    C = C.at[d].set(0.0)
    return C


def best_global_channel_offdiag(corr):
    """
    Choose (a*,b*) maximizing off-diagonal energy:
      score[a,b] = sum_{i!=j} corr[a,b,i,j]^2
    Return: (a_idx,b_idx,score,c_ij_matrix_with_diag0)
    """
    N = corr.shape[2]
    d = jnp.diag_indices(N)
    corr_use = corr.at[:, :, d[0], d[1]].set(0.0)

    scores = jnp.sum(corr_use ** 2, axis=(2, 3))  # (3,3)
    flat = int(jnp.argmax(scores))
    a_idx, b_idx = flat // 3, flat % 3
    return a_idx, b_idx, float(scores[a_idx, b_idx]), corr_use[a_idx, b_idx]


# -----------------------------------------------------------------------------
# 4) Negativity maps (pure-state reductions)
# -----------------------------------------------------------------------------
def rho_2q_from_pure(psi, N, i, j):
    psi = psi / jnp.linalg.norm(psi)
    if i > j:
        i, j = j, i
    psi_t = psi.reshape((2,) * N)
    psi_perm = jnp.moveaxis(psi_t, (i, j), (0, 1))
    psi_mat = psi_perm.reshape(4, -1)
    return psi_mat @ psi_mat.conj().T


def partial_transpose_B(rho4):
    r = rho4.reshape(2, 2, 2, 2)          # (a,b,a',b')
    r_pt = jnp.transpose(r, (0, 3, 2, 1)) # swap b and b'
    return r_pt.reshape(4, 4)


def negativity_2q(rho4):
    rho_pt = partial_transpose_B(rho4)
    s = jnp.linalg.svd(rho_pt, compute_uv=False)
    return 0.5 * (jnp.sum(s) - 1.0)


def negativity_map(psi, N):
    Neg = jnp.zeros((N, N), dtype=jnp.float64)
    for i in range(N):
        for j in range(i + 1, N):
            r2 = rho_2q_from_pure(psi, N, i, j)
            Nij = negativity_2q(r2)
            Neg = Neg.at[i, j].set(Nij)
            Neg = Neg.at[j, i].set(Nij)
    d = jnp.diag_indices(Neg.shape[0])
    Neg = Neg.at[d].set(0.0)
    return Neg


# -----------------------------------------------------------------------------
# 5) Meyer–Wallach Q (pure states)  [quant-ph/0108104]
# -----------------------------------------------------------------------------
def rho_1q_from_pure(psi, N, i):
    psi = psi / jnp.linalg.norm(psi)
    psi_t = psi.reshape((2,) * N)
    psi_perm = jnp.moveaxis(psi_t, i, 0)
    psi_mat = psi_perm.reshape(2, -1)
    return psi_mat @ psi_mat.conj().T


def meyer_wallach_Q(psi, N) -> float:
    """
    Q = 2 * (1 - (1/N) * sum_k Tr(rho_k^2))
    """
    psi = psi / jnp.linalg.norm(psi)
    purities = []
    for k in range(N):
        r1 = rho_1q_from_pure(psi, N, k)
        pk = jnp.real(jnp.trace(r1 @ r1))
        purities.append(pk)
    avg_purity = jnp.mean(jnp.array(purities))
    Q = 2.0 * (1.0 - avg_purity)
    Q = jnp.clip(Q, 0.0, 1.0)
    return float(Q)


def print_meyer_wallach(results_ABC: List[Dict[str, Any]]) -> None:
    for r in results_ABC:
        print(
            f"{r['label']:>18s} | N={r['N']:2d} | "
            f"Q_MW={r['Qmw']:.6f} | t_corr={r['t_corr']:.3f}s | t_neg={r['t_neg']:.3f}s"
        )
 
def state_A_GHZ6():
    N = 6
    ket0 = jnp.array([1, 0], dtype=jnp.complex128)
    ket1 = jnp.array([0, 1], dtype=jnp.complex128)
    psi0 = kron_all([ket0] * N)
    psi1 = kron_all([ket1] * N)
    psi = (psi0 + psi1) / jnp.sqrt(2)
    return psi, N


def state_B_triple_bell6():
    N = 6
    ket0 = jnp.array([1, 0], dtype=jnp.complex128)
    ket1 = jnp.array([0, 1], dtype=jnp.complex128)
    phi_plus = (jnp.kron(ket0, ket0) + jnp.kron(ket1, ket1)) / jnp.sqrt(2)
    psi = kron_all([phi_plus] * 3)
    return psi, N


def state_C_composite10():
    N1, ND, N2 = 3, 3, 4
    N = N1 + ND + N2
    ket0 = jnp.array([1, 0], dtype=jnp.complex128)
    ket1 = jnp.array([0, 1], dtype=jnp.complex128)

    # GHZ(3) rotated by (X,Y,Z)
    ghz3 = (kron_all([ket0] * N1) + kron_all([ket1] * N1)) / jnp.sqrt(2)
    psi_ghz_xyz = kron_all([ROT["X"], ROT["Y"], ROT["Z"]]) @ ghz3

    # Dicke(3,1)
    dicke = jnp.zeros(2 ** ND, dtype=jnp.complex128)
    dicke = dicke.at[4].set(1)
    dicke = dicke.at[2].set(1)
    dicke = dicke.at[1].set(1)
    psi_dicke = dicke / jnp.sqrt(3)

    # GHZ(4) rotated by (X,Z,X,Y)
    ghz4 = (kron_all([ket0] * N2) + kron_all([ket1] * N2)) / jnp.sqrt(2)
    psi_ghz_xzxy = kron_all([ROT["X"], ROT["Z"], ROT["X"], ROT["Y"]]) @ ghz4

    psi = kron_all([psi_ghz_xyz, psi_dicke, psi_ghz_xzxy])
    return psi, N

 
def compute_ABC_results(*, also_compute_cij: bool = True) -> List[Dict[str, Any]]:
    """
    Returns list with entries for A/B/C:
      - C : aggregated C_ij
      - Neg : pairwise negativity
      - Qmw : Meyer–Wallach Q
      - (optional) c : best-channel connected correlator matrix c_ij
    """
    states = [
        ("A: GHZ(6)", *state_A_GHZ6()),
        ("B: Bell^⊗3 (6)", *state_B_triple_bell6()),
        ("C: Composite(10)", *state_C_composite10()),
    ]

    results: List[Dict[str, Any]] = []
    for label, psi, N in states:
        psi = psi / jnp.linalg.norm(psi)

        t0 = time.time()
        corr = correlator_tensor(psi, N)
        t1 = time.time()

        C = aggregated_Cij(corr)

        if also_compute_cij:
            a_idx, b_idx, score, cmat = best_global_channel_offdiag(corr)
            best_chan = (PAULI_LABELS[a_idx], PAULI_LABELS[b_idx])
        else:
            score, cmat, best_chan = None, None, None

        t2 = time.time()
        Neg = negativity_map(psi, N)
        t3 = time.time()

        Qmw = meyer_wallach_Q(psi, N)

        out: Dict[str, Any] = {
            "label": label,
            "N": int(N),
            "C": np.array(C),
            "Neg": np.array(Neg),
            "Qmw": float(Qmw),
            "t_corr": t1 - t0,
            "t_neg": t3 - t2,
        }
        if also_compute_cij:
            out.update({
                "c": np.array(cmat),
                "best_channel": best_chan,
                "best_score": float(score),
            })
        results.append(out)

    return results


def make_ABC_2row_Cij_neg_figure(
    *,
    outdir: str,
    filename: str,
    results_ABC: Optional[List[Dict[str, Any]]] = None,

 
    wspace: float = 0.10,
    hspace: float = 0.17,
    figsize: Tuple[float, float] = (3.5 * 3, 5.0),

 
    cmap: str = "viridis",
    panel_letter_color: str = "white",


    cbar_box_top: Tuple[float, float, float, float] = (0.75, 0.56, 0.02, 0.36),	  #(left, bottom, width, height)
    cbar_box_bottom: Tuple[float, float, float, float] = (0.75, 0.10, 0.02, 0.36),

    # TOP colorbar controls (C_ij)
    cbar_label_top: str = r"$C_{ij}$",
    cbar_label_on_top_top: bool = True,
    cbar_label_fontsize_top: float = 20,
    cbar_label_pad_top: float = 10,
    cbar_tick_fontsize_top: float = 14,
    cbar_tick_pad_top: float = 2,

    # BOTTOM colorbar controls (Neg)
    cbar_label_bottom: str = r"${\cal N}_{ij}$",
    cbar_label_on_top_bottom: bool = True,
    cbar_label_fontsize_bottom: float = 20,
    cbar_label_pad_bottom: float = 10,
    cbar_tick_fontsize_bottom: float = 14,
    cbar_tick_pad_bottom: float = 2,

    # save/show controls
    show_figs: bool = True,
    close_after: bool = False,
    save_figs: bool = True,
    dpi: int = 500,
    pad_inches: float = 0.05,
    bbox_inches: str = "tight",
) -> str:
    """
    Creates a 2×3 paper figure:
      - top row: C_ij (aggregated connected correlator strength)
      - bottom row: Neg(i,j)

    Two independent colorbars with explicit placement:
      - cbar_box_top
      - cbar_box_bottom
    """

    if results_ABC is None:
        results_ABC = compute_ABC_results(also_compute_cij=False)
        print_meyer_wallach(results_ABC)

    C_mats = [np.asarray(r["C"]) for r in results_ABC]
    N_mats = [np.asarray(r["Neg"]) for r in results_ABC]
    C_vmin, C_vmax = 0.0, max(float(np.max(M)) for M in C_mats)
    N_vmin, N_vmax = 0.0, max(float(np.max(M)) for M in N_mats)

    fig, axes = plt.subplots(2, 3, figsize=figsize, constrained_layout=False)
    axes = np.asarray(axes).reshape(2, 3)
    letters = _panel_letters(6)

    ims_top: List[Any] = []
    ims_bot: List[Any] = []

    # --- top row: C
    for col in range(3):
        ax = axes[0, col]
        M = C_mats[col]
        im = ax.imshow(M, origin="upper", vmin=C_vmin, vmax=C_vmax, cmap=cmap)
        ims_top.append(im)

        _style_qubit_axes(
            ax, M.shape[0],
            show_xticks=False,
            show_yticks=True,
            show_xlabel=False,
            show_ylabel=(col == 0),
        )

        ax.text(0.03, 0.95, letters[col],
                transform=ax.transAxes, fontweight="bold",
                color=panel_letter_color, va="top", ha="left")

    # --- bottom row: Neg
    for col in range(3):
        ax = axes[1, col]
        M = N_mats[col]
        im = ax.imshow(M, origin="upper", vmin=N_vmin, vmax=N_vmax, cmap=cmap)
        ims_bot.append(im)

        _style_qubit_axes(
            ax, M.shape[0],
            show_xticks=True,
            show_yticks=True,
            show_xlabel=True,
            show_ylabel=(col == 0),
        )

        ax.text(0.03, 0.95, letters[col + 3],
                transform=ax.transAxes, fontweight="bold",
                color=panel_letter_color, va="top", ha="left")

    # Make room for colorbars (use whichever bar is more left)
    cbar_left = min(float(cbar_box_top[0]), float(cbar_box_bottom[0]))
    right_edge = min(0.86, cbar_left - 0.02)

    fig.subplots_adjust(
        left=0.08,
        right=right_edge,
        bottom=0.10,
        top=0.98,
        wspace=wspace,
        hspace=hspace,
    )

    # --- top colorbar (C)
    cax_top = fig.add_axes(cbar_box_top)
    cbar_t = fig.colorbar(ims_top[0], cax=cax_top)
    if cbar_label_top:
        if cbar_label_on_top_top:
            cbar_t.ax.set_title(cbar_label_top, fontsize=cbar_label_fontsize_top, pad=cbar_label_pad_top)
        else:
            cbar_t.set_label(cbar_label_top, fontsize=cbar_label_fontsize_top, labelpad=cbar_label_pad_top)
    cbar_t.ax.tick_params(labelsize=cbar_tick_fontsize_top, pad=cbar_tick_pad_top)

    # --- bottom colorbar (Neg)
    cax_bot = fig.add_axes(cbar_box_bottom)
    cbar_b = fig.colorbar(ims_bot[0], cax=cax_bot)
    if cbar_label_bottom:
        if cbar_label_on_top_bottom:
            cbar_b.ax.set_title(cbar_label_bottom, fontsize=cbar_label_fontsize_bottom, pad=cbar_label_pad_bottom)
        else:
            cbar_b.set_label(cbar_label_bottom, fontsize=cbar_label_fontsize_bottom, labelpad=cbar_label_pad_bottom)
    cbar_b.ax.tick_params(labelsize=cbar_tick_fontsize_bottom, pad=cbar_tick_pad_bottom)

    return save_and_maybe_show(
        fig,
        outdir=outdir,
        filename=filename,
        show_figs=show_figs,
        close_after=close_after,
        save_figs=save_figs,
        dpi=dpi,
        pad_inches=pad_inches,
        bbox_inches=bbox_inches,
    )



def _triptych_single_row(
    mats: List[np.ndarray],
    *,
    wspace: float,
    figsize: Tuple[float, float],
    cmap: str,
    panel_letter_color: str,
    cbar_box: Tuple[float, float, float, float],
    cbar_label: str,
    cbar_label_on_top: bool,
    cbar_label_fontsize: float,
    cbar_label_pad: float,
    cbar_tick_fontsize: float,
    cbar_tick_pad: float,
    vmin: float,
    vmax: float,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=False)
    letters = _panel_letters(3)
    ims = []

    for col in range(3):
        ax = axes[col]
        M = np.asarray(mats[col])
        im = ax.imshow(M, origin="upper", vmin=vmin, vmax=vmax, cmap=cmap)
        ims.append(im)

        _style_qubit_axes(
            ax, M.shape[0],
            show_xticks=True,
            show_yticks=True,
            show_xlabel=True,
            show_ylabel=(col == 0),
        )

        ax.text(0.03, 0.95, letters[col],
                transform=ax.transAxes, fontweight="bold",
                color=panel_letter_color, va="top", ha="left")

    fig.subplots_adjust(
        left=0.08,
        right=min(0.86, cbar_box[0] - 0.02),
        bottom=0.10,
        top=0.98,
        wspace=wspace,
    )

    cax = fig.add_axes(cbar_box)
    cbar = fig.colorbar(ims[0], cax=cax)

    if cbar_label:
        if cbar_label_on_top:
            cbar.ax.set_title(cbar_label, fontsize=cbar_label_fontsize, pad=cbar_label_pad)
        else:
            cbar.set_label(cbar_label, fontsize=cbar_label_fontsize, labelpad=cbar_label_pad)

    cbar.ax.tick_params(labelsize=cbar_tick_fontsize, pad=cbar_tick_pad)
    return fig


def make_ABC_Cij_triptych(
    *,
    outdir: str,
    filename: str,
    results_ABC: Optional[List[Dict[str, Any]]] = None,
    wspace: float = 0.10,
    figsize: Tuple[float, float] = (3.5 * 3, 3.0),
    cmap: str = "viridis",
    panel_letter_color: str = "white",
    cbar_box: Tuple[float, float, float, float] = (0.75, 0.15, 0.02, 0.70),
    cbar_label: str = r"$C_{ij}$",
    cbar_label_on_top: bool = True,
    cbar_label_fontsize: float = 20,
    cbar_label_pad: float = 10,
    cbar_tick_fontsize: float = 14,
    cbar_tick_pad: float = 2,
    show_figs: bool = True,
    close_after: bool = False,
    save_figs: bool = True,
    dpi: int = 500,
    pad_inches: float = 0.05,
    bbox_inches: str = "tight",
) -> str:
    if results_ABC is None:
        results_ABC = compute_ABC_results(also_compute_cij=False)
        print_meyer_wallach(results_ABC)

    mats = [np.asarray(r["C"]) for r in results_ABC]
    vmax = max(float(np.max(M)) for M in mats)

    fig = _triptych_single_row(
        mats,
        wspace=wspace,
        figsize=figsize,
        cmap=cmap,
        panel_letter_color=panel_letter_color,
        cbar_box=cbar_box,
        cbar_label=cbar_label,
        cbar_label_on_top=cbar_label_on_top,
        cbar_label_fontsize=cbar_label_fontsize,
        cbar_label_pad=cbar_label_pad,
        cbar_tick_fontsize=cbar_tick_fontsize,
        cbar_tick_pad=cbar_tick_pad,
        vmin=0.0,
        vmax=vmax,
    )
    return save_and_maybe_show(
        fig,
        outdir=outdir,
        filename=filename,
        show_figs=show_figs,
        close_after=close_after,
        save_figs=save_figs,
        dpi=dpi,
        pad_inches=pad_inches,
        bbox_inches=bbox_inches,
    )


def make_ABC_neg_triptych(
    *,
    outdir: str,
    filename: str,
    results_ABC: Optional[List[Dict[str, Any]]] = None,
    wspace: float = 0.10,
    figsize: Tuple[float, float] = (3.5 * 3, 3.0),
    cmap: str = "viridis",
    panel_letter_color: str = "white",
    cbar_box: Tuple[float, float, float, float] = (0.75, 0.15, 0.02, 0.70),
    cbar_label: str = r"${\cal N}_{ij}$",
    cbar_label_on_top: bool = True,
    cbar_label_fontsize: float = 20,
    cbar_label_pad: float = 10,
    cbar_tick_fontsize: float = 14,
    cbar_tick_pad: float = 2,
    show_figs: bool = True,
    close_after: bool = False,
    save_figs: bool = True,
    dpi: int = 500,
    pad_inches: float = 0.05,
    bbox_inches: str = "tight",
) -> str:
    if results_ABC is None:
        results_ABC = compute_ABC_results(also_compute_cij=False)
        print_meyer_wallach(results_ABC)

    mats = [np.asarray(r["Neg"]) for r in results_ABC]
    vmax = max(float(np.max(M)) for M in mats)

    fig = _triptych_single_row(
        mats,
        wspace=wspace,
        figsize=figsize,
        cmap=cmap,
        panel_letter_color=panel_letter_color,
        cbar_box=cbar_box,
        cbar_label=cbar_label,
        cbar_label_on_top=cbar_label_on_top,
        cbar_label_fontsize=cbar_label_fontsize,
        cbar_label_pad=cbar_label_pad,
        cbar_tick_fontsize=cbar_tick_fontsize,
        cbar_tick_pad=cbar_tick_pad,
        vmin=0.0,
        vmax=vmax,
    )
    return save_and_maybe_show(
        fig,
        outdir=outdir,
        filename=filename,
        show_figs=show_figs,
        close_after=close_after,
        save_figs=save_figs,
        dpi=dpi,
        pad_inches=pad_inches,
        bbox_inches=bbox_inches,
    )


def make_ABC_cij_triptych(
    *,
    outdir: str,
    filename: str,
    results_ABC: Optional[List[Dict[str, Any]]] = None,
    wspace: float = 0.10,
    figsize: Tuple[float, float] = (3.5 * 3, 3.0),
    cmap: str = "viridis",
    panel_letter_color: str = "white",
    cbar_box: Tuple[float, float, float, float] = (0.75, 0.15, 0.02, 0.70),
    cbar_label: str = r"$c_{ij}$",
    cbar_label_on_top: bool = True,
    cbar_label_fontsize: float = 20,
    cbar_label_pad: float = 10,
    cbar_tick_fontsize: float = 14,
    cbar_tick_pad: float = 2,
    show_figs: bool = True,
    close_after: bool = False,
    save_figs: bool = True,
    dpi: int = 500,
    pad_inches: float = 0.05,
    bbox_inches: str = "tight",
) -> str:
    """
    Optional: plot c_ij (best global connected Pauli correlator channel).
    NOTE: c_ij is signed, so we use symmetric vmin/vmax.
    """
    if results_ABC is None:
        results_ABC = compute_ABC_results(also_compute_cij=True)
        print_meyer_wallach(results_ABC)

    mats = [np.asarray(r["c"]) for r in results_ABC]
    vmax = max(float(np.max(np.abs(M))) for M in mats)

    fig = _triptych_single_row(
        mats,
        wspace=wspace,
        figsize=figsize,
        cmap=cmap,
        panel_letter_color=panel_letter_color,
        cbar_box=cbar_box,
        cbar_label=cbar_label,
        cbar_label_on_top=cbar_label_on_top,
        cbar_label_fontsize=cbar_label_fontsize,
        cbar_label_pad=cbar_label_pad,
        cbar_tick_fontsize=cbar_tick_fontsize,
        cbar_tick_pad=cbar_tick_pad,
        vmin=-vmax,
        vmax=vmax,
    )
    return save_and_maybe_show(
        fig,
        outdir=outdir,
        filename=filename,
        show_figs=show_figs,
        close_after=close_after,
        save_figs=save_figs,
        dpi=dpi,
        pad_inches=pad_inches,
        bbox_inches=bbox_inches,
    )



 
if __name__ == "__main__":
 
    results_ABC = compute_ABC_results(also_compute_cij=True)
    print("\n[Meyer–Wallach Q]")
    print_meyer_wallach(results_ABC)

 
    make_ABC_2row_Cij_neg_figure(
        outdir="./final_figures",
        filename="fig_3.png",
        results_ABC=results_ABC,

        wspace=0.16,
        hspace=0.17,

        figsize=(3.5 * 3, 5.0),
        cmap="viridis",
        panel_letter_color="white",

        # Your RBM-style explicit boxes:
        cbar_box_top=(0.75, 0.56, 0.02, 0.36),     # top row bar
        cbar_box_bottom=(0.75, 0.10, 0.02, 0.36),  # bottom row bar

        cbar_label_top=r"$C_{ij}$",
        cbar_label_bottom=r"${\cal N}_{ij}$",

        cbar_label_fontsize_top=20,
        cbar_label_pad_top=10,
        cbar_tick_fontsize_top=14,
        cbar_tick_pad_top=2,

        cbar_label_fontsize_bottom=20,
        cbar_label_pad_bottom=10,
        cbar_tick_fontsize_bottom=14,
        cbar_tick_pad_bottom=2,

        show_figs=True,
        close_after=False,
        save_figs=True,
        dpi=500,
        pad_inches=0.05,
        bbox_inches="tight",
    )

    # ---- (2) Optional separate triptychs ----
    # make_ABC_Cij_triptych(outdir="./final_figures_ABC", filename="triptych_Cij.png", results_ABC=results_ABC)
    # make_ABC_neg_triptych(outdir="./final_figures_ABC", filename="triptych_Neg.png", results_ABC=results_ABC)
    # make_ABC_cij_triptych(outdir="./final_figures_ABC", filename="triptych_cij_best_channel.png", results_ABC=results_ABC)
