#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Marcin Plodzien
"""
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

import jax
import jax.numpy as jnp

from .utils import sanitize_filename, config_suffix, tree_to_jax
from .quantum_core import decode_axes_to_string, is_graph_state_topology
from .engine import resolve_snns_partitions, snns_forward, nqs_forward_pure, NQS_Generative_Model


FIGURES_DIR = "./figures"
MEAS_DIR = "./measurements"
DATA_DIR = "./results"


def ensure_output_dirs() -> None:
    for d in [FIGURES_DIR, MEAS_DIR, DATA_DIR]:
        os.makedirs(d, exist_ok=True)


# =============================================================================
# SAVING
# =============================================================================

def save_measurement_data(
    N: int,
    measurements: List[Dict[str, Any]],
    data_probs: jnp.ndarray,
    basis_axes: jnp.ndarray,
    case_cfg: Dict[str, Any],
    cfg: Dict[str, Any],
) -> None:
    suffix = config_suffix(cfg, N)
    safe_name = sanitize_filename(case_cfg["name"])

    if measurements:
        path = os.path.join(MEAS_DIR, f"meas_{safe_name}_{suffix}.txt")
        with open(path, "w") as f:
            f.write("bitstring,basis\n")
            for rec in measurements:
                bits = format(rec["outcome_int"], f"0{N}b")
                spec = rec["basis_spec"]
                f.write(f"{bits},{spec}\n")
        print(f"    [IO] Bitstrings saved to: {path}")
        return

    path = os.path.join(MEAS_DIR, f"probs_{safe_name}_{suffix}.csv")
    basis_strings = [decode_axes_to_string(row) for row in basis_axes]
    cols = ["basis"] + [format(i, f"0{N}b") for i in range(2**N)]
    rows = []
    for i, b_str in enumerate(basis_strings):
        row = [b_str] + list(data_probs[i])
        rows.append(row)
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(path, index=False)
    print(f"    [IO] Exact probabilities saved to: {path}")


def build_result_row(
    scenario_cfg: Dict[str, Any],
    case_cfg: Dict[str, Any],
    ansatz_name: str,
    ansatz_cfg: Dict[str, Any],
    hist: Dict[str, Any],
    rho_target: jnp.ndarray,
    rho_est: jnp.ndarray,
    params,
    all_s: jnp.ndarray,
    N: int,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {}
    row["scenario_name"] = scenario_cfg.get("name", "")
    row["target_name"] = case_cfg["name"]
    row["ansatz_name"] = ansatz_name
    row["N_actual"] = N

    row["noise_model"] = scenario_cfg["noise_model"]
    row["p_noise"] = scenario_cfg["p_noise"]
    row["shots"] = scenario_cfg["shots"]
    row["random_bases_per_shot"] = scenario_cfg["random_bases_per_shot"]
    row["measurement_bases"] = scenario_cfg["measurement_bases"]

    row["state_type"] = ansatz_cfg.get("state_type", scenario_cfg["state_type"])
    row["ansatz_type"] = ansatz_cfg.get("ansatz_type", "global")
    row["mixed_method"] = ansatz_cfg.get("mixed_method", scenario_cfg.get("mixed_method", ""))

    row["partition_mode"] = ansatz_cfg.get("partition_mode", None)
    row["partitions"] = ansatz_cfg.get("partitions", None)
    row["groups"] = ansatz_cfg.get("groups", None)

    row["H_amp"] = ansatz_cfg.get("H_amp", scenario_cfg["H_amp"])
    row["H_phase"] = ansatz_cfg.get("H_phase", scenario_cfg["H_phase"])
    row["H_amp_block"] = ansatz_cfg.get("H_amp_block", scenario_cfg.get("H_amp_block", None))
    row["H_phase_block"] = ansatz_cfg.get("H_phase_block", scenario_cfg.get("H_phase_block", None))
    row["rank"] = ansatz_cfg.get("rank", scenario_cfg.get("rank", None))
    row["block_rank"] = ansatz_cfg.get(
        "block_rank",
        scenario_cfg.get("snns_block_rank_default", scenario_cfg.get("rank", None)),
    )

    row["hist_loss"] = hist["loss"]
    row["hist_fid"] = hist["fid"]
    row["hist_purity"] = hist.get("purity", [])
    row["hist_steps"] = hist["steps"]
    row["hist_params"] = hist["params"]

    row["final_fid"] = hist["fid"][-1] if hist["fid"] else None
    row["final_purity"] = hist["purity"][-1] if hist.get("purity") else None

    rho_target_np = np.array(rho_target)
    rho_learned_np = np.array(rho_est)
    row["rho_target"] = rho_target_np
    row["rho_learned"] = rho_learned_np

    row["purity_target"] = float(np.real(np.trace(rho_target_np @ rho_target_np)))

    # Save ensemble details if applicable
    if row["state_type"] == "mixed" and row["mixed_method"] == "ensemble":
        ans_type = str(row["ansatz_type"]).lower()
        w = jax.nn.softmax(tree_to_jax(params["weights"]))
        row["ens_weights"] = np.array(w)

        kets = []
        if ans_type == "snns":
            part_cfg = {
                "partition_mode": ansatz_cfg.get("partition_mode", "full_sep"),
                "partitions": ansatz_cfg.get("partitions", None),
                "groups": ansatz_cfg.get("groups", None),
            }
            partitions = resolve_snns_partitions(N, part_cfg)
            for comp_blocks in params["components"]:
                psi = snns_forward(tree_to_jax(comp_blocks), partitions, all_s)
                psi = psi / jnp.linalg.norm(psi)
                kets.append(np.array(psi))
        else:
            for comp in params["components"]:
                psi = nqs_forward_pure(tree_to_jax(comp), all_s)
                psi = psi / jnp.linalg.norm(psi)
                kets.append(np.array(psi))

        row["ens_kets"] = kets

    return row


def save_results_dataframe_multi(scenario_cfg: Dict[str, Any], case_cfg: Dict[str, Any], rows: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    fname = f"data_{sanitize_filename(scenario_cfg.get('name',''))}_{sanitize_filename(case_cfg['name'])}.pkl"
    path = os.path.join(DATA_DIR, fname)
    df.to_pickle(path)
    print(f"    [IO] DataFrame (all ansatzes) saved to: {path}")
    return df


def demo_time_machine_from_df(df: pd.DataFrame, ansatz_name: str) -> None:
    try:
        row = df[df["ansatz_name"] == ansatz_name].iloc[0]
    except IndexError:
        print(f"[TIME MACHINE] Ansats '{ansatz_name}' not found in DataFrame.")
        return

    params_snap = tree_to_jax(row["hist_params"][-1])
    cfg = row.to_dict()
    model = NQS_Generative_Model(cfg, params_snap)
    shots = model.sample(5, "X")
    print(f"[TIME MACHINE] 5 shots (X basis) from ansatz '{ansatz_name}': {shots}")


# =============================================================================
# PLOTTING
# =============================================================================

def get_sector_radial_layout(G: nx.Graph, root: int = 0):
    pos = {root: np.array([0.0, 0.0])}
    if len(G) <= 1:
        return pos
    try:
        T = nx.bfs_tree(G, root)
    except Exception:
        return nx.spring_layout(G)

    leaf_counts = {}
    for node in reversed(list(nx.topological_sort(T))):
        ch = list(T.successors(node))
        leaf_counts[node] = 1 if not ch else sum(leaf_counts[c] for c in ch)

    def _rec(node, ang_start, ang_end, depth):
        ch = list(T.successors(node))
        if not ch:
            return
        total = leaf_counts[node]
        span = ang_end - ang_start
        cur = ang_start
        for child in ch:
            w = leaf_counts[child] / total
            c_span = span * w
            mid = cur + c_span / 2.0
            r = depth + 1.0
            pos[child] = np.array([r * np.cos(mid), r * np.sin(mid)])
            _rec(child, cur, cur + c_span, depth + 1)
            cur += c_span

    _rec(root, 0.0, 2 * np.pi, 0)
    return pos


def get_node_colors(G: nx.Graph, mode: str):
    if mode == "partition":
        try:
            return [G.nodes[n]["subset"] for n in G.nodes]
        except Exception:
            return [nx.coloring.greedy_color(G)[i] for i in range(len(G))]
    if mode == "degree":
        deg = dict(G.degree())
        return [deg[i] for i in range(len(G))]
    return "skyblue"


def format_title_string(cfg: Dict[str, Any], case_cfg: Dict[str, Any], N: int, purity_target: float, target_type: str) -> str:
    topo = case_cfg.get("topology", case_cfg.get("kind", ""))
    topo_str = f"Target: {case_cfg['name']} (N={N}, {topo}, {target_type}, Tr(ρ²)={purity_target:.4f})"

    state_type = cfg.get("state_type", "pure")
    ansatz_type = str(cfg.get("ansatz_type", "global")).lower()
    mixed_method = cfg.get("mixed_method", "")
    rank = cfg.get("rank", None)
    block_rank = cfg.get("block_rank", None)

    if ansatz_type == "snns":
        if state_type == "pure":
            model_str = "Model: SNNS (pure)"
        else:
            if mixed_method == "ensemble":
                model_str = f"Model: SNNS (mixed / ensemble, rank={rank})"
            elif mixed_method == "purification":
                model_str = f"Model: SNNS (mixed / block-purification, D_block={block_rank})"
            else:
                model_str = f"Model: SNNS (mixed / {mixed_method})"
    else:
        if state_type == "pure":
            model_str = "Model: Global pure NQS"
        else:
            if mixed_method == "ensemble":
                model_str = f"Model: Global mixed (ensemble, rank={rank})"
            elif mixed_method == "purification":
                model_str = f"Model: Global mixed (purification, D={rank})"
            else:
                model_str = f"Model: Global mixed ({mixed_method})"

    shots_str = "inf" if cfg.get("shots", 0) <= 0 else str(cfg["shots"])
    noise_str = f"Noise: {cfg['noise_model']} (p_noise={cfg['p_noise']})"
    misc_str = f"Shots per basis: {shots_str}"

    return f"{topo_str}\n{model_str} | {noise_str} | {misc_str}"


def plot_multi_training_curves(results: Dict[str, Any], scenario_cfg: Dict[str, Any], case_cfg: Dict[str, Any], N: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax_loss, ax_fid = axes

    for name, res in results.items():
        hist = res["hist"]
        steps = hist["steps"]
        loss = hist["loss"]
        fid = hist["fid"]
        if not steps:
            continue
        label = f"{name} (F={fid[-1]:.3f})"
        ax_loss.plot(steps, loss, label=label)
        ax_fid.plot(steps, fid, label=label)

    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("NLL")
    ax_loss.set_title("NLL vs step (all ansatzes)")
    ax_loss.grid(alpha=0.3)

    ax_fid.set_xlabel("Step")
    ax_fid.set_ylabel("Fidelity")
    ax_fid.set_title("Fidelity vs step (all ansatzes)")
    ax_fid.set_ylim(0.0, 1.05)
    ax_fid.grid(alpha=0.3)
    ax_fid.legend(fontsize=8)

    title = f"Training comparison – Scenario: {scenario_cfg.get('name','')}\nTarget: {case_cfg['name']} (N={N})"
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])

    fname = f"MultiTrain_{sanitize_filename(scenario_cfg.get('name',''))}_{sanitize_filename(case_cfg['name'])}.png"
    path = os.path.join(FIGURES_DIR, fname)
    plt.savefig(path, dpi=120)
    plt.show()
    print(f"    [FIG] Multi-ansatz curves saved to: {path}")


def plot_final(
    rho_target: jnp.ndarray,
    rho_est: jnp.ndarray,
    G: nx.Graph,
    hist: Dict[str, Any],
    cfg: Dict[str, Any],
    case_cfg: Dict[str, Any],
    best_name: str,
    N: int,
) -> None:
    fig = plt.figure(figsize=(20, 10))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.2])

    ax_topo = fig.add_subplot(gs[0, 0])
    if is_graph_state_topology(case_cfg) and G is not None and len(G) > 0:
        layout = case_cfg.get("layout", "spring")
        if layout == "radial_sector":
            pos = get_sector_radial_layout(G, root=0)
        elif layout == "circular":
            pos = nx.circular_layout(G)
        elif layout == "kamada_kawai":
            pos = nx.kamada_kawai_layout(G)
        elif layout == "multipartite":
            pos = nx.multipartite_layout(G, subset_key="subset")
        else:
            pos = nx.spring_layout(G, seed=42)
        cols = get_node_colors(G, case_cfg.get("color_mode", "uniform"))
        nx.draw(G, pos, ax=ax_topo, with_labels=True, node_color=cols, cmap=plt.cm.Set3, node_size=600)
        if layout != "multipartite":
            ax_topo.set_aspect("equal")
        ax_topo.set_title(f"Topology ({layout})", fontsize=12)
    else:
        ax_topo.axis("off")
        ax_topo.text(0.5, 0.5, "No graph topology\n(non-graph target)", ha="center", va="center", fontsize=11)

    ax_loss = fig.add_subplot(gs[0, 1])
    ax_loss.plot(hist["steps"], hist["loss"], lw=2, label="NLL")
    ax_loss.set_title("NLL vs step (best ansatz)")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("NLL")
    ax_loss.grid(alpha=0.3)

    ax_fid = fig.add_subplot(gs[0, 2])
    ax_fid.plot(hist["steps"], hist["fid"], lw=2, label="Fidelity")
    ax_fid.set_title(f"Fidelity (final={hist['fid'][-1]:.4f})")
    ax_fid.set_xlabel("Step")
    ax_fid.set_ylabel("Fidelity")
    ax_fid.set_ylim(0.0, 1.05)
    ax_fid.grid(alpha=0.3)

    ax_pur = fig.add_subplot(gs[0, 3])
    if "purity" in hist and hist["purity"]:
        ax_pur.plot(hist["steps"], hist["purity"], lw=2, label="model")
        rho_t_np = np.array(rho_target)
        pur_tgt = float(np.real(np.trace(rho_t_np @ rho_t_np)))
        ax_pur.axhline(y=pur_tgt, linestyle="--", linewidth=1.0, color="gray", label="target")
        ax_pur.set_ylim(0.0, 1.05)
        ax_pur.legend(fontsize=8)
    ax_pur.set_title("Purity Tr(ρ²)")
    ax_pur.set_xlabel("Step")
    ax_pur.set_ylabel("Purity")
    ax_pur.grid(alpha=0.3)

    def hm(ax, d, label):
        sns.heatmap(np.array(d), ax=ax, cmap="RdBu_r", cbar=False, center=0, square=True)
        ax.set_title(label, fontsize=11)
        ax.axis("off")

    ax_tr = fig.add_subplot(gs[1, 0])
    hm(ax_tr, jnp.real(rho_target), "Target Re[ρ]")
    ax_lr = fig.add_subplot(gs[1, 1])
    hm(ax_lr, jnp.real(rho_est), "Learned Re[ρ]")
    ax_ti = fig.add_subplot(gs[1, 2])
    hm(ax_ti, jnp.imag(rho_target), "Target Im[ρ]")
    ax_li = fig.add_subplot(gs[1, 3])
    hm(ax_li, jnp.imag(rho_est), "Learned Im[ρ]")

    rho_t_np = np.array(rho_target)
    pur_tgt = float(np.real(np.trace(rho_t_np @ rho_t_np)))
    target_type = "pure" if abs(pur_tgt - 1.0) < 1e-6 else "mixed"
    full_title = format_title_string(cfg, case_cfg, N, pur_tgt, target_type)
    suffix = config_suffix(cfg, N)
    clean = sanitize_filename(case_cfg["name"])

    plt.suptitle(full_title + f"\nBest ansatz: {best_name}", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    path = os.path.join(FIGURES_DIR, f"Res_{clean}_{suffix}_best.png")
    plt.savefig(path, dpi=120)
    plt.show()
    print(f"    [FIG] Best-ansatz density+purity plot saved to: {path}")

