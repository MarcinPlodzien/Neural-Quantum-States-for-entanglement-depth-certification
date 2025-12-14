#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Marcin Plodzien
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import jax
import jax.numpy as jnp
from jax import random, value_and_grad, jit, vmap
import optax

jax.config.update("jax_enable_x64", True)

from .utils import tree_to_numpy, tree_to_jax, get_all_configs
from .quantum_core import batch_apply_rotations, apply_single_basis_rotation


# =============================================================================
# SNNS PARTITIONS + AUTO ANSATZ GENERATION
# =============================================================================

def fully_separable_partitions(N: int) -> List[List[int]]:
    return [[i] for i in range(N)]


def build_partitions_from_groups(N: int, groups: List[List[int]]) -> List[List[int]]:
    used = set()
    parts: List[List[int]] = []
    for g in groups:
        g_sorted = sorted(set(g))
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
    flat = sorted(i for block in partitions for i in block)
    if flat != list(range(N)):
        raise ValueError(f"Explicit partitions must cover 0..{N-1} exactly once, got {flat}")


def resolve_snns_partitions(N: int, cfg: Dict[str, Any]) -> List[List[int]]:
    mode = cfg.get("partition_mode", "full_sep")
    if mode == "full_sep":
        return fully_separable_partitions(N)
    if mode == "groups":
        groups = cfg.get("groups", [])
        if not groups:
            raise ValueError("partition_mode='groups' requires 'groups'.")
        return build_partitions_from_groups(N, groups)
    if mode == "explicit":
        parts = cfg.get("partitions", [])
        if not parts:
            raise ValueError("partition_mode='explicit' requires 'partitions'.")
        validate_explicit_partitions(N, parts)
        return [[int(i) for i in block] for block in parts]
    raise ValueError(f"Unknown partition_mode: {mode}")


def make_bipartition_sizes(N: int) -> List[Tuple[int, int]]:
    a = N // 2
    b = N - a
    sizes = []
    for d in range(0, a):
        s1 = a - d
        s2 = b + d
        if s1 >= 1 and s2 >= 1:
            sizes.append((s1, s2))
    return sizes


def make_bipartitions(N: int) -> List[List[List[int]]]:
    parts = []
    for s1, _s2 in make_bipartition_sizes(N):
        block1 = list(range(0, s1))
        block2 = list(range(s1, N))
        parts.append([block1, block2])
    return parts


def make_tripartition_sizes(N: int, max_imbalance: int = 1) -> List[Tuple[int, int, int]]:
    base = N // 3
    candidates = set()
    for d1 in range(-max_imbalance, max_imbalance + 1):
        for d2 in range(-max_imbalance, max_imbalance + 1):
            s1 = base + d1
            s2 = base + d2
            s3 = N - s1 - s2
            if s1 >= 1 and s2 >= 1 and s3 >= 1:
                triple = tuple(sorted((s1, s2, s3)))
                candidates.add(triple)
    sizes = sorted(candidates, key=lambda t: (max(t) - min(t), t))
    return sizes


def make_tripartitions(N: int, max_imbalance: int = 1) -> List[List[List[int]]]:
    parts = []
    for s1, s2, s3 in make_tripartition_sizes(N, max_imbalance):
        b1 = list(range(0, s1))
        b2 = list(range(s1, s1 + s2))
        b3 = list(range(s1 + s2, N))
        parts.append([b1, b2, b3])
    return parts


def build_default_ansatzes(N: int, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    ansatzes: List[Dict[str, Any]] = []
    ansatzes.append({"name": "Global", "ansatz_type": "global"})

    snns_state_type_default = cfg.get("snns_state_type_default", "pure")
    snns_mixed_method_default = cfg.get("snns_mixed_method_default", cfg.get("mixed_method", "ensemble"))
    snns_rank_default = int(cfg.get("snns_rank_default", cfg.get("rank", 3)))
    snns_block_rank_default = int(cfg.get("snns_block_rank_default", cfg.get("rank", 3)))

    def make_snns_def(name: str, partitions: List[List[int]]) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": name,
            "ansatz_type": "snns",
            "partition_mode": "explicit",
            "partitions": partitions,
            "state_type": snns_state_type_default,
        }
        if snns_state_type_default == "mixed":
            d["mixed_method"] = snns_mixed_method_default
            if snns_mixed_method_default == "ensemble":
                d["rank"] = snns_rank_default
            elif snns_mixed_method_default == "purification":
                d["block_rank"] = snns_block_rank_default
        return d

    if N > 1:
        for part in make_bipartitions(N):
            s1, s2 = len(part[0]), len(part[1])
            ansatzes.append(make_snns_def(f"SNNS_Bi_{s1}|{s2}", part))
        if N >= 3:
            for part in make_tripartitions(N, max_imbalance=1):
                s1, s2, s3 = len(part[0]), len(part[1]), len(part[2])
                ansatzes.append(make_snns_def(f"SNNS_Tri_{s1}|{s2}|{s3}", part))

    return ansatzes


# =============================================================================
# MODELS: NQS, PURIFICATION, SNNS
# =============================================================================

def init_pure_params(key, N, H_amp, H_phase):
    k = random.split(key, 6)
    s = 0.01
    return {
        "a": s * random.normal(k[0], (N,)),
        "b": s * random.normal(k[1], (H_amp,)),
        "W": s * random.normal(k[2], (N, H_amp)),
        "c": s * random.normal(k[3], (N,)),
        "d": s * random.normal(k[4], (H_phase,)),
        "U": s * random.normal(k[5], (N, H_phase)),
    }


def init_purification_params(key, N, D, H_amp, H_phase):
    k = random.split(key, 6)
    s = 0.01
    return {
        "a": s * random.normal(k[0], (D, N)),
        "b": s * random.normal(k[1], (D, H_amp)),
        "W": s * random.normal(k[2], (D, N, H_amp)),
        "c": s * random.normal(k[3], (D, N)),
        "d": s * random.normal(k[4], (D, H_phase)),
        "U": s * random.normal(k[5], (D, N, H_phase)),
    }


def nqs_forward_pure(params, s):
    la = jnp.dot(s, params["a"]) + jnp.sum(
        jnp.log(2.0 * jnp.cosh(jnp.dot(s, params["W"]) + params["b"])),
        axis=-1,
    )
    ph = jnp.dot(s, params["c"]) + jnp.sum(
        (2.0 / jnp.pi) * jnp.arctan(jnp.tanh(jnp.dot(s, params["U"]) + params["d"])) + 0.5,
        axis=-1,
    )
    return jnp.exp(la + 1j * 2 * jnp.pi * ph)


def purification_forward(params, s):
    bias = jnp.einsum("bi,di->bd", s, params["a"])
    W = jnp.einsum("bi,dih->bdh", s, params["W"])
    amp = jnp.exp(
        bias + jnp.sum(jnp.log(2.0 * jnp.cosh(params["b"][None, :, :] + W)), axis=-1)
    )
    ph_lin = jnp.einsum("bi,di->bd", s, params["c"])
    ph_hidden = jnp.einsum("bi,dih->bdh", s, params["U"]) + params["d"][None, :, :]
    ph = ph_lin + jnp.sum((2.0 / jnp.pi) * jnp.arctan(jnp.tanh(ph_hidden)) + 0.5, axis=-1)
    return amp * jnp.exp(1j * 2 * jnp.pi * ph)


def init_snns_pure_params(key, N, cfg: Dict[str, Any]):
    partitions = resolve_snns_partitions(N, cfg)
    num_blocks = len(partitions)
    keys = random.split(key, num_blocks)

    H_amp_block = int(cfg.get("H_amp_block") or cfg["H_amp"])
    H_phase_block = int(cfg.get("H_phase_block") or cfg["H_phase"])

    params_blocks: List[Dict[str, jnp.ndarray]] = []
    for k_sub, block in zip(keys, partitions):
        N_block = len(block)
        params_blocks.append(init_pure_params(k_sub, N_block, H_amp_block, H_phase_block))
    return params_blocks, partitions


def init_snns_block_purification_params(key, N, cfg: Dict[str, Any]):
    partitions = resolve_snns_partitions(N, cfg)
    num_blocks = len(partitions)
    keys = random.split(key, num_blocks)

    H_amp_block = int(cfg.get("H_amp_block") or cfg["H_amp"])
    H_phase_block = int(cfg.get("H_phase_block") or cfg["H_phase"])
    D_block = int(cfg.get("block_rank", cfg.get("snns_block_rank_default", cfg.get("rank", 3))))

    params_blocks: List[Dict[str, jnp.ndarray]] = []
    for k_sub, block in zip(keys, partitions):
        N_block = len(block)
        params_blocks.append(init_purification_params(k_sub, N_block, D_block, H_amp_block, H_phase_block))
    return params_blocks, partitions


def snns_forward(params_blocks, partitions, s):
    psi_total = jnp.ones(s.shape[0], dtype=jnp.complex128)
    for block_params, block in zip(params_blocks, partitions):
        s_block = s[:, block]
        psi_block = nqs_forward_pure(block_params, s_block)
        psi_total *= psi_block
    return psi_total


# =============================================================================
# LOSSES
# =============================================================================

def make_loss_snns(partitions):
    @jit
    def loss_snns(params_blocks, data_probs, all_s, basis_axes):
        psi = snns_forward(params_blocks, partitions, all_s)
        psi = psi / jnp.linalg.norm(psi)
        rot = batch_apply_rotations(psi, basis_axes)
        probs_model = jnp.abs(rot) ** 2
        return -jnp.mean(jnp.sum(data_probs * jnp.log(probs_model + 1e-12), axis=1))
    return loss_snns


def make_loss_snns_ensemble(partitions, rank: int):
    @jit
    def loss_snns_ens(params, data_probs, all_s, basis_axes):
        w = jax.nn.softmax(params["weights"])
        B = data_probs.shape[0]
        D = all_s.shape[0]
        probs_sum = jnp.zeros((B, D), dtype=jnp.float64)
        for k_i in range(rank):
            blocks_k = params["components"][k_i]
            psi = snns_forward(blocks_k, partitions, all_s)
            psi = psi / jnp.linalg.norm(psi)
            rot = batch_apply_rotations(psi, basis_axes)
            probs_sum += w[k_i] * jnp.abs(rot) ** 2
        return -jnp.mean(jnp.sum(data_probs * jnp.log(probs_sum + 1e-12), axis=1))
    return loss_snns_ens


def make_loss_snns_block_purification(partitions, blocks_info: List[Dict[str, jnp.ndarray]]):
    num_blocks = len(partitions)

    @jit
    def loss_snns_pur_block(params_blocks, data_probs, all_s_unused, basis_axes):
        B = data_probs.shape[0]
        dim_full = data_probs.shape[1]
        log_probs_model = jnp.zeros((B, dim_full), dtype=jnp.float64)

        for b_idx in range(num_blocks):
            params_block = params_blocks[b_idx]
            info = blocks_info[b_idx]
            all_s_block = info["all_s"]
            idx_map = info["index_map"]
            qubits = info["qubits"]

            axes_b = basis_axes[:, qubits]  # (B, N_b)
            A_b = purification_forward(params_block, all_s_block)  # (dim_b, D_b)
            A_b = A_b / jnp.sqrt(jnp.sum(jnp.abs(A_b) ** 2))

            rot = vmap(lambda v: batch_apply_rotations(v, axes_b))(A_b.T)  # (D_b,B,dim_b)
            probs_b = jnp.sum(jnp.abs(rot) ** 2, axis=0)  # (B,dim_b)
            probs_b = probs_b / jnp.sum(probs_b, axis=1, keepdims=True)

            pb_full = probs_b[:, idx_map]  # (B, dim_full)
            log_probs_model = log_probs_model + jnp.log(pb_full + 1e-12)

        # NLL
        return -jnp.mean(jnp.sum(data_probs * log_probs_model, axis=1))

    return loss_snns_pur_block


@jit
def loss_pure(params, data_probs, all_s, basis_axes):
    psi = nqs_forward_pure(params, all_s)
    psi = psi / jnp.linalg.norm(psi)
    rot = batch_apply_rotations(psi, basis_axes)
    probs_model = jnp.abs(rot) ** 2
    return -jnp.mean(jnp.sum(data_probs * jnp.log(probs_model + 1e-12), axis=1))


@jit
def loss_ensemble(params, data_probs, all_s, basis_axes):
    w = jax.nn.softmax(params["weights"])
    B = data_probs.shape[0]
    D = all_s.shape[0]
    probs_sum = jnp.zeros((B, D), dtype=jnp.float64)
    for k_i in range(w.shape[0]):
        comp_p = params["components"][k_i]
        psi = nqs_forward_pure(comp_p, all_s)
        psi = psi / jnp.linalg.norm(psi)
        rot = batch_apply_rotations(psi, basis_axes)
        probs_sum += w[k_i] * jnp.abs(rot) ** 2
    return -jnp.mean(jnp.sum(data_probs * jnp.log(probs_sum + 1e-12), axis=1))


@jit
def loss_purification(params, data_probs, all_s, basis_axes):
    A = purification_forward(params, all_s)
    A = A / jnp.sqrt(jnp.sum(jnp.abs(A) ** 2))
    rot = vmap(lambda v: batch_apply_rotations(v, basis_axes))(A.T)
    probs_model = jnp.sum(jnp.abs(rot) ** 2, axis=0)
    probs_model = probs_model / jnp.sum(probs_model, axis=1, keepdims=True)
    return -jnp.mean(jnp.sum(data_probs * jnp.log(probs_model + 1e-12), axis=1))


# =============================================================================
# BLOCK INFO FOR SNNS PURIFICATION
# =============================================================================

def build_blocks_info_for_purification(N: int, partitions: List[List[int]]) -> List[Dict[str, jnp.ndarray]]:
    dim_full = 2**N
    ints_full = jnp.arange(dim_full, dtype=jnp.int32)
    bits_full = (ints_full[:, None] >> jnp.arange(N)) & 1  # (dim_full,N)

    blocks_info: List[Dict[str, jnp.ndarray]] = []
    for block in partitions:
        qubits = jnp.array(block, dtype=jnp.int32)
        N_b = len(block)
        all_s_block = get_all_configs(N_b)  # (2^{N_b}, N_b)

        weights = (1 << jnp.arange(N_b)).astype(jnp.int32)
        bits_b = bits_full[:, qubits]  # (dim_full,N_b)
        idx_map = jnp.sum(bits_b * weights[None, :], axis=1)  # (dim_full,)

        blocks_info.append({"qubits": qubits, "all_s": all_s_block, "index_map": idx_map})
    return blocks_info


# =============================================================================
# RHO REBUILD
# =============================================================================

def build_rho_estimate_from_params(
    params,
    ansatz_type: str,
    state_type: str,
    mixed_method: str,
    N: int,
    all_s: jnp.ndarray,
    partitions: Optional[List[List[int]]] = None,
    blocks_info: Optional[List[Dict[str, jnp.ndarray]]] = None,
) -> jnp.ndarray:
    ansatz_type = ansatz_type.lower()

    if ansatz_type == "snns":
        partitions = partitions or []
        if state_type == "pure":
            psi = snns_forward(params, partitions, all_s)
            psi = psi / jnp.linalg.norm(psi)
            rho_est = jnp.outer(psi, psi.conj())

        elif state_type == "mixed" and mixed_method == "ensemble":
            w = jax.nn.softmax(params["weights"])
            d = all_s.shape[0]
            rho_est = jnp.zeros((d, d), dtype=jnp.complex128)
            for k_i in range(int(w.shape[0])):
                blocks_k = params["components"][k_i]
                psi = snns_forward(blocks_k, partitions, all_s)
                psi = psi / jnp.linalg.norm(psi)
                rho_est += w[k_i] * jnp.outer(psi, psi.conj())

        elif state_type == "mixed" and mixed_method == "purification":
            if blocks_info is None:
                raise ValueError("blocks_info is required for SNNS block-purification.")
            dim_full = 2**N
            rho_est = jnp.ones((dim_full, dim_full), dtype=jnp.complex128)
            for params_block, info in zip(params, blocks_info):
                all_s_block = info["all_s"]
                idx_map = info["index_map"]

                A_b = purification_forward(params_block, all_s_block)
                A_b = A_b / jnp.sqrt(jnp.sum(jnp.abs(A_b) ** 2))
                rho_b = A_b @ A_b.conj().T  # (dim_b, dim_b)

                rho_b_full = rho_b[idx_map[:, None], idx_map[None, :]]
                rho_est = rho_est * rho_b_full
        else:
            raise ValueError(f"Unsupported SNNS combination: state_type={state_type}, mixed_method={mixed_method}")

    else:
        if state_type == "pure":
            psi = nqs_forward_pure(params, all_s)
            psi = psi / jnp.linalg.norm(psi)
            rho_est = jnp.outer(psi, psi.conj())

        elif state_type == "mixed" and mixed_method == "ensemble":
            w = jax.nn.softmax(params["weights"])
            d = all_s.shape[0]
            rho_est = jnp.zeros((d, d), dtype=jnp.complex128)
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
            raise ValueError(f"Unsupported global combination: state_type={state_type}, mixed_method={mixed_method}")

    return rho_est


# =============================================================================
# TRAINING
# =============================================================================

def train_ansatz(
    key,
    N,
    cfg: Dict[str, Any],
    data_probs: jnp.ndarray,
    basis_axes: jnp.ndarray,
    all_s: jnp.ndarray,
    rho_target: jnp.ndarray,
):
    ansatz_type = cfg.get("ansatz_type", "global").lower()
    state_type = cfg.get("state_type", "pure")
    mixed_method = cfg.get("mixed_method", "purification")
    H_amp = cfg["H_amp"]
    H_phase = cfg["H_phase"]
    rank = int(cfg.get("rank", 3))

    blocks_info = None
    partitions = None

    if ansatz_type == "snns":
        partitions = resolve_snns_partitions(N, cfg)

        if state_type == "pure":
            params, partitions = init_snns_pure_params(key, N, cfg)
            loss_fn = make_loss_snns(partitions)

        elif state_type == "mixed":
            if mixed_method == "ensemble":
                key_w, key_comps = random.split(key)
                weights = 0.01 * random.normal(key_w, (rank,))
                comp_keys = random.split(key_comps, rank)
                components = []
                for k_i in range(rank):
                    pb, _ = init_snns_pure_params(comp_keys[k_i], N, cfg)
                    components.append(pb)
                params = {"weights": weights, "components": components}
                loss_fn = make_loss_snns_ensemble(partitions, rank)

            elif mixed_method == "purification":
                params, partitions = init_snns_block_purification_params(key, N, cfg)
                blocks_info = build_blocks_info_for_purification(N, partitions)
                loss_fn = make_loss_snns_block_purification(partitions, blocks_info)
            else:
                raise ValueError("SNNS: mixed_method must be 'ensemble' or 'purification'.")
        else:
            raise ValueError(f"Unknown state_type='{state_type}' for SNNS.")

    else:
        if state_type == "pure":
            params = init_pure_params(key, N, H_amp, H_phase)
            loss_fn = loss_pure
        elif state_type == "mixed":
            if mixed_method == "ensemble":
                k1, k2 = random.split(key)
                w = 0.01 * random.normal(k1, (rank,))
                sub_keys = random.split(k2, rank)
                comps = [init_pure_params(sk, N, H_amp, H_phase) for sk in sub_keys]
                params = {"weights": w, "components": comps}
                loss_fn = loss_ensemble
            elif mixed_method == "purification":
                params = init_purification_params(key, N, rank, H_amp, H_phase)
                loss_fn = loss_purification
            else:
                raise ValueError(f"Unknown mixed_method='{mixed_method}'.")
        else:
            raise ValueError(f"Unknown state_type='{state_type}'.")

    scheduler = optax.cosine_decay_schedule(init_value=cfg["lr"], decay_steps=cfg["epochs"], alpha=0.01)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate=scheduler))
    opt_state = opt.init(params)

    @jit
    def step_fn(p, s, t_data, t_axes):
        loss_val, grads = value_and_grad(loss_fn)(p, t_data, all_s, t_axes)
        updates, new_s = opt.update(grads, s, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_s, loss_val

    purity_target = float(jnp.real(jnp.trace(rho_target @ rho_target)))

    hist = {"loss": [], "fid": [], "purity": [], "steps": [], "params": [], "purity_target": purity_target}

    print(f"{'Step':<6} | {'Loss':<10} | {'Fidelity':<10} | {'Purity':<10}")
    print("-" * 50)

    for step in range(1, cfg["epochs"] + 1):
        params, opt_state, loss_val = step_fn(params, opt_state, data_probs, basis_axes)

        if step % cfg["log_every"] == 0:
            hist["loss"].append(float(loss_val))
            hist["steps"].append(step)
            hist["params"].append(tree_to_numpy(params))

            rho_est = build_rho_estimate_from_params(
                params, ansatz_type, state_type, mixed_method, N, all_s,
                partitions if ansatz_type == "snns" else None,
                blocks_info=blocks_info,
            )
            fid = float(jnp.real(jnp.trace(rho_est @ rho_target)))
            pur = float(jnp.real(jnp.trace(rho_est @ rho_est)))

            hist["fid"].append(fid)
            hist["purity"].append(pur)

            print(f"{step:<6d} | {float(loss_val):<10.4f} | {fid:<10.4f} | {pur:<10.4f}")

    rho_est = build_rho_estimate_from_params(
        params, ansatz_type, state_type, mixed_method, N, all_s,
        partitions if ansatz_type == "snns" else None,
        blocks_info=blocks_info,
    )

    return params, hist, rho_est


# =============================================================================
# SAMPLER (TIME MACHINE)
# =============================================================================

class NQS_Generative_Model:
    """
    Wrapper around trained parameters, used for sampling bitstrings.
    Supports global and SNNS, including SNNS block-purification.
    """
    def __init__(self, cfg: Dict[str, Any], params):
        self.cfg = cfg
        self.params = params
        self.N = int(cfg.get("N_actual", cfg.get("N", 1)))
        self.all_s = get_all_configs(self.N)
        self.model_type = cfg.get("state_type", "pure")
        self.mixed_method = cfg.get("mixed_method", "")
        self.ansatz_type = str(cfg.get("ansatz_type", "global")).lower()

    def sample(self, num_shots: int, basis: str = "Z") -> List[str]:
        basis = basis.upper()
        if basis not in ("Z", "X"):
            raise ValueError("sample supports basis 'Z' or 'X' only.")

        global_b_idx = jnp.zeros(self.N, dtype=jnp.int32) if basis == "Z" else jnp.ones(self.N, dtype=jnp.int32)
        rng = np.random.default_rng()

        # SNNS
        if self.ansatz_type == "snns":
            part_cfg = {
                "partition_mode": self.cfg.get("partition_mode", "full_sep"),
                "partitions": self.cfg.get("partitions", None),
                "groups": self.cfg.get("groups", None),
            }
            partitions = resolve_snns_partitions(self.N, part_cfg)

            if self.model_type == "pure":
                psi = snns_forward(self.params, partitions, self.all_s)
                psi = psi / jnp.linalg.norm(psi)
                rot = apply_single_basis_rotation(psi, global_b_idx)
                probs = np.array(jnp.abs(rot) ** 2, dtype=float)
                probs /= probs.sum()
                choices = rng.choice(2**self.N, size=num_shots, p=probs)

            elif self.model_type == "mixed" and self.mixed_method == "ensemble":
                w = jax.nn.softmax(tree_to_jax(self.params["weights"]))
                d = self.all_s.shape[0]
                probs = jnp.zeros(d)
                for k_i in range(int(w.shape[0])):
                    blocks = self.params["components"][k_i]
                    psi = snns_forward(blocks, partitions, self.all_s)
                    psi = psi / jnp.linalg.norm(psi)
                    rot = apply_single_basis_rotation(psi, global_b_idx)
                    probs += w[k_i] * jnp.abs(rot) ** 2

                probs = np.array(probs, dtype=float)
                probs = np.clip(probs, 0.0, 1.0)
                probs /= probs.sum()
                choices = rng.choice(2**self.N, size=num_shots, p=probs)

            elif self.model_type == "mixed" and self.mixed_method == "purification":
                # Block-purification: sample blocks independently and stitch
                final_shot_ints = np.zeros(num_shots, dtype=int)

                for b_idx, block in enumerate(partitions):
                    N_b = len(block)
                    params_b = self.params[b_idx]

                    all_s_b = get_all_configs(N_b)
                    A_b = purification_forward(params_b, all_s_b)
                    A_b = A_b / jnp.sqrt(jnp.sum(jnp.abs(A_b) ** 2))

                    local_b_idx = jnp.zeros(N_b, dtype=jnp.int32) if basis == "Z" else jnp.ones(N_b, dtype=jnp.int32)
                    rot_A = vmap(lambda col: apply_single_basis_rotation(col, local_b_idx))(A_b.T)
                    probs_b = jnp.sum(jnp.abs(rot_A) ** 2, axis=0)

                    probs_b = np.array(probs_b, dtype=float)
                    probs_b = np.clip(probs_b, 0.0, 1.0)
                    probs_b = probs_b / probs_b.sum() if probs_b.sum() > 0 else np.ones(2**N_b) / (2**N_b)

                    block_choices = rng.choice(2**N_b, size=num_shots, p=probs_b)

                    for j in range(N_b):
                        bits_j = (block_choices >> j) & 1
                        global_q = int(block[j])
                        final_shot_ints += bits_j.astype(int) << global_q

                choices = final_shot_ints

            else:
                raise ValueError("Unsupported SNNS model_type/mixed_method in sampler.")

        # Global
        else:
            if self.model_type == "pure":
                psi = nqs_forward_pure(self.params, self.all_s)
                psi = psi / jnp.linalg.norm(psi)
                rot = apply_single_basis_rotation(psi, global_b_idx)
                probs = jnp.abs(rot) ** 2

            elif self.model_type == "mixed" and self.mixed_method == "purification":
                A = purification_forward(self.params, self.all_s)
                A = A / jnp.sqrt(jnp.sum(jnp.abs(A) ** 2))
                rot = vmap(lambda v: apply_single_basis_rotation(v, global_b_idx))(A.T)
                probs = jnp.sum(jnp.abs(rot) ** 2, axis=0)

            elif self.model_type == "mixed" and self.mixed_method == "ensemble":
                w = jax.nn.softmax(tree_to_jax(self.params["weights"]))
                d = self.all_s.shape[0]
                probs = jnp.zeros(d)
                for k_i in range(int(w.shape[0])):
                    comp = self.params["components"][k_i]
                    psi = nqs_forward_pure(comp, self.all_s)
                    psi = psi / jnp.linalg.norm(psi)
                    rot = apply_single_basis_rotation(psi, global_b_idx)
                    probs += w[k_i] * jnp.abs(rot) ** 2
            else:
                raise ValueError("Unsupported global model_type/mixed_method in sampler.")

            p = np.array(probs, dtype=float)
            p = np.clip(p, 0.0, 1.0)
            p = p / p.sum()
            choices = rng.choice(2**self.N, size=num_shots, p=p)

        return [format(int(c), f"0{self.N}b") for c in choices]

