#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Marcin Plodzien
"""
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import networkx as nx

import jax
import jax.numpy as jnp
from jax import jit, vmap

jax.config.update("jax_enable_x64", True)

# =============================================================================
# LOCAL BASIS ROTATIONS
# =============================================================================

AXIS_TO_INDEX = {"Z": 0, "X": 1, "Y": 2}
INDEX_TO_AXIS = {0: "Z", 1: "X", 2: "Y"}

# LOCAL_BASIS_MATS[a] is the single-qubit basis change from Z→axis a:
#   a=0: Z (identity)
#   a=1: X
#   a=2: Y
LOCAL_BASIS_MATS = jnp.stack(
    [
        jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.complex128),  # Z
        (1.0 / jnp.sqrt(2.0))
        * jnp.array([[1.0, 1.0], [1.0, -1.0]], dtype=jnp.complex128),  # X
        (1.0 / jnp.sqrt(2.0))
        * jnp.array([[1.0, -1j], [1.0, 1j]], dtype=jnp.complex128),  # Y
    ],
    axis=0,
)


@jit
def apply_single_basis_rotation(psi_flat: jnp.ndarray, basis_axes: jnp.ndarray) -> jnp.ndarray:
    """
    Rotate an N-qubit state vector psi_flat (length 2^N) from Z basis to the
    local product basis given by basis_axes (integer-encoded axes per qubit).
    """
    N = basis_axes.shape[0]
    psi = psi_flat.reshape((2,) * N)
    for q in range(N):
        U = LOCAL_BASIS_MATS[basis_axes[q]]  # (2,2)
        psi = jnp.tensordot(psi, U, axes=[[q], [1]])  # new axis at end
        num_axes = psi.ndim
        new_axis = num_axes - 1
        perm = list(range(num_axes))
        perm.insert(q, perm.pop(new_axis))
        psi = jnp.transpose(psi, perm)
    return psi.reshape(-1)


# Batch version: apply same psi to a batch of bases (B,N).
batch_apply_rotations = vmap(apply_single_basis_rotation, in_axes=(None, 0))


def encode_basis_specs_to_axes(basis_specs: List[str], N: int) -> jnp.ndarray:
    """Convert basis strings like ['XYZ', 'ZYX'] into integer axes array (B,N)."""
    rows = []
    for spec in basis_specs:
        if len(spec) == 1:
            spec = spec * N
        if len(spec) != N:
            raise ValueError(f"basis spec '{spec}' must have length 1 or N={N}.")
        rows.append([AXIS_TO_INDEX[c.upper()] for c in spec])
    return jnp.array(rows, dtype=jnp.int32)


def decode_axes_to_string(axes_row: jnp.ndarray) -> str:
    """Inverse of encode: array of indices → string like 'XYZY...'."""
    return "".join(INDEX_TO_AXIS[int(i)] for i in axes_row)


# =============================================================================
# TARGET STATE ZOO + GRAPH HELPERS
# =============================================================================

GRAPH_STATE_TOPOLOGIES = {
    "r_ary_tree",
    "turan",
    "complete_multipartite",
    "square_grid",
    "hypercube",
    "watts_strogatz",
    "barabasi_albert",
    "cycle",
    "star",
    "wheel",
    "ladder",
    "complete",
    "line",
}


def is_graph_state_topology(case_cfg: Dict[str, Any]) -> bool:
    """Return True if this target should be plotted as a graph."""
    topo = str(case_cfg.get("topology", case_cfg.get("kind", ""))).lower()
    return topo in GRAPH_STATE_TOPOLOGIES


def resolve_system_size(case_cfg: Dict[str, Any], default_N: int) -> int:
    """
    Determine effective N from target case config.

    Priority:
      - product_spec for product states,
      - topology params (tree/grid/hypercube/...),
      - explicit N,
      - fallback default_N.
    """
    topo = str(case_cfg.get("topology", case_cfg.get("kind", ""))).lower()
    params = case_cfg.get("graph_params", {})

    if topo == "r_ary_tree":
        r = int(params.get("branching_r", 2))
        h = int(params.get("height_h", 2))
        return h + 1 if r == 1 else (r ** (h + 1) - 1) // (r - 1)
    if topo == "square_grid":
        dims = params.get("grid_dims", (3, 3))
        return int(dims[0]) * int(dims[1])
    if topo == "hypercube":
        return 2 ** int(params.get("dimension", 3))
    if topo == "complete_multipartite":
        return int(sum(params.get("group_sizes", [2, 2])))
    if topo == "product":
        spec = params.get("product_spec", case_cfg.get("product_spec", []))
        if spec:
            return int(sum(int(b.get("N", 0)) for b in spec))
    return int(params.get("N", case_cfg.get("N", default_N)))


def _single_axis_ket(axis: str, bit: int) -> jnp.ndarray:
    axis = axis.upper()
    if bit not in (0, 1):
        raise ValueError("bit must be 0 or 1.")
    if axis == "Z":
        return jnp.array([1.0, 0.0], dtype=jnp.complex128) if bit == 0 else jnp.array(
            [0.0, 1.0], dtype=jnp.complex128
        )
    if axis == "X":
        if bit == 0:
            return (1.0 / jnp.sqrt(2.0)) * jnp.array([1.0, 1.0], dtype=jnp.complex128)
        return (1.0 / jnp.sqrt(2.0)) * jnp.array([1.0, -1.0], dtype=jnp.complex128)
    if axis == "Y":
        if bit == 0:
            return (1.0 / jnp.sqrt(2.0)) * jnp.array([1.0, 1j], dtype=jnp.complex128)
        return (1.0 / jnp.sqrt(2.0)) * jnp.array([1.0, -1j], dtype=jnp.complex128)
    raise ValueError(f"Unknown axis '{axis}'.")


def get_generalized_ghz_state(N: int, local_bases: str = "Z", relative_phase: float = 0.0) -> jnp.ndarray:
    if len(local_bases) == 1:
        local_bases = local_bases * N
    if len(local_bases) != N:
        raise ValueError("local_bases must have length 1 or N.")

    psi0 = None
    psi1 = None
    for i, ax in enumerate(local_bases):
        v0 = _single_axis_ket(ax, 0)
        v1 = _single_axis_ket(ax, 1)
        if i == 0:
            psi0, psi1 = v0, v1
        else:
            psi0 = jnp.kron(psi0, v0)
            psi1 = jnp.kron(psi1, v1)

    phi = jnp.exp(1j * relative_phase)
    psi = (psi0 + phi * psi1) / jnp.sqrt(2.0)
    psi = psi / jnp.linalg.norm(psi)
    return psi


def get_ghz_state(N: int) -> jnp.ndarray:
    return get_generalized_ghz_state(N, "Z", 0.0)


def get_dicke_state(N: int, m: int) -> jnp.ndarray:
    if m < 0 or m > N:
        raise ValueError(f"Dicke m={m} must be in [0,N].")
    dim = 2**N
    psi = np.zeros(dim, dtype=np.complex128)
    norm = math.comb(N, m)
    if norm == 0:
        raise ValueError("Bad comb.")
    for i in range(dim):
        if bin(i).count("1") == m:
            psi[i] = 1.0 / math.sqrt(norm)
    psi = jnp.array(psi)
    psi = psi / jnp.linalg.norm(psi)
    return psi


def get_w_state(N: int) -> jnp.ndarray:
    return get_dicke_state(N, 1)


def get_3bell_state(N: int) -> jnp.ndarray:
    if N != 6:
        raise ValueError("get_3bell_state: N must be 6.")
    bell = jnp.array([1.0, 0.0, 0.0, 1.0], dtype=jnp.complex128) / jnp.sqrt(2.0)
    psi = jnp.kron(jnp.kron(bell, bell), bell)
    return psi / jnp.linalg.norm(psi)


def get_hybrid_state(N: int) -> jnp.ndarray:
    if N != 6:
        raise ValueError("get_hybrid_state: N must be 6.")
    bell = jnp.array([1.0, 0.0, 0.0, 1.0], dtype=jnp.complex128) / jnp.sqrt(2.0)
    plus = jnp.array([1.0, 1.0], dtype=jnp.complex128) / jnp.sqrt(2.0)
    psi = jnp.kron(jnp.kron(jnp.kron(bell, bell), plus), plus)
    return psi / jnp.linalg.norm(psi)


def get_time_evolved_state(N: int, t: float) -> jnp.ndarray:
    dim = 2**N
    k = jnp.arange(dim, dtype=jnp.int32)
    bits = (k[:, None] >> jnp.arange(N)) & 1
    w = jnp.sum(bits, axis=1)
    sz = N / 2.0 - w
    phase = jnp.exp(-1j * jnp.pi * (sz**2) * t)
    psi = phase / jnp.sqrt(2.0**N)
    psi = psi / jnp.linalg.norm(psi)
    return psi


def build_single_block_state(block: Dict[str, Any]) -> jnp.ndarray:
    kind = str(block.get("kind", "")).lower()
    N_block = int(block.get("N", 0))
    if N_block <= 0:
        raise ValueError(f"Block must have positive N, got {block}.")

    if kind == "ghz":
        lb = block.get("local_bases", "Z")
        rp = block.get("relative_phase", 0.0)
        return get_generalized_ghz_state(N_block, lb, rp)
    if kind == "dicke":
        m = block.get("m", block.get("excitation_number", 1))
        return get_dicke_state(N_block, int(m))
    if kind == "w":
        return get_w_state(N_block)
    if kind in ("plus", "+"):
        plus = jnp.array([1.0, 1.0], dtype=jnp.complex128) / jnp.sqrt(2.0)
        psi = plus
        for _ in range(N_block - 1):
            psi = jnp.kron(psi, plus)
        return psi / jnp.linalg.norm(psi)
    if kind == "3bell":
        return get_3bell_state(N_block)
    if kind == "hybrid":
        return get_hybrid_state(N_block)
    if kind in ("oat", "one_axis_twist", "time"):
        t = block.get("t", block.get("time_t", 0.0))
        return get_time_evolved_state(N_block, float(t))

    raise ValueError(f"Unknown block kind '{kind}' in {block}.")


def build_product_state_from_spec(spec: List[Dict[str, Any]]) -> Tuple[jnp.ndarray, int]:
    """
    Construct |ψ_total> on N_total qubits from product_spec.

    Convention:
      - spec[0] occupies qubits 0..N0-1 (LSBs),
      - spec[1] occupies qubits N0..N0+N1-1,
      - etc.
    """
    if not spec:
        raise ValueError("product_spec is empty.")

    psi_total = None
    N_total = 0

    for block in spec:
        psi_block = build_single_block_state(block)
        N_block = int(block.get("N", 0))

        if psi_total is None:
            psi_total = psi_block
        else:
            # New block goes on higher indices; old psi_total remains LSBs.
            psi_total = jnp.kron(psi_block, psi_total)

        N_total += N_block

    psi_total = psi_total / jnp.linalg.norm(psi_total)
    return psi_total, N_total


def build_product_graph_from_spec(spec: List[Dict[str, Any]]) -> nx.Graph:
    N_total = int(sum(int(b.get("N", 0)) for b in spec))
    G = nx.Graph()
    G.add_nodes_from(range(N_total))
    offset = 0
    for block in spec:
        N_block = int(block.get("N", 0))
        kind = str(block.get("kind", "")).lower()
        if N_block <= 1:
            offset += N_block
            continue
        if kind == "3bell" and N_block == 6:
            G.add_edges_from(
                [
                    (offset + 0, offset + 1),
                    (offset + 2, offset + 3),
                    (offset + 4, offset + 5),
                ]
            )
        else:
            G.add_edges_from((offset + i, offset + i + 1) for i in range(N_block - 1))
        offset += N_block
    return G


def get_target_state_pure(N: int, case_cfg: Dict[str, Any]) -> Tuple[jnp.ndarray, nx.Graph]:
    topo = case_cfg.get("topology", case_cfg.get("kind", "line"))
    params = case_cfg.get("graph_params", {})
    topo_l = str(topo).lower()

    # PRODUCT
    if topo_l == "product":
        spec = params.get("product_spec", case_cfg.get("product_spec", []))
        psi, N_spec = build_product_state_from_spec(spec)
        G = build_product_graph_from_spec(spec)
        if N_spec != N:
            print(f"WARNING: N from product_spec={N_spec} differs from N={N}")
        return psi, G

    # NON-GRAPH
    if topo_l == "ghz":
        N_local = int(params.get("N", case_cfg.get("N", N)))
        lb = params.get("local_bases", case_cfg.get("local_bases", "Z"))
        rp = params.get("relative_phase", case_cfg.get("relative_phase", 0.0))
        psi = get_generalized_ghz_state(N_local, lb, float(rp))
        G = nx.star_graph(N_local - 1)
        return psi, G

    if topo_l == "dicke":
        N_local = int(params.get("N", case_cfg.get("N", N)))
        m = params.get("m", params.get("excitation_number", case_cfg.get("m", N_local // 2)))
        psi = get_dicke_state(N_local, int(m))
        G = nx.complete_graph(N_local)
        return psi, G

    if topo_l == "w":
        N_local = int(params.get("N", case_cfg.get("N", N)))
        psi = get_w_state(N_local)
        G = nx.path_graph(N_local)
        return psi, G

    if topo_l == "3bell":
        N_local = int(params.get("N", case_cfg.get("N", N)))
        psi = get_3bell_state(N_local)
        G = nx.Graph()
        G.add_nodes_from(range(N_local))
        G.add_edges_from([(0, 1), (2, 3), (4, 5)])
        return psi, G

    if topo_l == "hybrid":
        N_local = int(params.get("N", case_cfg.get("N", N)))
        psi = get_hybrid_state(N_local)
        G = nx.Graph()
        G.add_nodes_from(range(N_local))
        G.add_edges_from([(0, 1), (2, 3)])
        return psi, G

    if topo_l in ("oat", "one_axis_twist", "time"):
        N_local = int(params.get("N", case_cfg.get("N", N)))
        t = params.get("t", params.get("time_t", case_cfg.get("t", 0.0)))
        psi = get_time_evolved_state(N_local, float(t))
        G = nx.complete_graph(N_local)
        return psi, G

    # GRAPH STATES
    N_graph = int(N)
    if topo_l == "r_ary_tree":
        r = params.get("branching_r", 2)
        h = params.get("height_h", 2)
        G = nx.balanced_tree(r, h)
        if len(G) > N_graph:
            G = G.subgraph(list(G.nodes)[:N_graph])
    elif topo_l == "turan":
        G = nx.turan_graph(N_graph, params.get("turan_r", 2))
        col = nx.coloring.greedy_color(G, strategy="largest_first")
        for n, c in col.items():
            G.nodes[n]["subset"] = c
    elif topo_l == "complete_multipartite":
        G = nx.complete_multipartite_graph(*params.get("group_sizes", [2, 2]))
    elif topo_l == "square_grid":
        dims = params.get("grid_dims", (3, 3))
        G = nx.grid_2d_graph(*dims)
    elif topo_l == "hypercube":
        G = nx.hypercube_graph(int(np.log2(N_graph)))
    elif topo_l == "watts_strogatz":
        G = nx.watts_strogatz_graph(N_graph, params.get("ws_k", 2), params.get("ws_p", 0.1), seed=42)
    elif topo_l == "barabasi_albert":
        G = nx.barabasi_albert_graph(N_graph, params.get("ba_m", 2), seed=42)
    elif topo_l == "cycle":
        G = nx.cycle_graph(N_graph)
    elif topo_l == "star":
        G = nx.star_graph(N_graph - 1)
    elif topo_l == "wheel":
        G = nx.wheel_graph(N_graph)
    elif topo_l == "ladder":
        G = nx.grid_2d_graph(2, N_graph // 2)
    elif topo_l == "complete":
        G = nx.complete_graph(N_graph)
    else:
        G = nx.path_graph(N_graph)

    G = nx.convert_node_labels_to_integers(G)

    plus = jnp.array([1.0, 1.0], dtype=jnp.complex128) / jnp.sqrt(2.0)
    psi = plus
    for _ in range(N_graph - 1):
        psi = jnp.kron(psi, plus)

    psi_tsr = psi.reshape((2,) * N_graph)
    phi = params.get("edge_phase", np.pi)
    phase_factor = jnp.exp(1j * float(phi))
    mask = jnp.ones((2, 2) + (2,) * (N_graph - 2), dtype=jnp.complex128).at[1, 1].set(phase_factor)

    for u, v in G.edges:
        if u >= N_graph or v >= N_graph:
            continue
        psi_tsr = jnp.moveaxis(psi_tsr, (int(u), int(v)), (0, 1))
        psi_tsr = psi_tsr * mask
        psi_tsr = jnp.moveaxis(psi_tsr, (0, 1), (int(u), int(v)))

    psi = psi_tsr.reshape(-1)
    psi = psi / jnp.linalg.norm(psi)
    return psi, G


# =============================================================================
# NOISE
# =============================================================================

def apply_noise_channel(rho: jnp.ndarray, p: float, channel: str) -> jnp.ndarray:
    d = rho.shape[0]
    if p <= 1e-9:
        return rho
    channel = str(channel)

    if channel == "depolarizing":
        return (1 - p) * rho + p * jnp.eye(d, dtype=rho.dtype) / d

    def get_kraus(ops):
        res = rho
        N = int(np.log2(d))
        for q in range(N):
            full_ops = []
            for K in ops:
                lst = [jnp.eye(2, dtype=jnp.complex128)] * N
                lst[q] = K
                Kf = lst[0]
                for i in range(1, N):
                    Kf = jnp.kron(Kf, lst[i])
                full_ops.append(Kf)
            new_res = jnp.zeros_like(res)
            for K in full_ops:
                new_res += K @ res @ K.conj().T
            res = new_res
        return res

    if channel in ("local_dephasing", "phase_flip"):
        K0 = jnp.sqrt(1 - p) * jnp.eye(2, dtype=jnp.complex128)
        K1 = jnp.sqrt(p) * jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex128)
        return get_kraus([K0, K1])

    if channel == "bit_flip":
        K0 = jnp.sqrt(1 - p) * jnp.eye(2, dtype=jnp.complex128)
        K1 = jnp.sqrt(p) * jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex128)
        return get_kraus([K0, K1])

    if channel == "amplitude_damping":
        K0 = jnp.array([[1.0, 0.0], [0.0, jnp.sqrt(1 - p)]], dtype=jnp.complex128)
        K1 = jnp.array([[0.0, jnp.sqrt(p)], [0.0, 0.0]], dtype=jnp.complex128)
        return get_kraus([K0, K1])

    if channel == "pauli_channel":
        px = py = pz = p / 3.0
        K0 = jnp.sqrt(1 - p) * jnp.eye(2, dtype=jnp.complex128)
        K1 = jnp.sqrt(px) * jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex128)
        K2 = jnp.sqrt(py) * jnp.array([[0.0, -1j], [1j, 0.0]], dtype=jnp.complex128)
        K3 = jnp.sqrt(pz) * jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex128)
        return get_kraus([K0, K1, K2, K3])

    return rho


def build_target_rho(
    N: int,
    case_cfg: Dict[str, Any],
    noise_model: str,
    p_noise: float,
) -> Tuple[jnp.ndarray, nx.Graph]:
    psi, G = get_target_state_pure(N, case_cfg)
    rho = jnp.outer(psi, psi.conj())
    rho_noisy = apply_noise_channel(rho, float(p_noise), str(noise_model))
    return rho_noisy, G


# =============================================================================
# DATA GENERATION FROM rho
# =============================================================================

def make_data_probs(rho: jnp.ndarray, N: int, cfg: Dict[str, Any]):
    """
    Given target rho, construct:
      - data_probs[b,:] : probabilities p_data(outcome | basis_b),
      - basis_axes[b,:] : integer axes for each basis,
      - measurements    : list of finite-shot outcomes (if shots>0),
                          otherwise empty.
    """
    seed = cfg.get("seed", 42)
    rng = np.random.RandomState(seed)
    shots = int(cfg.get("shots", 0))
    use_sampling = shots > 0

    # Build basis list
    if cfg.get("random_bases_per_shot", False):
        allowed = [b.upper() for b in cfg.get("measurement_bases", ["X", "Y", "Z"])]
        if not allowed:
            raise ValueError("measurement_bases must be non-empty.")
        num_possible = len(allowed) ** N
        B = cfg.get("num_random_bases", None)
        if B is None or B <= 0:
            B = min(200, num_possible)
        B = min(B, num_possible)
        specs = []
        seen = set()
        while len(specs) < B:
            s = "".join(rng.choice(allowed) for _ in range(N))
            if s not in seen:
                seen.add(s)
                specs.append(s)
    else:
        specs = []
        for b in cfg.get("measurement_bases", ["Z"]):
            if len(b) == 1:
                specs.append(b * N)
            else:
                if len(b) != N:
                    raise ValueError(f"basis '{b}' must have length 1 or N.")
                specs.append(b)

    basis_axes = encode_basis_specs_to_axes(specs, N)

    # Diagonalize rho and rotate eigenkets to all bases
    evals, evecs = jnp.linalg.eigh(rho)
    eigen_kets = evecs.T  # (dim, dim)
    prot = vmap(lambda ket: batch_apply_rotations(ket, basis_axes))(eigen_kets)  # (dim,B,dim)
    p_exact = jnp.einsum("j, jbs -> bs", evals, jnp.abs(prot) ** 2)
    p_exact = p_exact / jnp.sum(p_exact, axis=1, keepdims=True)

    measurements: List[Dict[str, Any]] = []
    probs_list = []
    dim = 2**N

    for spec, p_row in zip(specs, p_exact):
        p_raw = np.array(p_row, dtype=float)
        p_raw = np.clip(p_raw, 0.0, 1.0)
        if p_raw.sum() <= 0:
            p_raw = np.ones(dim) / dim
        else:
            p_raw = p_raw / p_raw.sum()

        if use_sampling:
            sampled = rng.choice(dim, size=shots, p=p_raw)
            counts = np.bincount(sampled, minlength=dim) / float(shots)
            probs_list.append(jnp.array(counts, dtype=jnp.float64))
            for o in sampled:
                measurements.append({"outcome_int": int(o), "basis_spec": spec})
        else:
            probs_list.append(jnp.array(p_raw, dtype=jnp.float64))

    data_probs = jnp.stack(probs_list, axis=0)
    return data_probs, basis_axes, measurements

