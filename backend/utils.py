#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Marcin Plodzien
"""
from typing import Any, Dict

import numpy as np
import jax
import jax.numpy as jnp


def sanitize_filename(name: str) -> str:
    """Make a string safe to use in filenames."""
    return (
        str(name)
        .replace("/", "_div_")
        .replace("\\", "_")
        .replace(":", "-")
        .replace(" ", "")
    )


def tree_to_numpy(tree: Any) -> Any:
    """Convert (possibly nested) JAX arrays to NumPy arrays."""
    return jax.tree_util.tree_map(lambda x: np.array(x), tree)


def tree_to_jax(tree: Any) -> Any:
    """Convert a tree of NumPy arrays back to JAX DeviceArrays."""
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x), tree)


def bin_to_spin(bin_array: jnp.ndarray) -> jnp.ndarray:
    """Map bits {0,1} → spins {-1,+1}."""
    return 2 * bin_array - 1


def get_all_configs(N: int) -> jnp.ndarray:
    """
    Generate all 2^N Ising spin configurations (+1/-1) for N qubits.

    Returns
    -------
    s : array, shape (2^N, N)
        Each row is a spin configuration.
    """
    ints = jnp.arange(2**N, dtype=jnp.int32)
    bits = (ints[:, None] >> jnp.arange(N)) & 1
    return bin_to_spin(bits)


def config_suffix(cfg: Dict[str, Any], N: int) -> str:
    """
    Build a filename suffix that encodes:
      - state_type (pure/mixed),
      - N,
      - measurement basis strategy,
      - noise model and p_noise,
      - shots,
      - mixed_method and rank if relevant,
      - ansatz_type if present.
    """
    bases = (
        "rand"
        if cfg.get("random_bases_per_shot", False)
        else "".join(str(b) for b in cfg.get("measurement_bases", []))
    )
    shots = "inf" if cfg.get("shots", 0) <= 0 else str(cfg["shots"])
    base_str = (
        f"{cfg.get('state_type','pure')}_N{N}_{bases}_"
        f"{cfg['noise_model']}_p{cfg['p_noise']}_shots{shots}"
    )

    if cfg.get("state_type", "pure") == "mixed":
        mm = cfg.get("mixed_method", "")
        r = cfg.get("rank", None)
        mix_str = f"_mix-{mm}"
        if r is not None:
            mix_str += f"_r{r}"
    else:
        mix_str = ""

    atype = cfg.get("ansatz_type", None)
    atype_str = f"_{atype}" if atype is not None else ""

    return base_str + mix_str + atype_str

