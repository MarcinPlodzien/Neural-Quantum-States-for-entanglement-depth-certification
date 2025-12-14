#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Marcin Plodzien

Likelihood-based certification of multipartite entanglement depth from local Pauli
measurements using interpretable neural quantum states.

This repository contains numerical experiments accompanying:

    Marcin Płodzień,
    "Neural quantum states for entanglement depth certification from randomized Pauli measurements"


Summary
-------
Entanglement-depth and non-k-separability certification is recast as *likelihood-based
model selection* among neural quantum state (NQS) models whose *architecture enforces*
a chosen entanglement constraint. A hierarchy of separable neural quantum states (SNQS)
is trained on the same local Pauli measurement outcomes as an unconstrained reference
NQS. If all SNQS models compatible with maximal block size <= k are statistically
disfavoured (robust positive likelihood gaps), the data certify entanglement depth
d_e > k without full density-matrix tomography. The method is validated on simulated
datasets (GHZ, Dicke, Bell-pair clusters) and shown robust for mixed states under
local noise. Lightweight interpretability diagnostics derived from trained parameters
can expose coarse qubit groupings/entanglement patterns directly from bitstring data.
 

---------------------
Given a set of experiment configurations (targets, measurement settings, and model
families), this script:
  1) Generates or loads finite-shot measurement datasets in random local Pauli bases.
     The negative log-likelihood (NLL) objective is:
         L(A;θ) = - Σ_b Σ_s f_b(s) log p_θ(s|b).                                  
  2) Trains:
       - an unrestricted ("global") NQS reference model A_full, and
       - a family of SNQS models A_P indexed by qubit partitions P (separable blocks).
  3) Records the optimized losses L*_A and computes likelihood gaps:
         Δ_P = L*_{A_P} - L*_{A_full}.                                            
  4) Uses the likelihood-gap criterion to certify non-k-separability / entanglement
     depth lower bounds from finite-shot statistics.                               
  5) Optionally (simulation/benchmark mode only): computes diagnostic overlaps/distances
     against the known target state; certification itself relies on Δ_P.          

Pure vs mixed targets
---------------------
The paper treats mixed targets by generalizing the variational model from a single
pure NQS to a *low-rank ensemble of pure components* with learnable mixing weights,
and applies the same SNQS-vs-global likelihood comparison in the noisy setting.

Project layout
--------------
- configs.py            : CONFIG_DEFAULT and CONFIG_LIST (experiment scenarios).
- backend/engine.py     : training loop / experiment runner.
- backend/quantum_core.py : target construction + Born probabilities.
- backend/utils.py      : helpers (seeding, batching, IO, etc.).
- backend/reporting.py  : saving results + plotting helpers.
- measurements/         : generated datasets (finite-shot or exact probabilities).
- results/              : serialized outputs (PKL/NPZ/JSON depending on settings).
- figures/              : figures produced by analysis/plot scripts.

Quickstart
----------
1) Edit configs.py:
   - Choose / add a scenario in CONFIG_LIST (targets, noise, shots, ansatzes).
2) Run:
       python 01_run_experiment.py
3) Results are written to ./results/ and measurement data to ./measurements/.
4) Use 02_results_analysis.py and figure scripts to reproduce plots.

===============================================================================
CONFIGURATION (how to read / run experiments)
===============================================================================

The main entry point is CONFIG_LIST in configs.py.
Each element of CONFIG_LIST is a "scenario" dict that fully specifies one sweep.

Keys (high-level)
-----------------
seed
    RNG seed for JAX/NumPy.

N
    Nominal number of qubits (may be overridden by resolve_system_size for some
    target topologies).

state_type
    Default model state_type for *global* ansatzes: "pure" or "mixed".

mixed_method
    When state_type="mixed", choose the global mixed-state parametrization:
      - "ensemble"      : convex mixture of K pure NQS components,
      - "purification"  : PSD model via A A† with latent dimension D.

rank
    Rank / latent dimension for global mixed methods:
      - ensemble      : number of pure components K,
      - purification  : latent dimension D.

H_amp, H_phase
    Hidden units for amplitude/phase RBMs (global NQS).

H_amp_block, H_phase_block
    Default hidden sizes for SNQS blocks; if None, use H_amp/H_phase.

loss_mode
    Currently "measurements": NLL between the empirical data distribution and the
    model distribution.

random_bases_per_shot
    If True, we build a random pool of local Pauli bases; if False, we use fixed
    global bases in measurement_bases.

num_random_bases
    Size of the random basis pool (upper bound).

measurement_bases
    If random_bases_per_shot=True: allowed local axes per qubit (e.g. ["X","Y","Z"]).
    If random_bases_per_shot=False: list of fixed global bases / axis sets.

shots
    Number of shots per basis. shots = 0 means "infinite statistics" (use exact
    Born probabilities as data).

noise_model, p_noise
    Defines the channel E_{p_noise}. This controls whether the *target* is pure
    (p_noise=0) or mixed (p_noise>0).

epochs, lr, log_every
    Training hyperparameters.

target_cases
    List of dicts describing each target in this scenario. Typical fields include:
      - kind / topology (e.g. "ghz", "dicke", "graph", "product", ...)
      - target-specific parameters (e.g. m for Dicke, graph_params for graphs)
      - optional label/name used for filenames

snns_*
    Defaults for SNQS auto-generated ansatz families (e.g. which partitions to try,
    block sizes, ranks for block-purification, etc.).

ansatzes
    Explicit list of ansatz configs to train. If empty, we call:
        build_default_ansatzes(N, scenario_cfg)
    which constructs a reasonable set of global + SNQS baselines for certification.

Notes / tips
------------
- For certification experiments, the key output is the likelihood gap Δ_P between
  separability-constrained SNQS models and the unrestricted global NQS.
- For simulated targets, optional fidelity/purity are logged as diagnostics; they are
  not required for certification on real data.

How to cite
-----------
If you use this code in academic work, please cite the paper above. A BibTeX stub:

@misc{Plodzien2025LikelihoodNQS,
  author       = {Płodzień, Marcin},
  title        = {Neural quantum states for entanglement depth certification from randomized Pauli measurements},
  year         = {2025},
  note         = {Manuscript (2025). See the accompanying paper / preprint.}
}

License
-------
This project is licensed under the Apache License, Version 2.0 (Apache-2.0).
See the LICENSE file for details.

If you use this code in academic work, please cite the accompanying manuscript
(see the “How to cite” section above / CITATION.cff).

"""




import copy
from typing import Any, Dict, List, Tuple

import numpy as np
import jax
from jax import random
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from configs import CONFIG_LIST
from backend.utils import get_all_configs
from backend.quantum_core import resolve_system_size, build_target_rho, make_data_probs
from backend.engine import build_default_ansatzes, train_ansatz
from backend.reporting import (
    ensure_output_dirs,
    save_measurement_data,
    build_result_row,
    save_results_dataframe_multi,
    plot_multi_training_curves,
    plot_final,
    demo_time_machine_from_df,
)


def _unique_name(name: str, used: Dict[str, int]) -> str:
    """Ensure ansatz names are unique (configs may contain duplicates)."""
    if name not in used:
        used[name] = 1
        return name
    used[name] += 1
    return f"{name}__{used[name]}"


def main():
    ensure_output_dirs()

    for scenario_cfg in CONFIG_LIST:
        print("\n===================================================")
        print(f"SCENARIO: {scenario_cfg.get('name','<unnamed>')}")
        print("===================================================")

        global_key = random.PRNGKey(int(scenario_cfg.get("seed", 42)))

        for case_cfg in scenario_cfg["target_cases"]:
            print(f"\n--- Target case: {case_cfg['name']} ---")
            N_act = resolve_system_size(case_cfg, int(scenario_cfg.get("N", 8)))
            print(f"    Effective N = {N_act}")
            all_s = get_all_configs(N_act)

            rho_target, G = build_target_rho(
                N_act, case_cfg, scenario_cfg["noise_model"], scenario_cfg["p_noise"]
            )

            pur_tgt = float(np.real(np.trace(np.array(rho_target) @ np.array(rho_target))))
            print(f"    Target purity Tr(ρ²) = {pur_tgt:.6f}")

            data_probs, basis_axes, meas = make_data_probs(rho_target, N_act, scenario_cfg)
            save_measurement_data(N_act, meas, data_probs, basis_axes, case_cfg, scenario_cfg)

            ansatzes = scenario_cfg.get("ansatzes", [])
            if not ansatzes:
                ansatzes = build_default_ansatzes(N_act, scenario_cfg)

            results: Dict[str, Any] = {}
            rows: List[Dict[str, Any]] = []
            used_names: Dict[str, int] = {}

            for ans_def in ansatzes:
                ansatz_name_raw = ans_def["name"]
                ansatz_name = _unique_name(ansatz_name_raw, used_names)
                print(f"\n  >>> Training ansatz: {ansatz_name}")

                # Merge scenario_cfg + ans_def into ansatz_cfg
                ansatz_cfg = copy.deepcopy(scenario_cfg)
                ansatz_cfg.update(ans_def)
                ansatz_cfg["ansatz_type"] = ansatz_cfg.get("ansatz_type", "global")

                # Default state_type
                if "state_type" not in ans_def:
                    if str(ansatz_cfg["ansatz_type"]).lower() == "snns":
                        ansatz_cfg["state_type"] = scenario_cfg.get(
                            "snns_state_type_default",
                            scenario_cfg.get("state_type", "pure"),
                        )
                    else:
                        ansatz_cfg["state_type"] = scenario_cfg.get("state_type", "pure")

                # SNNS defaults if mixed
                if str(ansatz_cfg["ansatz_type"]).lower() == "snns" and ansatz_cfg["state_type"] == "mixed":
                    ansatz_cfg.setdefault(
                        "mixed_method",
                        scenario_cfg.get("snns_mixed_method_default", scenario_cfg.get("mixed_method", "ensemble")),
                    )
                    if ansatz_cfg["mixed_method"] == "ensemble":
                        ansatz_cfg.setdefault("rank", scenario_cfg.get("snns_rank_default", scenario_cfg.get("rank", 3)))
                    elif ansatz_cfg["mixed_method"] == "purification":
                        ansatz_cfg.setdefault(
                            "block_rank",
                            scenario_cfg.get("snns_block_rank_default", scenario_cfg.get("rank", 3)),
                        )

                global_key, subkey = random.split(global_key)
                params, hist, rho_est = train_ansatz(
                    subkey, N_act, ansatz_cfg, data_probs, basis_axes, all_s, rho_target
                )

                results[ansatz_name] = {"cfg": ansatz_cfg, "hist": hist, "rho_est": rho_est, "params": params}

                row = build_result_row(
                    scenario_cfg, case_cfg, ansatz_name, ansatz_cfg,
                    hist, rho_target, rho_est, params, all_s, N_act
                )
                rows.append(row)

            df = save_results_dataframe_multi(scenario_cfg, case_cfg, rows)

            plot_multi_training_curves(results, scenario_cfg, case_cfg, N_act)

            def final_fid(nm: str) -> float:
                h = results[nm]["hist"]["fid"]
                return float(h[-1]) if h else -1e18

            best_name = max(results.keys(), key=final_fid)
            best = results[best_name]
            print(f"\n  >>> Best ansatz for '{case_cfg['name']}': {best_name}")

            plot_final(rho_target, best["rho_est"], G, best["hist"], best["cfg"], case_cfg, best_name, N_act)

            demo_time_machine_from_df(df, best_name)


if __name__ == "__main__":
    main()

