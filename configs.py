#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Marcin Plodzien
"""

import copy
from typing import Any, Dict, List

import numpy as np

# =============================================================================
# CONFIGURATION
# =============================================================================
 
# Keys:
# -------------------
#  seed                 : RNG seed for JAX/NumPy.
#  N                    : nominal number of qubits (may be overridden by
#                         resolve_system_size for some topologies).
#
#  state_type           : default model state_type for *global* ansatzes
#                         ("pure" or "mixed").
#  mixed_method         : when state_type="mixed", choose "ensemble" or
#                         "purification" for global ansatzes.
#  rank                 : rank for global mixed methods:
#                         - ensemble: number of pure components K,
#                         - purification: latent dimension D.
#
#  H_amp, H_phase       : hidden units for amplitude/phase RBMs.
#  H_amp_block/H_phase_block:
#                         default hidden sizes for SNNS blocks; if None,
#                         use H_amp/H_phase.
#
#  loss_mode            : currently only "measurements" (NLL between data
#                         distribution and model distribution).
#
#  random_bases_per_shot:
#                         if True, we build a random pool of local bases;
#                         if False, we use fixed global bases in
#                         measurement_bases.
#  num_random_bases     : size of random basis pool (upper bound).
#  measurement_bases    : when random_bases_per_shot=True, allowed axes
#                         per qubit; when False, global bases such as
#                         ["X","Y","Z"].
#
#  shots                : number of shots per basis. 0 => infinite statistics.
#
#  noise_model, p_noise : define the channel E_{p_noise}. This controls
#                         whether the *target* is pure (p_noise=0) or
#                         mixed (p_noise>0).
#
#  epochs, lr, log_every:
#                         training hyperparameters.
#
#  target_cases         : list of dicts describing each target in this
#                         scenario (see below for examples).
#
#  snns_*               : defaults for SNNS auto-generated ansatz families.
#
#  ansatzes             : explicit list of ansatz configs. If empty, we
#                         call build_default_ansatzes(N, scenario_cfg).
#
CONFIG_DEFAULT: Dict[str, Any] = {
    "seed": 42,
    "N": 8,

    # Default *global* model type (per scenario).
    "state_type": "pure",          # "pure" or "mixed"

    # Default mixed-method for global ansatzes when state_type="mixed".
    "mixed_method": "ensemble",  # "ensemble" 

    # Rank for global mixed models:
    #   - ensemble: number of pure components in the mixture,
    "rank": 4,

    # RBM expressivity (global ansatz).
    "H_amp": 64,
    "H_phase": 64,

    # If None: SNNS blocks reuse H_amp/H_phase.
    "H_amp_block": None,
    "H_phase_block": None,

    # Only NLL from measurements is implemented.
    "loss_mode": "measurements",

    # Measurement strategy:
    #   - If True: generate random local basis strings from measurement_bases.
    #   - If False: use fixed global bases (e.g. ["X","Y","Z"]).
    "random_bases_per_shot": True,
    "num_random_bases": 200,
    "measurement_bases": ["X", "Y", "Z"],

    # shots per basis: 0 => infinite statistics.
    "shots": 2000,

    # Noise model acting on |ψ_ideal><ψ_ideal|.
    # This *does not* depend on ansatz type.
    "noise_model": "depolarizing",
    "p_noise": 0.0,

    # Optimization
    "epochs": 6000,
    "lr": 0.005,
    "log_every": 10,

    # List of target cases for this scenario.
    "target_cases": [],

    # SNNS defaults (for auto-generated structured ansatz families)
    "snns_state_type_default": "pure",        # "pure" or "mixed"
    "snns_mixed_method_default": "ensemble",  # "ensemble" or "purification"
    "snns_rank_default": 3,                   # for SNNS ensemble
    "snns_block_rank_default": 3,             # for SNNS block-purification

    # List of ansatz definitions; if empty, auto-generate.
    "ansatzes": [],
}

# =============================================================================
# PARTITION HELPERS
# =============================================================================
 

def partitions_N6() -> Dict[str, List[List[int]]]:
    """
    Useful partitions for N = 6 (indices 0..5).
    """
    return {
        "3|3": [[0, 1, 2], [3, 4, 5]],                   # 3|3 split
        "2|2|2": [[0, 1], [2, 3], [4, 5]],               # three 2-qubit blocks
        "2|4": [[0, 1], [2, 3, 4, 5]],                   # 2|4 split
        "1|5": [[0], [1, 2, 3, 4, 5]],                   # 1|5 split
        "1|1|1|1|1|1": [[0], [1], [2], [3], [4], [5]],   # product state
    }


def partitions_N10() -> Dict[str, List[List[int]]]:
    """
    Useful partitions for N = 10 (indices 0..9).

    Notes:
      - These match the exact partitions you used in the original "cfg_8" and
        "cfg_Prod_mixed" lists.
      - We include the "zoo" of 2-block and 3-block splits plus fully-factorized.
    """
    return {
        # ---------------------------------------------------------------------
        # 3-block structures
        # ---------------------------------------------------------------------
        "3|3|4": [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9]],
        "4|3|3": [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]],
        "3|4|3": [[0, 1, 2], [3, 4, 5, 6], [7, 8, 9]],
        "4|2|4": [[0, 1, 2, 3], [4, 5], [6, 7, 8, 9]],
        "2|4|4": [[0, 1], [2, 3, 4, 5], [6, 7, 8, 9]],
        "4|4|2": [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]],
        "5|1|4": [[0, 1, 2, 3, 4], [5], [6, 7, 8, 9]],
        "4|1|5": [[0, 1, 2, 3], [4], [5, 6, 7, 8, 9]],
        "1|4|5": [[0], [1, 2, 3, 4], [5, 6, 7, 8, 9]],
        "1|5|4": [[0], [1, 2, 3, 4, 5], [6, 7, 8, 9]],
        "5|4|1": [[0, 1, 2, 3, 4], [5, 6, 7, 8], [9]],
        "4|5|1": [[0, 1, 2, 3], [4, 5, 6, 7, 8], [9]],
        "1|8|1": [[0], [1, 2, 3, 4, 5, 6, 7, 8], [9]],

        # ---------------------------------------------------------------------
        # 2-block structures
        # ---------------------------------------------------------------------
        "4|6": [[0, 1, 2, 3], [4, 5, 6, 7, 8, 9]],
        "6|4": [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9]],
        "5|5": [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
        "3|7": [[0, 1, 2], [3, 4, 5, 6, 7, 8, 9]],
        "7|3": [[0, 1, 2, 3, 4, 5, 6], [7, 8, 9]],

        # ---------------------------------------------------------------------
        # many blocks / fully factorized
        # ---------------------------------------------------------------------
        "2|2|2|2|2": [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
        "1|1|1|1|1|1|1|1|1|1": [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]],
    }


 


##################################################################################################
######################### PURE STATE EXPERIMENTS
##################################################################################################

CONFIG_LIST: List[Dict[str, Any]] = []

 
p6 = partitions_N6()
p10 = partitions_N10()

# -----------------------------------------------------------------------------
# PURE: 3 Bell pairs on 6 qubits
# -----------------------------------------------------------------------------
cfg_3_Bell_pure = copy.deepcopy(CONFIG_DEFAULT)
 
# --- Target: ideal product of 3 Bell pairs on 6 qubits ---
cfg_3_Bell_pure["N"] = 6                         # 3 Bell pairs => 6 qubits (indices 0..5)
 
# --- Target-case: 3 Bell pairs on 6 qubits ---
cfg_3_Bell_pure["target_cases"] = [
    {
        "name": "3Bell_N6_pure",
        "topology": "3bell",           # uses get_3bell_state(N=6)
        "graph_params": {"N": 6},
        "layout": "spring",            # layout for graph plot
        "color_mode": "uniform",
    }
]

cfg_3_Bell_pure["ansatzes"] = [
    # -------------------------------------------------------------------------
    # (0) Global, unconstrained pure NQS
    # -------------------------------------------------------------------------
    {
        "name": "unconstrained",
        "ansatz_type": "global",       # global NQS (no partition structure)
        "state_type": "pure",          # pure-state ansatz
    },

    # -------------------------------------------------------------------------
    # (1) SNNS with partition [0,1,2] | [3,4,5]
    #     → natural “block” structure: two 3-qubit groups
    # -------------------------------------------------------------------------
    {
        "name": "3|3",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["3|3"],
        "state_type": "pure",
    },

    # -------------------------------------------------------------------------
    # (2) SNNS with partition [0,1] | [2,3] | [4,5]
    #     → three 2-qubit blocks: each Bell pair isolated as its own block.
    # -------------------------------------------------------------------------
    {
        "name": "2|2|2",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["2|2|2"],
        "state_type": "pure",
    },

    # -------------------------------------------------------------------------
    # (3) SNNS with partition [0,1] | [2,3,4,5]
    #     → one 2-qubit block and one 4-qubit block.
    # -------------------------------------------------------------------------
    {
        "name": "2|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["2|4"],
        "state_type": "pure",
    },

    # -------------------------------------------------------------------------
    # (4) SNNS with partition [0] | [1,2,3,4,5]
    #     → one single qubit separated from a 5-qubit block (maximal asymmetry).
    # -------------------------------------------------------------------------
    {
        "name": "1|5",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["1|5"],
        "state_type": "pure",
    },

    # -------------------------------------------------------------------------
    # (5) SNNS with partition 1|1|1|1|1|1
    #     product state
    # -------------------------------------------------------------------------
    {
        "name": "1|1|1|1|1|1",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["1|1|1|1|1|1"],
        "state_type": "pure",
    },
]

CONFIG_LIST.append(cfg_3_Bell_pure)

# -----------------------------------------------------------------------------
# PURE: GHZ state on 6 qubits
# -----------------------------------------------------------------------------
cfg_GHZ_N6_pure = copy.deepcopy(CONFIG_DEFAULT)
cfg_GHZ_N6_pure["name"] = "GHZ_N6_pure"
cfg_GHZ_N6_pure["N"] = 6
 

cfg_GHZ_N6_pure["target_cases"] = [
    {
        "name": "GHZ_N6_pure",
        "topology": "ghz",
        "graph_params": {"N": 6},
    }
]

cfg_GHZ_N6_pure["ansatzes"] = [
    # 1. Global baseline (should succeed)
    {
        "name": "unconstrained",
        "ansatz_type": "global",
        "state_type": "pure",
    },

    {
        "name": "3|3",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["3|3"],
        "state_type": "pure",
    },

    {
        "name": "2|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["2|4"],
        "state_type": "pure",
    },

    {
        "name": "1|5",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["1|5"],
        "state_type": "pure",
    },

    {
        "name": "2|2|2",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["2|2|2"],
        "state_type": "pure",
    },

    {
        "name": "1|1|1|1|1|1",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["1|1|1|1|1|1"],
        "state_type": "pure",
    },
]

CONFIG_LIST.append(cfg_GHZ_N6_pure)

# =============================================================================
# SCENARIO 8
# =============================================================================
# "Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_pure"
#
# Goal:
#   - Target: product of several *different* blocks:
#       GHZ_3 in XYZ local bases, a Dicke_3(m=1), GHZ_4 in XZXY
#   - Pure target, no noise; total N = 3 + 3 + 4 = 10 qubits.
#
# Physics storyline:
#   - This is a more complex *non-graph* structured target with heterogeneous
#     entanglement structure and local bases.
#   - We test how SNNS block choices reflect the underlying product structure,
#     and how this impacts NLL / fidelity / purity.
#   - This will be the third Results subsection (larger N, heterogeneous blocks).
# =============================================================================
cfg_8 = copy.deepcopy(CONFIG_DEFAULT)
cfg_8["name"] = "Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_pure"

cfg_8["state_type"] = "pure"   
cfg_8["target_cases"] = [
    {
        "name": "Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_pure",
        "topology": "product",   
        "graph_params": {
            "product_spec": [
                {"kind": "ghz",   "N": 3, "local_bases": "XYZ"},
                {"kind": "dicke", "N": 3, "m": 1},
                {"kind": "ghz",   "N": 4, "local_bases": "XZXY"},
            ]
        },
        "layout": "spring",
        "color_mode": "uniform",
    }
]

cfg_8["ansatzes"] = [
    # ------------------------------------------------------------------
    # Unconstrained global pure NQS
    # ------------------------------------------------------------------
    {
        "name": "unconstrained",
        "ansatz_type": "global",
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with explicit 3|3|4 block structure
    # ------------------------------------------------------------------
    {
        "name": "3|3|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["3|3|4"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with explicit 4|3|3 block structure
    # ------------------------------------------------------------------
    {
        "name": "4|3|3",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|3|3"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 3|4|3 split:
    # ------------------------------------------------------------------
    {
        "name": "3|4|3",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["3|4|3"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 4|6 split:
    # ------------------------------------------------------------------
    {
        "name": "4|6",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|6"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 6|4 split:
    # ------------------------------------------------------------------
    {
        "name": "6|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["6|4"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 5|5 split:
    # ------------------------------------------------------------------
    {
        "name": "5|5",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["5|5"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 4|2|4 split:
    # ------------------------------------------------------------------
    {
        "name": "4|2|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|2|4"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 2|4|4 split:
    # ------------------------------------------------------------------
    {
        "name": "2|4|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["2|4|4"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 4|4|2 split:
    # ------------------------------------------------------------------
    {
        "name": "4|4|2",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|4|2"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 5|1|4 split:
    # ------------------------------------------------------------------
    {
        "name": "5|1|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["5|1|4"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 4|1|5 split:
    # ------------------------------------------------------------------
    {
        "name": "4|1|5",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|1|5"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 1|4|5 split:
    # ------------------------------------------------------------------
    {
        "name": "1|4|5",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["1|4|5"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 1|5|4 split:
    # ------------------------------------------------------------------
    {
        "name": "1|5|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["1|5|4"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 5|4|1 split:
    # ------------------------------------------------------------------
    {
        "name": "5|4|1",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["5|4|1"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 4|5|1 split:
    # ------------------------------------------------------------------
    {
        "name": "4|5|1",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|5|1"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 1|8|1 split:
    # ------------------------------------------------------------------
    {
        "name": "1|8|1",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["1|8|1"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # The following duplicates are present in your original cfg_8:
    # ------------------------------------------------------------------
    {
        "name": "2|4|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["2|4|4"],
        "state_type": "pure",
    },
    {
        "name": "4|4|2",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|4|2"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 3|7 split:
    # ------------------------------------------------------------------
    {
        "name": "3|7",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["3|7"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 7|3 split:
    # ------------------------------------------------------------------
    {
        "name": "7|3",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["7|3"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 2|2|2|2|2 split:
    # ------------------------------------------------------------------
    {
        "name": "2|2|2|2|2",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["2|2|2|2|2"],
        "state_type": "pure",
    },

    # ------------------------------------------------------------------
    # SNNS with 1|1|1|1|1|1|1|1|1|1 split:
    # ------------------------------------------------------------------
    {
        "name": "1|1|1|1|1|1|1|1|1|1",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["1|1|1|1|1|1|1|1|1|1"],
        "state_type": "pure",
    },
]

CONFIG_LIST.append(cfg_8)

####################################################################################
####################################################################################

# ###################################################################################
# ######################## Mixed states experiments  ################################
# ###################################################################################

# =============================================================================
# SCENARIO: 3-Bell Mixed
# =============================================================================
cfg_3Bell_mixed = copy.deepcopy(CONFIG_DEFAULT)
cfg_3Bell_mixed["name"] = "3Bell_mixed_ensemble"
cfg_3Bell_mixed["N"] = 6

# --- Mixed State Settings ---
cfg_3Bell_mixed["state_type"] = "mixed"       # Model type
cfg_3Bell_mixed["mixed_method"] = "ensemble"  # Ansatz method
cfg_3Bell_mixed["rank"] = 4                   # Rank for ensemble
cfg_3Bell_mixed["noise_model"] = "amplitude_damping"
cfg_3Bell_mixed["p_noise"] = 0.05

# --- Measurement ---
cfg_3Bell_mixed["shots"] = 2000
cfg_3Bell_mixed["random_bases_per_shot"] = True
cfg_3Bell_mixed["measurement_bases"] = ["X", "Y", "Z"]

# --- Target ---
cfg_3Bell_mixed["target_cases"] = [
    {
        "name": "3Bell_N6_mixed",
        "topology": "3bell",
        "graph_params": {"N": 6},
        "layout": "spring",
    }
]

cfg_3Bell_mixed["ansatzes"] = [
    # Global Mixed Ensemble
    {
        "name": "unconstrained",
        "ansatz_type": "global",
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # SNNS Mixed Ensembles
    {
        "name": "3|3",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["3|3"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },
    {
        "name": "2|2|2",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["2|2|2"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },
    {
        "name": "2|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["2|4"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },
    {
        "name": "1|5",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["1|5"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },
    {
        "name": "1|1|1|1|1|1",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["1|1|1|1|1|1"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },
]

CONFIG_LIST.append(cfg_3Bell_mixed)

# =============================================================================
# SCENARIO: GHZ Mixed
# =============================================================================
cfg_GHZ_mixed = copy.deepcopy(CONFIG_DEFAULT)
cfg_GHZ_mixed["name"] = "GHZ_N6_mixed_ensemble"
cfg_GHZ_mixed["N"] = 6

# --- Mixed State Settings ---
cfg_GHZ_mixed["state_type"] = "mixed"
cfg_GHZ_mixed["mixed_method"] = "ensemble"
cfg_GHZ_mixed["rank"] = 4
cfg_GHZ_mixed["noise_model"] = "amplitude_damping"
cfg_GHZ_mixed["p_noise"] = 0.05

# --- Target ---
cfg_GHZ_mixed["target_cases"] = [
    {
        "name": "GHZ_N6_mixed",
        "topology": "ghz",
        "graph_params": {"N": 6},
    }
]

cfg_GHZ_mixed["ansatzes"] = [
    {
        "name": "unconstrained",
        "ansatz_type": "global",
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },
    {
        "name": "3|3",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["3|3"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },
    {
        "name": "2|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["2|4"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },
    {
        "name": "1|5",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["1|5"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },
    {
        "name": "2|2|2",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["2|2|2"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },
    {
        "name": "1|1|1|1|1|1",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p6["1|1|1|1|1|1"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },
]

CONFIG_LIST.append(cfg_GHZ_mixed)

# =============================================================================
# SCENARIO: Product State Mixed (10 Qubits)
# =============================================================================
cfg_Prod_mixed = copy.deepcopy(CONFIG_DEFAULT)
cfg_Prod_mixed["name"] = "Prod_10Q_mixed_ensemble"

# --- Mixed State Settings ---
cfg_Prod_mixed["state_type"] = "mixed"
cfg_Prod_mixed["mixed_method"] = "ensemble"
cfg_Prod_mixed["rank"] = 4
cfg_Prod_mixed["noise_model"] = "amplitude_damping"
cfg_Prod_mixed["p_noise"] = 0.05

# --- Target ---
cfg_Prod_mixed["target_cases"] = [
    {
        "name": "Prod_GHZ_XYZ_Dicke3_m1_GHZ_XZXY_mixed",
        "topology": "product",
        "graph_params": {
            "product_spec": [
                {"kind": "ghz",   "N": 3, "local_bases": "XYZ"},
                {"kind": "dicke", "N": 3, "m": 1},
                {"kind": "ghz",   "N": 4, "local_bases": "XZXY"},
            ]
        },
        "layout": "spring",
    }
]

cfg_Prod_mixed["ansatzes"] = [
    # ------------------------------------------------------------------
    # Unconstrained global mixed NQS (ensemble)
    # ------------------------------------------------------------------
    {
        "name": "unconstrained",
        "ansatz_type": "global",
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with explicit 3|3|4 block structure
    # ------------------------------------------------------------------
    {
        "name": "3|3|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["3|3|4"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with explicit 4|3|3 block structure
    # ------------------------------------------------------------------
    {
        "name": "4|3|3",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|3|3"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 3|4|3 split:
    # ------------------------------------------------------------------
    {
        "name": "3|4|3",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["3|4|3"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 4|6 split:
    # ------------------------------------------------------------------
    {
        "name": "4|6",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|6"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 6|4 split:
    # ------------------------------------------------------------------
    {
        "name": "6|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["6|4"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 5|5 split:
    # ------------------------------------------------------------------
    {
        "name": "5|5",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["5|5"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 4|2|4 split:
    # ------------------------------------------------------------------
    {
        "name": "4|2|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|2|4"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 2|4|4 split:
    # ------------------------------------------------------------------
    {
        "name": "2|4|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["2|4|4"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 4|4|2 split:
    # ------------------------------------------------------------------
    {
        "name": "4|4|2",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|4|2"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 5|1|4 split:
    # ------------------------------------------------------------------
    {
        "name": "5|1|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["5|1|4"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 4|1|5 split:
    # ------------------------------------------------------------------
    {
        "name": "4|1|5",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|1|5"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 1|4|5 split:
    # ------------------------------------------------------------------
    {
        "name": "1|4|5",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["1|4|5"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 1|5|4 split:
    # ------------------------------------------------------------------
    {
        "name": "1|5|4",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["1|5|4"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 5|4|1 split:
    # ------------------------------------------------------------------
    {
        "name": "5|4|1",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["5|4|1"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 4|5|1 split:
    # ------------------------------------------------------------------
    {
        "name": "4|5|1",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["4|5|1"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 1|8|1 split:
    # ------------------------------------------------------------------
    {
        "name": "1|8|1",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["1|8|1"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

 

    # ------------------------------------------------------------------
    # SNNS with 3|7 split:
    # ------------------------------------------------------------------
    {
        "name": "3|7",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["3|7"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 7|3 split:
    # ------------------------------------------------------------------
    {
        "name": "7|3",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["7|3"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 2|2|2|2|2 split:
    # ------------------------------------------------------------------
    {
        "name": "2|2|2|2|2",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["2|2|2|2|2"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },

    # ------------------------------------------------------------------
    # SNNS with 1|1|...|1 split:
    # ------------------------------------------------------------------
    {
        "name": "1|1|1|1|1|1|1|1|1|1",
        "ansatz_type": "snns",
        "partition_mode": "explicit",
        "partitions": p10["1|1|1|1|1|1|1|1|1|1"],
        "state_type": "mixed",
        "mixed_method": "ensemble",
    },
]

CONFIG_LIST.append(cfg_Prod_mixed)
