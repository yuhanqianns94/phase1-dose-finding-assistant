import os

# OC simulation: square true-DLT grids (K = n_dose or len(skeleton), diagonal = target_tox)
# via ``sim_scenario_matrix.default_sim_scenarios_true_dlt(config)`` or
# ``build_sim_scenarios_true_dlt(K, target_tox)`` for any K >= 2.
# 3+3 trial configs omit target_tox; OC uses ``three_plus_three_GPT.DEFAULT_3P3_SIM_TARGET_TOX``.

# If False: after trial CONFIG validates, skip the OC console/LLM step (no user interaction)
# and go straight to saving config for the interactive trial. Override with env RUN_OC_SIMULATION=0|false|no|off.
def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


# Default when env is unset — set ``_RUN_OC_SIMULATION_DEFAULT`` to False to skip OC without env.
_RUN_OC_SIMULATION_DEFAULT = True
RUN_OC_SIMULATION = _env_bool("RUN_OC_SIMULATION", default=_RUN_OC_SIMULATION_DEFAULT)

SIMULATION_NSIM = 10000
SIMULATION_SEED = 9

CONFIG_CRM = {
    "design": "CRM",
    "dose": {
        "skeleton": [0.1, 0.2, 0.3, 0.4, 0.5],
        "start_dose_idx": 1,
    },
    "target_tox": 0.3,
    "decision": {
        "max_step": 1
    },
    "early_stop": {
        "enabled": True,
        "toxstop": 0.95
    },
    "bayes": {
        "prior": {"mean": 0.0, "sd": 1.34},
    },
    "cohort": {
        "cohort_size": 3,
        "ncohort": 10
    }
}


CONFIG_3PLUS3 = {
    "design": "3plus3",
    "n_dose": 5,
    "start_dose_idx": 1,
    "cohort_size": 3,
    "n_cohort": 7,
}


CONFIG_BOIN = {
    "design": "BOIN",
    "dose": {
        "n_dose": 6,
        "start_dose_idx": 2
    },
    "cohort": {
        "cohort_size": 4,
        "ncohort": 12
    },
    "stop_rule": {
        "enabled": True,
        "m": 12
    },
    "target_tox": 0.35,
    "boin": {
        "use_default_boundaries": True,
        "phi1": None,
        "phi2": None,
        "modify_1_3_deesc_to_stay": False,
        "accelerated_titration": {
            "enabled": True,
            "cap_dose_level": 5
        },
        "overdose_control": {
            "cutoff": 0.95,
            "check_lowest_dose": True,
            "lowest_dose_delta": 0.03,
            "check_final_mtd_deesc_bound": True
        },
        "select_mtd": {
            "use_isotonic": True
        }
    }
}