import copy
import json
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from cli_input import read_line_or_exit
from config import CONFIG_3PLUS3, SIMULATION_NSIM, SIMULATION_SEED
from config_checker import validate_config
from prompts import WORKFLOW_BYE
from sim_progress import simulation_progress_bar
from sim_scenario_matrix import default_sim_scenarios_true_dlt

# Default true-DLT diagonal for 3+3 OC scenario matrices when config has no target_tox.
DEFAULT_3P3_SIM_TARGET_TOX: float = 0.33


def _config_with_3p3_sim_target_tox(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Deep copy and set target_tox for OC matrix generation (3+3 only)."""
    c = copy.deepcopy(cfg)
    if c.get("design") == "3plus3":
        c.setdefault("target_tox", float(DEFAULT_3P3_SIM_TARGET_TOX))
    return c


class ThreePlusThreeTrialEngine:
    """
    3+3 engine that:
    - does NOT simulate outcomes
    - accepts external cohort outcomes via step(tox_i)
    - keeps the original 3+3 decision logic unchanged
    """

    def __init__(self, config: Dict[str, Any]):

        required = ["design", "n_dose", "start_dose_idx", "cohort_size", "n_cohort"]
        missing = [k for k in required if k not in config]
        if missing:
            raise KeyError(f"Missing required config keys: {missing}")

        if config["design"] != "3plus3":
            raise ValueError("config['design'] must be '3plus3'")

        self.n_dose = int(config["n_dose"])
        if self.n_dose < 2:
            raise ValueError("n_dose must be >= 2")

        self.cohort_size = int(config["cohort_size"])

        if self.cohort_size != 3:
            raise ValueError("cohort_size must be 3 to keep original 3+3 logic unchanged")

        self.n_cohort = int(config["n_cohort"])
        if self.n_cohort < 1:
            raise ValueError("n_cohort must be >= 1")

        self.max_dose_index = self.n_dose - 1
        start_dose_level = int(config["start_dose_idx"])
        self.curr_dose_index = start_dose_level - 1
        if not (1 <= start_dose_level <= self.n_dose):
            raise ValueError("start_dose_idx out of range")

        self.dlt = np.zeros(self.n_dose, dtype=float)
        self.treatment_num = np.zeros(self.n_dose, dtype=float)

        self.flag_up = 0
        self.cohort_idx = 0
        self.stop = False

        # final result
        self.mtd_idx: Optional[int] = None
        self.stop_reason: str = ""

    # -------- terminal check --------
    def terminal_check(self) -> Tuple[bool, Optional[int], str]:
        """
        Returns:
          (should_stop, mtd_idx (internal) or None, reason)
        """

        # If de-escalated below dose 1 -> no safe dose
        if self.curr_dose_index < 0:
            return True, None, "Dose range is not reasonable: even dose 1 is overly toxic."

        # If escalated beyond top dose -> return top dose
        if self.curr_dose_index > self.max_dose_index:
            return True, self.max_dose_index, f"Reached above the highest dose; returning dose {self.max_dose_index + 1}."

        
        # if flag_up == 1 and treatment_num[curr]==6: return curr-1
        # elif flag_up == 0 and treatment_num[curr]==6: return curr
        if self.flag_up == 1 and self.treatment_num[self.curr_dose_index] == 6:
            mtd = self.curr_dose_index - 1
            if mtd < 0:
                return True, None, "Dose range is not reasonable: even dose 1 is overly toxic."
            return True, mtd, f"3+3 stop rule triggered; returning dose {mtd + 1}."

        if self.flag_up == 0 and self.treatment_num[self.curr_dose_index] == 6:
            return True, self.curr_dose_index, f"3+3 stop rule triggered; returning dose {self.curr_dose_index + 1}."

        return False, None, ""

    def _stop_with(self, mtd_idx: Optional[int], reason: str) -> Dict[str, Any]:
        self.stop = True
        self.mtd_idx = mtd_idx
        self.stop_reason = reason
        return {
            "stop": True,
            "reason": reason,
            "mtd_idx": None if mtd_idx is None else int(mtd_idx + 1),
            "mtd_dose": None if mtd_idx is None else int(mtd_idx + 1),
            "dose_curr_end": int(self.curr_dose_index + 1),
            "dlt": self.dlt.astype(int).tolist(),
            "treatment_num": self.treatment_num.astype(int).tolist(),
        }

    def step(self, tox_i: int) -> Dict[str, Any]:
        """
        Provide one cohort outcome (#DLTs) at current dose.

        If n_cohort is reached and not stopped, we stop and return the CURRENT dose.
        """
        if self.stop:
            return {"stop": True, "message": "Trial has already stopped.", "mtd_dose": None if self.mtd_idx is None else self.mtd_idx + 1}

        
        should_stop, mtd, reason = self.terminal_check()
        if should_stop:
            return self._stop_with(mtd, reason)

        tox_i = int(tox_i)
        if tox_i < 0 or tox_i > self.cohort_size:
            raise ValueError(f"tox_i must be between 0 and {self.cohort_size}.")

        treated_dose = int(self.curr_dose_index)
        self.cohort_idx += 1

        
        self.dlt[self.curr_dose_index] += tox_i
        self.treatment_num[self.curr_dose_index] += self.cohort_size

        curr_dlt = self.dlt[self.curr_dose_index]
        curr_treated = self.treatment_num[self.curr_dose_index]

        
        if curr_treated == 3:
            if curr_dlt == 0:
                self.curr_dose_index += 1
                self.flag_up = 1
            elif curr_dlt == 1:
                pass  # stay
            else:
                self.curr_dose_index -= 1
                self.flag_up = 0

        if curr_treated == 6:
            if curr_dlt <= 1:
                self.curr_dose_index += 1
                self.flag_up = 1
            elif curr_dlt == 2:
                mtd2 = self.curr_dose_index - 1
                if mtd2 < 0:
                    return self._stop_with(None, "Dose range is not reasonable: even dose 1 is overly toxic.")
                return self._stop_with(mtd2, f"3+3 stop rule triggered; returning dose {mtd2 + 1}.")
            else:
                self.curr_dose_index -= 1
                self.flag_up = 0

        
        should_stop2, mtd3, reason2 = self.terminal_check()
        if should_stop2:
            return self._stop_with(mtd3, reason2)

        
        if self.cohort_idx >= self.n_cohort:
            return self._stop_with(self.curr_dose_index, f"Reached n_cohort={self.n_cohort}; returning current dose {self.curr_dose_index + 1}.")

        return {
            "stop": False,
            "cohort_idx": int(self.cohort_idx),
            "treated_dose_idx": int(treated_dose + 1),
            "treated_dose": int(treated_dose + 1),
            "tox_i": int(tox_i),
            "recommend_next_dose_idx": int(self.curr_dose_index + 1),
            "recommend_next_dose": int(self.curr_dose_index + 1),
            "flag_up": int(self.flag_up),
            "dlt": self.dlt.astype(int).tolist(),
            "treatment_num": self.treatment_num.astype(int).tolist(),
        }


def run_3plus3(config: Dict[str, Any]) -> Optional[int]:
    """
    Interactive loop:
    - Ask user for tox_i each cohort
    - Stop when 3+3 stops, return mtd_dose or None
    """
    engine = ThreePlusThreeTrialEngine(config)

    print("=== 3+3 Interactive Trial (External DLT Inputs) ===")
    print(f"n_dose = {engine.n_dose} (dose levels are 1..{engine.n_dose})")
    print(f"start dose = {engine.curr_dose_index + 1}")
    print(f"n_cohort = {engine.n_cohort}, cohort_size = {engine.cohort_size}")
    print("---------------------------------------------------")

    while not engine.stop:
        
        should_stop, mtd, reason = engine.terminal_check()
        if should_stop:
            out = engine._stop_with(mtd, reason)
            print(json.dumps(out, indent=2))
            break

        s = read_line_or_exit(
            f"[Cohort {engine.cohort_idx + 1}/{engine.n_cohort}] "
            f"Treated dose={engine.curr_dose_index + 1}. Enter #DLTs (0-3): "
        )
        if s is None:
            print(WORKFLOW_BYE)
            return None

        try:
            tox_i = int(s)
        except Exception:
            print("Invalid input. Please enter an integer 0..3.")
            continue

        out = engine.step(tox_i)
        print(json.dumps(out, indent=2))

    return None if engine.mtd_idx is None else engine.mtd_idx + 1


# ============================================================
# Operating-characteristics simulation (multi-scenario table)
# ============================================================
# Defaults: ``config.CONFIG_3PLUS3`` + ``default_sim_scenarios_true_dlt``.

DEFAULT_3P3_SIMULATION_CONFIG: Dict[str, Any] = copy.deepcopy(CONFIG_3PLUS3)
THREE_PLUS_THREE_SIMULATION_CONFIG: Dict[str, Any] = copy.deepcopy(
    DEFAULT_3P3_SIMULATION_CONFIG
)

SIMULATION_LAST_RESULT: Optional[Dict[str, Any]] = None


def _simulate_one_3p3_trial(
    true_dlt: np.ndarray,
    config: Dict[str, Any],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    engine = ThreePlusThreeTrialEngine(copy.deepcopy(config))
    p_true = np.asarray(true_dlt, dtype=float)
    guard = 0
    guard_max = int(config["n_cohort"]) * 20

    while not engine.stop:
        guard += 1
        if guard > guard_max:
            raise RuntimeError("3+3 simulation exceeded iteration guard; check config.")

        should_stop, mtd, reason = engine.terminal_check()
        if should_stop:
            engine._stop_with(mtd, reason)
            break

        d = int(engine.curr_dose_index)
        if d < 0 or d >= engine.n_dose:
            break

        tox_i = int(rng.binomial(engine.cohort_size, float(p_true[d])))
        engine.step(tox_i)

    n_by_dose = engine.treatment_num.astype(int)
    total_n = int(np.sum(n_by_dose))
    mtd_idx = engine.mtd_idx
    early = engine.stop and mtd_idx is None
    return {
        "early_stop_no_mtd": early,
        "selected_idx": None if mtd_idx is None else int(mtd_idx + 1),
        "n_by_dose": n_by_dose,
        "total_n": total_n,
    }


def run_3plus3_simulations(
    scenarios_true_dlt: Optional[Union[np.ndarray, List[List[float]]]] = None,
    nsim: Optional[int] = None,
    seed: Optional[int] = None,
    trial_config: Optional[Dict[str, Any]] = None,
    n_dose: Optional[int] = None,
    target_tox: Optional[float] = None,
    *,
    show_progress: bool = True,
    store_result: bool = True,
) -> Dict[str, Any]:
    global SIMULATION_LAST_RESULT

    cfg = copy.deepcopy(THREE_PLUS_THREE_SIMULATION_CONFIG if trial_config is None else trial_config)
    if n_dose is not None:
        cfg["n_dose"] = int(n_dose)
    # OC matrix diagonal: optional override; else fixed default (not part of validated trial schema).
    if target_tox is not None:
        cfg["target_tox"] = float(target_tox)
    else:
        cfg.setdefault("target_tox", float(DEFAULT_3P3_SIM_TARGET_TOX))

    K = int(cfg["n_dose"])

    ok, v_errors, _ = validate_config(cfg)
    if not ok:
        raise ValueError(
            "trial_config failed validate_config:\n- " + "\n- ".join(v_errors)
        )

    if scenarios_true_dlt is None:
        scen = default_sim_scenarios_true_dlt(cfg)
    else:
        scen = np.asarray(scenarios_true_dlt, dtype=float)

    if scen.ndim != 2:
        raise ValueError("scenarios_true_dlt must be a 2D array (n_scenarios x n_doses).")
    n_scen, K2 = scen.shape

    nsim_eff = SIMULATION_NSIM if nsim is None else int(nsim)
    seed_eff = SIMULATION_SEED if seed is None else int(seed)

    if K2 != K:
        raise ValueError(
            f"Number of doses in scenarios ({K2}) must match config n_dose ({K})."
        )

    rng = np.random.default_rng(seed_eff)
    scenario_rows: List[Dict[str, Any]] = []

    total_trials = int(n_scen * nsim_eff)
    with simulation_progress_bar(
        total_trials,
        "3+3 OC",
        enabled=show_progress,
    ) as pbar:
        for s in range(n_scen):
            early_count = 0
            sel_counts = np.zeros(K, dtype=int)
            n_matrix = np.zeros((nsim_eff, K), dtype=float)

            for i in range(nsim_eff):
                out = _simulate_one_3p3_trial(scen[s], cfg, rng)
                n_matrix[i, :] = out["n_by_dose"]
                if out["early_stop_no_mtd"]:
                    early_count += 1
                elif out["selected_idx"] is not None:
                    sel_counts[int(out["selected_idx"]) - 1] += 1
                pbar.update(1)

            totals = np.maximum(n_matrix.sum(axis=1, keepdims=True), 1.0)
            pct_pts = (100.0 * np.mean(n_matrix / totals, axis=0)).tolist()

            scenario_rows.append(
                {
                    "scenario_index": int(s + 1),
                    "true_dlt": scen[s].tolist(),
                    "pct_early_stop": float(100.0 * early_count / nsim_eff),
                    "mean_n_patients": float(np.mean(n_matrix.sum(axis=1))),
                    "selection_pct": (100.0 * sel_counts / nsim_eff).tolist(),
                    "pct_pts_treated_mean": pct_pts,
                }
            )

    result: Dict[str, Any] = {
        "design": "3plus3",
        "nsim": nsim_eff,
        "seed": seed_eff,
        "n_scenarios": n_scen,
        "n_doses": K,
        "scenarios_true_dlt": scen.tolist(),
        "trial_config": copy.deepcopy(cfg),
        "rows": scenario_rows,
    }
    if store_result:
        SIMULATION_LAST_RESULT = result
    return result


def print_3plus3_simulation_table(result: Optional[Dict[str, Any]] = None) -> None:
    r = SIMULATION_LAST_RESULT if result is None else result
    if r is None:
        print("No simulation result; run run_3plus3_simulations() first.")
        return
    print(f"=== 3+3 operating characteristics (nsim={r['nsim']}, seed={r['seed']}) ===")
    for row in r["rows"]:
        si = row["scenario_index"]
        print(f"\n--- Scenario {si} ---")
        td = row["true_dlt"]
        print("True DLT rate   " + "  ".join(f"{x:>6.2f}" for x in td))
        print("Selection %     " + "  ".join(f"{x:>6.1f}" for x in row["selection_pct"]))
        print("% Pts treated   " + "  ".join(f"{x:>6.1f}" for x in row["pct_pts_treated_mean"]))
        print(
            f"N patients (mean) = {row['mean_n_patients']:.2f}   "
            f"% early stop = {row['pct_early_stop']:.1f}"
        )


if __name__ == "__main__":
    run_3plus3_simulations()
    print_3plus3_simulation_table()

