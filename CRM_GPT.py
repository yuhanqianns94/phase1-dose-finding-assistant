import copy
import json
import time
from typing import Any, Dict, List, Optional, Union

import numpy as np
from scipy.integrate import quad

from cli_input import read_line_or_exit
from config import CONFIG_CRM, SIMULATION_NSIM, SIMULATION_SEED
from config_checker import validate_config
from prompts import WORKFLOW_BYE
from sim_progress import simulation_progress_bar
from sim_scenario_matrix import default_crm_skeleton_for_n, default_sim_scenarios_true_dlt



def parse_bool(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        s = x.strip().lower()
        if s == "true":
            return True
        if s == "false":
            return False
    raise ValueError(f"Cannot parse boolean from: {x!r}")




def Power_Function(a: float, p: float) -> float:
    """CRM mapping: pi(a) = p ** exp(a)."""
    return p ** np.exp(a)


def Likelihood_Function(a: float, p: np.ndarray, y: np.ndarray, n: np.ndarray) -> float:
    """Aggregated binomial likelihood across doses."""
    likelihood = 1.0
    for j in range(len(p)):
        pi = Power_Function(a, p[j])
        likelihood *= (pi ** y[j]) * ((1.0 - pi) ** (n[j] - y[j]))
    return likelihood


def prior_distribution(a: float, mean: float, sd: float) -> float:
    """Normal prior density for a (up to a constant): a ~ Normal(mean, sd^2)."""
    return np.exp(-(a - mean) ** 2 / (2 * sd ** 2))


def posterior(a: float, p: np.ndarray, y: np.ndarray, n: np.ndarray, prior_mean: float, prior_sd: float) -> float:
    """Unnormalized posterior: prior(a) * likelihood(a)."""
    return prior_distribution(a, mean=prior_mean, sd=prior_sd) * Likelihood_Function(a, p, y, n)


def Marginal_Likelihood(p: np.ndarray, y: np.ndarray, n: np.ndarray, prior_mean: float, prior_sd: float) -> float:
    """
    Posterior normalizing constant m = ∫ posterior(a) da.

    Note: Integration bounds are engineering constants; not part of config.
    """
    marginal, _ = quad(posterior, -10, 10, args=(p, y, n, prior_mean, prior_sd))
    return marginal


def posterior_mean(p: np.ndarray, y: np.ndarray, n: np.ndarray, prior_mean: float, prior_sd: float) -> np.ndarray:
    """
    Posterior mean toxicity probability for each dose:
        p_hat[i] = E[ pi_i(a) | data ].
    """
    p_hat = np.zeros(len(p))
    m = Marginal_Likelihood(p, y, n, prior_mean=prior_mean, prior_sd=prior_sd)

    for i in range(len(p)):
        def integrand(a):
            return Power_Function(a, p[i]) * posterior(a, p, y, n, prior_mean, prior_sd)

        val, _ = quad(integrand, -10, 10)
        p_hat[i] = val / m

    return p_hat


def choose_next_dose_closest(p_hat: np.ndarray, target_tox: float) -> int:
    """Choose dose index minimizing |p_hat - target_tox|."""
    return int(np.argmin(np.abs(p_hat - target_tox)))


def p_overtox_prob(p: np.ndarray, y: np.ndarray, n: np.ndarray, target_tox: float, prior_mean: float, prior_sd: float) -> float:
    """
    Early stopping quantity:
        Pr(pi_1 > target_tox | data),
    where pi_1(a) = p[0] ** exp(a).

    pi_1(a) > target_tox <=> a < c,
    c = log( log(target_tox) / log(p[0]) ).
    """
    marginal, _ = quad(posterior, -10, 10, args=(p, y, n, prior_mean, prior_sd))
    c = np.log(np.log(target_tox) / np.log(p[0]))
    num, _ = quad(posterior, -np.inf, c, args=(p, y, n, prior_mean, prior_sd))
    return num / marginal


# ============================================================
# Cohort-by-cohort engine 
# ============================================================

class CRMTrialEngine:
    """
    Stateful CRM trial engine driven entirely by the provided config.

    Per-cohort update logic (unchanged):
      1) Update y and n at current dose
      2) Compute p_hat
      3) If early stop enabled: compute p_overtox; stop if p_overtox > toxstop
      4) Choose dose_best = argmin |p_hat - target|
      5) Move dose_curr toward dose_best by at most max_step
    """

    def __init__(self, config: dict):
        self.P = np.asarray(config["dose"]["skeleton"], dtype=float)
        self.K = len(self.P)

        self.target_tox = float(config["target_tox"])
        start_dose_level = int(config["dose"]["start_dose_idx"])
        if not (1 <= start_dose_level <= self.K):
            raise ValueError("dose.start_dose_idx out of range.")
        self.dose_curr = start_dose_level - 1

        self.max_step = int(config["decision"]["max_step"])

        self.early_stop_enabled = parse_bool(config["early_stop"]["enabled"])
        if self.early_stop_enabled:
            self.toxstop = float(config["early_stop"]["toxstop"])
        else:
            self.toxstop = None

        self.prior_mean = float(config["bayes"]["prior"]["mean"])
        self.prior_sd = float(config["bayes"]["prior"]["sd"])

        self.cohort_size = int(config["cohort"]["cohort_size"])
        self.ncohort = int(config["cohort"]["ncohort"])

        self.max_dose = self.K - 1

        self.y = np.zeros(self.K, dtype=float)
        self.n = np.zeros(self.K, dtype=float)

        self.cohort_idx = 0
        self.stop = False

        self.p_hat = None
        self.p_overtox = None
        self.dose_best_idx = None

    def step(self, tox_i: int) -> dict:
        """
        Process one cohort outcome tox_i (#DLTs in this cohort).
        """
        if self.stop:
            return {"stop": True, "message": "Trial has already stopped."}

        tox_i = int(tox_i)
        treated_dose = int(self.dose_curr)
        self.cohort_idx += 1

        # (1) Update aggregated counts
        self.y[self.dose_curr] += tox_i
        self.n[self.dose_curr] += self.cohort_size

        # (2) Posterior mean
        self.p_hat = posterior_mean(
            self.P, self.y, self.n,
            prior_mean=self.prior_mean,
            prior_sd=self.prior_sd
        )

        # (3) Early stop check
        self.p_overtox = None
        if self.early_stop_enabled:
            self.p_overtox = p_overtox_prob(
                self.P, self.y, self.n,
                target_tox=self.target_tox,
                prior_mean=self.prior_mean,
                prior_sd=self.prior_sd
            )
            if self.p_overtox > self.toxstop:
                self.stop = True
                self.dose_best_idx = None
                return {
                    "cohort_idx": int(self.cohort_idx),
                    "treated_dose_idx": int(treated_dose + 1),
                    "tox_i": int(tox_i),
                    "stop": True,
                    "p_overtox": float(self.p_overtox),
                    "toxstop": float(self.toxstop),
                    "p_hat": self.p_hat.copy(),
                    "y": self.y.copy(),
                    "n": self.n.copy(),
                    "dose_best_idx": None,
                    "recommend_next_dose_idx": None,
                    "dose_curr_end": int(self.dose_curr + 1),
                }

        # (4) Choose best dose
        self.dose_best_idx = choose_next_dose_closest(self.p_hat, self.target_tox)

        # (5) Move by at most max_step toward dose_best
        if self.dose_best_idx > self.dose_curr and self.dose_curr != self.max_dose:
            step = min(self.max_step, self.dose_best_idx - self.dose_curr)
            self.dose_curr = min(self.max_dose, self.dose_curr + step)
        elif self.dose_best_idx < self.dose_curr and self.dose_curr != 0:
            step = min(self.max_step, self.dose_curr - self.dose_best_idx)
            self.dose_curr = max(0, self.dose_curr - step)

        if self.early_stop_enabled:
            return {
                "cohort_idx": int(self.cohort_idx),
                "treated_dose_idx": int(treated_dose + 1),
                "tox_i": int(tox_i),
                "stop": False,
                "p_overtox": None if self.p_overtox is None else float(self.p_overtox),
                "toxstop": float(self.toxstop),
                "p_hat": self.p_hat.copy(),
                "y": self.y.copy(),
                "n": self.n.copy(),
                "dose_best_idx": int(self.dose_best_idx + 1),
                "recommend_next_dose_idx": int(self.dose_curr + 1),
                "dose_curr_end": int(self.dose_curr + 1),
            }
        else:
            return {
                "cohort_idx": int(self.cohort_idx),
                "treated_dose_idx": int(treated_dose + 1),
                "tox_i": int(tox_i),
                "stop": False,
                "p_overtox": None if self.p_overtox is None else float(self.p_overtox),
                "toxstop": self.toxstop,
                "p_hat": self.p_hat.copy(),
                "y": self.y.copy(),
                "n": self.n.copy(),
                "dose_best_idx": int(self.dose_best_idx + 1),
                "recommend_next_dose_idx": int(self.dose_curr + 1),
                "dose_curr_end": int(self.dose_curr + 1),
            }

    def get_state(self) -> dict:
        """Export current state as a JSON-serializable dict."""
        return {
            "dose_curr": int(self.dose_curr + 1),
            "cohort_idx": int(self.cohort_idx),
            "stop": bool(self.stop),
            "y": self.y.astype(int).tolist(),
            "n": self.n.astype(int).tolist(),
        }

    def final_recommendation(self):
        """
        Final recommendation when the trial ends without early stop:
            argmin |p_hat - target|.
        """
        if self.p_hat is None:
            return None
        return int(np.argmin(np.abs(self.p_hat - self.target_tox)))


# ============================================================
# CLI: ask user until all cohorts finish (or early stop triggers)
# ============================================================

def run_CRM(config: dict):
    """
    Initialize from config, repeatedly ask the user for cohort outcomes until:
      - all planned cohorts are processed (config['cohort']['ncohort']), or
      - early stopping triggers.
    """
    engine = CRMTrialEngine(config)

    print("=== CRM Interactive Trial ===")
    print(f"K = {engine.K} doses")
    print(f"Skeleton P = {engine.P}")
    print(f"Start dose = {engine.dose_curr + 1}")
    print(f"Cohort size = {engine.cohort_size}, planned ncohort = {engine.ncohort}")
    print(f"Target tox = {engine.target_tox}, max_step = {engine.max_step}")
    print(f"Early stop enabled = {engine.early_stop_enabled}, toxstop = {engine.toxstop}")
    print(f"Prior mean = {engine.prior_mean}, sd = {engine.prior_sd}")
    print("----------------------------------")

    t0 = time.perf_counter()

    for c in range(1, engine.ncohort + 1):
        if engine.stop:
            break

        # Ask for the current cohort outcome
        while True:
            s = read_line_or_exit(
                f"[Cohort {c}/{engine.ncohort}] Treated dose = {engine.dose_curr + 1}. "
                f"Enter #DLTs (0-{engine.cohort_size}): "
            )
            if s is None:
                print(WORKFLOW_BYE)
                return
            try:
                tox_i = int(s)
                if tox_i < 0 or tox_i > engine.cohort_size:
                    raise ValueError
                break
            except Exception:
                print(f"Invalid input. Please enter an integer between 0 and {engine.cohort_size}.")

        out = engine.step(tox_i)

        print("\n--- Update Results ---")
        print(json.dumps(_json_safe(out), indent=2))

        if out.get("stop", False):
            print("\n*** EARLY STOP TRIGGERED ***")
            break

        print("----------------------------------")

    t1 = time.perf_counter()

    # End summary
    print("\n=== Trial End Summary ===")
    print(f"Processed cohorts = {engine.cohort_idx}/{engine.ncohort}")
    print(f"Stopped early = {engine.stop}")
    if not engine.stop:
        final_rec = engine.final_recommendation()
        print(f"Final recommended dose = {final_rec + 1}")
    print("Final state:")
    print(json.dumps(engine.get_state(), indent=2))
    print(f"Elapsed time = {t1 - t0:.4f} seconds")


def _json_safe(d: dict) -> dict:
    """Convert numpy arrays inside d into JSON-safe types."""
    out = {}
    for k, v in d.items():
        out[k] = v.tolist() if isinstance(v, np.ndarray) else v
    return out


# ============================================================
# Operating-characteristics simulation (multi-scenario table)
# ============================================================
# Defaults: trial layout from ``config.CONFIG_CRM``; true-DLT grid from
# ``sim_scenario_matrix.default_sim_scenarios_true_dlt``.

DEFAULT_CRM_SIMULATION_CONFIG: Dict[str, Any] = copy.deepcopy(CONFIG_CRM)
CRM_SIMULATION_CONFIG: Dict[str, Any] = copy.deepcopy(DEFAULT_CRM_SIMULATION_CONFIG)

SIMULATION_LAST_RESULT: Optional[Dict[str, Any]] = None


def _simulate_one_crm_trial(
    true_dlt: np.ndarray,
    config: Dict[str, Any],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """One independent CRM trial; true_dlt[j] = true toxicity rate at dose j."""
    engine = CRMTrialEngine(copy.deepcopy(config))
    p_true = np.asarray(true_dlt, dtype=float)
    last_out: Optional[Dict[str, Any]] = None

    while engine.cohort_idx < engine.ncohort and not engine.stop:
        d = int(engine.dose_curr)
        tox_i = int(rng.binomial(engine.cohort_size, float(p_true[d])))
        last_out = engine.step(tox_i)
        if last_out.get("stop"):
            break

    n_by_dose = engine.n.astype(int)
    total_n = int(np.sum(n_by_dose))

    early_tox = bool(
        last_out is not None
        and last_out.get("stop")
        and last_out.get("dose_best_idx") is None
    )
    if early_tox:
        selected = None
    else:
        selected = engine.final_recommendation() + 1

    return {
        "early_tox_stop": early_tox,
        "selected_idx": selected,
        "n_by_dose": n_by_dose,
        "total_n": total_n,
    }


def run_crm_simulations(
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
    """
    Run nsim trials per scenario; summarize selection %, % patients per dose,
    mean sample size, and % early (toxicity) stopping.

    When ``scenarios_true_dlt`` is None, builds an (K x K) matrix with
    ``target_tox`` on the diagonal (K = len(skeleton), or ``n_dose`` if given).

    Uses the same cohort-wise Binomial simulation idea as ``CRM_Modi_Yuhan.trial_randomtox``.
    """
    global SIMULATION_LAST_RESULT

    cfg = copy.deepcopy(CRM_SIMULATION_CONFIG if trial_config is None else trial_config)
    if target_tox is not None:
        cfg["target_tox"] = float(target_tox)
    if n_dose is not None:
        cfg["dose"]["skeleton"] = default_crm_skeleton_for_n(
            int(n_dose), float(cfg["target_tox"])
        )

    ok, v_errors, _ = validate_config(cfg)
    if not ok:
        raise ValueError(
            "trial_config failed validate_config:\n- " + "\n- ".join(v_errors)
        )

    sk = np.asarray(cfg["dose"]["skeleton"], dtype=float)
    K = len(sk)

    if scenarios_true_dlt is None:
        scen = default_sim_scenarios_true_dlt(cfg)
    else:
        scen = np.asarray(scenarios_true_dlt, dtype=float)

    if scen.ndim != 2:
        raise ValueError("scenarios_true_dlt must be a 2D array (n_scenarios x n_doses).")
    n_scen, K2 = scen.shape
    if K2 != K:
        raise ValueError(
            f"Number of doses in scenarios ({K2}) must match len(dose.skeleton) ({K})."
        )

    nsim_eff = SIMULATION_NSIM if nsim is None else int(nsim)
    seed_eff = SIMULATION_SEED if seed is None else int(seed)

    rng = np.random.default_rng(seed_eff)
    scenario_rows: List[Dict[str, Any]] = []

    total_trials = int(n_scen * nsim_eff)
    with simulation_progress_bar(
        total_trials,
        "CRM OC",
        enabled=show_progress,
    ) as pbar:
        for s in range(n_scen):
            early_count = 0
            sel_counts = np.zeros(K, dtype=int)
            n_matrix = np.zeros((nsim_eff, K), dtype=float)

            for i in range(nsim_eff):
                out = _simulate_one_crm_trial(scen[s], cfg, rng)
                n_matrix[i, :] = out["n_by_dose"]
                if out["early_tox_stop"]:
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
        "design": "CRM",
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


def print_crm_simulation_table(result: Optional[Dict[str, Any]] = None) -> None:
    """Pretty-print OC summary (similar layout to standard dose-finding tables)."""
    r = SIMULATION_LAST_RESULT if result is None else result
    if r is None:
        print("No simulation result; run run_crm_simulations() first.")
        return
    print(f"=== CRM operating characteristics (nsim={r['nsim']}, seed={r['seed']}) ===")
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
    run_crm_simulations()
    print_crm_simulation_table()
