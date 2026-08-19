import copy
import json
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.stats import beta

from cli_input import read_line_or_exit
from config import CONFIG_BOIN, SIMULATION_NSIM, SIMULATION_SEED
from config_checker import validate_config
from prompts import WORKFLOW_BYE
from sim_progress import simulation_progress_bar
from sim_scenario_matrix import default_sim_scenarios_true_dlt


def parse_bool(x):
    """Parse strict booleans from Python bool or JSON-like strings."""
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        s = x.strip().lower()
        if s == "true":
            return True
        if s == "false":
            return False
    raise ValueError(f"Cannot parse boolean from: {x!r}")


def _validate_probability(name: str, x: float) -> float:
    """Validate that x is a probability strictly inside (0, 1)."""
    x = float(x)
    if not (0.0 < x < 1.0):
        raise ValueError(f"{name} must be in (0, 1), got {x}.")
    return x


def _validate_probability_closed_right(name: str, x: float) -> float:
    """Validate that x is a probability in (0, 1]."""
    x = float(x)
    if not (0.0 < x <= 1.0):
        raise ValueError(f"{name} must be in (0, 1], got {x}.")
    return x


def compute_boin_boundaries(
    target_tox: float,
    phi1: Optional[float] = None,
    phi2: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """
    Compute local BOIN escalation / de-escalation boundaries.

    Default calibration follows the BOIN recommendation:
        phi1 = 0.6 * target_tox
        phi2 = 1.4 * target_tox

    Returns
    -------
    (lambda_e, lambda_d, phi1, phi2)
        lambda_e: escalate if observed rate <= lambda_e
        lambda_d: de-escalate if observed rate >= lambda_d
    """
    target_tox = _validate_probability("target_tox", target_tox)

    if phi1 is None:
        phi1 = 0.6 * target_tox
    if phi2 is None:
        phi2 = 1.4 * target_tox

    phi1 = _validate_probability("phi1", phi1)
    phi2 = _validate_probability("phi2", phi2)

    if not (phi1 < target_tox < phi2):
        raise ValueError(
            f"BOIN requires phi1 < target_tox < phi2, got phi1={phi1}, "
            f"target_tox={target_tox}, phi2={phi2}."
        )

    lambda_e = np.log((1.0 - phi1) / (1.0 - target_tox)) / np.log(
        (target_tox * (1.0 - phi1)) / (phi1 * (1.0 - target_tox))
    )
    lambda_d = np.log((1.0 - target_tox) / (1.0 - phi2)) / np.log(
        (phi2 * (1.0 - target_tox)) / (target_tox * (1.0 - phi2))
    )

    return float(lambda_e), float(lambda_d), float(phi1), float(phi2)


def posterior_overtox_prob(
    y: int,
    n: int,
    target_tox: float,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
) -> float:
    """
    Compute Pr(p > target_tox | y, n) under Beta-Binomial updating.

    Prior:
        p ~ Beta(prior_a, prior_b)
    Posterior:
        p | y, n ~ Beta(prior_a + y, prior_b + n - y)
    """
    target_tox = _validate_probability("target_tox", target_tox)
    if n < 0 or y < 0 or y > n:
        raise ValueError(f"Need 0 <= y <= n, got y={y}, n={n}.")

    post_a = prior_a + y
    post_b = prior_b + n - y
    return float(1.0 - beta.cdf(target_tox, post_a, post_b))


def isotonic_regression(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Weighted pooled-adjacent-violators algorithm (PAVA).
    """
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)

    if y.ndim != 1 or w.ndim != 1 or len(y) != len(w):
        raise ValueError("y and w must be 1D arrays of the same length.")

    blocks: List[Dict[str, Any]] = []
    for i in range(len(y)):
        wi = float(w[i])
        yi = float(y[i])

        if wi <= 0:
            wi = 1e-12

        blocks.append({"sum_w": wi, "sum_yw": wi * yi, "start": i, "end": i})

        while len(blocks) >= 2:
            b2 = blocks[-1]
            b1 = blocks[-2]
            mean1 = b1["sum_yw"] / b1["sum_w"]
            mean2 = b2["sum_yw"] / b2["sum_w"]
            if mean1 <= mean2 + 1e-15:
                break
            merged = {
                "sum_w": b1["sum_w"] + b2["sum_w"],
                "sum_yw": b1["sum_yw"] + b2["sum_yw"],
                "start": b1["start"],
                "end": b2["end"],
            }
            blocks.pop()
            blocks.pop()
            blocks.append(merged)

    out = np.zeros(len(y), dtype=float)
    for block in blocks:
        mean = block["sum_yw"] / block["sum_w"]
        out[block["start"]: block["end"] + 1] = mean
    return out


def choose_mtd_from_isotonic(
    y: np.ndarray,
    n: np.ndarray,
    target_tox: float,
    admissible_mask: Optional[np.ndarray] = None,
    upper_bound: Optional[float] = None,
) -> Optional[int]:
    """
    Choose the final MTD using isotonic regression on observed toxicity rates.

    Rule
    ----
    - Compute observed rates p_hat_j = y_j / n_j for tried doses.
    - Apply PAVA with weights n_j.
    - Keep only admissible tried doses.
    - If upper_bound is not None, require isotonic estimate <= upper_bound.
    - Select the admissible dose whose isotonic estimate is closest to target_tox.
    - Tie break:
        * if tied estimate < target, choose the highest tied dose
        * if tied estimate > target, choose the lowest tied dose
        * if exactly equal, choose the highest tied dose
    """
    y = np.asarray(y, dtype=float)
    n = np.asarray(n, dtype=float)

    if len(y) == 0:
        return None

    with np.errstate(divide="ignore", invalid="ignore"):
        p_obs = np.divide(y, n, out=np.zeros_like(y, dtype=float), where=n > 0)

    p_tilde = isotonic_regression(p_obs, n)

    if admissible_mask is None:
        admissible_mask = np.ones(len(y), dtype=bool)
    else:
        admissible_mask = np.asarray(admissible_mask, dtype=bool)

    tried_mask = n > 0
    candidate_mask = admissible_mask & tried_mask

    if upper_bound is not None:
        candidate_mask = candidate_mask & (p_tilde <= upper_bound + 1e-12)

    if not np.any(candidate_mask):
        return None

    diffs = np.abs(p_tilde - target_tox)
    best_diff = np.min(diffs[candidate_mask])
    tied = np.where(candidate_mask & (np.abs(diffs - best_diff) <= 1e-12))[0]

    if len(tied) == 1:
        return int(tied[0])

    tied_vals = p_tilde[tied]
    if np.all(tied_vals < target_tox):
        return int(np.max(tied))
    if np.all(tied_vals > target_tox):
        return int(np.min(tied))
    if np.any(np.isclose(tied_vals, target_tox)):
        exact = tied[np.isclose(tied_vals, target_tox)]
        return int(np.max(exact))

    return int(np.max(tied))


class BOINTrialEngine:
    """
    Stateful BOIN trial engine aligned more closely with the BOIN platform UI.

    Supported config schema
    -----------------------
    {
      "design": "BOIN",
      "dose": {
        "n_dose": 5,
        "start_dose_idx": 1
      },
      "cohort": {
        "cohort_size": 3,
        "ncohort": 10
      },
      "stop_rule": {
        "enabled": true,
        "m": 12
      },
      "target_tox": 0.25,
      "boin": {
        "use_default_boundaries": true,
        "phi1": null,
        "phi2": null,
        "modify_1_3_deesc_to_stay": false,
        "overdose_control": {
          "cutoff": 0.95,
          "check_lowest_dose": false,
          "lowest_dose_delta": 0.05,
          "check_final_mtd_deesc_bound": false
        },
        "select_mtd": {
          "use_isotonic": true
        }
      }
    }

    Notes
    -----
    - start_dose_idx is interpreted as a dose level (1..K).
    - If use_default_boundaries = True, phi1 / phi2 are ignored and replaced by
      0.6 * target_tox and 1.4 * target_tox.
    - Dose skipping is not allowed.
    """

    def __init__(self, config: Dict[str, Any]):
        if config.get("design") != "BOIN":
            raise ValueError("config['design'] must be 'BOIN'.")

        self.K = int(config["dose"]["n_dose"])
        if self.K < 2:
            raise ValueError("dose.n_dose must be >= 2.")

        self.target_tox = _validate_probability("target_tox", config["target_tox"])

        start_dose_level = int(config["dose"]["start_dose_idx"])
        if not (1 <= start_dose_level <= self.K):
            raise ValueError("dose.start_dose_idx out of range.")
        self.dose_curr = start_dose_level - 1

        self.cohort_size = int(config["cohort"]["cohort_size"])
        self.ncohort = int(config["cohort"]["ncohort"])
        if self.cohort_size < 1:
            raise ValueError("cohort.cohort_size must be >= 1.")
        if self.ncohort < 1:
            raise ValueError("cohort.ncohort must be >= 1.")

        stop_rule_cfg = config.get("stop_rule", {})
        stop_enabled_raw = stop_rule_cfg.get("enabled")
        self.stop_rule_enabled = True if stop_enabled_raw is None else parse_bool(stop_enabled_raw)
        self.stop_rule_m = int(stop_rule_cfg.get("m", 12))
        if self.stop_rule_m < self.cohort_size:
            raise ValueError("stop_rule.m should be >= cohort_size.")

        boin_cfg = config.get("boin", {})
        use_default_raw = boin_cfg.get("use_default_boundaries")
        self.use_default_boundaries = True if use_default_raw is None else parse_bool(use_default_raw)

        if self.use_default_boundaries:
            phi1 = None
            phi2 = None
        else:
            phi1 = boin_cfg.get("phi1")
            phi2 = boin_cfg.get("phi2")
            if phi1 is None or phi2 is None:
                raise ValueError(
                    "When boin.use_default_boundaries is false, boin.phi1 and boin.phi2 must be provided."
                )

        self.lambda_e, self.lambda_d, self.phi1, self.phi2 = compute_boin_boundaries(
            target_tox=self.target_tox,
            phi1=phi1,
            phi2=phi2,
        )

        mod_13_raw = boin_cfg.get("modify_1_3_deesc_to_stay")
        self.modify_1_3_deesc_to_stay = False if mod_13_raw is None else parse_bool(mod_13_raw)

        accel_cfg = boin_cfg.get("accelerated_titration", {})
        accel_enabled_raw = accel_cfg.get("enabled")
        self.accelerated_titration_enabled = (
            False if accel_enabled_raw is None else parse_bool(accel_enabled_raw)
        )

        cap_level_raw = accel_cfg.get("cap_dose_level")
        if self.accelerated_titration_enabled:
            if cap_level_raw is None:
                raise ValueError(
                    "boin.accelerated_titration.cap_dose_level must be provided "
                    "when accelerated titration is enabled."
                )
            self.accelerated_titration_cap_level = int(cap_level_raw)
        else:
            self.accelerated_titration_cap_level = (
                self.K if cap_level_raw is None else int(cap_level_raw)
            )

        if not (1 <= self.accelerated_titration_cap_level <= self.K):
            raise ValueError(
                f"boin.accelerated_titration.cap_dose_level must be between 1 and {self.K}."
            )

        if self.accelerated_titration_cap_level < self.dose_curr + 1:
            raise ValueError(
                "boin.accelerated_titration.cap_dose_level must be >= the starting dose level."
            )

        self.accelerated_titration_cap_idx = self.accelerated_titration_cap_level - 1

        overdose_cfg = boin_cfg.get("overdose_control", {})

        cutoff_raw = overdose_cfg.get("cutoff")
        self.elim_cutoff = _validate_probability_closed_right(
            "boin.overdose_control.cutoff",
            0.95 if cutoff_raw is None else cutoff_raw
        )

        check_lowest_raw = overdose_cfg.get("check_lowest_dose")
        self.check_lowest_dose = False if check_lowest_raw is None else parse_bool(check_lowest_raw)

        lowest_delta_raw = overdose_cfg.get("lowest_dose_delta")
        self.lowest_dose_delta = float(0.05 if lowest_delta_raw is None else lowest_delta_raw)
        if self.lowest_dose_delta < 0:
            raise ValueError("boin.overdose_control.lowest_dose_delta must be >= 0.")

        check_final_raw = overdose_cfg.get("check_final_mtd_deesc_bound")
        self.check_final_mtd_deesc_bound = (
            False if check_final_raw is None else parse_bool(check_final_raw)
        )

        self.elim_offset = 0
        self.extrasafe = parse_bool(overdose_cfg.get("extrasafe", False))

        select_mtd_cfg = boin_cfg.get("select_mtd", {})
        self.use_isotonic = parse_bool(select_mtd_cfg.get("use_isotonic", True))

        self.max_dose = self.K - 1
        self.y = np.zeros(self.K, dtype=float)
        self.n = np.zeros(self.K, dtype=float)
        self.eliminated = np.zeros(self.K, dtype=bool)

        self.cohort_idx = 0
        self.stop = False
        self.stop_reason: str = ""
        self.mtd_idx: Optional[int] = None

        self.last_p_hat_curr: Optional[float] = None
        self.last_overtox_prob: Optional[float] = None
        self.last_decision: Optional[str] = None
        self.last_p_tilde: Optional[np.ndarray] = None

        self.accel_active = (
            self.accelerated_titration_enabled
            and self.cohort_size > 1
            and self.dose_curr < self.max_dose
        )
        self.accel_grade2_total = 0
        self.accel_pending_fill = 0
        self.accel_last_trigger: Optional[str] = None

    def _current_observed_rate(self, dose_idx: int) -> float:
        """Return the cumulative observed toxicity rate at dose_idx."""
        if self.n[dose_idx] <= 0:
            return 0.0
        return float(self.y[dose_idx] / self.n[dose_idx])

    def _external_dose(self, dose_idx: Optional[int]) -> Optional[int]:
        """Convert an internal dose array index to a dose level."""
        return None if dose_idx is None else int(dose_idx + 1)

    def _posterior_overtox_at(self, dose_idx: int) -> Optional[float]:
        """Return Pr(p_j > target | data) at dose_idx if tried; else None."""
        n_j = int(self.n[dose_idx])
        y_j = int(self.y[dose_idx])
        if n_j <= 0:
            return None
        return posterior_overtox_prob(y_j, n_j, self.target_tox)

    def _apply_overdose_control(
        self,
        dose_idx: int,
    ) -> Tuple[bool, Optional[float], Optional[int], Optional[float]]:
        """
        Apply overdose control rules.

        Returns
        -------
        (did_stop, overtox_prob, eliminated_from_idx, lowest_dose_threshold)
        """
        n_j = int(self.n[dose_idx])
        y_j = int(self.y[dose_idx])

        if n_j <= 0:
            return False, None, None, None

        overtox = posterior_overtox_prob(y_j, n_j, self.target_tox)

        # More stringent safety stopping rule on the lowest dose
        lowest_threshold = None
        if self.check_lowest_dose and dose_idx == 0:
            lowest_threshold = self.elim_cutoff - self.lowest_dose_delta
            if overtox > lowest_threshold:
                self.stop = True
                self.stop_reason = (
                    "More stringent safety stopping rule triggered on the lowest dose."
                )
                self.mtd_idx = None
                return True, overtox, None, lowest_threshold

        # Standard elimination rule
        if overtox <= self.elim_cutoff:
            return False, overtox, None, lowest_threshold

        elim_from = max(0, dose_idx - self.elim_offset)
        self.eliminated[elim_from:] = True

        if self.eliminated[0]:
            self.stop = True
            self.stop_reason = (
                "Dose elimination rule triggered at the first dose; trial stopped for excessive toxicity."
            )
            self.mtd_idx = None
            return True, overtox, elim_from, lowest_threshold

        available_lower = (
            np.where(~self.eliminated[:elim_from])[0]
            if elim_from > 0
            else np.array([], dtype=int)
        )
        if len(available_lower) > 0:
            self.dose_curr = int(available_lower[-1])
        else:
            self.dose_curr = 0

        return False, overtox, elim_from, lowest_threshold

    def _default_boin_decision(self) -> Tuple[str, int]:
        """
        Default BOIN move based on cumulative toxicity at the current dose.

        Important safety rule:
        - Never recommend escalation to an already eliminated dose.
        """
        j = int(self.dose_curr)
        p_hat_j = self._current_observed_rate(j)
        self.last_p_hat_curr = p_hat_j

        # Escalate
        if p_hat_j <= self.lambda_e:
            if j >= self.max_dose:
                return "stay_top", j

            next_j = j + 1

            # Never escalate to an eliminated dose
            if self.eliminated[next_j]:
                return "stay_blocked_by_elimination", j

            return "escalate", next_j

        # De-escalate
        if p_hat_j >= self.lambda_d:
            if j <= 0:
                return "stay_bottom", j

            next_j = j - 1
            while next_j >= 0 and self.eliminated[next_j]:
                next_j -= 1

            if next_j < 0:
                return "stay_bottom", 0

            return "deescalate", next_j

        # Stay
        return "stay", j

    def _apply_platform_decision_modifications(
        self,
        decision: str,
        next_dose: int,
        dose_idx: int,
    ) -> Tuple[str, int]:
        """
        Apply platform-style optional decision modifications.

        1) Modify de-escalation to stay when observing 1/3.
        """
        y_j = int(self.y[dose_idx])
        n_j = int(self.n[dose_idx])

        # Option 1: 1/3 changes de-escalation -> stay
        if (
            self.modify_1_3_deesc_to_stay
            and n_j == 3
            and y_j == 1
            and decision == "deescalate"
        ):
            return "stay_modified_from_1_over_3", dose_idx

        return decision, next_dose

    def _boin_decision(self) -> Tuple[str, int]:
        """
        Make the BOIN move based on current cumulative data plus optional platform modifications.
        """
        dose_idx = int(self.dose_curr)
        decision, next_dose = self._default_boin_decision()
        decision, next_dose = self._apply_platform_decision_modifications(
            decision, next_dose, dose_idx
        )
        return decision, next_dose

    def _check_stop_rule_m_patients(self, treated_dose: int, decision: str) -> bool:
        """
        Stop rule:
        stop trial if the number of patients assigned to a single dose reaches m
        and the decision is to stay.
        """
        if not self.stop_rule_enabled:
            return False

        stay_like = decision.startswith("stay")
        if stay_like and int(self.n[treated_dose]) >= self.stop_rule_m:
            self.stop = True
            self.mtd_idx = self.final_recommendation()
            self.stop_reason = (
                f"Stop rule triggered: patients assigned to dose {treated_dose + 1} "
                f"reached m={self.stop_rule_m} and the decision was stay."
            )
            return True

        return False

    def _common_result_payload(
        self,
        treated_dose: int,
        tox_i: int,
        *,
        stop: bool,
        overtox: Optional[float],
        lowest_threshold: Optional[float],
        elim_from: Optional[int],
        decision: Optional[str] = None,
        group_size: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build the shared result payload returned by BOIN updates."""
        payload = {
            "stop": bool(stop),
            "cohort_idx": int(self.cohort_idx),
            "treated_dose_idx": self._external_dose(treated_dose),
            "treated_dose": self._external_dose(treated_dose),
            "tox_i": int(tox_i),
            "lambda_e": float(self.lambda_e),
            "lambda_d": float(self.lambda_d),
            "p_hat_curr": None if self.last_p_hat_curr is None else float(self.last_p_hat_curr),
            "overtox_prob": None if overtox is None else float(overtox),
            "elim_cutoff": float(self.elim_cutoff),
            "lowest_dose_threshold": None if lowest_threshold is None else float(lowest_threshold),
            "eliminated_from_idx": self._external_dose(elim_from),
            "eliminated": self.eliminated.astype(int).tolist(),
            "y": self.y.astype(int).tolist(),
            "n": self.n.astype(int).tolist(),
        }

        if group_size is not None:
            payload["group_size"] = int(group_size)

        if decision is not None:
            payload["decision"] = decision

        if extra:
            payload.update(extra)

        return payload

    def _add_recommendation_fields(
        self,
        payload: Dict[str, Any],
        *,
        next_dose_idx: Optional[int],
    ) -> Dict[str, Any]:
        """Attach next-dose recommendation fields to a result payload."""
        payload["recommend_next_dose_idx"] = self._external_dose(next_dose_idx)
        payload["recommend_next_dose"] = self._external_dose(next_dose_idx)
        return payload

    def _process_observation_group(
        self,
        tox_i: int,
        group_size: int,
        count_as_cohort: bool = True,
    ) -> Dict[str, Any]:
        """
        Core BOIN update for one observed group of patients.

        This keeps the original cohort-based BOIN logic but allows arbitrary
        group sizes so accelerated titration can reuse the same decision path.
        """
        if self.stop:
            return {
                "stop": True,
                "message": "Trial has already stopped.",
                "reason": self.stop_reason,
                "mtd_idx": self._external_dose(self.mtd_idx),
            }

        tox_i = int(tox_i)
        group_size = int(group_size)
        if group_size < 1:
            raise ValueError("group_size must be >= 1.")
        if tox_i < 0 or tox_i > group_size:
            raise ValueError(f"tox_i must be between 0 and {group_size}.")

        treated_dose = int(self.dose_curr)
        if self.eliminated[treated_dose]:
            raise RuntimeError(f"Current dose {treated_dose + 1} has already been eliminated.")

        if count_as_cohort:
            self.cohort_idx += 1
        self.y[treated_dose] += tox_i
        self.n[treated_dose] += group_size

        did_stop, overtox, elim_from, lowest_threshold = self._apply_overdose_control(
            treated_dose
        )
        self.last_overtox_prob = overtox

        if did_stop:
            return self._common_result_payload(
                treated_dose=treated_dose,
                tox_i=tox_i,
                stop=True,
                overtox=overtox,
                lowest_threshold=lowest_threshold,
                elim_from=elim_from,
                group_size=group_size,
                extra={
                    "reason": self.stop_reason,
                    "mtd_idx": self._external_dose(self.mtd_idx),
                    "mtd_dose": self._external_dose(self.mtd_idx),
                },
            )

        if elim_from is not None:
            decision = "deescalate_after_elimination"
            self.last_decision = decision

            if self._check_stop_rule_m_patients(treated_dose, decision):
                payload = self._common_result_payload(
                    treated_dose=treated_dose,
                    tox_i=tox_i,
                    stop=True,
                    overtox=overtox,
                    lowest_threshold=lowest_threshold,
                    elim_from=elim_from,
                    decision=decision,
                    group_size=group_size,
                    extra={
                        "reason": self.stop_reason,
                        "mtd_idx": self._external_dose(self.mtd_idx),
                        "mtd_dose": self._external_dose(self.mtd_idx),
                    },
                )
                return self._add_recommendation_fields(payload, next_dose_idx=None)
        else:
            decision, next_dose = self._boin_decision()
            self.last_decision = decision
            self.dose_curr = int(next_dose)

            if self._check_stop_rule_m_patients(treated_dose, decision):
                payload = self._common_result_payload(
                    treated_dose=treated_dose,
                    tox_i=tox_i,
                    stop=True,
                    overtox=overtox,
                    lowest_threshold=lowest_threshold,
                    elim_from=elim_from,
                    decision=decision,
                    group_size=group_size,
                    extra={
                        "reason": self.stop_reason,
                        "mtd_idx": self._external_dose(self.mtd_idx),
                        "mtd_dose": self._external_dose(self.mtd_idx),
                    },
                )
                return self._add_recommendation_fields(payload, next_dose_idx=None)

        if count_as_cohort and self.cohort_idx >= self.ncohort:
            self.stop = True
            self.mtd_idx = self.final_recommendation()
            self.stop_reason = f"Reached ncohort={self.ncohort}; returning final BOIN recommendation."
            payload = self._common_result_payload(
                treated_dose=treated_dose,
                tox_i=tox_i,
                stop=True,
                overtox=overtox,
                lowest_threshold=lowest_threshold,
                elim_from=elim_from,
                decision=decision,
                group_size=group_size,
                extra={
                    "reason": self.stop_reason,
                    "mtd_idx": self._external_dose(self.mtd_idx),
                    "mtd_dose": self._external_dose(self.mtd_idx),
                },
            )
            return self._add_recommendation_fields(payload, next_dose_idx=None)

        payload = self._common_result_payload(
            treated_dose=treated_dose,
            tox_i=tox_i,
            stop=False,
            overtox=overtox,
            lowest_threshold=lowest_threshold,
            elim_from=elim_from,
            decision=decision,
            group_size=group_size,
        )
        return self._add_recommendation_fields(payload, next_dose_idx=self.dose_curr)

    def step_accelerated_titration(self, tox_i: int, grade2_i: int = 0) -> Dict[str, Any]:
        """
        Process one single-patient accelerated titration update.
        """
        if self.stop:
            return {
                "stop": True,
                "message": "Trial has already stopped.",
                "reason": self.stop_reason,
                "mtd_idx": self._external_dose(self.mtd_idx),
            }

        if not self.accel_active:
            raise RuntimeError("Accelerated titration is not active.")

        tox_i = int(tox_i)
        grade2_i = int(grade2_i)

        if tox_i not in (0, 1):
            raise ValueError("During accelerated titration, tox_i must be 0 or 1.")
        if grade2_i not in (0, 1):
            raise ValueError("During accelerated titration, grade2_i must be 0 or 1.")
        if tox_i == 1 and grade2_i == 1:
            raise ValueError(
                "A patient cannot be recorded as both DLT=1 and grade2=1 in the same accelerated titration step."
            )

        treated_dose = int(self.dose_curr)
        if self.eliminated[treated_dose]:
            raise RuntimeError(f"Current dose {treated_dose + 1} has already been eliminated.")

        self.y[treated_dose] += tox_i
        self.n[treated_dose] += 1
        self.last_p_hat_curr = self._current_observed_rate(treated_dose)

        if grade2_i == 1:
            self.accel_grade2_total += 1

        did_stop, overtox, elim_from, lowest_threshold = self._apply_overdose_control(
            treated_dose
        )
        self.last_overtox_prob = overtox

        if did_stop:
            self.accel_active = False
            self.accel_pending_fill = 0
            self.accel_last_trigger = "overdose_control_stop"
            payload = self._common_result_payload(
                treated_dose=treated_dose,
                tox_i=tox_i,
                stop=True,
                overtox=overtox,
                lowest_threshold=lowest_threshold,
                elim_from=elim_from,
                extra={
                    "mode": "accelerated_titration",
                    "grade2_i": int(grade2_i),
                    "reason": self.stop_reason,
                    "mtd_idx": self._external_dose(self.mtd_idx),
                    "mtd_dose": self._external_dose(self.mtd_idx),
                    "decision": "stop_during_accelerated_titration",
                    "accelerated_titration_active": False,
                    "accelerated_titration_trigger": self.accel_last_trigger,
                    "pending_additional_patients": 0,
                    "accel_grade2_total": int(self.accel_grade2_total),
                },
            )
            return self._add_recommendation_fields(payload, next_dose_idx=None)

        if elim_from is not None:
            self.accel_active = False
            self.accel_pending_fill = 0
            self.accel_last_trigger = "elimination"
            self.last_decision = "deescalate_after_elimination_during_accelerated_titration"
            payload = self._common_result_payload(
                treated_dose=treated_dose,
                tox_i=tox_i,
                stop=False,
                overtox=overtox,
                lowest_threshold=lowest_threshold,
                elim_from=elim_from,
                decision=self.last_decision,
                extra={
                    "mode": "accelerated_titration",
                    "grade2_i": int(grade2_i),
                    "accelerated_titration_active": False,
                    "accelerated_titration_trigger": self.accel_last_trigger,
                    "pending_additional_patients": 0,
                    "accel_grade2_total": int(self.accel_grade2_total),
                },
            )
            return self._add_recommendation_fields(payload, next_dose_idx=self.dose_curr)

        trigger: Optional[str] = None
        if tox_i == 1:
            trigger = "first_dlt"
        elif self.accel_grade2_total >= 2:
            trigger = "second_grade2"
        elif treated_dose >= self.accelerated_titration_cap_idx:
            if treated_dose >= self.max_dose:
                trigger = "reached_highest_dose"
            else:
                trigger = "reached_titration_cap"

        if trigger is None:
            self.dose_curr = min(treated_dose + 1, self.max_dose)
            self.last_decision = "accelerated_escalate"
            self.accel_last_trigger = None
            payload = self._common_result_payload(
                treated_dose=treated_dose,
                tox_i=tox_i,
                stop=False,
                overtox=overtox,
                lowest_threshold=lowest_threshold,
                elim_from=elim_from,
                decision=self.last_decision,
                extra={
                    "mode": "accelerated_titration",
                    "grade2_i": int(grade2_i),
                    "accelerated_titration_active": True,
                    "accelerated_titration_trigger": None,
                    "pending_additional_patients": 0,
                    "accel_grade2_total": int(self.accel_grade2_total),
                },
            )
            return self._add_recommendation_fields(payload, next_dose_idx=self.dose_curr)

        self.accel_active = False
        self.accel_last_trigger = trigger

        if trigger == "reached_titration_cap":
            self.accel_pending_fill = 0
            self.dose_curr = min(treated_dose + 1, self.max_dose)
            self.last_decision = "exit_accelerated_titration_start_standard_cohort_next_dose"
        else:
            self.accel_pending_fill = self.cohort_size - 1
            self.dose_curr = treated_dose
            self.last_decision = "exit_accelerated_titration_fill_current_dose"

        payload = self._common_result_payload(
            treated_dose=treated_dose,
            tox_i=tox_i,
            stop=False,
            overtox=overtox,
            lowest_threshold=lowest_threshold,
            elim_from=elim_from,
            decision=self.last_decision,
            extra={
                "mode": "accelerated_titration",
                "grade2_i": int(grade2_i),
                "accelerated_titration_active": False,
                "accelerated_titration_trigger": trigger,
                "pending_additional_patients": int(self.accel_pending_fill),
                "accel_grade2_total": int(self.accel_grade2_total),
            },
        )
        return self._add_recommendation_fields(payload, next_dose_idx=self.dose_curr)

    def step_accelerated_completion(self, tox_i: int) -> Dict[str, Any]:
        """
        Complete the first full cohort after accelerated titration exits.
        """
        if self.accel_pending_fill <= 0:
            raise RuntimeError(
                "There are no pending additional patients to complete after accelerated titration."
            )

        pending = int(self.accel_pending_fill)
        out = self._process_observation_group(
            tox_i=tox_i,
            group_size=pending,
            count_as_cohort=True,
        )
        self.accel_pending_fill = 0
        out["mode"] = "standard_after_accelerated_titration"
        out["accelerated_titration_active"] = False
        out["accelerated_titration_trigger"] = self.accel_last_trigger
        out["pending_additional_patients"] = 0
        out["accel_grade2_total"] = int(self.accel_grade2_total)
        return out

    def step(self, tox_i: int) -> Dict[str, Any]:
        """
        Process one standard BOIN cohort outcome.
        """
        if self.accel_active:
            raise RuntimeError(
                "Accelerated titration is active. Use step_accelerated_titration() first."
            )
        if self.accel_pending_fill > 0:
            raise RuntimeError(
                "Accelerated titration has ended and the current dose still needs additional patients. "
                "Use step_accelerated_completion() first."
            )
        return self._process_observation_group(
            tox_i=tox_i,
            group_size=self.cohort_size,
            count_as_cohort=True,
        )

    def final_recommendation(self) -> Optional[int]:
        """
        Final MTD recommendation after the trial ends.
        """
        admissible = ~self.eliminated
        if not np.any(admissible):
            return None

        upper_bound = self.lambda_d if self.check_final_mtd_deesc_bound else None

        if self.use_isotonic:
            return choose_mtd_from_isotonic(
                y=self.y,
                n=self.n,
                target_tox=self.target_tox,
                admissible_mask=admissible,
                upper_bound=upper_bound,
            )

        tried = self.n > 0
        candidate = admissible & tried
        if not np.any(candidate):
            return None

        p_obs = np.divide(self.y, self.n, out=np.zeros_like(self.y), where=self.n > 0)
        if upper_bound is not None:
            candidate = candidate & (p_obs <= upper_bound + 1e-12)
            if not np.any(candidate):
                return None

        idx = np.argmin(np.where(candidate, np.abs(p_obs - self.target_tox), np.inf))
        return int(idx)

    def get_state(self) -> Dict[str, Any]:
        """Export current state as a JSON-safe dict."""
        return {
            "dose_curr": self._external_dose(self.dose_curr),
            "cohort_idx": int(self.cohort_idx),
            "stop": bool(self.stop),
            "stop_reason": self.stop_reason,
            "mtd_idx": self._external_dose(self.mtd_idx),
            "y": self.y.astype(int).tolist(),
            "n": self.n.astype(int).tolist(),
            "eliminated": self.eliminated.astype(int).tolist(),
            "accelerated_titration_enabled": bool(self.accelerated_titration_enabled),
            "accelerated_titration_active": bool(self.accel_active),
            "accelerated_titration_cap_level": int(self.accelerated_titration_cap_level),
            "accelerated_titration_grade2_total": int(self.accel_grade2_total),
            "accelerated_titration_pending_fill": int(self.accel_pending_fill),
            "accelerated_titration_last_trigger": self.accel_last_trigger,
        }


def run_BOIN(config: Dict[str, Any]) -> Optional[int]:
    """
    Interactive BOIN loop.

    Returns
    -------
    Optional[int]
        Final recommended dose level, or None if no dose is acceptable.
    """
    engine = BOINTrialEngine(config)

    print("=== BOIN Interactive Trial ===")
    print(f"K = {engine.K} doses")
    print(f"Start dose = {engine.dose_curr + 1}")
    print(f"Cohort size = {engine.cohort_size}, planned ncohort = {engine.ncohort}")

    print(f"Stop rule enabled = {engine.stop_rule_enabled}, m = {engine.stop_rule_m}")
    print(f"Target tox = {engine.target_tox}")
    print(f"use_default_boundaries = {engine.use_default_boundaries}")
    print(f"phi1 = {engine.phi1}, phi2 = {engine.phi2}")
    print(f"lambda_e = {engine.lambda_e:.6f}, lambda_d = {engine.lambda_d:.6f}")
    print(f"modify_1_3_deesc_to_stay = {engine.modify_1_3_deesc_to_stay}")
    print(f"accelerated_titration_enabled = {engine.accelerated_titration_enabled}")
    print(f"accelerated_titration_cap_level = {engine.accelerated_titration_cap_level}")
    print(f"accelerated_titration_active = {engine.accel_active}")
    print(f"overdose cutoff = {engine.elim_cutoff}")
    print(f"check_lowest_dose = {engine.check_lowest_dose}, lowest_dose_delta = {engine.lowest_dose_delta}")
    print(f"check_final_mtd_deesc_bound = {engine.check_final_mtd_deesc_bound}")
    print(f"use_isotonic = {engine.use_isotonic}")
    print("----------------------------------")

    t0 = time.perf_counter()

    while not engine.stop:
        c = engine.cohort_idx + 1

        if engine.accel_active:
            print(
                f"[Accelerated titration] Treat 1 patient at dose {engine.dose_curr + 1}."
            )
            while True:
                s_dlt = read_line_or_exit("Enter DLT for this patient (0/1): ")
                if s_dlt is None:
                    print(WORKFLOW_BYE)
                    return None
                s_grade2 = read_line_or_exit(
                    "Enter grade 2 moderate toxicity for this patient (0/1): "
                )
                if s_grade2 is None:
                    print(WORKFLOW_BYE)
                    return None
                try:
                    tox_i = int(s_dlt)
                    grade2_i = int(s_grade2)
                    out = engine.step_accelerated_titration(tox_i=tox_i, grade2_i=grade2_i)
                    break
                except Exception as e:
                    print(f"Invalid input. {e}")

        elif engine.accel_pending_fill > 0:
            remaining = int(engine.accel_pending_fill)
            while True:
                s = read_line_or_exit(
                    f"[Accelerated titration exit] Treat {remaining} additional patient(s) "
                    f"at dose {engine.dose_curr + 1}. Enter #DLTs (0-{remaining}): "
                )
                if s is None:
                    print(WORKFLOW_BYE)
                    return None
                try:
                    tox_i = int(s)
                    out = engine.step_accelerated_completion(tox_i)
                    break
                except Exception as e:
                    print(f"Invalid input. {e}")

        else:
            while True:
                s = read_line_or_exit(
                    f"[Cohort {c}/{engine.ncohort}] Treated dose = {engine.dose_curr + 1}. "
                    f"Enter #DLTs (0-{engine.cohort_size}): "
                )
                if s is None:
                    print(WORKFLOW_BYE)
                    return None
                try:
                    tox_i = int(s)
                    out = engine.step(tox_i)
                    break
                except Exception as e:
                    print(f"Invalid input. {e}")

        print("\n--- Update Results ---")
        print(json.dumps(out, indent=2))

        if out.get("stop", False):
            print("\n*** BOIN STOPPED ***")
            break

        print("----------------------------------")

    t1 = time.perf_counter()

    print("\n=== Trial End Summary ===")
    print(f"Processed cohorts = {engine.cohort_idx}/{engine.ncohort}")
    print(f"Stopped early = {engine.stop}")
    print("Final state:")
    print(json.dumps(engine.get_state(), indent=2))
    print(f"Elapsed time = {t1 - t0:.4f} seconds")

    return None if engine.mtd_idx is None else engine.mtd_idx + 1


def _bucket_decision(decision: str) -> str:
    """Map engine decision names to 4 display buckets."""
    if decision.startswith("escalate"):
        return "escalate"
    if decision.startswith("deescalate"):
        return "de-escalate"
    if decision.startswith("stay"):
        return "stay"
    return decision


def _format_values_as_ranges(values: List[int]) -> str:
    """Convert [3,4,5,7] -> '3-5, 7'."""
    if not values:
        return "NA"

    values = sorted(values)
    ranges: List[Tuple[int, int]] = []
    start = values[0]
    end = values[0]

    for v in values[1:]:
        if v == end + 1:
            end = v
        else:
            ranges.append((start, end))
            start = v
            end = v
    ranges.append((start, end))

    out = []
    for lo, hi in ranges:
        if lo == hi:
            out.append(str(lo))
        else:
            out.append(f"{lo}-{hi}")
    return ", ".join(out)


def classify_one_boin_case(
    config: Dict[str, Any],
    n_patients: int,
    n_dlts: int,
    dose_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Reuse the current BOIN engine logic to classify one (n, y) case.
    """
    if not (0 <= n_dlts <= n_patients):
        raise ValueError(f"Need 0 <= n_dlts <= n_patients, got y={n_dlts}, n={n_patients}.")

    engine = BOINTrialEngine(config)

    # Use an interior dose to avoid top/bottom boundary artifacts.
    if dose_idx is None:
        if engine.K >= 3:
            dose_idx = 1
        else:
            dose_idx = 0

    engine.dose_curr = int(dose_idx)
    engine.y[:] = 0
    engine.n[:] = 0
    engine.eliminated[:] = False

    engine.y[dose_idx] = int(n_dlts)
    engine.n[dose_idx] = int(n_patients)

    did_stop, overtox, elim_from, lowest_threshold = engine._apply_overdose_control(dose_idx)

    if did_stop or elim_from is not None:
        raw_decision = "eliminate"
        decision = "eliminate"
    else:
        raw_decision, _ = engine._boin_decision()
        decision = _bucket_decision(raw_decision)

    return {
        "n": n_patients,
        "y": n_dlts,
        "decision": decision,
        "raw_decision": raw_decision,
        "overtox_prob": overtox,
        "lowest_dose_threshold": lowest_threshold,
        "eliminated_from_idx": None if elim_from is None else int(elim_from + 1),
    }


def generate_boin_decision_matrix(
    config: Dict[str, Any],
    n_min: int = 3,
    n_max: int = 21,
    dose_idx: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Enumerate all cohort possibilities and summarize them into rows.
    """
    rows: List[Dict[str, Any]] = []

    for n in range(n_min, n_max + 1):
        buckets = {
            "escalate": [],
            "stay": [],
            "de-escalate": [],
            "eliminate": [],
        }

        for y in range(n + 1):
            result = classify_one_boin_case(
                config=config,
                n_patients=n,
                n_dlts=y,
                dose_idx=dose_idx,
            )
            buckets[result["decision"]].append(y)

        rows.append(
            {
                "n": n,
                "escalate_max": max(buckets["escalate"]) if buckets["escalate"] else None,
                "stay_values": buckets["stay"],
                "stay_text": _format_values_as_ranges(buckets["stay"]),
                "deescalate_min": min(buckets["de-escalate"]) if buckets["de-escalate"] else None,
                "eliminate_min": min(buckets["eliminate"]) if buckets["eliminate"] else None,
            }
        )

    return rows


def print_boin_decision_matrix(
    config: Dict[str, Any],
    n_min: int = 3,
    n_max: int = 21,
    dose_idx: Optional[int] = None,
) -> None:
    """
    Print a table similar to the BOIN screenshot.
    """
    rows = generate_boin_decision_matrix(
        config=config,
        n_min=n_min,
        n_max=n_max,
        dose_idx=dose_idx,
    )

    header = [str(r["n"]) for r in rows]
    line1 = ["NA" if r["escalate_max"] is None else str(r["escalate_max"]) for r in rows]
    line2 = [r["stay_text"] for r in rows]
    line3 = ["NA" if r["deescalate_min"] is None else str(r["deescalate_min"]) for r in rows]
    line4 = ["NA" if r["eliminate_min"] is None else str(r["eliminate_min"]) for r in rows]

    table_rows = [
        ("Number of evaluable patients treated", header),
        ("Escalate if # of DLT <=", line1),
        ("Stay if # of DLT =", line2),
        ("De-escalate if # of DLT >=", line3),
        ("Eliminate if # of DLT >=", line4),
    ]

    first_col_width = max(len(label) for label, _ in table_rows)
    col_widths = []
    for i in range(len(rows)):
        col_widths.append(max(len(values[i]) for _, values in table_rows))

    print("=== BOIN Decision Matrix (engine-based) ===")
    for label, values in table_rows:
        cells = [f"{values[i]:>{col_widths[i]}}" for i in range(len(values))]
        print(f"{label:<{first_col_width}} | " + " | ".join(cells))


# ============================================================
# Operating-characteristics simulation (multi-scenario table)
# ============================================================
# Defaults: ``config.CONFIG_BOIN`` + ``default_sim_scenarios_true_dlt``.

DEFAULT_BOIN_SIMULATION_CONFIG: Dict[str, Any] = copy.deepcopy(CONFIG_BOIN)
BOIN_SIMULATION_CONFIG: Dict[str, Any] = copy.deepcopy(DEFAULT_BOIN_SIMULATION_CONFIG)

SIMULATION_LAST_RESULT: Optional[Dict[str, Any]] = None

# Set True in __main__ to print the dose–decision matrix instead of OC simulation.
BOIN_MAIN_PRINT_DECISION_MATRIX: bool = False

# Optional manual override for OC scenarios used by run_boin_simulations().
# - Keep None to use default_sim_scenarios_true_dlt(cfg).
# - Set to a 2D list/array with shape (n_scenarios, n_doses) to provide your own
#   scenario-specific true DLT rates.
BOIN_MAIN_SCENARIOS_TRUE_DLT: Optional[List[List[float]]] = [
    [0.35, 0.49, 0.54, 0.60, 0.65, 0.70],
    [0.19, 0.35, 0.50, 0.56, 0.62, 0.69],
    [0.04, 0.17, 0.35, 0.52, 0.58, 0.64],
    [0.02, 0.11, 0.19, 0.35, 0.53, 0.66],
    [0.03, 0.09, 0.14, 0.20, 0.35, 0.52],
    [0.06, 0.10, 0.13, 0.17, 0.21, 0.35],
]

# Optional extra knobs for __main__ simulation entry.
# Keep None to use defaults from config.py (SIMULATION_NSIM / SIMULATION_SEED).
BOIN_MAIN_NSIM: Optional[int] = None
BOIN_MAIN_SEED: Optional[int] = None

_BOIN_MAIN_DECISION_MATRIX_CONFIG: Dict[str, Any] = {
    "design": "BOIN",
    "dose": {"n_dose": 8, "start_dose_idx": 1},
    "cohort": {"cohort_size": 3, "ncohort": 10},
    "stop_rule": {"enabled": True, "m": 14},
    "target_tox": 0.30,
    "boin": {
        "use_default_boundaries": True,
        "phi1": None,
        "phi2": None,
        "modify_1_3_deesc_to_stay": False,
        "accelerated_titration": {"enabled": True, "cap_dose_level": 5},
        "overdose_control": {
            "cutoff": 0.95,
            "check_lowest_dose": False,
            "lowest_dose_delta": 0.05,
            "check_final_mtd_deesc_bound": False,
        },
        "select_mtd": {"use_isotonic": True},
    },
}


def _simulate_one_boin_trial(
    true_dlt: np.ndarray,
    config: Dict[str, Any],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Drive ``BOINTrialEngine`` with simulated Binomial outcomes.

    Mirrors the interactive ``run_BOIN`` branches: standard cohort ``step``,
    accelerated single-patient ``step_accelerated_titration``, and
    ``step_accelerated_completion`` when pending patients remain.
    """
    engine = BOINTrialEngine(copy.deepcopy(config))
    p_true = np.asarray(true_dlt, dtype=float)
    K = int(engine.K)
    guard = 0
    guard_max = max(
        10000,
        int(engine.ncohort) * max(int(engine.cohort_size), 1) * K * 40,
    )

    while not engine.stop:
        guard += 1
        if guard > guard_max:
            raise RuntimeError(
                f"BOIN simulation exceeded iteration guard ({guard_max}); "
                "check cohort.ncohort / dose levels or design settings."
            )

        d = int(engine.dose_curr)
        if engine.eliminated[d]:
            raise RuntimeError("BOIN simulation: current dose eliminated unexpectedly.")

        p = float(p_true[d])

        if engine.accel_active:
            tox_i = int(rng.binomial(1, p))
            grade2_i = 0 if tox_i == 1 else int(rng.binomial(1, 0.06))
            engine.step_accelerated_titration(tox_i=tox_i, grade2_i=grade2_i)

        elif engine.accel_pending_fill > 0:
            pending = int(engine.accel_pending_fill)
            tox_i = int(rng.binomial(pending, p))
            engine.step_accelerated_completion(tox_i)

        else:
            tox_i = int(rng.binomial(engine.cohort_size, p))
            engine.step(tox_i)

    n_by_dose = engine.n.astype(int)
    total_n = int(np.sum(n_by_dose))
    early = engine.mtd_idx is None
    selected = None if early else int(engine.mtd_idx + 1)

    return {
        "early_stop_no_mtd": early,
        "selected_idx": selected,
        "n_by_dose": n_by_dose,
        "total_n": total_n,
    }


def run_boin_simulations(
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

    cfg = copy.deepcopy(BOIN_SIMULATION_CONFIG if trial_config is None else trial_config)
    if target_tox is not None:
        cfg["target_tox"] = float(target_tox)
    if n_dose is not None:
        cfg["dose"]["n_dose"] = int(n_dose)

    K = int(cfg["dose"]["n_dose"])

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
            f"Number of doses in scenarios ({K2}) must match dose.n_dose ({K})."
        )

    rng = np.random.default_rng(seed_eff)
    scenario_rows: List[Dict[str, Any]] = []

    total_trials = int(n_scen * nsim_eff)
    with simulation_progress_bar(
        total_trials,
        "BOIN OC",
        enabled=show_progress,
    ) as pbar:
        for s in range(n_scen):
            early_count = 0
            sel_counts = np.zeros(K, dtype=int)
            n_matrix = np.zeros((nsim_eff, K), dtype=float)

            for i in range(nsim_eff):
                out = _simulate_one_boin_trial(scen[s], cfg, rng)
                n_matrix[i, :] = out["n_by_dose"]
                if out["early_stop_no_mtd"]:
                    early_count += 1
                elif out["selected_idx"] is not None:
                    sel_counts[int(out["selected_idx"]) - 1] += 1
                pbar.update(1)

            pooled_total = max(float(np.sum(n_matrix)), 1.0)
            pct_pts = (100.0 * np.sum(n_matrix, axis=0) / pooled_total).tolist()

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
        "design": "BOIN",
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


def print_boin_simulation_table(result: Optional[Dict[str, Any]] = None) -> None:
    r = SIMULATION_LAST_RESULT if result is None else result
    if r is None:
        print("No simulation result; run run_boin_simulations() first.")
        return
    print(f"=== BOIN operating characteristics (nsim={r['nsim']}, seed={r['seed']}) ===")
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
    if BOIN_MAIN_PRINT_DECISION_MATRIX:
        print_boin_decision_matrix(
            config=_BOIN_MAIN_DECISION_MATRIX_CONFIG,
            n_min=3,
            n_max=21,
        )
    else:
        run_boin_simulations(
            scenarios_true_dlt=BOIN_MAIN_SCENARIOS_TRUE_DLT,
            nsim=BOIN_MAIN_NSIM,
            seed=BOIN_MAIN_SEED,
        )
        print_boin_simulation_table()