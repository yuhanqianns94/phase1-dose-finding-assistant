"""
True DLT scenario matrices for operating-characteristic simulation.

Design pattern (from standard OC tables):
- Square matrix of shape (n_dose, n_dose): scenario i = row i tests when the
  clinically ``ideal'' dose (toxicity = target_tox) is dose level i+1.
- Main diagonal: M[i, i] = target_tox for all i.
- Each row is strictly increasing (higher dose => higher true DLT rate).
- Below diagonal (j < i): probabilities < target_tox (sub-target doses).
- Above diagonal (j > i): probabilities > target_tox (supra-target doses).

``n_dose`` may be any integer >= 2; the matrix size always matches ``n_dose``
(and thus matches CRM skeleton length / BOIN n_dose / 3+3 n_dose when wired
that way in the simulation entry points).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def _build_diagonal_target_matrix(
    n_dose: int,
    target_tox: float,
    *,
    p_floor: float = 0.02,
    p_cap: float | None = None,
) -> np.ndarray:
    """
    KxK matrix: diagonal = T, each row strictly increasing.
    Linear ramps below / above diagonal (scaled with T and K).
    """
    K = int(n_dose)
    T = float(target_tox)
    if K < 2:
        raise ValueError("n_dose must be >= 2.")
    if not (0.0 < T < 1.0):
        raise ValueError("target_tox must lie in (0, 1).")

    cap = float(0.65 if p_cap is None else p_cap)
    cap = float(np.clip(cap, T + 0.03, 0.95))
    pf = float(np.clip(p_floor, 1e-6, T - 0.02))

    eps_below = float(np.clip(0.13 * (T / 0.25), 0.06, min(T - pf - 0.01, 0.20)))
    jump_above = float(np.clip(0.15 * (T / 0.25) ** 0.5, 0.07, min(0.30, (1.0 - T) * 0.85)))

    M = np.zeros((K, K), dtype=float)
    for i in range(K):
        L, R = i, K - 1 - i
        if L > 0:
            hi_left = T - eps_below * (1.0 + 0.04 * max(0, L - 2))
            hi_left = max(hi_left, pf + (T - pf) * 0.15)
            span = max(hi_left - pf, 0.05)
            lo_left = max(pf, hi_left - span * (0.35 + 0.20 * (K - 1 - i) / max(1, K - 1)))
            if lo_left >= hi_left - (L - 1) * 1e-4:
                lo_left = max(pf, hi_left - 0.08 * L)
            M[i, :L] = np.linspace(lo_left, hi_left, L)

        M[i, i] = T

        if R > 0:
            r0 = T + jump_above
            stretch = (cap - r0) * (0.55 + 0.35 * (1.0 - R / max(1, K - 1)))
            stretch += 0.06 * (i / max(1, K - 1))
            r1 = float(np.clip(r0 + stretch, r0 + 0.02 * max(1, R - 1), cap))
            M[i, i + 1 : K] = np.linspace(r0, r1, R)

    for i in range(K):
        for c in range(1, K):
            if M[i, c] <= M[i, c - 1]:
                M[i, c] = M[i, c - 1] + 1e-4
        M[i, i] = T
        M[i] = np.clip(M[i], pf, cap)
        M[i, i] = T

    return M


def build_sim_scenarios_true_dlt(
    n_dose: int,
    target_tox: float,
    *,
    p_floor: float = 0.02,
    p_cap: float | None = None,
) -> np.ndarray:
    """
    Build an (n_dose x n_dose) true-DLT matrix for OC simulation.

    ``n_dose`` is only required to be >= 2; scenario count always equals
    ``n_dose`` (same as dose count from skeleton / config).
    """
    return _build_diagonal_target_matrix(
        int(n_dose), float(target_tox), p_floor=p_floor, p_cap=p_cap
    )


def default_sim_scenarios_true_dlt(config: Dict[str, Any]) -> np.ndarray:
    """
    Build the default KxK true-DLT grid from a trial config dict (``config.py``
    ``CONFIG_CRM`` / ``CONFIG_3PLUS3`` / ``CONFIG_BOIN`` shape).

    K and ``target_tox`` are inferred from ``design``. For 3+3, if ``target_tox``
    is absent, ``three_plus_three_GPT.DEFAULT_3P3_SIM_TARGET_TOX`` is used.
    """
    design = config.get("design")
    if design == "CRM":
        sk = config.get("dose", {}).get("skeleton")
        if not isinstance(sk, list) or len(sk) < 2:
            raise ValueError("CRM config needs dose.skeleton with length >= 2.")
        K = len(sk)
        T = float(config["target_tox"])
    elif design == "3plus3":
        K = int(config["n_dose"])
        raw_tt = config.get("target_tox")
        if raw_tt is None:
            from three_plus_three_GPT import DEFAULT_3P3_SIM_TARGET_TOX

            T = float(DEFAULT_3P3_SIM_TARGET_TOX)
        else:
            T = float(raw_tt)
    elif design == "BOIN":
        K = int(config["dose"]["n_dose"])
        T = float(config["target_tox"])
    else:
        raise ValueError(f"Unsupported design for default_sim_scenarios_true_dlt: {design!r}")
    return build_sim_scenarios_true_dlt(K, T)


def default_crm_skeleton_for_n(n_dose: int, target_tox: float) -> List[float]:
    """Strictly increasing CRM skeleton of length ``n_dose`` in (0, 1)."""
    K = int(n_dose)
    T = float(target_tox)
    if K < 2:
        raise ValueError("n_dose must be >= 2.")
    lo = max(0.04, min(T * 0.35, T - 0.12))
    hi = min(0.92, max(T + 0.20, T * 1.8))
    if hi <= lo + 0.04 * (K - 1):
        hi = lo + 0.04 * K + 0.25
    sk = np.linspace(lo, hi, K).tolist()
    for i, x in enumerate(sk):
        sk[i] = float(np.clip(x, 0.02, 0.98))
    return sk
