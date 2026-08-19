from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from prompts import (
    OC_ERR_3PLUS3_N_DOSE,
    OC_ERR_BOIN_N_DOSE,
    OC_ERR_CRM_SKELETON_K,
    OC_ERR_MATRIX_BOUNDS,
    OC_ERR_MATRIX_NDIM,
    OC_ERR_MATRIX_SHAPE,
    OC_ERR_NSIM,
    OC_ERR_SCENARIO_INDEX_RANGE,
    OC_ERR_SCENARIO_ROW_JSON_ARRAY,
    OC_ERR_SCENARIO_ROW_PREFIX,
    OC_ERR_SCENARIO_ROW_PROBS_LEN,
    OC_ERR_SEED,
    OC_ERR_UNKNOWN_DESIGN_OC,
)
from sim_scenario_matrix import default_sim_scenarios_true_dlt


def _get_nested(d: Dict[str, Any], path: List[str]) -> Any:
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _both_phi_valid(phi1: Any, phi2: Any) -> bool:
    if not (_is_number(phi1) and _is_number(phi2)):
        return False
    return 0.0 < float(phi1) < 1.0 and 0.0 < float(phi2) < 1.0


def normalize_boin_config_inplace(config: Dict[str, Any]) -> None:
    """
    Mutate ``config['boin']`` before validation:
    - If both ``phi1`` and ``phi2`` are valid probabilities, set ``use_default_boundaries`` to false.
    - If ``use_default_boundaries`` is null/missing and both phis are absent, set it to true.
    - If ``use_default_boundaries`` is true, clear ``phi1``/``phi2`` to null.
    """
    boin = config.get("boin")
    if not isinstance(boin, dict):
        return
    phi1, phi2 = boin.get("phi1"), boin.get("phi2")
    ud_raw = boin.get("use_default_boundaries")

    if _both_phi_valid(phi1, phi2):
        boin["use_default_boundaries"] = False
    elif ud_raw is None and phi1 is None and phi2 is None:
        boin["use_default_boundaries"] = True

    ud = _to_bool_strict(boin.get("use_default_boundaries"))
    if ud is True:
        boin["phi1"] = None
        boin["phi2"] = None


def _to_bool_strict(x: Any) -> Optional[bool]:
    """
    Strict boolean parsing:
    - Accepts Python bool directly.
    - Accepts JSON-like strings "true"/"false".
    - Rejects other strings to avoid silent mistakes.
    """
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        s = x.strip().lower()
        if s == "true":
            return True
        if s == "false":
            return False
    return None


def validate_config(config: Dict[str, Any]) -> Tuple[bool, List[str], List[str]]:
    """
    Validate a config dict.
    Supports:
    - CRM
    - 3plus3
    - BOIN
    """
    errors: List[str] = []
    questions: List[str] = []

    if not isinstance(config, dict):
        return (
            False,
            ["Config must be a JSON object (dict)."],
            ["Please provide config as a JSON object."],
        )

    design = config.get("design")
    if design is None:
        errors.append("Missing top-level key: 'design'.")
        questions.append("Please specify the design type: 'CRM', '3plus3', or 'BOIN'.")
        return (False, errors, _dedup(questions))

    # ============================================================
    # Branch 1) 3plus3 validation
    # ============================================================
    if design == "3plus3":
        required_top = ["design", "n_dose", "start_dose_idx", "cohort_size", "n_cohort"]
        for k in required_top:
            if k not in config:
                errors.append(f"Missing top-level key: '{k}'.")
        if errors:
            questions.append(
                "Provide a complete 3plus3 config with keys: design, n_dose, start_dose_idx, cohort_size, n_cohort."
            )
            return (False, errors, _dedup(questions))

        n_dose = config.get("n_dose")
        start_idx = config.get("start_dose_idx")
        cohort_size = config.get("cohort_size")
        n_cohort = config.get("n_cohort")

        if not isinstance(n_dose, int) or isinstance(n_dose, bool):
            errors.append("Field 'n_dose' must be an integer >= 2.")
            questions.append("Set n_dose to an integer >= 2 (number of dose levels).")
        elif n_dose < 2:
            errors.append("Field 'n_dose' must be >= 2.")
            questions.append("Increase n_dose to at least 2.")

        if not isinstance(start_idx, int) or isinstance(start_idx, bool):
            errors.append("Field 'start_dose_idx' must be an integer dose level.")
            questions.append("Set start_dose_idx as an integer dose level, e.g., 1 for the first dose.")
        elif isinstance(n_dose, int) and n_dose >= 2 and not (1 <= start_idx <= n_dose):
            errors.append(f"start_dose_idx={start_idx} out of range; must satisfy 1 <= dose level <= {n_dose}.")
            questions.append(f"Choose start_dose_idx between 1 and {n_dose}.")

        if not isinstance(cohort_size, int) or isinstance(cohort_size, bool):
            errors.append("Field 'cohort_size' must be an integer >= 1.")
            questions.append("Set cohort_size to an integer (typical 3+3 uses 3).")
        else:
            if cohort_size < 1:
                errors.append("Field 'cohort_size' must be >= 1.")
                questions.append("Increase cohort_size to at least 1.")
            if cohort_size != 3:
                errors.append("For standard 3+3, cohort_size must be 3.")
                questions.append("Set cohort_size = 3 to match the standard 3+3 rules.")

        if not isinstance(n_cohort, int) or isinstance(n_cohort, bool):
            errors.append("Field 'n_cohort' must be an integer >= 1.")
            questions.append("Set n_cohort to an integer >= 1 (number of cohorts).")
        elif n_cohort < 1:
            errors.append("Field 'n_cohort' must be >= 1.")
            questions.append("Increase n_cohort to at least 1.")

        ok = (len(errors) == 0)
        return (ok, errors, _dedup(questions))

    # ============================================================
    # Branch 2) BOIN validation
    # ============================================================
    if design == "BOIN":
        # Keep BOIN permissive for fields that the engine already defaults.
        # Missing optional sections/fields should not trigger follow-up questions.
        required_top = ["design", "dose", "cohort", "target_tox"]
        for k in required_top:
            if k not in config:
                errors.append(f"Missing top-level key: '{k}'.")

        if errors:
            questions.append("Please provide the missing top-level keys required for a BOIN config.")
            return (False, errors, _dedup(questions))

        normalize_boin_config_inplace(config)

        # dose
        n_dose = _get_nested(config, ["dose", "n_dose"])
        start_idx = _get_nested(config, ["dose", "start_dose_idx"])

        if n_dose is None:
            errors.append("Missing field: dose.n_dose.")
            questions.append("Provide dose.n_dose as an integer >= 2 (number of dose levels).")
        elif not isinstance(n_dose, int) or isinstance(n_dose, bool):
            errors.append("Field 'dose.n_dose' must be an integer >= 2.")
            questions.append("Set dose.n_dose to an integer >= 2.")
        elif n_dose < 2:
            errors.append("Field 'dose.n_dose' must be >= 2.")
            questions.append("Increase dose.n_dose to at least 2.")

        if start_idx is None:
            errors.append("Missing field: dose.start_dose_idx.")
            questions.append("Provide dose.start_dose_idx as an integer dose level, e.g., 1 for the first dose.")
        elif not isinstance(start_idx, int) or isinstance(start_idx, bool):
            errors.append("Field 'dose.start_dose_idx' must be an integer dose level.")
            questions.append("Set dose.start_dose_idx as an integer dose level.")
        elif isinstance(n_dose, int) and n_dose >= 2 and not (1 <= start_idx <= n_dose):
            errors.append(f"dose.start_dose_idx={start_idx} out of range; must satisfy 1 <= dose level <= {n_dose}.")
            questions.append(f"Choose dose.start_dose_idx between 1 and {n_dose}.")

        # cohort
        cohort_size = _get_nested(config, ["cohort", "cohort_size"])
        ncohort = _get_nested(config, ["cohort", "ncohort"])

        if cohort_size is None:
            errors.append("Missing field: cohort.cohort_size.")
            questions.append("Provide cohort.cohort_size as an integer >= 1 (e.g., 3).")
        elif not isinstance(cohort_size, int) or isinstance(cohort_size, bool) or cohort_size < 1:
            errors.append("cohort.cohort_size must be an integer >= 1.")
            questions.append("Set cohort.cohort_size to an integer >= 1.")

        if ncohort is None:
            errors.append("Missing field: cohort.ncohort.")
            questions.append("Provide cohort.ncohort as an integer >= 1 (e.g., 10).")
        elif not isinstance(ncohort, int) or isinstance(ncohort, bool) or ncohort < 1:
            errors.append("cohort.ncohort must be an integer >= 1.")
            questions.append("Set cohort.ncohort to an integer >= 1.")

        # stop_rule (defaults: enabled=True, m=12 when missing)
        stop_enabled_raw = _get_nested(config, ["stop_rule", "enabled"])
        stop_m = _get_nested(config, ["stop_rule", "m"])

        stop_enabled = _to_bool_strict(stop_enabled_raw)
        if stop_enabled_raw is not None and stop_enabled is None:
            errors.append("Field 'stop_rule.enabled' must be a boolean (true/false).")
            questions.append("If you provide stop_rule.enabled, specify it as true or false (JSON boolean).")

        stop_m_eff = 12 if stop_m is None else stop_m
        if not isinstance(stop_m_eff, int) or isinstance(stop_m_eff, bool) or stop_m_eff < 1:
            errors.append("stop_rule.m must be an integer >= 1.")
            questions.append("Set stop_rule.m to an integer >= 1.")

        if (
            isinstance(stop_m_eff, int)
            and not isinstance(stop_m_eff, bool)
            and isinstance(cohort_size, int)
            and not isinstance(cohort_size, bool)
            and cohort_size >= 1
            and stop_m_eff < cohort_size
        ):
            errors.append("stop_rule.m should be >= cohort.cohort_size.")
            questions.append("Set stop_rule.m to be at least cohort.cohort_size.")

        # target
        target = config.get("target_tox")
        if target is None:
            errors.append("Missing field: target_tox.")
            questions.append("Provide target_tox as a probability in (0,1), e.g., 0.25.")
        elif not _is_number(target):
            errors.append("Field 'target_tox' must be a number in (0,1).")
            questions.append("Provide target_tox as a numeric probability between 0 and 1.")
        elif not (0.0 < float(target) < 1.0):
            errors.append(f"target_tox={target} out of range; must be in (0,1).")
            questions.append("Fix target_tox to be strictly between 0 and 1.")

        # boin.use_default_boundaries (default true when omitted)
        use_default_raw = _get_nested(config, ["boin", "use_default_boundaries"])
        use_default = True if use_default_raw is None else _to_bool_strict(use_default_raw)
        if use_default_raw is not None and use_default is None:
            errors.append("Field 'boin.use_default_boundaries' must be a boolean (true/false).")
            questions.append("Set boin.use_default_boundaries to true or false.")

        phi1 = _get_nested(config, ["boin", "phi1"])
        phi2 = _get_nested(config, ["boin", "phi2"])

        if use_default is False:
            if phi1 is None:
                errors.append("Missing field: boin.phi1 (required when boin.use_default_boundaries is false).")
                questions.append("Provide boin.phi1 as a probability in (0,1).")
            elif not _is_number(phi1):
                errors.append("boin.phi1 must be a number in (0,1).")
                questions.append("Set boin.phi1 to a numeric probability in (0,1).")
            elif not (0.0 < float(phi1) < 1.0):
                errors.append(f"boin.phi1={phi1} out of range; must be in (0,1).")
                questions.append("Fix boin.phi1 to be strictly between 0 and 1.")

            if phi2 is None:
                errors.append("Missing field: boin.phi2 (required when boin.use_default_boundaries is false).")
                questions.append("Provide boin.phi2 as a probability in (0,1).")
            elif not _is_number(phi2):
                errors.append("boin.phi2 must be a number in (0,1).")
                questions.append("Set boin.phi2 to a numeric probability in (0,1).")
            elif not (0.0 < float(phi2) < 1.0):
                errors.append(f"boin.phi2={phi2} out of range; must be in (0,1).")
                questions.append("Fix boin.phi2 to be strictly between 0 and 1.")

            if _is_number(phi1) and _is_number(phi2):
                if not (_is_number(target) and float(phi1) < float(target) < float(phi2)):
                    errors.append("BOIN requires boin.phi1 < target_tox < boin.phi2.")
                    questions.append("Set boin.phi1 < target_tox < boin.phi2.")
        else:
            if phi1 is not None and (not _is_number(phi1) or not (0.0 < float(phi1) < 1.0)):
                errors.append("If provided, boin.phi1 must be a number in (0,1).")
                questions.append("If you provide boin.phi1, make it a numeric probability in (0,1), or set it to null.")
            if phi2 is not None and (not _is_number(phi2) or not (0.0 < float(phi2) < 1.0)):
                errors.append("If provided, boin.phi2 must be a number in (0,1).")
                questions.append("If you provide boin.phi2, make it a numeric probability in (0,1), or set it to null.")

        # decision modifications
        mod_13_raw = _get_nested(config, ["boin", "modify_1_3_deesc_to_stay"])

        if mod_13_raw is not None and _to_bool_strict(mod_13_raw) is None:
            errors.append("Field 'boin.modify_1_3_deesc_to_stay' must be a boolean (true/false) if provided.")
            questions.append("If you provide boin.modify_1_3_deesc_to_stay, specify it as true or false.")

        # accelerated titration (default disabled when omitted)
        accel_enabled_raw = _get_nested(config, ["boin", "accelerated_titration", "enabled"])
        cap_dose_level = _get_nested(config, ["boin", "accelerated_titration", "cap_dose_level"])

        accel_enabled = False if accel_enabled_raw is None else _to_bool_strict(accel_enabled_raw)
        if accel_enabled_raw is not None and accel_enabled is None:
            errors.append("Field 'boin.accelerated_titration.enabled' must be a boolean (true/false).")
            questions.append("Specify boin.accelerated_titration.enabled as true or false.")
        elif accel_enabled:
            cap_dose_level_eff = n_dose if cap_dose_level is None else cap_dose_level
            if not isinstance(cap_dose_level_eff, int) or isinstance(cap_dose_level_eff, bool):
                errors.append("boin.accelerated_titration.cap_dose_level must be an integer dose level.")
                questions.append("Set boin.accelerated_titration.cap_dose_level to an integer between 1 and dose.n_dose.")
            elif isinstance(n_dose, int) and n_dose >= 2 and not (1 <= cap_dose_level_eff <= n_dose):
                errors.append(f"boin.accelerated_titration.cap_dose_level={cap_dose_level_eff} out of range; must satisfy 1 <= level <= {n_dose}.")
                questions.append(f"Choose boin.accelerated_titration.cap_dose_level between 1 and {n_dose}.")
        else:
            if cap_dose_level is not None:
                if not isinstance(cap_dose_level, int) or isinstance(cap_dose_level, bool):
                    errors.append("If provided, boin.accelerated_titration.cap_dose_level must be an integer dose level.")
                    questions.append("If you provide boin.accelerated_titration.cap_dose_level, set it to an integer between 1 and dose.n_dose, or set it to null.")
                elif isinstance(n_dose, int) and n_dose >= 2 and not (1 <= cap_dose_level <= n_dose):
                    errors.append(f"If provided, boin.accelerated_titration.cap_dose_level={cap_dose_level} out of range; must satisfy 1 <= level <= {n_dose}.")
                    questions.append(f"Fix boin.accelerated_titration.cap_dose_level to be between 1 and {n_dose}, or set it to null.")

        if (
            isinstance(start_idx, int) and not isinstance(start_idx, bool)
            and isinstance(cap_dose_level if cap_dose_level is not None else n_dose, int)
            and not isinstance(cap_dose_level if cap_dose_level is not None else n_dose, bool)
            and (cap_dose_level if cap_dose_level is not None else n_dose) < start_idx
        ):
            errors.append("boin.accelerated_titration.cap_dose_level must be >= the starting dose level.")
            questions.append("Set boin.accelerated_titration.cap_dose_level to be at least the starting dose level.")

        # overdose control
        cutoff = _get_nested(config, ["boin", "overdose_control", "cutoff"])
        check_lowest_raw = _get_nested(config, ["boin", "overdose_control", "check_lowest_dose"])
        lowest_delta = _get_nested(config, ["boin", "overdose_control", "lowest_dose_delta"])
        check_final_raw = _get_nested(config, ["boin", "overdose_control", "check_final_mtd_deesc_bound"])
        

        cutoff_eff = 0.95 if cutoff is None else cutoff
        if not _is_number(cutoff_eff):
            errors.append("boin.overdose_control.cutoff must be a number in (0,1].")
            questions.append("Set boin.overdose_control.cutoff to a numeric probability in (0,1].")
        elif not (0.0 < float(cutoff_eff) <= 1.0):
            errors.append(f"boin.overdose_control.cutoff={cutoff_eff} out of range; must be in (0,1].")
            questions.append("Fix boin.overdose_control.cutoff to be in (0,1].")

        check_lowest = False if check_lowest_raw is None else _to_bool_strict(check_lowest_raw)
        if check_lowest_raw is not None and check_lowest is None:
            errors.append("Field 'boin.overdose_control.check_lowest_dose' must be a boolean (true/false).")
            questions.append("If you provide boin.overdose_control.check_lowest_dose, specify it as true or false.")
        elif check_lowest:
            lowest_delta_eff = 0.05 if lowest_delta is None else lowest_delta
            if not _is_number(lowest_delta_eff):
                errors.append("boin.overdose_control.lowest_dose_delta must be a number >= 0.")
                questions.append("Set boin.overdose_control.lowest_dose_delta to a numeric value >= 0.")
            elif float(lowest_delta_eff) < 0:
                errors.append("boin.overdose_control.lowest_dose_delta must be >= 0.")
                questions.append("Fix boin.overdose_control.lowest_dose_delta to be >= 0.")
        else:
            if lowest_delta is not None:
                if not _is_number(lowest_delta):
                    errors.append("If provided, boin.overdose_control.lowest_dose_delta must be a number >= 0.")
                    questions.append("If you provide boin.overdose_control.lowest_dose_delta, set it to a numeric value >= 0.")
                elif float(lowest_delta) < 0:
                    errors.append("If provided, boin.overdose_control.lowest_dose_delta must be >= 0.")
                    questions.append("Fix boin.overdose_control.lowest_dose_delta to be >= 0 or set it to null.")

        if check_final_raw is not None and _to_bool_strict(check_final_raw) is None:
            errors.append("Field 'boin.overdose_control.check_final_mtd_deesc_bound' must be a boolean (true/false).")
            questions.append("If you provide boin.overdose_control.check_final_mtd_deesc_bound, specify it as true or false.")


        # select_mtd
        use_isotonic_raw = _get_nested(config, ["boin", "select_mtd", "use_isotonic"])
        if use_isotonic_raw is not None and _to_bool_strict(use_isotonic_raw) is None:
            errors.append("Field 'boin.select_mtd.use_isotonic' must be a boolean (true/false).")
            questions.append("If you provide boin.select_mtd.use_isotonic, specify it as true or false.")

        ok = (len(errors) == 0)
        return (ok, errors, _dedup(questions))

    # ============================================================
    # Branch 3) CRM validation
    # ============================================================
    if design != "CRM":
        errors.append("Field 'design' must be exactly 'CRM', '3plus3', or 'BOIN'.")
        questions.append("Confirm the design type. Should it be CRM, 3plus3, or BOIN?")
        return (False, errors, _dedup(questions))

    required_top = ["design", "dose", "target_tox", "decision", "early_stop", "bayes", "cohort"]
    for k in required_top:
        if k not in config:
            errors.append(f"Missing top-level key: '{k}'.")

    if errors:
        questions.append("Please provide the missing top-level keys required for a CRM config.")
        return (False, errors, _dedup(questions))

    skeleton = _get_nested(config, ["dose", "skeleton"])
    start_idx = _get_nested(config, ["dose", "start_dose_idx"])

    if skeleton is None:
        errors.append("Missing field: dose.skeleton.")
        questions.append("Provide dose skeleton probabilities as a list, e.g., [0.1, 0.2, 0.3].")
        K = None
    else:
        if not isinstance(skeleton, list):
            errors.append("Field 'dose.skeleton' must be a JSON array (list) of numbers.")
            questions.append("Provide dose skeleton as a JSON list of numbers, e.g., [0.1, 0.2, 0.3].")
            K = None
        else:
            K = len(skeleton)
            if K < 2:
                errors.append("Field 'dose.skeleton' must have length >= 2.")
                questions.append("Provide at least 2 dose levels in skeleton.")
            for i, v in enumerate(skeleton):
                if v is None:
                    errors.append(f"dose.skeleton[{i}] is null; each skeleton element must be a number in (0,1).")
                    questions.append("Fill all skeleton probabilities as numbers between 0 and 1 (exclusive).")
                elif not _is_number(v):
                    errors.append(f"dose.skeleton[{i}] must be a number in (0,1).")
                    questions.append("Ensure all skeleton elements are numeric probabilities.")
                elif not (0.0 < float(v) < 1.0):
                    errors.append(f"dose.skeleton[{i}] = {v} is out of range; must be in (0,1).")
                    questions.append("Fix skeleton probabilities to be strictly between 0 and 1.")

            if isinstance(skeleton, list) and all(_is_number(v) for v in skeleton):
                inc = all(float(skeleton[i]) < float(skeleton[i + 1]) for i in range(len(skeleton) - 1))
                if not inc:
                    errors.append("dose.skeleton should be strictly increasing for a standard CRM skeleton.")
                    questions.append("Confirm a strictly increasing skeleton (typical CRM assumption).")

    if start_idx is None:
        errors.append("Missing field: dose.start_dose_idx.")
        questions.append("Provide the starting dose level as an integer, e.g., 1 for the first dose.")
    elif not isinstance(start_idx, int) or isinstance(start_idx, bool):
        errors.append("Field 'dose.start_dose_idx' must be an integer dose level.")
        questions.append("Provide start_dose_idx as an integer dose level.")
    elif K is not None and not (1 <= start_idx <= K):
        errors.append(f"start_dose_idx={start_idx} out of range; must satisfy 1 <= dose level <= {K}.")
        questions.append(f"Choose start_dose_idx between 1 and {K}.")

    target = config.get("target_tox")
    if target is None:
        errors.append("Missing field: target_tox.")
        questions.append("Provide target_tox as a probability in (0,1), e.g., 0.3.")
    elif not _is_number(target):
        errors.append("Field 'target_tox' must be a number in (0,1).")
        questions.append("Provide target_tox as a numeric probability between 0 and 1.")
    elif not (0.0 < float(target) < 1.0):
        errors.append(f"target_tox={target} out of range; must be in (0,1).")
        questions.append("Fix target_tox to be strictly between 0 and 1.")

    max_step = _get_nested(config, ["decision", "max_step"])
    if max_step is None:
        errors.append("Missing field: decision.max_step.")
        questions.append("Provide max_step as an integer >= 1 (e.g., 1 means no skipping).")
    elif not isinstance(max_step, int) or isinstance(max_step, bool):
        errors.append("Field 'decision.max_step' must be an integer >= 1.")
        questions.append("Set decision.max_step to an integer >= 1.")
    else:
        if max_step < 1:
            errors.append("decision.max_step must be >= 1.")
            questions.append("Increase decision.max_step to at least 1.")
        if K is not None and max_step > (K - 1):
            errors.append(f"decision.max_step={max_step} too large for K={K}; must be <= {K - 1}.")
            questions.append(f"Reduce decision.max_step to <= {K - 1}.")

    enabled_raw = _get_nested(config, ["early_stop", "enabled"])
    toxstop = _get_nested(config, ["early_stop", "toxstop"])
    enabled = _to_bool_strict(enabled_raw)

    if enabled is None:
        errors.append("Field 'early_stop.enabled' must be a boolean (true/false).")
        questions.append("Specify early_stop.enabled as true or false (JSON boolean).")
    else:
        if enabled is True:
            if toxstop is None:
                errors.append("Missing field: early_stop.toxstop (required when early_stop.enabled is true).")
                questions.append("Provide early_stop.toxstop as a probability threshold in (0,1], e.g., 0.95.")
            elif not _is_number(toxstop):
                errors.append("early_stop.toxstop must be a number in (0,1].")
                questions.append("Provide early_stop.toxstop as a numeric probability in (0,1].")
            elif not (0.0 < float(toxstop) <= 1.0):
                errors.append(f"early_stop.toxstop={toxstop} out of range; must be in (0,1].")
                questions.append("Fix early_stop.toxstop to be in (0,1].")
        else:
            if toxstop is not None:
                if not _is_number(toxstop):
                    errors.append("early_stop.toxstop must be a number in (0,1] if provided.")
                    questions.append("If you provide early_stop.toxstop, it must be a numeric probability in (0,1].")
                elif not (0.0 < float(toxstop) <= 1.0):
                    errors.append(f"early_stop.toxstop={toxstop} out of range; must be in (0,1].")
                    questions.append("Fix early_stop.toxstop to be in (0,1] or set it to null when early stop is disabled.")

    prior_mean = _get_nested(config, ["bayes", "prior", "mean"])
    prior_sd = _get_nested(config, ["bayes", "prior", "sd"])

    if prior_mean is None:
        errors.append("Missing field: bayes.prior.mean.")
        questions.append("Provide prior mean (any real number), e.g., 0.0.")
    elif not _is_number(prior_mean):
        errors.append("bayes.prior.mean must be a number.")
        questions.append("Set bayes.prior.mean to a numeric value.")

    if prior_sd is None:
        errors.append("Missing field: bayes.prior.sd.")
        questions.append("Provide prior sd (>0), e.g., 2.")
    elif not _is_number(prior_sd) or float(prior_sd) <= 0.0:
        errors.append("bayes.prior.sd must be a number > 0.")
        questions.append("Set bayes.prior.sd to a positive number.")

    cohort_size = _get_nested(config, ["cohort", "cohort_size"])
    ncohort = _get_nested(config, ["cohort", "ncohort"])

    if cohort_size is None:
        errors.append("Missing field: cohort.cohort_size.")
        questions.append("Provide cohort_size as an integer >= 1 (e.g., 3).")
    elif not isinstance(cohort_size, int) or isinstance(cohort_size, bool) or cohort_size < 1:
        errors.append("cohort.cohort_size must be an integer >= 1.")
        questions.append("Set cohort.cohort_size to an integer >= 1.")

    if ncohort is None:
        errors.append("Missing field: cohort.ncohort.")
        questions.append("Provide ncohort as an integer >= 1 (e.g., 10).")
    elif not isinstance(ncohort, int) or isinstance(ncohort, bool) or ncohort < 1:
        errors.append("cohort.ncohort must be an integer >= 1.")
        questions.append("Set cohort.ncohort to an integer >= 1.")

    ok = (len(errors) == 0)
    return (ok, errors, _dedup(questions))


def _dedup(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


# --- OC simulation: config prep, matrix parsing, and runtime checks ---


def ensure_sim_ready_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep copy trial config and add internal OC-only fields when needed (3+3: implicit default for scenario-matrix construction).
    """
    c = copy.deepcopy(cfg)
    if c.get("design") == "3plus3" and "target_tox" not in c:
        from three_plus_three_GPT import DEFAULT_3P3_SIM_TARGET_TOX

        c["target_tox"] = float(DEFAULT_3P3_SIM_TARGET_TOX)
    return c


def n_dose_for_oc_simulation(trial_cfg: Dict[str, Any]) -> int:
    """Number of dose levels K for OC scenario matrix (must match design)."""
    design = trial_cfg.get("design")
    if design == "CRM":
        sk = _get_nested(trial_cfg, ["dose", "skeleton"])
        if not isinstance(sk, list) or len(sk) < 2:
            raise ValueError(OC_ERR_CRM_SKELETON_K)
        return len(sk)
    if design == "3plus3":
        k = trial_cfg.get("n_dose")
        if not isinstance(k, int) or isinstance(k, bool) or k < 2:
            raise ValueError(OC_ERR_3PLUS3_N_DOSE)
        return int(k)
    if design == "BOIN":
        k = _get_nested(trial_cfg, ["dose", "n_dose"])
        if not isinstance(k, int) or isinstance(k, bool) or k < 2:
            raise ValueError(OC_ERR_BOIN_N_DOSE)
        return int(k)
    raise ValueError(OC_ERR_UNKNOWN_DESIGN_OC.format(design=design))


def validate_oc_sim_params(nsim: int, seed: int) -> Tuple[bool, List[str]]:
    """Validate nsim/seed after parsing user input or loading from config."""
    errors: List[str] = []
    if not isinstance(nsim, int) or isinstance(nsim, bool) or nsim < 1:
        errors.append(OC_ERR_NSIM)
    if not isinstance(seed, int) or isinstance(seed, bool):
        errors.append(OC_ERR_SEED)
    return (len(errors) == 0, errors)


def validate_scenarios_true_dlt_matrix(
    arr: Union[np.ndarray, List[List[Any]]],
    trial_cfg: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """
    True-DLT scenario matrix must be K×K with entries in [0, 1] for OC simulation.
    """
    errors: List[str] = []
    try:
        K = n_dose_for_oc_simulation(trial_cfg)
    except ValueError as e:
        return (False, [str(e)])
    a = np.asarray(arr, dtype=float)
    if a.ndim != 2:
        errors.append(OC_ERR_MATRIX_NDIM)
        return (False, errors)
    if a.shape != (K, K):
        errors.append(OC_ERR_MATRIX_SHAPE.format(k=K, shape=a.shape))
        return (False, errors)
    if a.size and (np.any(a < 0.0) or np.any(a > 1.0)):
        errors.append(OC_ERR_MATRIX_BOUNDS)
    return (len(errors) == 0, errors)


def parse_scenario_row_override(line: str, trial_cfg: Dict[str, Any]) -> np.ndarray:
    """
    Line format: ``<scenario index> <JSON array of K probabilities>``
    Example: ``2 [0.12, 0.25, 0.42, 0.49, 0.55]``
    """
    line = line.strip()
    m = re.match(r"^(\d+)\s+", line)
    if not m:
        raise ValueError(OC_ERR_SCENARIO_ROW_PREFIX)
    s0 = int(m.group(1)) - 1
    json_part = line[m.end() :].strip()
    try:
        row = json.loads(json_part)
    except json.JSONDecodeError as e:
        raise ValueError(OC_ERR_SCENARIO_ROW_JSON_ARRAY) from e
    if not isinstance(row, list):
        raise ValueError(OC_ERR_SCENARIO_ROW_JSON_ARRAY)
    base = default_sim_scenarios_true_dlt(trial_cfg).copy()
    if s0 < 0 or s0 >= base.shape[0]:
        raise ValueError(OC_ERR_SCENARIO_INDEX_RANGE.format(lo=1, hi=base.shape[0], got=s0 + 1))
    if len(row) != base.shape[1]:
        raise ValueError(OC_ERR_SCENARIO_ROW_PROBS_LEN.format(k=base.shape[1]))
    base[s0, :] = np.asarray(row, dtype=float)
    ok, emsgs = validate_scenarios_true_dlt_matrix(base, trial_cfg)
    if not ok:
        raise ValueError("; ".join(emsgs))
    return base