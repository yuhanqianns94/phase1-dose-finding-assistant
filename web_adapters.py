from __future__ import annotations

import copy
import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np

from BOIN_GPT import BOINTrialEngine, run_boin_simulations
from CRM_GPT import CRMTrialEngine, run_crm_simulations
from GPT_Engine import complete_workflow_assistant_text, extract_config_from_reply, extract_sections
from config import SIMULATION_NSIM, SIMULATION_SEED
from config_checker import (
    ensure_sim_ready_config,
    n_dose_for_oc_simulation,
    validate_config,
    validate_oc_sim_params,
)
from prompts import SYSTEM_PROMPT, build_validation_feedback_prompt
from protocol_writer import generate_protocol_html
from sim_scenario_matrix import default_sim_scenarios_true_dlt
from three_plus_three_GPT import ThreePlusThreeTrialEngine, run_3plus3_simulations
from web_state import SessionState


def reset_trial_state(state: SessionState) -> None:
    state.trial_engine = None
    state.trial_history = []
    state.trial_done = False
    state.final_result = None


def workflow_user_turn(state: SessionState, user_text: str) -> Dict[str, Any]:
    text = (user_text or "").strip()
    if not text:
        raise ValueError("Input text is empty.")

    if not state.messages:
        state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    state.messages.append({"role": "user", "content": text})
    assistant_reply = complete_workflow_assistant_text(state.messages)
    state.messages.append({"role": "assistant", "content": assistant_reply})
    state.last_assistant_reply = assistant_reply
    state.candidate_config = extract_config_from_reply(assistant_reply)

    summary, _cfg_text, confirm = extract_sections(assistant_reply)
    return {
        "summary": summary,
        "confirm": confirm,
        "has_candidate_config": state.candidate_config is not None,
    }


def workflow_confirm_and_validate(state: SessionState) -> Dict[str, Any]:
    if state.candidate_config is None:
        return {
            "ok": False,
            "stage": "no_candidate",
            "errors": ["No candidate CONFIG_JSON available yet."],
            "questions": [],
        }

    state.protocol_raw_config = copy.deepcopy(state.candidate_config)
    cfg = copy.deepcopy(state.candidate_config)
    ok, errors, questions = validate_config(cfg)
    state.validation_errors = errors
    state.validation_questions = questions

    if ok:
        state.validated_config = cfg
        state.oc_config = build_default_oc_config(cfg)
        reset_trial_state(state)
        return {
            "ok": True,
            "stage": "validated",
            "errors": [],
            "questions": [],
            "validated_config": state.validated_config,
            "oc_config": state.oc_config,
        }

    feedback = build_validation_feedback_prompt(errors, questions, cfg)
    state.messages.append({"role": "user", "content": feedback})
    assistant_reply = complete_workflow_assistant_text(state.messages)
    state.messages.append({"role": "assistant", "content": assistant_reply})
    state.last_assistant_reply = assistant_reply
    state.candidate_config = extract_config_from_reply(assistant_reply)
    summary, _cfg_text, confirm = extract_sections(assistant_reply)

    return {
        "ok": False,
        "stage": "needs_revision",
        "errors": errors,
        "questions": questions,
        "summary": summary,
        "confirm": confirm,
        "has_candidate_config": state.candidate_config is not None,
    }


def build_default_oc_config(validated_cfg: Dict[str, Any]) -> Dict[str, Any]:
    sim_ready_cfg = ensure_sim_ready_config(validated_cfg)
    matrix = default_sim_scenarios_true_dlt(sim_ready_cfg).tolist()
    design = validated_cfg.get("design")
    return {
        "nsim": int(SIMULATION_NSIM),
        "seed": int(SIMULATION_SEED),
        "scenarios_true_dlt": matrix,
        "simulate_3plus3_comparison": bool(design == "BOIN"),
    }


def _validate_web_oc_matrix(arr: np.ndarray, validated_cfg: Dict[str, Any]) -> list[str]:
    """
    Web OC matrix validation:
    - allow user-defined number of scenarios (rows >= 1)
    - enforce dose columns to match design dose count K
    - keep probabilities in [0, 1]
    """
    errors: list[str] = []
    try:
        k = n_dose_for_oc_simulation(validated_cfg)
    except Exception as exc:
        return [str(exc)]

    if arr.ndim != 2:
        return ["Scenario matrix must be a 2D array (n_scenarios x n_doses)."]
    n_scen, n_dose = arr.shape
    if n_scen < 1:
        errors.append("At least one scenario is required.")
    if n_dose != k:
        errors.append(f"Each scenario must contain {k} dose probabilities.")
    if arr.size and (np.any(arr < 0.0) or np.any(arr > 1.0)):
        errors.append("All scenario probabilities must be between 0 and 1.")
    return errors


def update_and_run_oc(state: SessionState, oc_payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if state.validated_config is None:
        raise ValueError("No validated config. Complete workflow validation first.")

    payload = oc_payload or {}
    if state.oc_config is None:
        state.oc_config = build_default_oc_config(state.validated_config)

    nsim = int(payload.get("nsim", state.oc_config["nsim"]))
    seed = int(payload.get("seed", state.oc_config["seed"]))
    scenarios = payload.get("scenarios_true_dlt", state.oc_config["scenarios_true_dlt"])
    compare_3plus3 = bool(payload.get("simulate_3plus3_comparison", state.oc_config.get("simulate_3plus3_comparison", False)))
    scenarios_arr = np.asarray(scenarios, dtype=float)

    ok_params, param_errors = validate_oc_sim_params(nsim, seed)
    matrix_errors = _validate_web_oc_matrix(scenarios_arr, state.validated_config)
    errors = [*param_errors, *matrix_errors]
    if (not ok_params) or matrix_errors:
        return {"ok": False, "errors": errors}

    design = state.validated_config.get("design")
    if design == "CRM":
        sim_result = run_crm_simulations(
            scenarios_true_dlt=scenarios_arr,
            nsim=nsim,
            seed=seed,
            trial_config=state.validated_config,
            show_progress=False,
            store_result=False,
        )
    elif design == "3plus3":
        sim_result = run_3plus3_simulations(
            scenarios_true_dlt=scenarios_arr,
            nsim=nsim,
            seed=seed,
            trial_config=state.validated_config,
            show_progress=False,
            store_result=False,
        )
    elif design == "BOIN":
        sim_result = run_boin_simulations(
            scenarios_true_dlt=scenarios_arr,
            nsim=nsim,
            seed=seed,
            trial_config=state.validated_config,
            show_progress=False,
            store_result=False,
        )
        if compare_3plus3:
            boin_cfg = state.validated_config
            boin_ncohort = int(_to_jsonable(boin_cfg.get("cohort", {}).get("ncohort", 1)))
            boin_cohort_size = int(_to_jsonable(boin_cfg.get("cohort", {}).get("cohort_size", 3)))
            max_total_patients = max(1, boin_ncohort * boin_cohort_size)
            n_cohort_3p3 = max(1, (max_total_patients + 2) // 3)
            comparison_cfg = {
                "design": "3plus3",
                "n_dose": int(_to_jsonable(boin_cfg.get("dose", {}).get("n_dose", 2))),
                "start_dose_idx": int(_to_jsonable(boin_cfg.get("dose", {}).get("start_dose_idx", 1))),
                "cohort_size": 3,
                "n_cohort": n_cohort_3p3,
                "target_tox": float(_to_jsonable(boin_cfg.get("target_tox", 0.3))),
            }
            sim_result["comparison_3plus3"] = run_3plus3_simulations(
                scenarios_true_dlt=scenarios_arr,
                nsim=nsim,
                seed=seed,
                trial_config=comparison_cfg,
                show_progress=False,
                store_result=False,
            )
    else:
        raise ValueError(f"Unsupported design: {design!r}")

    state.oc_config = {
        "nsim": nsim,
        "seed": seed,
        "scenarios_true_dlt": scenarios_arr.tolist(),
        "simulate_3plus3_comparison": compare_3plus3,
    }
    state.oc_result = sim_result
    return {"ok": True, "result": sim_result, "oc_config": state.oc_config}


def start_trial(state: SessionState) -> Dict[str, Any]:
    if state.validated_config is None:
        raise ValueError("No validated config. Complete workflow validation first.")

    cfg = copy.deepcopy(state.validated_config)
    design = cfg.get("design")
    if design == "CRM":
        state.trial_engine = CRMTrialEngine(cfg)
    elif design == "3plus3":
        state.trial_engine = ThreePlusThreeTrialEngine(cfg)
    elif design == "BOIN":
        state.trial_engine = BOINTrialEngine(cfg)
    else:
        raise ValueError(f"Unsupported design: {design!r}")

    state.trial_history = []
    state.trial_done = False
    state.final_result = None
    return current_trial_status(state)


def current_trial_status(state: SessionState) -> Dict[str, Any]:
    if state.trial_engine is None:
        return {"started": False}
    engine = state.trial_engine
    payload: Dict[str, Any] = {
        "started": True,
        "design": state.validated_config.get("design") if state.validated_config else None,
        "trial_done": bool(state.trial_done),
        "history_len": len(state.trial_history),
    }
    if hasattr(engine, "get_state"):
        payload["engine_state"] = engine.get_state()
    if state.final_result is not None:
        payload["final_result"] = state.final_result
    return payload


def trial_step(state: SessionState, payload: Dict[str, Any]) -> Dict[str, Any]:
    if state.trial_engine is None:
        raise ValueError("Trial engine is not initialized.")
    if state.trial_done:
        return {"ok": True, "done": True, "result": state.final_result}

    engine = state.trial_engine
    design = state.validated_config.get("design") if state.validated_config else None

    if design in ("CRM", "3plus3"):
        tox_i = int(payload["tox_i"])
        out = engine.step(tox_i)
    elif design == "BOIN":
        if engine.accel_active:
            tox_i = int(payload["tox_i"])
            grade2_i = int(payload.get("grade2_i", 0))
            out = engine.step_accelerated_titration(tox_i=tox_i, grade2_i=grade2_i)
        elif engine.accel_pending_fill > 0:
            tox_i = int(payload["tox_i"])
            out = engine.step_accelerated_completion(tox_i=tox_i)
        else:
            tox_i = int(payload["tox_i"])
            out = engine.step(tox_i)
    else:
        raise ValueError(f"Unsupported design: {design!r}")

    state.trial_history.append(out)
    if out.get("stop", False):
        state.trial_done = True
        state.final_result = out

    return {
        "ok": True,
        "done": bool(state.trial_done),
        "result": out,
        "status": current_trial_status(state),
    }


def _rewrite_tone(text: str) -> str:
    out = (text or "").strip()
    if not out:
        return out
    replacements = {
        "Configuration validation passed. Next is OC simulation.": "Great, your setup is valid. Next: Operating Characteristics (OC) simulation.",
        "In the OC stage, enter `run` to execute with default settings, send JSON to override settings, or enter `proceed` to start the trial.": "Type `run` to use default OC settings. Send JSON to customize. Type `proceed` to start the trial.",
        "OC run completed. Full result is shown below. Enter `proceed` to start Trial, or send JSON again to re-run OC.": "OC run is complete. See the scenario tables below. Type `proceed` to start the trial, or send JSON to run OC again.",
        "Step completed successfully.": "Done. Here is the latest step result.",
        "Current trial status:": "Here is the current trial status.",
        "Trial is complete. Enter `new` to start another session.": "The trial is complete. Type `new` to start another session.",
    }
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _chat_append(
    state: SessionState,
    role: str,
    text: str,
    table: Optional[Dict[str, Any]] = None,
    tables: Optional[list[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    msg_text = _rewrite_tone(text) if role == "assistant" else text
    msg: Dict[str, Any] = {"role": role, "text": msg_text}
    if table is not None:
        msg["table"] = table
    if tables is not None:
        msg["tables"] = tables
    state.chat_messages.append(msg)
    return msg


def _extract_ints(text: str) -> list[int]:
    return [int(x) for x in re.findall(r"-?\d+", text)]


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    return value


def _parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    s = (text or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _build_oc_table(sim_result: Dict[str, Any]) -> Dict[str, Any]:
    headers = [
        "Scenario",
        "True DLT rates",
        "Average patients",
        "Early stop (%)",
        "Dose selection (%)",
        "Patients treated by dose (%)",
    ]
    rows = []
    for row in sim_result.get("rows", []):
        rows.append(
            [
                row.get("scenario_index"),
                ", ".join(f"{x:.3f}" for x in row.get("true_dlt", [])),
                round(float(row.get("mean_n_patients", 0.0)), 2),
                round(float(row.get("pct_early_stop", 0.0)), 2),
                ", ".join(f"{x:.1f}" for x in row.get("selection_pct", [])),
                ", ".join(f"{x:.1f}" for x in row.get("pct_pts_treated_mean", [])),
            ]
        )
    return {"title": "Operating Characteristics (Full Result)", "headers": headers, "rows": rows}


def _build_oc_scenario_tables(sim_result: Dict[str, Any]) -> list[Dict[str, Any]]:
    n_doses = int(sim_result.get("n_doses", 0))
    dose_headers = [f"Dose {i}" for i in range(1, n_doses + 1)]
    tables: list[Dict[str, Any]] = []
    for row in sim_result.get("rows", []):
        headers = ["Metric", *dose_headers, "Summary"]
        true_dlt = [f"{x:.3f}" for x in row.get("true_dlt", [])]
        selection = [f"{x:.1f}%" for x in row.get("selection_pct", [])]
        treated = [f"{x:.1f}%" for x in row.get("pct_pts_treated_mean", [])]
        summary = f"Mean patients: {float(row.get('mean_n_patients', 0.0)):.2f} | Early stop: {float(row.get('pct_early_stop', 0.0)):.2f}%"
        rows = [
            ["True DLT rate", *true_dlt, ""],
            ["Selection probability", *selection, ""],
            ["Patients treated", *treated, ""],
            ["Trial summary", *([""] * n_doses), summary],
        ]
        tables.append(
            {
                "title": f"Scenario {row.get('scenario_index')}",
                "headers": headers,
                "rows": rows,
            }
        )
    return tables


def _build_boin_vs_3plus3_tables(sim_result: Dict[str, Any]) -> list[Dict[str, Any]]:
    cmp = sim_result.get("comparison_3plus3")
    if not isinstance(cmp, dict):
        return []
    tables = _build_oc_scenario_tables(cmp)
    for t in tables:
        title = str(t.get("title", "")).strip()
        t["title"] = f"3+3 {title}" if title else "3+3"
    return tables


def _format_value(v: Any) -> str:
    j = _to_jsonable(v)
    if isinstance(j, list):
        if j and isinstance(j[0], list):
            return "; ".join(", ".join(str(x) for x in row) for row in j)
        return ", ".join(str(x) for x in j)
    if isinstance(j, float):
        return f"{j:.4f}"
    return str(j)


_FIELD_LABELS = {
    "stop": "Stop triggered",
    "reason": "Reason",
    "cohort_idx": "Cohort number",
    "treated_dose_idx": "Treated dose level",
    "treated_dose": "Treated dose level",
    "tox_i": "Observed DLT count",
    "decision": "Decision",
    "recommend_next_dose_idx": "Recommended next dose level",
    "mtd_idx": "Recommended MTD level",
    "mtd_dose": "Recommended MTD level",
    "p_hat_curr": "Observed toxicity rate at current dose",
    "overtox_prob": "Probability of overdosing at current dose",
    "lambda_e": "Escalation boundary",
    "lambda_d": "De-escalation boundary",
    "started": "Trial started",
    "design": "Design",
    "trial_done": "Trial completed",
    "history_len": "Number of processed steps",
}


def _build_key_value_table(title: str, data: Dict[str, Any], key_order: list[str]) -> Dict[str, Any]:
    rows = []
    for k in key_order:
        if k in data:
            rows.append([_FIELD_LABELS.get(k, k.replace("_", " ").title()), _format_value(data[k])])
    for k, v in data.items():
        if k not in key_order:
            rows.append([_FIELD_LABELS.get(k, k.replace("_", " ").title()), _format_value(v)])
    return {"title": title, "headers": ["Item", "Value"], "rows": rows}


def _build_trial_result_message(out: Dict[str, Any], done: bool) -> tuple[str, Dict[str, Any]]:
    key_order = [
        "stop",
        "reason",
        "cohort_idx",
        "treated_dose_idx",
        "tox_i",
        "decision",
        "recommend_next_dose_idx",
        "mtd_idx",
        "mtd_dose",
        "p_hat_curr",
        "overtox_prob",
        "lambda_e",
        "lambda_d",
    ]
    title = "Trial Step Result"
    text = "Step completed successfully."
    if done:
        title = "Trial Final Result"
        text = "Trial is complete. Final result is shown below."
    table = _build_key_value_table(title, _to_jsonable(out), key_order)
    return text, table


_PATH_LABELS = {
    "stop_rule.m": "maximum number of patients allowed at one dose level",
    "stop_rule.enabled": "whether the stopping rule is enabled",
    "dose.start_dose_idx": "starting dose level",
    "dose.n_dose": "number of dose levels",
    "cohort.cohort_size": "cohort size",
    "cohort.ncohort": "number of planned cohorts",
    "n_cohort": "number of planned cohorts",
    "n_dose": "number of dose levels",
    "target_tox": "target toxicity rate",
    "boin.phi1": "lower BOIN boundary",
    "boin.phi2": "upper BOIN boundary",
    "boin.use_default_boundaries": "whether default BOIN boundaries are used",
    "boin.modify_1_3_deesc_to_stay": "special BOIN rule for 1 out of 3 toxicity",
    "boin.accelerated_titration.enabled": "whether accelerated titration is enabled",
    "boin.accelerated_titration.cap_dose_level": "highest dose level allowed in accelerated titration",
    "boin.overdose_control.cutoff": "overdose control cutoff probability",
    "boin.overdose_control.check_lowest_dose": "whether to apply extra safety checks at the lowest dose",
    "boin.overdose_control.lowest_dose_delta": "extra safety margin at the lowest dose",
    "boin.overdose_control.check_final_mtd_deesc_bound": "whether final MTD selection should respect de-escalation bound",
    "boin.select_mtd.use_isotonic": "whether isotonic regression is used for final MTD selection",
    "early_stop.enabled": "whether early stopping is enabled",
    "early_stop.toxstop": "early stopping threshold",
    "decision.max_step": "maximum dose movement per cohort",
    "bayes.prior.mean": "prior mean",
    "bayes.prior.sd": "prior standard deviation",
    "dose.skeleton": "dose skeleton probabilities",
    "start_dose_idx": "starting dose level",
}


def _naturalize_user_text(text: str) -> str:
    out = text or ""
    out = out.replace("CONFIG_JSON", "configuration")
    for path, label in _PATH_LABELS.items():
        out = out.replace(f"`{path}`", label)
        out = out.replace(f"'{path}'", label)
        out = out.replace(f"\"{path}\"", label)
        out = out.replace(path, label)
    # fallback: convert unknown dotted paths into readable wording
    dotted = set(re.findall(r"[A-Za-z_]+(?:\.[A-Za-z_]+)+", out))
    for path in sorted(dotted, key=len, reverse=True):
        friendly = path.replace(".", " ").replace("_", " ")
        out = out.replace(path, friendly)

    # Make constraints human-readable.
    out = re.sub(r">=\s*([0-9]+(?:\.[0-9]+)?)", r"at least \1", out)
    out = re.sub(r"<=\s*([0-9]+(?:\.[0-9]+)?)", r"at most \1", out)
    out = re.sub(r"\(0,\s*1\]", "between 0 and 1 (including 1)", out)
    out = re.sub(r"\(0,\s*1\)", "between 0 and 1", out)
    out = re.sub(r"\b>=\b", "at least", out)
    out = re.sub(r"\b<=\b", "at most", out)

    # Light de-dup for repeated long sentences from model replies.
    parts = re.split(r"(?<=[.!?])\s+", out.strip())
    seen = set()
    cleaned = []
    for p in parts:
        key = re.sub(r"\W+", "", p).lower()
        if key and key not in seen:
            cleaned.append(p)
            seen.add(key)
    out = " ".join(cleaned).strip()
    return out


def _build_status_table(status: Dict[str, Any]) -> Dict[str, Any]:
    return _build_key_value_table(
        "Trial Status",
        _to_jsonable(status),
        ["started", "design", "trial_done", "history_len"],
    )


def _save_experiment_record(state: SessionState, *, status: str) -> None:
    if state.validated_config is None:
        return
    state.record_seq += 1
    record = {
        "id": f"exp-{state.record_seq}",
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "design": state.validated_config.get("design", "Unknown"),
        "status": status,
        "oc_ran": state.oc_result is not None,
        "trial_done": bool(state.trial_done),
        "summary": {
            "messages": len(state.chat_messages),
            "trial_steps": len(state.trial_history),
        },
        "validated_config": _to_jsonable(state.validated_config),
        "oc_result": _to_jsonable(state.oc_result),
        "final_result": _to_jsonable(state.final_result),
    }
    state.experiment_records.insert(0, record)
    state.experiment_records = state.experiment_records[:10]


def _trial_prompt_for_next_input(state: SessionState) -> str:
    if state.trial_engine is None:
        return "Trial has not started."
    design = state.validated_config.get("design") if state.validated_config else ""
    engine = state.trial_engine
    if design == "CRM":
        return (
            f"CRM: current treatment dose is {engine.dose_curr + 1}. "
            f"Please enter the number of DLTs in this cohort (0 to {engine.cohort_size})."
        )
    if design == "3plus3":
        return (
            f"3+3: current dose is {engine.curr_dose_index + 1}. "
            "Please enter the number of DLTs in this cohort (0 to 3)."
        )
    if design == "BOIN":
        if engine.accel_active:
            return (
                f"BOIN accelerated titration: current dose is {engine.dose_curr + 1}. "
                "Please enter two values: DLT count and Grade 2 toxicity count (example: 0 1)."
            )
        if engine.accel_pending_fill > 0:
            return (
                f"BOIN: {engine.accel_pending_fill} additional patient(s) are required at the same dose. "
                f"Please enter the DLT count (0 to {engine.accel_pending_fill})."
            )
        return (
            f"BOIN: current dose is {engine.dose_curr + 1}. "
            f"Please enter the number of DLTs in this cohort (0 to {engine.cohort_size})."
        )
    return "Please provide next trial input."


def _ensure_chat_bootstrap(state: SessionState) -> None:
    if state.chat_messages:
        return
    _chat_append(
        state,
        "assistant",
        "Welcome to the trial workflow chat mode. Start by describing your Phase I setup in natural language. "
        "I will guide you through the sequence: Workflow -> OC simulation -> Trial execution.",
    )


def chat_handle_user_message(state: SessionState, user_text: str) -> Dict[str, Any]:
    text = (user_text or "").strip()
    if not text:
        raise ValueError("Input cannot be empty.")
    _ensure_chat_bootstrap(state)
    _chat_append(state, "user", text)

    lower = text.lower().strip()

    if state.stage == "workflow":
        if lower == "yes":
            v = workflow_confirm_and_validate(state)
            if v.get("ok"):
                state.stage = "oc"
                _chat_append(
                    state,
                    "assistant",
                    _naturalize_user_text(
                        "Configuration validation passed. Next is OC simulation. "
                        "Use the OC form below, run defaults, or customize settings before proceeding."
                    ),
                )
                return {"messages": state.chat_messages, "stage": state.stage}
            _chat_append(
                state,
                "assistant",
                _naturalize_user_text((v.get("summary") or "") + "\n\n" + (v.get("confirm") or "")),
            )
            return {"messages": state.chat_messages, "stage": state.stage}

        r = workflow_user_turn(state, text)
        reply = (r.get("summary") or "") + "\n\n" + (r.get("confirm") or "")
        _chat_append(state, "assistant", _naturalize_user_text(reply.strip()))
        return {"messages": state.chat_messages, "stage": state.stage}

    if state.stage == "oc":
        if lower in {"skip", "skip oc"}:
            start_trial(state)
            state.stage = "trial"
            _chat_append(state, "assistant", "OC skipped. Entering Trial.")
            _chat_append(state, "assistant", _trial_prompt_for_next_input(state))
            return {"messages": state.chat_messages, "stage": state.stage}

        if lower in {"proceed", "start trial"}:
            start_trial(state)
            state.stage = "trial"
            _chat_append(state, "assistant", "Entering Trial.")
            _chat_append(state, "assistant", _trial_prompt_for_next_input(state))
            return {"messages": state.chat_messages, "stage": state.stage}

        payload: Dict[str, Any] = {}
        parsed = _parse_json_object(text)
        if parsed is not None:
            payload = parsed
        elif lower in {"run", "run oc", "yes"}:
            payload = {}
        else:
            _chat_append(
                state,
                "assistant",
                "In the OC stage, enter `run` to execute with default settings, send JSON to override settings, "
                "or enter `proceed` to start the trial.",
            )
            return {"messages": state.chat_messages, "stage": state.stage}

        oc = update_and_run_oc(state, payload)
        if not oc.get("ok"):
            _chat_append(
                state,
                "assistant",
                _naturalize_user_text("OC parameter validation failed: " + "; ".join(oc.get("errors", []))),
            )
            return {"messages": state.chat_messages, "stage": state.stage}

        tables = _build_oc_scenario_tables(oc["result"])
        cmp_tables = _build_boin_vs_3plus3_tables(oc["result"])
        all_tables = tables + cmp_tables
        _chat_append(
            state,
            "assistant",
            "OC run completed. Full result is shown below. Choose whether to start the trial now "
            "or run another simulation.",
            tables=all_tables,
        )
        state.stage = "oc_done"
        return {"messages": state.chat_messages, "stage": state.stage}

    if state.stage == "oc_done":
        if lower in {"proceed", "start trial"}:
            start_trial(state)
            state.stage = "trial"
            _chat_append(state, "assistant", "Entering Trial.")
            _chat_append(state, "assistant", _trial_prompt_for_next_input(state))
            return {"messages": state.chat_messages, "stage": state.stage}
        if lower in {"run another simulation", "new simulation", "simulate again", "rerun", "run"}:
            state.stage = "oc"
            _chat_append(
                state,
                "assistant",
                "Okay, let's run another simulation. Update the settings below and submit.",
            )
            return {"messages": state.chat_messages, "stage": state.stage}
        _chat_append(
            state,
            "assistant",
            "Please choose: `Start trial` or `Run another simulation`.",
        )
        return {"messages": state.chat_messages, "stage": state.stage}

    if state.stage == "trial":
        if lower == "status":
            status = current_trial_status(state)
            _chat_append(state, "assistant", "Current trial status:", table=_build_status_table(status))
            return {"messages": state.chat_messages, "stage": state.stage}

        ints = _extract_ints(text)
        payload: Dict[str, Any]
        design = state.validated_config.get("design") if state.validated_config else ""
        if design == "BOIN" and state.trial_engine is not None and state.trial_engine.accel_active:
            if len(ints) < 2:
                _chat_append(
                    state,
                    "assistant",
                    "Please provide two numbers: DLT count and Grade 2 toxicity count (example: `0 1`).",
                )
                return {"messages": state.chat_messages, "stage": state.stage}
            payload = {"tox_i": ints[0], "grade2_i": ints[1]}
        else:
            if not ints:
                _chat_append(state, "assistant", "Please provide a DLT count (integer).")
                return {"messages": state.chat_messages, "stage": state.stage}
            payload = {"tox_i": ints[0]}

        out = trial_step(state, payload)
        msg_text, msg_table = _build_trial_result_message(out["result"], bool(out.get("done")))
        _chat_append(state, "assistant", msg_text, table=msg_table)
        if out.get("done"):
            state.stage = "done"
            _save_experiment_record(state, status="completed")
            _chat_append(state, "assistant", "Trial is complete. Enter `new` to start another session.")
        else:
            _chat_append(state, "assistant", _trial_prompt_for_next_input(state))
        return {"messages": state.chat_messages, "stage": state.stage}

    if state.stage == "done":
        if lower in {"new", "restart"}:
            state.stage = "workflow"
            state.messages = []
            state.last_assistant_reply = ""
            state.candidate_config = None
            state.validated_config = None
            state.protocol_raw_config = None
            state.protocol_path = None
            state.validation_errors = []
            state.validation_questions = []
            state.oc_config = None
            state.oc_result = None
            reset_trial_state(state)
            _chat_append(state, "assistant", "Session reset. Please describe a new Phase I setup.")
            return {"messages": state.chat_messages, "stage": state.stage}
        _chat_append(state, "assistant", "This run is finished. Enter `new` to start a new session.")
        return {"messages": state.chat_messages, "stage": state.stage}

    _chat_append(state, "assistant", "Unknown state detected. Switched back to workflow. Please describe your setup.")
    state.stage = "workflow"
    return {"messages": state.chat_messages, "stage": state.stage}


def get_expected_user_input(state: SessionState) -> Dict[str, Any]:
    if state.stage == "oc" and state.validated_config is not None:
        if state.oc_config is None:
            state.oc_config = build_default_oc_config(state.validated_config)
        is_boin = state.validated_config.get("design") == "BOIN"
        return {
            "type": "oc_form",
            "title": "Operating Characteristics (OC) simulation settings",
            "nsim": int(state.oc_config.get("nsim", SIMULATION_NSIM)),
            "seed": int(state.oc_config.get("seed", SIMULATION_SEED)),
            "scenarios_true_dlt": _to_jsonable(state.oc_config.get("scenarios_true_dlt", [])),
            "show_compare_3plus3": bool(is_boin),
            "simulate_3plus3_comparison": bool(state.oc_config.get("simulate_3plus3_comparison", is_boin)),
        }

    if state.stage == "oc_done":
        return {
            "type": "oc_post_choice",
            "title": "What would you like to do next?",
            "options": [
                {"id": "start_trial", "label": "Start trial"},
                {"id": "run_another_simulation", "label": "Run another simulation"},
            ],
        }

    if state.stage == "trial" and state.trial_engine is not None:
        design = state.validated_config.get("design") if state.validated_config else ""
        engine = state.trial_engine
        if design == "BOIN" and engine.accel_active:
            return {
                "type": "form",
                "title": "Fill in this step",
                "fields": [
                    {"name": "tox_i", "label": "DLT count", "input_type": "number", "min": 0, "max": 1, "value": 0},
                    {"name": "grade2_i", "label": "Grade 2 toxicity count", "input_type": "number", "min": 0, "max": 1, "value": 0},
                ],
            }
        if design == "BOIN" and engine.accel_pending_fill > 0:
            return {
                "type": "form",
                "title": "Fill in this step",
                "fields": [
                    {
                        "name": "tox_i",
                        "label": "DLT count",
                        "input_type": "number",
                        "min": 0,
                        "max": int(engine.accel_pending_fill),
                        "value": 0,
                    }
                ],
            }
        max_tox = int(getattr(engine, "cohort_size", 3))
        return {
            "type": "form",
            "title": "Fill in this cohort",
            "fields": [
                {"name": "tox_i", "label": "DLT count", "input_type": "number", "min": 0, "max": max_tox, "value": 0}
            ],
        }

    if state.stage in {"trial", "done"} and state.validated_config is not None:
        if state.validated_config.get("design") == "BOIN":
            return {
                "type": "protocol_export",
                "enabled": True,
                "label": "Export Protocol",
                "hint": "",
            }

    return {"type": "free_text"}


def export_protocol(state: SessionState) -> Dict[str, Any]:
    if state.validated_config is None:
        return {"ok": False, "error": "No validated trial configuration is available."}

    raw_cfg = copy.deepcopy(state.protocol_raw_config or state.validated_config)
    validated_cfg = copy.deepcopy(state.validated_config)
    sim_result = copy.deepcopy(state.oc_result)

    path = generate_protocol_html(
        raw_cfg=raw_cfg,
        validated_cfg=validated_cfg,
        sim_result=sim_result,
        output_dir=os.path.dirname(__file__),
    )
    if not path:
        return {"ok": False, "error": "Protocol export is currently available for BOIN design only."}

    state.protocol_path = path
    return {
        "ok": True,
        "path": path,
        "filename": os.path.basename(path),
    }


def get_experiment_records(state: SessionState) -> list[Dict[str, Any]]:
    return copy.deepcopy(state.experiment_records)
