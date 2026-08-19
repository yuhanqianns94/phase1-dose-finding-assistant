"""
Interactive operating-characteristics (OC) simulation after trial config is validated.

Flow: build default OC simulation config from trial settings → show nsim, seed, and matrix
table (no JSON dump on console) → user confirms (Y) or describes edits → LLM returns
updated OC_SIM_CONFIG_JSON → repeat until user confirms → run OC (Ctrl+C can interrupt) →
ask whether to proceed to the interactive trial.

``run_oc_simulation_interactive`` requires ``oc_llm_messages_complete`` (from ``GPT_Engine``).
"""

from __future__ import annotations

import copy
import json
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np

from cli_input import read_line_or_exit
from config import SIMULATION_NSIM, SIMULATION_SEED
from config_checker import (
    ensure_sim_ready_config,
    n_dose_for_oc_simulation,
    validate_config,
    validate_oc_sim_params,
    validate_scenarios_true_dlt_matrix,
)
from prompts import (
    OC_BACK_OR_QUIT,
    OC_BANNER_LINE,
    OC_ERR_UNKNOWN_DESIGN_SIM,
    OC_ERROR_SIM_FAILED,
    OC_ERROR_USER_INPUT,
    OC_MATRIX_PREVIEW_NOTE,
    OC_POST_SIM_NOT_PROCEEDING,
    OC_PROCEED_TO_INTERACTIVE_TRIAL,
    OC_RETRY_MENU_GENERIC,
    OC_RETRY_MENU_INPUT,
    OC_RUNNING,
    OC_SEPARATOR,
    OC_SIM_CONFIG_INVALID,
    OC_SIM_CONSOLE_HEADER,
    OC_SIM_INTERRUPT_HINT,
    OC_SIM_INTERRUPTED,
    OC_SIM_LLM_PARSE_FAILED,
    OC_SIM_MODEL_SAYS,
    OC_SIM_NATURAL_OR_CONFIRM,
    OC_SIM_NSIM_LINE,
    OC_SIM_SEED_LINE,
    OC_SIM_VALIDATION_FAILED,
    OC_TITLE,
    OC_TRUE_DLT_MATRIX_HEADER,
    SYSTEM_OC_SIM_EDITOR,
)
from sim_scenario_matrix import default_sim_scenarios_true_dlt

Outcome = Literal["proceed", "restart", "exit"]

OC_SIM_JSON_MARKER = "OC_SIM_CONFIG_JSON:"
LAST_OC_SIM_RESULT: Optional[Dict[str, Any]] = None


def get_last_oc_simulation_result() -> Optional[Dict[str, Any]]:
    """Return the latest OC simulation result, if one was run successfully."""
    return LAST_OC_SIM_RESULT


def build_default_oc_sim_config(trial_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Default OC JSON: nsim/seed from config, matrix from ``default_sim_scenarios_true_dlt``."""
    dm = default_sim_scenarios_true_dlt(trial_cfg)
    return {
        "nsim": int(SIMULATION_NSIM),
        "seed": int(SIMULATION_SEED),
        "scenarios_true_dlt": [
            [round(float(x), 6) for x in row] for row in dm.tolist()
        ],
    }


def _format_true_dlt_matrix(M: np.ndarray) -> str:
    """Human-readable table; two decimal places."""
    arr = np.asarray(M, dtype=float)
    r, c = arr.shape
    col_w = 8
    header = " " * 14 + "".join(f"dose {j + 1}".rjust(col_w) for j in range(c))
    lines = [header]
    for i in range(r):
        row_label = f"scenario {i + 1:<2}"
        body = "".join(f"{arr[i, j]:>{col_w}.2f}" for j in range(c))
        lines.append(row_label + body)
    return "\n".join(lines)


def _parse_json_object_from_text(s: str) -> Optional[Dict[str, Any]]:
    s = s.strip()
    start = s.find("{")
    if start == -1:
        return None
    dec = json.JSONDecoder()
    try:
        obj, _ = dec.raw_decode(s[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _extract_oc_sim_editor_reply(text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Parse REPLY + OC_SIM_CONFIG_JSON sections from model output."""
    t = text.strip()
    reply_txt = ""
    if "REPLY:" in t:
        a = t.find("REPLY:") + len("REPLY:")
        b = t.find(OC_SIM_JSON_MARKER, a)
        if b == -1:
            reply_txt = t[a:].strip()
        else:
            reply_txt = t[a:b].strip()
    json_blob = t
    if OC_SIM_JSON_MARKER in t:
        json_blob = t[t.find(OC_SIM_JSON_MARKER) + len(OC_SIM_JSON_MARKER) :].strip()
    cfg = _parse_json_object_from_text(json_blob)
    return reply_txt, cfg


def _normalize_oc_sim_config(
    d: Dict[str, Any], trial_cfg: Dict[str, Any]
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Validate and return JSON-serializable sim config, or None with errors."""
    if "nsim" not in d or "seed" not in d or "scenarios_true_dlt" not in d:
        return None, ["JSON must include nsim, seed, and scenarios_true_dlt."]
    nsim, seed = d["nsim"], d["seed"]
    mat = d["scenarios_true_dlt"]
    if not isinstance(nsim, int) or isinstance(nsim, bool):
        try:
            nsim = int(nsim)
        except (TypeError, ValueError):
            return None, ["nsim must be an integer."]
    if not isinstance(seed, int) or isinstance(seed, bool):
        try:
            seed = int(seed)
        except (TypeError, ValueError):
            return None, ["seed must be an integer."]
    okp, perrs = validate_oc_sim_params(nsim, seed)
    if not okp:
        return None, perrs
    try:
        arr = np.asarray(mat, dtype=float)
    except (TypeError, ValueError):
        return None, ["scenarios_true_dlt must be a numeric 2D array."]
    okm, merrs = validate_scenarios_true_dlt_matrix(arr, trial_cfg)
    if not okm:
        return None, merrs
    clean = {
        "nsim": int(nsim),
        "seed": int(seed),
        "scenarios_true_dlt": [
            [round(float(x), 6) for x in row] for row in arr.tolist()
        ],
    }
    return clean, []


def _is_oc_run_confirm(line: str) -> bool:
    s = (line or "").strip()
    if not s:
        return False
    low = s.lower()
    return low in ("y", "yes", "ok", "proceed", "run", "confirm", "confirmed", "go")


def _trial_context_blurb(trial_cfg: Dict[str, Any]) -> str:
    parts = [f"design={trial_cfg.get('design')!r}"]
    tt = trial_cfg.get("target_tox")
    # 3+3 trial CONFIG_JSON has no target_tox; OC may inject one internally — do not surface it.
    if tt is not None and trial_cfg.get("design") != "3plus3":
        parts.append(f"target_tox={tt!r}")
    try:
        k = n_dose_for_oc_simulation(trial_cfg)
        parts.append(f"K (dose levels)={k}")
    except Exception:
        pass
    return "Trial context (read-only): " + ", ".join(parts) + "."


def _run_oc_and_print_table(
    trial_cfg: Dict[str, Any],
    *,
    nsim: int,
    seed: int,
    scenarios_true_dlt: Optional[np.ndarray],
    show_progress: bool,
) -> Dict[str, Any]:
    design = trial_cfg["design"]
    kw: Dict[str, Any] = dict(
        trial_config=copy.deepcopy(trial_cfg),
        nsim=int(nsim),
        seed=int(seed),
        show_progress=show_progress,
    )
    if scenarios_true_dlt is not None:
        kw["scenarios_true_dlt"] = scenarios_true_dlt

    if design == "CRM":
        from CRM_GPT import run_crm_simulations, print_crm_simulation_table

        res = run_crm_simulations(**kw)
        print_crm_simulation_table(res)
        return res
    if design == "3plus3":
        from three_plus_three_GPT import run_3plus3_simulations, print_3plus3_simulation_table

        res = run_3plus3_simulations(**kw)
        print_3plus3_simulation_table(res)
        return res
    if design == "BOIN":
        from BOIN_GPT import run_boin_simulations, print_boin_simulation_table

        res = run_boin_simulations(**kw)
        print_boin_simulation_table(res)
        return res
    raise ValueError(OC_ERR_UNKNOWN_DESIGN_SIM.format(design=design))


def run_oc_simulation_interactive(
    raw_cfg: Dict[str, Any],
    *,
    oc_llm_messages_complete: Callable[[List[Dict[str, str]]], str],
) -> Outcome:
    """
    OC step: default sim JSON → user confirms or edits via LLM → run sim → proceed / restart / exit.
    """
    global LAST_OC_SIM_RESULT
    LAST_OC_SIM_RESULT = None
    trial_cfg = ensure_sim_ready_config(raw_cfg)
    ok, errs, _ = validate_config(trial_cfg)
    if not ok:
        print(OC_SIM_VALIDATION_FAILED.format(errors="\n- ".join(errs)))
        sub = read_line_or_exit(OC_BACK_OR_QUIT)
        if sub is None:
            return "exit"
        sub = sub.lower()
        return "restart" if sub == "1" else "exit"

    try:
        sim_cfg: Dict[str, Any] = build_default_oc_sim_config(trial_cfg)
    except Exception as ex:
        print(OC_MATRIX_PREVIEW_NOTE.format(exc=ex))
        sub = read_line_or_exit(OC_BACK_OR_QUIT)
        if sub is None:
            return "exit"
        return "restart" if sub.strip().lower() == "1" else "exit"

    llm_messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_OC_SIM_EDITOR}]

    while True:
        while True:
            print("\n" + OC_BANNER_LINE)
            print(OC_TITLE)
            print(OC_BANNER_LINE)
            print()
            print(OC_SIM_CONSOLE_HEADER)
            print(OC_SIM_NSIM_LINE.format(nsim=sim_cfg["nsim"]))
            print(OC_SIM_SEED_LINE.format(seed=sim_cfg["seed"]))
            print()
            print(OC_TRUE_DLT_MATRIX_HEADER)
            print(_format_true_dlt_matrix(np.asarray(sim_cfg["scenarios_true_dlt"], dtype=float)))

            user_line = read_line_or_exit(OC_SIM_NATURAL_OR_CONFIRM)
            if user_line is None:
                return "exit"

            if _is_oc_run_confirm(user_line):
                normalized, verrs = _normalize_oc_sim_config(sim_cfg, trial_cfg)
                if normalized is None:
                    print(OC_SIM_CONFIG_INVALID.format(errors="\n- ".join(verrs)))
                    continue
                sim_cfg = normalized
                break

            ctx = _trial_context_blurb(trial_cfg)
            payload = (
                f"{ctx}\n\n"
                f"Current OC simulation config JSON:\n"
                f"{json.dumps(sim_cfg, indent=2, ensure_ascii=False)}\n\n"
                f"User instruction (natural language):\n{user_line.strip()}"
            )
            llm_messages.append({"role": "user", "content": payload})
            reply = oc_llm_messages_complete(llm_messages)
            llm_messages.append({"role": "assistant", "content": reply})

            reply_txt, parsed = _extract_oc_sim_editor_reply(reply)
            if reply_txt:
                print(OC_SIM_MODEL_SAYS.format(text=reply_txt))

            if parsed is None:
                print(OC_SIM_LLM_PARSE_FAILED)
                continue

            normalized, verrs = _normalize_oc_sim_config(parsed, trial_cfg)
            if normalized is None:
                print(OC_SIM_CONFIG_INVALID.format(errors="\n- ".join(verrs)))
                continue

            sim_cfg = normalized

        show_progress = True
        print(OC_RUNNING)
        print(OC_SIM_INTERRUPT_HINT, end="")
        scenarios_arr = np.asarray(sim_cfg["scenarios_true_dlt"], dtype=float)
        try:
            LAST_OC_SIM_RESULT = _run_oc_and_print_table(
                trial_cfg,
                nsim=int(sim_cfg["nsim"]),
                seed=int(sim_cfg["seed"]),
                scenarios_true_dlt=scenarios_arr,
                show_progress=show_progress,
            )
        except KeyboardInterrupt:
            print(OC_SIM_INTERRUPTED)
            retry = read_line_or_exit(OC_RETRY_MENU_INPUT)
            if retry is None:
                return "exit"
            retry = retry.lower()
            if retry == "b":
                return "restart"
            if retry in ("q", "quit", "exit"):
                return "exit"
            continue
        except (ValueError, json.JSONDecodeError, TypeError) as e:
            print(OC_ERROR_USER_INPUT.format(exc=e))
            retry = read_line_or_exit(OC_RETRY_MENU_INPUT)
            if retry is None:
                return "exit"
            retry = retry.lower()
            if retry == "b":
                return "restart"
            if retry in ("q", "quit", "exit"):
                return "exit"
            continue
        except Exception as e:
            print(OC_ERROR_SIM_FAILED.format(exc=e))
            retry = read_line_or_exit(OC_RETRY_MENU_GENERIC)
            if retry is None:
                return "exit"
            retry = retry.lower()
            if retry == "b":
                return "restart"
            if retry in ("q", "quit", "exit"):
                return "exit"
            continue

        print(OC_SEPARATOR, end="")
        pr_raw = read_line_or_exit(OC_PROCEED_TO_INTERACTIVE_TRIAL)
        if pr_raw is None:
            return "exit"
        pl = pr_raw.strip().lower()
        if pl in ("", "y", "yes") or _is_oc_run_confirm(pr_raw):
            return "proceed"

        while True:
            sub = read_line_or_exit(OC_POST_SIM_NOT_PROCEEDING)
            if sub is None:
                return "exit"
            sub = sub.strip().lower()
            if sub == "1":
                return "restart"
            if sub in ("q", "quit", "exit"):
                return "exit"
            if sub == "2":
                sim_cfg = build_default_oc_sim_config(trial_cfg)
                llm_messages = [{"role": "system", "content": SYSTEM_OC_SIM_EDITOR}]
                break
            print("\n[System] Enter 1, 2, or q.\n")
