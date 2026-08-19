"""
GPT_Engine.py

Workflow:
1) User describes the Phase I experiment in plain language.
2) Model returns:
   - SUMMARY: a concise textual summary
   - CONFIG_JSON: a single JSON object (missing fields use null or [])
   - CONFIRM: ask user to reply 'yes' to confirm or provide corrections
3) If user replies 'yes', validate CONFIG_JSON via config_checker.py.
4) If validation fails, send validation errors back to the model so it can ask
   targeted questions and produce a corrected summary + JSON.
5) When validation passes, an operating-characteristics simulation may run
   (``sim_workflow.run_oc_simulation_interactive``) unless disabled via
   ``app_config.RUN_OC_SIMULATION`` / env ``RUN_OC_SIMULATION`` or
   ``run_workflow_chat(run_oc_simulation=False)``. If enabled: nsim, seed, and matrix
   table; user edits via LLM; OC runs (Ctrl+C can interrupt); then proceed or re-configure.
   If disabled: no OC interaction; validated config is saved for the interactive trial.
6) On success, the final validated config is stored in module-level ``config`` (after OC if enabled, or immediately if OC is skipped).

Supported designs:
- CRM
- 3plus3
- BOIN

External access:
- from GPT_Engine import config, get_config, get_last_assistant_reply
"""

from __future__ import annotations

import os
import copy
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import requests

from dotenv import load_dotenv

from cli_input import read_line_or_exit
import config as app_config
from config_checker import validate_config
from prompts import (
    ASSISTANT_CONFIRM_LABEL,
    ASSISTANT_HEADER,
    ASSISTANT_REDACTED_CONFIG,
    ASSISTANT_SUMMARY_LABEL,
    SYSTEM_CONFIG_VALIDATED,
    SYSTEM_NO_CONFIG_YET,
    SYSTEM_OC_NEXT,
    SYSTEM_OC_SKIPPED,
    SYSTEM_QUIT_BEFORE_TRIAL,
    SYSTEM_RESTART_TRIAL_SETUP,
    SYSTEM_SAVED_CONFIG,
    SYSTEM_PROMPT,
    WORKFLOW_API_KEY_ERROR,
    WORKFLOW_BASE_URL,
    WORKFLOW_BYE,
    WORKFLOW_EXIT_HINT,
    WORKFLOW_MODEL,
    WORKFLOW_TITLE,
    WORKFLOW_USER_PROMPT,
    FORMAT_RETRY_USER,
    build_validation_feedback_prompt,
)
from sim_workflow import get_last_oc_simulation_result, run_oc_simulation_interactive
from protocol_writer import generate_protocol_html


config: Optional[Dict[str, Any]] = None
last_assistant_reply: str = ""


def get_config() -> Optional[Dict[str, Any]]:
    """Return the latest validated config dict (or None)."""
    return config


def get_last_assistant_reply() -> str:
    """Return the latest raw assistant reply text (includes SUMMARY/CONFIG_JSON/CONFIRM)."""
    return last_assistant_reply


# ============================================================
# 1) Configuration
# ============================================================

DOTENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(DOTENV_PATH)

API_KEY_ENV = "DASHSCOPE_API_KEY"
API_KEY = os.getenv(API_KEY_ENV)

# Beijing (default)
BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1"
)

MODEL = os.getenv("QWEN_MODEL")

TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
TIMEOUT_SEC = float(os.getenv("TIMEOUT_SEC", "60"))


def chat_completions(
    base_url,
    api_key,
    model,
    messages,
    temperature,
    timeout,
):
    """Call the OpenAI-compatible Chat Completions endpoint."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    return resp.json()


def extract_assistant_text(resp: Dict[str, Any]) -> str:
    """Extract assistant message content from OpenAI-style response."""
    return (
        resp.get("choices", [{}])[0]
        .get("message", {})
        .get("content", "")
    )


def workflow_reply_has_required_markers(text: str) -> bool:
    """True if the reply contains SUMMARY: / CONFIG_JSON: / CONFIRM: in that order."""
    if not (text or "").strip():
        return False
    i_s = text.find("SUMMARY:")
    i_j = text.find("CONFIG_JSON:")
    i_c = text.find("CONFIRM:")
    if i_s < 0 or i_j < 0 or i_c < 0:
        return False
    return i_s < i_j < i_c


def complete_workflow_assistant_text(messages: List[Dict[str, str]]) -> str:
    """
    Run one chat completion; if section markers are missing or out of order, append one
    synthetic user turn (FORMAT_RETRY_USER) and call again.
    """
    resp = chat_completions(
        base_url=BASE_URL,
        api_key=API_KEY,
        model=MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        timeout=TIMEOUT_SEC,
    )
    text = extract_assistant_text(resp)
    if workflow_reply_has_required_markers(text):
        return text
    messages.append({"role": "assistant", "content": text})
    messages.append({"role": "user", "content": FORMAT_RETRY_USER})
    resp2 = chat_completions(
        base_url=BASE_URL,
        api_key=API_KEY,
        model=MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        timeout=TIMEOUT_SEC,
    )
    return extract_assistant_text(resp2)


def _slice_until_first_of(text: str, start_marker: str, end_markers: Tuple[str, ...]) -> str:
    """Slice from after start_marker to the earliest end_marker (exclusive)."""
    s = text.find(start_marker)
    if s == -1:
        return ""
    s += len(start_marker)
    end_pos = len(text)
    for em in end_markers:
        e = text.find(em, s)
        if e != -1 and e < end_pos:
            end_pos = e
    return text[s:end_pos].strip()


def _extract_first_json_fence_body(text: str) -> str:
    """Return inner text of the first ```json / ``` fence whose body looks like JSON."""
    i = 0
    n = len(text)
    while i < n:
        tick = text.find("```", i)
        if tick == -1:
            return ""
        nl = text.find("\n", tick + 3)
        if nl == -1:
            return ""
        lang = text[tick + 3 : nl].strip().lower()
        body_start = nl + 1
        close = text.find("```", body_start)
        if close == -1:
            return ""
        body = text[body_start:close].strip()
        lead = body.lstrip()
        if lang == "json" or (lang == "" and lead.startswith(("{", "["))):
            return body
        i = close + 3
    return ""


def _redact_fenced_json_blocks(text: str) -> str:
    """Replace fenced JSON blocks so console output hides config payloads."""
    if not text:
        return text
    result: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        tick = text.find("```", i)
        if tick == -1:
            result.append(text[i:])
            break
        result.append(text[i:tick])
        nl = text.find("\n", tick + 3)
        if nl == -1:
            result.append(text[tick:])
            break
        lang = text[tick + 3 : nl].strip().lower()
        body_start = nl + 1
        close = text.find("```", body_start)
        if close == -1:
            result.append(text[tick:])
            break
        body = text[body_start:close]
        stripped = body.lstrip()
        if lang == "json" or (lang == "" and stripped.startswith(("{", "["))):
            result.append("```\n[HIDDEN]\n```")
            i = close + 3
            continue
        result.append(text[tick : close + 3])
        i = close + 3
    return "".join(result)


def _strip_role_labels(text: str) -> str:
    """Remove stray role labels occasionally echoed by the model."""
    if not text:
        return text
    cleaned_lines: List[str] = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:You|Assistant)\s*:\s*", "", line, flags=re.IGNORECASE)
        cleaned_lines.append(cleaned)
    return "\n".join(cleaned_lines).strip()


_SUMMARY_END_MARKERS: Tuple[str, ...] = (
    "CONFIG_JSON:",
    "```json",
    "### JSON Configuration:",
    "### JSON configuration:",
    "## JSON Configuration:",
    "### Configuration (JSON):",
    "```",
)

_CONFIG_END_MARKERS: Tuple[str, ...] = (
    "CONFIRM:",
    "### CONFIRMATION:",
    "## CONFIRMATION:",
    "### Confirmation:",
    "## Confirmation:",
)


def extract_sections(reply_text: str) -> Tuple[str, str, str]:
    """
    Extract SUMMARY / CONFIG_JSON / CONFIRM sections from the assistant reply.
    Returns (summary, config_json_text, confirm).
    """
    text = reply_text.strip()

    def _slice(start_marker: str, end_marker: Optional[str]) -> str:
        s = text.find(start_marker)
        if s == -1:
            return ""
        s += len(start_marker)
        if end_marker is None:
            return text[s:].strip()
        e = text.find(end_marker, s)
        if e == -1:
            return text[s:].strip()
        return text[s:e].strip()

    summary = _slice_until_first_of(text, "SUMMARY:", _SUMMARY_END_MARKERS)

    config_json_text = ""
    if "CONFIG_JSON:" in text:
        s = text.find("CONFIG_JSON:") + len("CONFIG_JSON:")
        end_pos = len(text)
        for em in _CONFIG_END_MARKERS:
            e = text.find(em, s)
            if e != -1 and e < end_pos:
                end_pos = e
        config_json_text = text[s:end_pos].strip()
    if not config_json_text:
        config_json_text = _extract_first_json_fence_body(text)

    confirm = _slice("CONFIRM:", None)
    if not confirm:
        for sm in ("### CONFIRMATION:", "## CONFIRMATION:", "### Confirmation:", "## Confirmation:"):
            confirm = _slice(sm, None)
            if confirm:
                break

    return summary, config_json_text, confirm


def extract_config_from_reply(reply_text: str) -> Optional[Dict[str, Any]]:
    """
    Extract the CONFIG_JSON object from reply_text and return it as a dict.

    Behavior:
    - Prefer parsing the first JSON object AFTER the marker 'CONFIG_JSON:' (case-sensitive).
    - If marker is not found or parsing fails there, fallback to extracting the first JSON
      object in the entire reply_text.
    - Only accept it if the parsed value is a JSON object (Python dict).
    - Return None if no JSON object can be extracted.

    Parameters
    ----------
    reply_text : str
        Raw text that may contain SUMMARY/CONFIG_JSON/CONFIRM and extra text.

    Returns
    -------
    Optional[Dict[str, Any]]
        Parsed CONFIG_JSON dict, or None if extraction fails.
    """
    if not reply_text:
        return None

    text = reply_text.strip()
    marker = "CONFIG_JSON:"

    def _parse_first_json_object(s: str) -> Optional[Dict[str, Any]]:
        s = s.strip()
        start = s.find("{")
        if start == -1:
            return None
        decoder = json.JSONDecoder()
        try:
            obj, _end = decoder.raw_decode(s[start:])
        except json.JSONDecodeError:
            return None
        return obj if isinstance(obj, dict) else None

    # 1) Prefer JSON after CONFIG_JSON:
    idx = text.find(marker)
    if idx != -1:
        tail = text[idx + len(marker):].strip()
        obj = _parse_first_json_object(tail)
        if obj is not None:
            return obj

    # 2) Fallback: first JSON in whole reply
    return _parse_first_json_object(text)


def print_assistant_summary_only(reply_text: str) -> None:
    """
    Print only SUMMARY + CONFIRM to console, hiding CONFIG_JSON.
    """
    summary, _cfg, confirm = extract_sections(reply_text)

    if not summary and not confirm:
        redacted = _strip_role_labels(reply_text)
        # crude redaction: replace anything between "CONFIG_JSON:" and "CONFIRM:"
        if "CONFIG_JSON:" in redacted and "CONFIRM:" in redacted:
            a = redacted.find("CONFIG_JSON:")
            b = redacted.find("CONFIRM:", a)
            redacted = redacted[:a] + ASSISTANT_REDACTED_CONFIG + redacted[b:]
        redacted = _redact_fenced_json_blocks(redacted)
        print(ASSISTANT_HEADER, redacted, "\n")
        return

    print(ASSISTANT_HEADER)
    if summary:
        print(ASSISTANT_SUMMARY_LABEL + _strip_role_labels(_redact_fenced_json_blocks(summary)) + "\n")
    if confirm:
        print(ASSISTANT_CONFIRM_LABEL + _strip_role_labels(_redact_fenced_json_blocks(confirm)) + "\n")


# ============================================================
# 4) Workflow loop with validation
# ============================================================

def run_workflow_chat(
    *,
    run_oc_simulation: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """
    Interactive workflow:
    - user describes trial
    - model outputs summary + config + confirm
    - user replies 'yes' to validate
    - if invalid, loop to fix; if valid, optionally run OC then store module-level ``config``

    Parameters
    ----------
    run_oc_simulation
        If ``None``, use ``app_config.RUN_OC_SIMULATION`` (from ``config.py`` / env ``RUN_OC_SIMULATION``).
        If ``False``, skip the OC step entirely (no console interaction).

    Console output policy:
    - Do NOT print CONFIG_JSON.
    - Print only SUMMARY + CONFIRM.
    """
    global config, last_assistant_reply

    if not API_KEY or not API_KEY.startswith("sk-"):
        raise RuntimeError(WORKFLOW_API_KEY_ERROR.format(env=API_KEY_ENV))

    print(WORKFLOW_TITLE)
    print(WORKFLOW_BASE_URL.format(base_url=BASE_URL))
    print(WORKFLOW_MODEL.format(model=MODEL))
    print(WORKFLOW_EXIT_HINT)

    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    candidate_config: Optional[Dict[str, Any]] = None

    while True:
        user_text = read_line_or_exit(WORKFLOW_USER_PROMPT)
        if user_text is None:
            print(WORKFLOW_BYE)
            break
        if not user_text:
            continue

        # If the user confirms, validate the latest candidate_config
        if user_text.lower() == "yes":
            if candidate_config is None:
                print(SYSTEM_NO_CONFIG_YET)
                continue

            protocol_raw_config = copy.deepcopy(candidate_config)

            ok, errors, questions = validate_config(candidate_config)
            if ok:
                print(SYSTEM_CONFIG_VALIDATED)
                oc_on = (
                    app_config.RUN_OC_SIMULATION
                    if run_oc_simulation is None
                    else run_oc_simulation
                )
                if not oc_on:
                    print(SYSTEM_OC_SKIPPED)
                    config = candidate_config
                    print(SYSTEM_SAVED_CONFIG)
                    return config

                print(SYSTEM_OC_NEXT)

                def _oc_llm_complete(msgs: List[Dict[str, str]]) -> str:
                    r = chat_completions(
                        base_url=BASE_URL,
                        api_key=API_KEY,
                        model=MODEL,
                        messages=msgs,
                        temperature=TEMPERATURE,
                        timeout=TIMEOUT_SEC,
                    )
                    return extract_assistant_text(r)

                outcome = run_oc_simulation_interactive(
                    candidate_config,
                    oc_llm_messages_complete=_oc_llm_complete,
                )
                if outcome == "proceed":
                    config = candidate_config
                    if candidate_config.get("design") == "BOIN":
                        sim_result = get_last_oc_simulation_result()
                        protocol_path = generate_protocol_html(
                            raw_cfg=protocol_raw_config,
                            validated_cfg=candidate_config,
                            sim_result=sim_result,
                            output_dir=os.path.dirname(__file__),
                        )
                        if protocol_path:
                            print(f"\n[System] Saved protocol HTML to: {protocol_path}\n")
                    print(SYSTEM_SAVED_CONFIG)
                    return config
                if outcome == "restart":
                    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                    candidate_config = None
                    print(SYSTEM_RESTART_TRIAL_SETUP)
                    continue
                # exit
                print(SYSTEM_QUIT_BEFORE_TRIAL)
                return None

            # Validation failed -> ask model to query user & revise
            feedback = build_validation_feedback_prompt(errors, questions, candidate_config)
            messages.append({"role": "user", "content": feedback})

            last_assistant_reply = complete_workflow_assistant_text(messages)
            messages.append({"role": "assistant", "content": last_assistant_reply})

            # Print only SUMMARY + CONFIRM
            print_assistant_summary_only(last_assistant_reply)

            candidate_config = extract_config_from_reply(last_assistant_reply)
            continue

        messages.append({"role": "user", "content": user_text})

        last_assistant_reply = complete_workflow_assistant_text(messages)
        messages.append({"role": "assistant", "content": last_assistant_reply})

        print_assistant_summary_only(last_assistant_reply)

        candidate_config = extract_config_from_reply(last_assistant_reply)

    return None


if __name__ == "__main__":
    run_workflow_chat()