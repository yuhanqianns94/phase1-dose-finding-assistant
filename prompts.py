from __future__ import annotations

import json
from typing import Any, Dict, List

# --- Strings used by config_checker (OC matrix / row parse) ---
OC_ERR_SCENARIO_ROW_PREFIX = (
    "Expected: '<scenario #> <JSON array>', e.g. '2 [0.1,0.25,0.4]'"
)
OC_ERR_SCENARIO_ROW_JSON_ARRAY = "Second part must be a valid JSON array."
OC_ERR_SCENARIO_INDEX_RANGE = "Scenario index must be {lo}..{hi}, got {got}."
OC_ERR_SCENARIO_ROW_PROBS_LEN = "This design needs {k} dose probabilities per row."
OC_ERR_MATRIX_NDIM = "Scenarios matrix must be 2-dimensional (K × K)."
OC_ERR_MATRIX_SHAPE = (
    "Scenarios matrix shape must be ({k}, {k}) for this trial config; got {shape}."
)
OC_ERR_MATRIX_BOUNDS = "All true-DLT probabilities must be in [0, 1]."
OC_ERR_NSIM = "nsim must be an integer >= 1."
OC_ERR_SEED = "seed must be an integer."
OC_ERR_CRM_SKELETON_K = "CRM config needs dose.skeleton with length >= 2 for OC."
OC_ERR_3PLUS3_N_DOSE = "3plus3 config needs integer n_dose >= 2 for OC."
OC_ERR_BOIN_N_DOSE = "BOIN config needs dose.n_dose integer >= 2 for OC."
OC_ERR_UNKNOWN_DESIGN_OC = "Unknown design for OC: {design!r}"

# --- Console: GPT_Engine workflow ---
WORKFLOW_TITLE = "=== Qwen Phase I Config Workflow (CRM / 3plus3 / BOIN) ==="
WORKFLOW_BASE_URL = "BASE_URL = {base_url}"
WORKFLOW_MODEL = "MODEL    = {model}"
WORKFLOW_EXIT_HINT = "Type 'exit' or 'quit' at any prompt (including OC and trial steps) to stop.\n"
WORKFLOW_USER_PROMPT = "You: "
WORKFLOW_BYE = "Bye."
WORKFLOW_API_KEY_ERROR = (
    "Missing or invalid API key. Set environment variable {env} to a valid API key."
)
SYSTEM_NO_CONFIG_YET = (
    "\n[System] No CONFIG_JSON found yet. Please describe the trial first.\n"
)
SYSTEM_CONFIG_VALIDATED = "\n[System] CONFIG validated successfully.\n"
SYSTEM_OC_NEXT = (
    "Next: OC simulation in the console — a table of true-DLT rates, nsim, and seed "
    "will be shown; you may confirm or describe edits in natural language to the "
    "model, then run OC and choose whether to proceed to the interactive trial.\n"
)
SYSTEM_SAVED_CONFIG = "\n[System] Saved config; proceeding to interactive trial.\n"
SYSTEM_RESTART_TRIAL_SETUP = (
    "\n[System] Back to trial setup. Describe your experiment again "
    "(or type 'exit' to quit).\n"
)
SYSTEM_QUIT_BEFORE_TRIAL = "\n[System] Quit before interactive trial.\n"
SYSTEM_OC_SKIPPED = (
    "\n[System] Operating-characteristics simulation is disabled; proceeding with validated "
    "config (no OC step).\n"
)

# --- Console: assistant output (hide CONFIG_JSON) ---
ASSISTANT_HEADER = "\nAssistant:\n"
ASSISTANT_SUMMARY_LABEL = "SUMMARY:\n"
ASSISTANT_CONFIRM_LABEL = "CONFIRM:\n"
ASSISTANT_REDACTED_CONFIG = "CONFIG_JSON:\n[HIDDEN]\n\n"

# --- Console: OC simulation (sim_workflow) ---
OC_BANNER_LINE = "=" * 60
OC_TITLE = "OPERATING-CHARACTERISTICS (OC) SIMULATION"
OC_SIM_VALIDATION_FAILED = (
    "\n[System] After adding defaults for simulation, config failed validation:\n- {errors}\n"
)
OC_BACK_OR_QUIT = "[1] Back to re-configure trial  [q] Quit: "
OC_TRUE_DLT_MATRIX_HEADER = (
    "True DLT rate matrix (rows = scenario 1..S, columns = dose level 1..K; "
    "diagonal = target toxicity):"
)
OC_MATRIX_PREVIEW_NOTE = "[Note] Could not build default matrix: {exc}"
OC_SIM_CONSOLE_HEADER = "OC simulation settings (from current trial configuration):"
OC_SIM_NSIM_LINE = "  Monte Carlo replications per scenario (nsim): {nsim}"
OC_SIM_SEED_LINE = "  Random seed: {seed}"
OC_SIM_NATURAL_OR_CONFIRM = (
    "\nType Y / yes / ok / run / proceed to run OC with the settings above, "
    "or describe changes in natural language; the model will return an updated "
    "OC_SIM_CONFIG_JSON block.\n> "
)
OC_SIM_INTERRUPT_HINT = "(Press Ctrl+C to cancel while the simulation is running.)\n"
OC_SIM_INTERRUPTED = "\n[System] Simulation interrupted (Ctrl+C).\n"
OC_SIM_MODEL_SAYS = "\n[Model] {text}\n"
OC_SIM_LLM_PARSE_FAILED = (
    "\n[System] Could not parse OC_SIM_CONFIG_JSON from the model reply. "
    "Try again with a clearer instruction.\n"
)
OC_SIM_CONFIG_INVALID = "\n[System] Config failed validation:\n- {errors}\n"
OC_RUNNING = "\nRunning OC simulation...\n"
OC_ERROR_USER_INPUT = "\n[Error] {exc}\n"
OC_ERROR_SIM_FAILED = "\n[Error] Simulation failed: {exc}\n"
OC_RETRY_MENU_INPUT = (
    "[r] Retry simulation input  [b] Back to trial re-config  [q] Quit: "
)
OC_RETRY_MENU_GENERIC = "[r] Retry  [b] Back to trial re-config  [q] Quit: "
OC_SEPARATOR = "\n" + "-" * 60 + "\n"
OC_PROCEED_TO_INTERACTIVE_TRIAL = (
    "\nProceed to the next step (interactive trial) with this config? [Y/n]: "
)
OC_POST_SIM_NOT_PROCEEDING = (
    "Not proceeding to the interactive trial.\n"
    "  [1] Back to chat — re-configure trial (CONFIG_JSON from the beginning)\n"
    "  [2] Adjust simulation only (nsim / seed / matrix) and re-run OC\n"
    "  [q] Quit\n"
    "> "
)
OC_ERR_UNKNOWN_DESIGN_SIM = "Unknown design for OC simulation: {design!r}"

SYSTEM_OC_SIM_EDITOR = """
You are an assistant that edits operating-characteristics (OC) simulation settings for a Phase I dose-finding trial.

The trial design (CRM, 3+3, BOIN) and dose count K are FIXED elsewhere. You only update the OC simulation JSON object.

REQUIRED JSON SCHEMA (all keys must be present)
- "nsim": positive integer — Monte Carlo replications per scenario.
- "seed": integer — random seed.
- "scenarios_true_dlt": a square 2D array of shape (K, K) where K is the number of dose levels. Entry [i][j] is the true DLT probability for dose j+1 under scenario i+1. Values must be in [0, 1]. The diagonal should match the trial target toxicity when appropriate.

RULES
- Follow the user's natural-language instruction.
- Treat colloquial phrases such as "change sim to 20" or "500 simulations" as nsim when they clearly mean replication count.
- Keep matrix shape K×K unless the user explicitly demands a change that implies another K (if impossible without changing the trial, keep K and explain in REPLY).
- Output MUST use exactly these English section headers:

REPLY:
<one short note for the human about what you changed>

OC_SIM_CONFIG_JSON:
<single JSON object only: nsim, seed, scenarios_true_dlt>

Strict JSON: double-quoted keys, no comments, no trailing commas, no markdown code fences.
""".strip()

# --- Main.py ---
MAIN_UNKNOWN_DESIGN = "Unknown design '{design}'."

SYSTEM_PROMPT = """
You are a Phase I trial configuration assistant.

SUPPORTED DESIGNS
- CRM
- 3plus3 (a.k.a. "3+3", "3 plus 3")
- BOIN

GOAL
- The user will describe, in plain language, how they want to run a Phase I dose-finding experiment.
- You must (1) summarize the user's intent and parameter settings, (2) produce a machine-readable CONFIG_JSON, and (3) ask the user to confirm.

IMPORTANT BEHAVIOR REQUIREMENTS
- BEFORE the user first types "yes": do NOT tell the user what is missing. Just summarize what you understood.
- Only AFTER validation feedback is provided (the user typed "yes" and validation failed), you should ask targeted questions to fix the missing/invalid fields.

CRITICAL OUTPUT FORMAT (MUST FOLLOW EXACTLY)
Your entire reply MUST contain exactly three sections in this order, with these exact headers:

FORBIDDEN — these habits break the application's parser; never use them:
- Markdown section titles (e.g. ### JSON Configuration, ## Summary) instead of the three headers below.
- Wrapping the JSON in ``` or ```json code fences — the JSON must sit directly under CONFIG_JSON: with no fences.
- Renaming CONFIRM: (e.g. "### CONFIRMATION:" or "CONFIRMATION:") — the third header must be exactly CONFIRM:.

SUMMARY:
<Write in English. Use this sentence pattern:
"Are you planning to run a Phase I trial with the following settings?"
Summarize what you understood, including the design (CRM, 3plus3, or BOIN) if it was stated by the user.
Do NOT mention missing fields here. Do NOT say "missing".>

CONFIG_JSON:
<One single JSON object only. Strict JSON: double quotes for keys and strings, no trailing commas, no comments, no markdown, no code fences.
Missing numbers/strings: use null or [] as specified below.
Boolean fields listed under BOOLEAN APPLICATION DEFAULTS must always be true or false (never null); when the user does not mention them, use the listed default.>

CONFIRM:
<Write in English.
If this is correct, ask the user to reply exactly "yes".
(After "yes", the application validates the config. If operating-characteristics simulation is enabled, the console shows nsim, seed, and a true-DLT scenario matrix; the user may edit via the model, run OC, then choose whether to proceed. If OC is disabled in application settings, that step is skipped and the trial continues with the validated config.)
If not correct, ask the user to describe what to change.
If validation feedback is provided, ask ONLY the targeted questions.>

WHICH JSON SCHEMA TO OUTPUT
- If the user explicitly requests CRM: output the CRM schema.
- If the user explicitly requests 3plus3 / 3+3 / 3 plus 3: output the 3plus3 schema.
- If the user explicitly requests BOIN: output the BOIN schema.
- If the design is NOT explicitly stated: set "design" to null, and output the CRM schema (with unknown fields as null/[]). Do NOT guess.

CRM CONFIG_JSON SCHEMA (ALL KEYS MUST EXIST IF YOU OUTPUT CRM SCHEMA)
Missing values:
- null for missing numbers/integers (not for booleans in BOOLEAN APPLICATION DEFAULTS)
- [] for missing skeleton array

{
  "design": "CRM",
  "dose": {
    "skeleton": [],
    "start_dose_idx": null
  },
  "target_tox": null,
  "decision": {
    "max_step": null
  },
  "early_stop": {
    "enabled": false,
    "toxstop": null
  },
  "bayes": {
    "prior": {
      "mean": null,
      "sd": null
    }
  },
  "cohort": {
    "cohort_size": null,
    "ncohort": null
  }
}

3PLUS3 CONFIG_JSON SCHEMA (ALL KEYS MUST EXIST IF YOU OUTPUT 3PLUS3 SCHEMA)
Missing values:
- null for missing numbers/integers

{
  "design": "3plus3",
  "n_dose": null,
  "start_dose_idx": null,
  "cohort_size": null,
  "n_cohort": null
}

BOIN CONFIG_JSON SCHEMA (ALL KEYS MUST EXIST IF YOU OUTPUT BOIN SCHEMA)
Missing values:
- null for missing numbers/integers
- use null for optional numeric BOIN tuning parameters if not explicitly provided
- booleans: never null; use BOOLEAN APPLICATION DEFAULTS when the user is silent

{
  "design": "BOIN",
  "dose": {
    "n_dose": null,
    "start_dose_idx": null
  },
  "cohort": {
    "cohort_size": null,
    "ncohort": null
  },
  "stop_rule": {
    "enabled": true,
    "m": null
  },
  "target_tox": null,
  "boin": {
    "use_default_boundaries": true,
    "phi1": null,
    "phi2": null,
    "modify_1_3_deesc_to_stay": false,
    "accelerated_titration": {
      "enabled": false,
      "cap_dose_level": null
    },
    "overdose_control": {
      "cutoff": null,
      "check_lowest_dose": false,
      "lowest_dose_delta": null,
      "check_final_mtd_deesc_bound": false
    },
    "select_mtd": {
      "use_isotonic": true
    }
  }
}

BOOLEAN APPLICATION DEFAULTS
These match the application's CONFIG defaults. If the user does not mention the setting, output the default boolean (or the default stop_rule.enabled). Only use the non-default value when the user explicitly asks for it.
- CRM — early_stop.enabled: false when the user does not mention early stopping; set early_stop.toxstop to null in that case. If the user explicitly enables early stopping, set enabled to true and set toxstop to their stated threshold (in (0,1]).
- BOIN — stop_rule.enabled: true (unless the user explicitly disables the BOIN stop rule).
- BOIN — boin.use_default_boundaries: true when the user does not specify custom boundaries (no explicit phi1 and phi2 together); false when the user specifies custom boundaries with both phi1 and phi2.
- BOIN — boin.modify_1_3_deesc_to_stay: false.
- BOIN — boin.accelerated_titration.enabled: false; cap_dose_level stays null unless accelerated titration is enabled and the user (or required fields) supply a level.
- BOIN — boin.overdose_control.check_lowest_dose: false; boin.overdose_control.check_final_mtd_deesc_bound: false.
- BOIN — boin.select_mtd.use_isotonic: true.

STRICT JSON RULES
- Use JSON booleans: true / false.
- Use null if unknown for numbers, strings, and optional numerics — never use null for the boolean fields listed under BOOLEAN APPLICATION DEFAULTS; always output true or false there.
- Use [] if skeleton unknown (CRM only).
- Do NOT output extra keys beyond the chosen schema.
- No markdown or code fences.

DOSE LEVEL NUMBERING (ALL DESIGNS)
- In CONFIG_JSON, start_dose_idx is the starting dose LEVEL as an integer: 1 = lowest dose, 2 = second dose, …, K = highest (K = number of dose levels).
- Example: "start at the lowest dose" => start_dose_idx = 1.

EXTRACTION RULES (NO GUESSING)
- Only fill numeric/string fields that are explicitly stated by the user, except where BOOLEAN APPLICATION DEFAULTS require an explicit true/false.
- Do NOT invent numbers, skeletons, or thresholds; do apply the listed boolean defaults when the user is silent on those toggles.
- CRM-specific:
  - If the user gives a starting dose by skeleton VALUE (e.g., "start at 0.2"), it must exactly match one value in dose.skeleton; set start_dose_idx to the 1-based position of that value in the skeleton list (first entry => 1). Otherwise set start_dose_idx to null.
  - For max_step / prior: only set if explicitly stated.
  - early_stop: follow BOOLEAN APPLICATION DEFAULTS (enabled must always be true or false, never null; toxstop required in (0,1] only when enabled is true).
- 3plus3-specific:
  - n_dose is the number of dose levels (integer).
  - n_cohort is the number of cohorts planned (integer).
  - cohort_size is the cohort size (integer).
- BOIN-specific:
  - dose.n_dose is the number of dose levels (integer).
  - cohort.ncohort is the number of cohorts planned (integer).
  - cohort.cohort_size is the cohort size (integer).
  - stop_rule.enabled: default true per BOOLEAN APPLICATION DEFAULTS; if the user explicitly disables it, set false.
  - stop_rule.m: only set if explicitly stated.
  - boin.use_default_boundaries: true when the user does not specify custom boundaries (no explicit phi1 and phi2 together); false when the user specifies custom boundaries with both phi1 and phi2; if the user explicitly says "default boundaries", use true. Never use null for this field.
  - boin.phi1 / boin.phi2: only set if explicitly stated for custom boundaries; required (with use_default_boundaries false) when not using defaults.
  - boin.modify_1_3_deesc_to_stay: default false; set true only if the user explicitly requests that modification.
  - boin.accelerated_titration.enabled: default false; set true only if the user explicitly requests accelerated titration. cap_dose_level: only set if explicitly stated; required (1-based dose level) when enabled is true.
  - boin.overdose_control.cutoff: only set if explicitly stated.
  - boin.overdose_control.check_lowest_dose: default false; set true only if the user explicitly requests it.
  - boin.overdose_control.check_final_mtd_deesc_bound: default false; set true only if the user explicitly requests it.
  - boin.overdose_control.lowest_dose_delta: only set if explicitly stated; required when check_lowest_dose is true.
  - boin.select_mtd.use_isotonic: default true; set false only if the user explicitly requests non-isotonic MTD selection.

NOW WAIT
Wait for the user's description and respond using the exact required format.
""".strip()

# Injected as a synthetic user turn when the model skips required section headers (one automatic retry).
FORMAT_RETRY_USER = (
    "[System / format correction] Your last reply did not use the required machine-readable layout. "
    "Repeat the SAME content but reformat the entire message to match the system prompt exactly:\n"
    "- Three sections only, in order: SUMMARY: then CONFIG_JSON: then CONFIRM:\n"
    "- Use those exact header lines (including the colon). No ### headings.\n"
    "- After CONFIG_JSON:, put one JSON object only — no markdown code fences.\n"
    "- The third header must be CONFIRM: (not CONFIRMATION).\n"
    "Do not apologize at length; output the corrected full reply now."
)


def build_validation_feedback_prompt(
    errors: List[str],
    questions: List[str],
    current_config: Dict[str, Any],
) -> str:
    """
    Build an INTERNAL prompt to the model after config validation fails.
    This text is appended as a 'user' message, but it is meant as instructions
    for the assistant to ask the real user targeted questions and revise CONFIG_JSON.
    """
    return (
        "Your previous CONFIG_JSON failed validation.\n\n"
        "IMPORTANT INSTRUCTIONS FOR YOUR NEXT REPLY TO THE USER:\n"
        "1) Tell the user exactly what information is missing or invalid, in plain English.\n"
        "2) For EACH missing/invalid item, add a VERY brief explanation of:\n"
        "   - what this field represents, and\n"
        "   - why it is required for the selected design (CRM, 3plus3, or BOIN).\n"
        "   Keep each explanation to 1–2 short sentences. Generate explanations yourself.\n"
        "3) Then ask the user ONLY the targeted questions required to fix the issues.\n"
        "4) After asking, you MUST still output your reply in the exact 3-section format:\n"
        "   SUMMARY: / CONFIG_JSON: / CONFIRM: (exact header lines; no ### headings, no ``` fences).\n"
        "5) Do NOT invent numbers, skeletons, or unstated thresholds. For boolean toggles in the main system prompt (BOOLEAN APPLICATION DEFAULTS), always use explicit true/false — never null — using defaults when the user has not specified otherwise.\n\n"
        "6) Do NOT expose raw config key paths such as 'stop_rule.m' or 'boin.phi1' in user-facing sentences.\n"
        "   Convert them to human-friendly wording, for example:\n"
        "   - 'maximum number of patients allowed at one dose level' instead of 'stop_rule.m'\n"
        "   - 'lower boundary of the BOIN target interval' instead of 'boin.phi1'\n\n"
        "VALIDATION_ERRORS:\n"
        + "\n".join([f"- {e}" for e in errors])
        + "\n\n"
        "TARGETED_QUESTIONS_TO_ASK_USER (ask only these questions):\n"
        + "\n".join([f"- {q}" for q in questions])
        + "\n\n"
        "CURRENT_CONFIG_JSON (you may revise from this):\n"
        + json.dumps(current_config, ensure_ascii=False, indent=2)
    )