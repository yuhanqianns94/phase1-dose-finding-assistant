"""
Main.py

Entry script:
1) Run the LLM workflow chat to extract and validate a trial CONFIG; optionally run the
   OC simulation step (see ``config.RUN_OC_SIMULATION`` or env ``RUN_OC_SIMULATION``,
   or ``run_workflow_chat(run_oc_simulation=False)``).
2) Dispatch to CRM, 3+3, or BOIN interactive trial based on config["design"].
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from GPT_Engine import run_workflow_chat, get_config
from CRM_GPT import run_CRM
from three_plus_three_GPT import run_3plus3
from BOIN_GPT import run_BOIN
from prompts import MAIN_UNKNOWN_DESIGN



def main() -> None:
    # Step 1: Run the workflow chat until a validated config is produced
    cfg: Optional[Dict[str, Any]] = run_workflow_chat()

    # Step 2: Fallback to getter if needed
    if cfg is None:
        cfg = get_config()

    if cfg is None:
        # User typed exit/quit during workflow or OC, or closed without a saved config
        return

    design = cfg["design"]

    if design == "CRM":
        run_CRM(cfg)
    elif design == "3plus3":
        run_3plus3(cfg)
    elif design == "BOIN":
        run_BOIN(cfg)
    else:
        raise RuntimeError(MAIN_UNKNOWN_DESIGN.format(design=cfg["design"]))



if __name__ == "__main__":
    main()

#run webpage
#uvicorn web_app:app --host 0.0.0.0 --port 8000
#open browser to http://localhost:8000