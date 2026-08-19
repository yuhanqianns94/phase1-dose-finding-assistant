# LLM-Assisted Phase I Dose-Finding Assistant

A research software prototype that converts natural-language Phase I trial
requirements into validated dose-finding workflows for **CRM**, **BOIN**, and
**3+3** designs.

The application connects four tasks in one workflow:

1. extract structured trial settings from a conversation;
2. validate design-specific parameters and request targeted corrections;
3. run Monte Carlo operating-characteristics simulations and interactive
   cohort-by-cohort trial execution;
4. generate an HTML protocol draft for BOIN designs.

## Why this project?

Phase I dose-finding methods require many interdependent statistical
parameters. Manually translating a clinical trial concept into executable
software can be time-consuming and error-prone. This project uses an LLM as a
natural-language interface while keeping validation, simulation, and dose
recommendations inside deterministic Python statistical engines.

The LLM does **not** directly make dose decisions.

## Main features

- Natural-language trial setup with machine-readable JSON output
- Design-specific parameter validation and guided error correction
- Interactive execution of CRM, BOIN, and 3+3 trials
- Configurable Monte Carlo operating-characteristics simulation
- Dose-selection, patient-allocation, sample-size, and early-stop summaries
- BOIN overdose control, accelerated titration, and isotonic MTD selection
- BOIN protocol generation with decision tables and simulation summaries
- FastAPI web interface and command-line workflow

## Workflow

```text
Natural-language trial description
                  |
                  v
       Structured configuration
                  |
                  v
     Validation and guided repair
                  |
                  v
 Operating-characteristics simulation
                  |
                  v
 Interactive cohort-by-cohort trial
                  |
                  v
     Results and BOIN protocol HTML
```

## Technology

- Python
- FastAPI and Uvicorn
- NumPy and SciPy
- Jinja2
- Qwen through the DashScope OpenAI-compatible API
- HTML, CSS, and JavaScript

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and provide your own DashScope API key and Qwen model name. Never
commit the completed `.env` file.

## Run the web application

```bash
uvicorn web_app:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000>.

## Run the command-line workflow

```bash
python Main.py
```

## Current scope

- Protocol export is currently implemented for BOIN designs.
- Session data is stored in memory.
- The project is a research prototype and has not been validated for clinical
  deployment, regulatory submission, or direct patient-care decisions.

## Disclaimer

This software is intended for research and educational use only. Trial designs,
simulation assumptions, and dose recommendations must be independently
reviewed by qualified clinicians and biostatisticians before any practical use.
