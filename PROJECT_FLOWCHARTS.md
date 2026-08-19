# Project Flowcharts

This document provides layered flowcharts for the current project:
- overview module architecture
- main runtime sequence
- OC simulation pipeline
- BOIN custom-scenario execution path

## 1) Overview Architecture (Modules and Dependencies)

```mermaid
flowchart TD
    MainPy[Main.py]
    GPTEngine[GPT_Engine.py]
    ConfigPy[config.py]
    ConfigChecker[config_checker.py]
    PromptsPy[prompts.py]
    CliInput[cli_input.py]
    SimWorkflow[sim_workflow.py]
    SimScenario[sim_scenario_matrix.py]
    SimProgress[sim_progress.py]
    ProtocolWriter[protocol_writer.py]
    CRMGPT[CRM_GPT.py]
    ThreePlus[three_plus_three_GPT.py]
    BOINGPT[BOIN_GPT.py]

    MainPy --> GPTEngine
    MainPy --> CRMGPT
    MainPy --> ThreePlus
    MainPy --> BOINGPT
    MainPy --> PromptsPy

    GPTEngine --> CliInput
    GPTEngine --> ConfigPy
    GPTEngine --> ConfigChecker
    GPTEngine --> PromptsPy
    GPTEngine --> SimWorkflow
    GPTEngine --> ProtocolWriter

    SimWorkflow --> ConfigPy
    SimWorkflow --> ConfigChecker
    SimWorkflow --> PromptsPy
    SimWorkflow --> CliInput
    SimWorkflow --> SimScenario
    SimWorkflow -.-> CRMGPT
    SimWorkflow -.-> ThreePlus
    SimWorkflow -.-> BOINGPT

    CRMGPT --> ConfigPy
    CRMGPT --> ConfigChecker
    CRMGPT --> PromptsPy
    CRMGPT --> CliInput
    CRMGPT --> SimScenario
    CRMGPT --> SimProgress

    ThreePlus --> ConfigPy
    ThreePlus --> ConfigChecker
    ThreePlus --> PromptsPy
    ThreePlus --> CliInput
    ThreePlus --> SimScenario
    ThreePlus --> SimProgress

    BOINGPT --> ConfigPy
    BOINGPT --> ConfigChecker
    BOINGPT --> PromptsPy
    BOINGPT --> CliInput
    BOINGPT --> SimScenario
    BOINGPT --> SimProgress

    ConfigChecker -.-> ThreePlus
    SimScenario -.-> ThreePlus
    ProtocolWriter -.-> BOINGPT
```

Legend:
- solid arrow: direct import/call dependency
- dashed arrow: lazy/runtime import dependency

## 2) Main Runtime Sequence (From Main.py)

```mermaid
flowchart TD
    StartNode[Start]
    MainEntry["Main.main()"]
    Workflow["GPT_Engine.run_workflow_chat()"]
    Validate["validate_config(candidate_config)"]
    OcGate{"RUN_OC_SIMULATION enabled?"}
    RunOc["sim_workflow.run_oc_simulation_interactive()"]
    OcOutcome{"OC outcome"}
    SaveCfg["save config in GPT_Engine"]
    GetCfg["GPT_Engine.get_config() fallback"]
    HasCfg{"Config exists?"}
    DesignDispatch{"cfg.design"}
    RunCRM["CRM_GPT.run_CRM(cfg)"]
    Run3P3["three_plus_three_GPT.run_3plus3(cfg)"]
    RunBOIN["BOIN_GPT.run_BOIN(cfg)"]
    EndNode[End]

    StartNode --> MainEntry
    MainEntry --> Workflow
    Workflow --> Validate
    Validate --> OcGate
    OcGate -->|No| SaveCfg
    OcGate -->|Yes| RunOc
    RunOc --> OcOutcome
    OcOutcome -->|proceed| SaveCfg
    OcOutcome -->|restart| Workflow
    OcOutcome -->|exit| EndNode
    SaveCfg --> GetCfg
    MainEntry --> GetCfg
    GetCfg --> HasCfg
    HasCfg -->|No| EndNode
    HasCfg -->|Yes| DesignDispatch
    DesignDispatch -->|CRM| RunCRM
    DesignDispatch -->|3plus3| Run3P3
    DesignDispatch -->|BOIN| RunBOIN
    RunCRM --> EndNode
    Run3P3 --> EndNode
    RunBOIN --> EndNode
```

## 3) OC Simulation Pipeline

```mermaid
flowchart TD
    OcStart["run_oc_simulation_interactive(raw_cfg)"]
    EnsureReady["ensure_sim_ready_config(raw_cfg)"]
    ValidateTrial["validate_config(trial_cfg)"]
    BuildDefault["build_default_oc_sim_config(trial_cfg)"]
    DefaultScenario["default_sim_scenarios_true_dlt(trial_cfg)"]
    DefaultsFromConfig["SIMULATION_NSIM and SIMULATION_SEED from config.py"]
    EditLoop["user/LLM edit OC JSON"]
    Normalize["normalize and validate OC params"]
    Dispatch["sim_workflow._run_oc_and_print_table(...)"]
    DesignBranch{"trial_cfg.design"}
    CrmSim["CRM_GPT.run_crm_simulations + table"]
    PlusSim["three_plus_three_GPT.run_3plus3_simulations + table"]
    BoinSim["BOIN_GPT.run_boin_simulations + table"]
    OcEnd["return proceed/restart/exit"]

    OcStart --> EnsureReady
    EnsureReady --> ValidateTrial
    ValidateTrial --> BuildDefault
    BuildDefault --> DefaultScenario
    BuildDefault --> DefaultsFromConfig
    DefaultScenario --> EditLoop
    DefaultsFromConfig --> EditLoop
    EditLoop --> Normalize
    Normalize --> Dispatch
    Dispatch --> DesignBranch
    DesignBranch -->|CRM| CrmSim
    DesignBranch -->|3plus3| PlusSim
    DesignBranch -->|BOIN| BoinSim
    CrmSim --> OcEnd
    PlusSim --> OcEnd
    BoinSim --> OcEnd
```

## 4) BOIN Simulation and Custom Scenario Override

```mermaid
flowchart TD
    ScriptStart["python BOIN_GPT.py"]
    MainSwitch{"BOIN_MAIN_PRINT_DECISION_MATRIX?"}
    PrintMatrix["print_boin_decision_matrix(...)"]
    RunSim["run_boin_simulations(...)"]
    UseMainScenario{"BOIN_MAIN_SCENARIOS_TRUE_DLT is set?"}
    OverrideScenario["use BOIN_MAIN_SCENARIOS_TRUE_DLT"]
    DefaultScenario["use default_sim_scenarios_true_dlt(cfg)"]
    ResolveCfg["cfg from BOIN_SIMULATION_CONFIG or trial_config"]
    ResolveNsimSeed["nsim/seed from BOIN_MAIN_NSIM and BOIN_MAIN_SEED; fallback to config defaults"]
    SimLoop["simulate scenarios x nsim"]
    SaveResult["SIMULATION_LAST_RESULT = result"]
    PrintTable["print_boin_simulation_table()"]
    ScriptEnd[End]

    ScriptStart --> MainSwitch
    MainSwitch -->|Yes| PrintMatrix
    MainSwitch -->|No| RunSim
    RunSim --> ResolveCfg
    RunSim --> ResolveNsimSeed
    RunSim --> UseMainScenario
    UseMainScenario -->|Yes| OverrideScenario
    UseMainScenario -->|No| DefaultScenario
    OverrideScenario --> SimLoop
    DefaultScenario --> SimLoop
    ResolveCfg --> SimLoop
    ResolveNsimSeed --> SimLoop
    SimLoop --> SaveResult
    SaveResult --> PrintTable
    PrintMatrix --> ScriptEnd
    PrintTable --> ScriptEnd
```
