# Project Caspian — Repository Architecture Map

Clean, modular folder layout preserving 100% Python import compatibility (`experiments/__init__.py` and `tests/__init__.py` extend `__path__` across subpackages).

```text
Project_Caspian/
├── agent/                          # Agent orchestration & interfaces
├── configs/                        # Experiment & environment YAML/JSON configs
├── environment/                    # Core simulated environments & Semantic Firewall
├── evaluation/                     # Metrics & evaluation helpers
├── learning/                       # Online/recurrent trainers & dataset buffers
├── prototype/                      # Phase 19 operational cluster prototype (ops_env.py, caspian_ops_agent.py)
│
├── models/                         # Pure-NumPy neural & Bayesian world models
│   ├── world_model.py              # Core Bayesian dynamics world model (frozen 19G base)
│   ├── transfer_decision.py        # Phase 19G default transfer decision engine
│   ├── probabilistic_diagnostics.py# Iterative Soft-ECM & alignment covariance
│   ├── uncertainty_adequacy.py     # Phase 19H uncertainty & conformal diagnostics
│   ├── uncertainty_adequacy_fast.py# Stage 4.4 batched/vectorized fast kernels (opt-in)
│   ├── caspian_min_ucd.py          # Phase 19H Stage 4.6D MinUCD-C (opt-in baseline)
│   ├── caspian_min_ucd_d.py        # Phase 19H Stage 4.6G.2 MinUCD-D (opt-in)
│   ├── caspian_min_ucd_e.py        # Phase 19H Stage 4.6I MinUCD-E (opt-in, Hurdle Bayes)
│   └── ...                         # Core layers, optimizers, memory, causal, planner
│
├── experiments/                    # Organized into 5 clean subpackages
│   ├── core/                       # logger, safe_io, report_generator, investigation, baselines
│   ├── phase19/                    # Phase 19–19H runners & Stage 4.3/4.4 benchmarks
│   ├── archive_phases_1_18/        # Historical Phase 1–18d runners
│   ├── analyzers/                  # Analysis & independent audit scripts
│   └── report_generators/          # DOCX, PDF monograph, and study curriculum generators
│
├── tests/                          # Organized into 3 clean test suites (auto-discovered by pytest)
│   ├── core/                       # Unit tests for models, trainers, env, safe_io, firewall
│   ├── phases_1_18/                # Historical Phase 5–18d regression tests
│   └── phase19/                    # Phase 19–19H & MinUCD-C/D/E adversarial tests
│
├── docs/                           # Permanent documentation & research records
│   ├── reports/                    # All 50 permanent CSP-P*.docx reports
│   ├── monograph/                  # Master Technical Monograph PDF & Study Curriculum DOCX
│   ├── phases/                     # Per-phase EXPERIMENT_REGISTRY.md & OPERATIONAL_RECORD.md (phase10–19h)
│   ├── security/                   # Security, Sandboxing & Contamination Threat Model (README.md)
│   ├── curriculum/                 # Living study curriculum markdown
│   ├── development/                # Branching & governance docs
│   ├── experiments/                # General experimental design docs
│   └── assets/                     # Figures & diagrams
│
├── reports/                        # Detailed Stage 4.5–4.6I audit & falsification packages
│   ├── phase19g/
│   └── phase19h/                   # stage4_5, stage4_6..stage4_6i
│
└── logs/                           # Raw JSON experiment outputs & SHA-256 manifests
    ├── archive_pre_phase10/        # Pre-Phase 10 archived JSON logs
    └── phase10/ .. phase19h/       # Per-phase raw JSON logs & SHA-256 manifests
```
