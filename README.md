# Project Caspian

Project Caspian is a 20-phase research codebase that tests whether an artificial agent can build useful internal world models, transfer them across changing environments, and detect when a transfer is unsafe, all without receiving human semantic labels.

Every neural network and statistical estimator in `models/` is written from scratch in pure NumPy with analytical gradients checked against finite differences. All experiments follow a pre-registration workflow with disjoint exploratory and confirmatory seeds, permanent Layer B reports, and post-phase forensic audits.

## Quickstart

Set up the environment and run the 1-command end-to-end demo (takes about 7 seconds on CPU):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python demo.py
```

The demo runs four checks on a fresh non-confirmatory seed (`77701`):
1. AST Semantic Firewall audit across the core model files (`0` violations).
2. Continual learning across four sequential worlds (`Cluster_A`, `C1`, `C2`, `C3`) with `1.0000` source retention (`0%` forgetting).
3. Hard safety on a non-isomorphic world (`C7`) for both Frozen Phase 19G (`REJECT`) and opt-in `MinUCD-E` (`ABSTAIN`), plus nonlinear misspecification detection (`F4-quad`).
4. Post-transfer monitoring with `PostTransferCircuitBreaker` on a clean nominal rollout (`tripped=False`) versus stealth drift (`tripped=True`).

Run the core Phase 19H and Phase 20 regression suite:

```bash
.venv/bin/pytest -q tests/phase20/ tests/phase19/test_caspian_min_ucd_e.py tests/phase19/test_caspian_min_ucd_d.py tests/phase19/test_caspian_min_ucd.py
```

## How Caspian works

At each discrete step $t$, the environment holds a hidden state $E_t$. The agent receives a strictly numeric observation $O_t = G(E_t)$, updates its internal representation $S_t = F_\theta(S_{t-1}, O_t, A_{t-1})$, chooses an action $A_t = \pi_\theta(S_t)$, and observes $O_{t+1} = G(T(E_t, A_t))$.

Humans never tell Caspian what objects are called, which properties matter, or which interactions are helpful or harmful. A runtime check (`Observation.assert_semantic_purity()` in [environment/observations.py](file:///home/henshawmike/Projects/Project_Caspian/environment/observations.py)) scans every observation for forbidden semantic tokens (`food`, `hazard`, `reward`, `beneficial`, `harmful`, `goal`, `threat`, and related terms) and raises `SemanticFirewallViolation` if any appear. Static AST checks also verify that no file in `models/` reads ground-truth simulator internals.

Caspian is an experimental world-modeling and transfer-safety system. It is not an LLM wrapper, a claim of consciousness, or an unrestricted autonomous internet agent.

## What Phases 0 to 20 established

The full empirical record spans 20 completed phases, 51 Layer B reports in `docs/reports/`, and a living textbook in [docs/monograph/Caspian_First_Principles_Study_Curriculum.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/monograph/Caspian_First_Principles_Study_Curriculum.docx). A concise technical paper is in [docs/monograph/caspian_arxiv_paper.tex](file:///home/henshawmike/Projects/Project_Caspian/docs/monograph/caspian_arxiv_paper.tex).

| Phases | Focus | Verified outcomes and honest limits |
| :--- | :--- | :--- |
| Phases 0 to 4 | Deterministic world, prediction, memory, generalization, planning | Bitwise trajectory reproducibility (`ce150a82`), Elman RNN BPTT over occluded states, permutation-invariant `DeepSetsPredictiveModel`, and receding-horizon MPC planning. |
| Phases 5 to 9 | Categories, online rule flips, causal intervention, scale | Continuous property channels enabled zero-shot functional clustering; online surprise detection recovered from rule flips; scaling MLPs from 157 to 13,185 parameters did not close compositional gaps. |
| Phases 10 to 12 | Compositional audit and inductive bias | Phase 10 refuted naive MLP extrapolation: linear probes decoded properties at $R^2 \in [0.96, 1.0]$ while the MLP readout failed on unseen combinations. Phases 11 and 12 showed `additive` and `additive_residual` architectures solved additive and interactive worlds with far fewer parameters. |
| Phases 13 to 15 | Property, interaction, and causal discovery | Kurtosis unmixing recovered latent properties from 12D entangled sensors (`slot_match_r2` up to `1.000`). Frisch-Waugh-Lovell + ISTA + Gauss-Lasso reached `F1 = 1.000` with `0` false interactions across `50/50` cells. Active interventions recovered exact causal parents (`causal_f1 = 1.000` in `40/40` cells) under hidden confounding. |
| Phases 16 to 17C | Cross-world transfer and persistent memory | `ModularTransferModelV3` (66 parameters) separated reusable structure from world-specific adapters. `PersistentWorldMemory` achieved `0.0000` forgetting and `100%` (`60/60`) zero-`world_id` retrieval on fresh seeds `151 to 165`. |
| Phases 18 to 18D | Integrated world model, box projection, selective transfer | `CaspianWorldModel` + `AutonomousPlanner` reached `99.55%` of oracle planning return (`461.62`) with exact orthogonal basis synchronization (`5.08e-15`). Leave-one-out Procrustes selective transfer achieved `0.0%` harmful transfer on mutated worlds. |
| Phases 19 to 19G | Operational cluster prototype and probabilistic diagnostics | `CaspianOpsAgent` hit `99.77%` of oracle on `Cluster_A` (`5.0%` SLA breach vs `36.5%` rule-based autoscaler) with `0 B` raw telemetry stored. Phase 19G (`dcc4d68`, frozen default) combined scale-invariant Cholesky Mahalanobis compatibility, joint Fisher alignment covariance, and exact Dirichlet-MAP ECM (`7/8` hypotheses met; `0/20` C7/C7b false positives; `+37.24` gain over scratch). |
| Phase 19H | Uncertainty adequacy, red-teaming, and `MinUCD-C/D/E` | Stage 4 (880 seeds) proved `0/400` hard safety violations for `D2_sand` while exposing calibration shift (`S4-H3`), `C3` utility regressions (`S4-H5`), and mild quadratic drift misses (`S4-S4`). Stages 4.6E to 4.6I reconstructed the engine into `Caspian-MinUCD-E` (Hurdle Bayes calibration for the `Z <= 1e-6` point mass, non-double-trimmed 5-fold geometry, Dependent Wild Bootstrap ICM, and fail-closed sentinels). Stage 4.6I cut `F6` ECE from `0.1765` to `0.0721` (`rs_True`: `0.2235` to `0.0810`), raised `C1_N40` recall from `0%` to `95%`, and kept `0` safety violations. Frozen Phase 19G remains default; `MinUCD-E` is opt-in. |
| Phase 20 | Integrated validation and post-transfer circuit breaker | Locked 60-seed suite (`50001 to 50060`, `198.84s`): `0` AST firewall violations (`P20-H1` met), `1.0000` continual retention across `20/20` seeds (`P20-H2` met), `0/20` clean false trips and `20/20` step-1 stealth drift detections for the clip-aware `PostTransferCircuitBreaker` (`P20-H4` met), and `100%` bit-for-bit repeatability (`P20-H5` met). `P20-H3` recorded `NOT MET` under the locked runner because `phase20_experiments.py:195` omitted Phase 19G's native safe `"REJECT"` label from its whitelist; auditing the raw logged decisions confirmed `+42.531` mean SLA gain over scratch (`95% CI [+28.164, +59.423]`), `0/20` true harmful transfers for both Phase 19G (`12 REJECT`, `8 RECONSTRUCT`) and `MinUCD-E` (`19 ABSTAIN`, `1 RECONSTRUCT`), and `20/20` (`100%`) `F4-quad` nonlinear detection. |

## Security posture

Caspian does not use an LLM prompt loop or arbitrary shell/tool execution, so it is immune to prompt injection and tool-use hijacking today. It is not immune to data poisoning, engram/memory corruption, or calibration-set poisoning if an attacker controls its input streams. Phase 20's clip-aware CUSUM `PostTransferCircuitBreaker` closes the post-transfer runtime drift gap, while engram and calibration integrity checks remain open future work. See [docs/security/README.md](file:///home/henshawmike/Projects/Project_Caspian/docs/security/README.md) for the full threat model.

## Repository layout

See [ARCHITECTURE_MAP.md](file:///home/henshawmike/Projects/Project_Caspian/ARCHITECTURE_MAP.md) for the complete directory index.

```text
Project_Caspian/
├── demo.py                             # 1-command end-to-end demo (Phases 0-20)
├── README.md                           # Project overview and quickstart
├── ARCHITECTURE_MAP.md                 # Full repository map
├── AGENTS.md                           # Scientific governance and branching rules
├── models/                             # Pure-NumPy models (MLP, RNN, DeepSets, WorldModel, Phase 19G, MinUCD-C/D/E, Phase 20)
├── environment/                        # Deterministic GridWorld, telemetry simulators, Semantic Firewall
├── agent/                              # Baseline and neural agents
├── learning/                           # Offline, recurrent, and online trainers
├── evaluation/                         # Metrics, baselines, and MPC rollout harness
├── experiments/                        # Phase runners (core/, phase19/, phase20/, archive_phases_1_18/, analyzers/, report_generators/)
├── tests/                              # Unit, gradient-check, and forensic regression tests (core/, phases_1_18/, phase19/, phase20/)
├── logs/                               # Immutable confirmatory JSON results and SHA-256 manifests
└── docs/
    ├── reports/                        # 51 permanent Layer B DOCX reports (CSP-P1-E001 through CSP-P20-E001)
    ├── monograph/                      # arXiv LaTeX paper, Master Technical Monograph PDF, Living Study Curriculum DOCX
    ├── phases/                         # Pre-registration registries, operational records, and Stage C investigations
    ├── security/                       # Threat model and contamination analysis
    └── curriculum/                     # Markdown version of the Living Study Curriculum
```

## Scientific governance

Every confirmatory phase follows three locked stages defined in [AGENTS.md](file:///home/henshawmike/Projects/Project_Caspian/AGENTS.md):
1. Stage A (pre-registration): commit `EXPERIMENT_REGISTRY.md`, models, runner, and unit tests before running confirmatory seeds.
2. Stage B (confirmatory execution): run locked disjoint seeds, write raw results via overwrite-protected `safe_write_json`, generate the permanent DOCX report, and record commit and SHA-256 hashes.
3. Stage C (investigation): audit zero leakage, live parameter movement, cross-seed independence, and negative controls in `INVESTIGATION.md`, and derive root causes for any `NOT MET` criterion without altering locked confirmatory logs.
