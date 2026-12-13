"""Generates and updates the living First-Principles Study & Defense Curriculum
for Project Caspian (`docs/Caspian_First_Principles_Study_Curriculum.docx` and
`docs/curriculum/CASPIAN_STUDY_CURRICULUM.md`).

This script is designed to be extended after every phase (Phases 0-20) so the
researcher has a complete, first-principles textbook and viva-defense guide
linked directly to the codebase and empirical ledger.
"""
import sys
from pathlib import Path
from typing import List, Dict, Any
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from experiments.report_generator import (
    docx,
    Inches,
    Pt,
    RGBColor,
    WD_TABLE_ALIGNMENT,
    _set_cell_background,
    _set_cell_margins,
)


CURRICULUM_MODULES: List[Dict[str, Any]] = [
    {
        "module_id": "Module 0",
        "title": "Mathematical, Algorithmic & Experimental Foundations (First Principles)",
        "code_files": [
            "environment/world.py",
            "environment/observations.py",
            "models/layers.py",
            "models/activations.py",
            "models/normalization.py",
            "models/optimizers.py",
            "experiments/investigation.py",
        ],
        "first_principles": (
            "1. Agent-Environment Dynamical Loop: Let E_t be the hidden ground-truth simulator state at discrete step t. "
            "The agent never sees E_t directly; it receives a projection O_t = G(E_t) stripped of all human semantic labels. "
            "The agent updates its internal representation S_t = F_theta(S_{t-1}, O_t, A_{t-1}), selects action A_t = pi(S_t), "
            "and observes the consequence O_{t+1} = G(T(E_t, A_t)).\n"
            "2. Analytical Backpropagation in Pure NumPy: Every LinearLayer computes Z = X W + b (where X is B x D_in, W is D_in x D_out). "
            "Given upstream gradient dL/dZ (B x D_out), by matrix chain rule: dL/dW = X^T (dL/dZ), dL/db = sum_b (dL/dZ)_b, "
            "and downstream gradient dL/dX = (dL/dZ) W^T. Every model in models/ is verified against central finite differences: "
            "[L(theta + eps) - L(theta - eps)] / (2 * eps) with tolerance < 1e-5.\n"
            "3. Variance-Preserving Initialization & Feature Normalization: For ReLU networks, He initialization sets Var(W_ij) = 2 / D_in "
            "so activation variance neither explodes nor vanishes across depth. Because raw observations combine coordinates of different scales, "
            "FeatureNormalizer applies z-score standardization (X - mu_train) / sigma_train fit strictly on training data.\n"
            "4. Statistical Inference & Pre-Registration: Primary error is normalized RMSE (nRMSE = sqrt(mean((y_hat - y)^2)) / value_range). "
            "Paired hypothesis test T(a vs b, margin m) requires: (i) mean paired improvement d = metric_b - metric_a >= m, "
            "(ii) 95% bootstrap confidence interval (10,000 resamples) lower bound > 0, and (iii) d >= m in >= 80% of seeds (8/10)."
        ),
        "empirical_link": (
            "All 20 test modules (129 unit, gradient, and forensic tests) enforce these foundations continuously. "
            "Every confirmatory experiment uses a two-stage commit protocol (Stage A pre-registration before data collection; "
            "Stage B confirmatory execution on disjoint seeds; Stage C forensic 'Fake vs. Legit' & first-principles investigation)."
        ),
        "defense_qa": [
            (
                "Why build the entire neural stack in pure NumPy instead of PyTorch or JAX?",
                "Using pure NumPy eliminates black-box autograd magic and forces every forward pass, backward Jacobian, "
                "normalizer, and regularizer (such as BPTT in Phase 2, permutation-invariant max-pooling in Phase 3, and "
                "Riemannian Stiefel kurtosis unmixing in Phase 13) to be derived analytically from first principles and "
                "verified against numerical finite differences."
            ),
            (
                "How do you guarantee the agent is not cheating via hidden semantic labels or data leakage?",
                "Three independent barriers enforce this: (1) Observation.assert_semantic_purity() recursively scans every observation "
                "against FORBIDDEN_SEMANTIC_TOKENS at runtime; (2) train_combos and heldout_combos are mathematically disjoint and "
                "audited for leak_rows == 0; and (3) experiments/investigation.py parses the AST of all files in models/ to prove "
                "zero references to simulator decoding or ground-truth methods."
            ),
        ],
    },
    {
        "module_id": "Phase 0",
        "title": "Research & Safety Foundation — Determinism, Semantic Firewall & Baselines",
        "code_files": [
            "environment/world.py",
            "environment/entities.py",
            "environment/dynamics.py",
            "environment/observations.py",
            "agent/random_agent.py",
            "agent/oracle_agent.py",
            "experiments/deterministic_baseline.py",
        ],
        "first_principles": (
            "Before testing learning, a scientific instrument must have zero measurement noise unless explicitly injected. "
            "GridWorld transitions E_{t+1} = T(E_t, A_t) are pure functions of state and seeded NumPy Generator instances. "
            "Trajectory reproducibility is proven by hashing full state-action-observation rollouts with SHA-256. "
            "Two bounding policies anchor the performance spectrum: RandomAgent (zero-knowledge lower bound, uniform over 6 actions) "
            "and OracleAgent (privileged ground-truth upper bound using Manhattan pathfinding to beneficial entities)."
        ),
        "empirical_link": (
            "Report CSP-P0-E001 verified 100% bitwise trajectory reproducibility (identical SHA-256 digest ce150a82... across repeated runs), "
            "0 SemanticFirewallViolation exceptions, and established the baseline gap between RandomAgent and OracleAgent."
        ),
        "defense_qa": [
            (
                "Why is an OracleAgent allowed to see hidden_state_delta if Caspian forbids semantic leakage?",
                "OracleAgent is strictly an external evaluation upper-bound reference in agent/oracle_agent.py, never part of Caspian's "
                "learning architecture. It establishes the maximum achievable return given the geometry of the world."
            ),
        ],
    },
    {
        "module_id": "Phase 1",
        "title": "Predictive Interaction — Learning Consequence Rules from Unlabeled Experience",
        "code_files": [
            "models/mlp.py",
            "learning/dataset.py",
            "learning/trainer.py",
            "agent/predictive_agent.py",
            "evaluation/baselines.py",
            "experiments/phase1_experiments.py",
        ],
        "first_principles": (
            "Can an agent learn to predict internal state changes Delta_E = E_{t+1} - E_t from neutral state-action vectors x_t = [O_t; one_hot(A_t)]? "
            "PredictiveMLP maps x_t in R^37 through two ReLU hidden layers (32, 16) to a scalar prediction y_hat = Delta_E_hat: "
            "h_1 = ReLU(x_t W_1 + b_1), S_t = ReLU(h_1 W_2 + b_2), y_hat = S_t W_3 + b_3. "
            "Trained offline via mini-batch Adam on MSE loss L = (1/N) sum (y_hat_i - Delta_E_i)^2, and compared against "
            "ZeroBaseline, MeanBaseline, PersistenceBaseline, and ReactiveLookupBaseline."
        ),
        "empirical_link": (
            "Report CSP-P1-E001 (8 seeds): PredictiveMLP achieved held-out R^2 = 0.6026 at 500 steps and R^2 = 0.8799 at 1,000 steps, "
            "outperforming all non-neural baselines and enabling epsilon-greedy action selection that improved survival/energy return."
        ),
        "defense_qa": [
            (
                "Why is predicting Delta_E better than predicting absolute E_{t+1}?",
                "Absolute internal energy E_t is non-stationary (it drifts as a random walk over time), whereas the physical interaction rule "
                "Delta_E = E_{t+1} - E_t is a stationary function of local entity properties and action. Predicting the residual Delta_E "
                "removes the trivial identity shortcut E_{t+1} approx E_t."
            ),
        ],
    },
    {
        "module_id": "Phase 2",
        "title": "Memory & Temporal Persistence — Bridging Partial Observability via Elman BPTT",
        "code_files": [
            "environment/entities.py",
            "models/rnn.py",
            "learning/sequence_dataset.py",
            "learning/recurrent_trainer.py",
            "tests/test_rnn_gradient_check.py",
        ],
        "first_principles": (
            "When entities flicker (visible only when t mod flicker_period < on_steps) or leave a finite radius of vision, "
            "the observation O_t becomes a Partially Observable Markov Decision Process (POMDP): P(Delta_E | O_t, A_t) != P(Delta_E | O_{1:t}, A_{1:t}). "
            "A stateless MLP F(O_t, A_t) must fail during occluded steps because O_t contains no entity features. "
            "RecurrentPredictiveModel maintains hidden state h_t = tanh(x_t W_{xh} + h_{t-1} W_{hh} + b_h), y_hat_t = h_t W_{hy} + b_y. "
            "Analytical Backpropagation Through Time (BPTT) unrolls gradients backward from t = T down to 1: "
            "delta_t = ((dL/dy_hat_t) W_{hy}^T + delta_{t+1} W_{hh}^T) * (1 - h_t^2)."
        ),
        "empirical_link": (
            "Report CSP-P2-E001 and test_rnn_gradient_check.py verified exact analytical BPTT gradients (< 1e-6 finite-difference error) "
            "and demonstrated that recurrent state h_t retains occluded entity information across dark steps where stateless MLPs collapse."
        ),
        "defense_qa": [
            (
                "How do you prevent exploding or vanishing gradients during pure-NumPy BPTT?",
                "Episodes are segmented into bounded sequences in EpisodeSequenceDataset, weights are initialized with scaled Xavier/orthogonal "
                "bounds, and gradient norms are clipped analytically before optimizer steps."
            ),
        ],
    },
    {
        "module_id": "Phase 3",
        "title": "Spatial & Set Generalisation — Nearest-First Canonical Ordering & DeepSets",
        "code_files": [
            "environment/observations.py",
            "models/deepsets.py",
            "learning/deepsets_trainer.py",
            "tests/test_observation_entity_ordering.py",
        ],
        "first_principles": (
            "If an environment contains a variable number of entities {e_1, ..., e_m}, an arbitrary slot ordering makes the input representation "
            "sensitive to entity index permutations. By Zaheer et al. (2017), a function f({e_1, ..., e_m}) is permutation-invariant iff it can "
            "be decomposed as f(E) = rho(pool_{i=1..m} phi(e_i)). DeepSetsPredictiveModel applies a shared entity encoder phi to each relative "
            "entity vector, aggregates via masked channel-wise max-pooling over visible entities, concatenates agent self-state and action, "
            "and passes the result through prediction network rho."
        ),
        "empirical_link": (
            "Report CSP-P3-E001: Relative coordinate encoding + nearest-first canonical ordering + DeepSetsPredictiveModel enabled transfer "
            "across unseen spatial coordinates, obstacle layouts, and variable entity counts, while documenting multi-entity seed variance."
        ),
        "defense_qa": [
            (
                "How does analytical backpropagation work through a max-pooling operation over a variable-sized entity set?",
                "During the forward pass over valid (non-padded) entities, DeepSetsPredictiveModel records the argmax entity index m*(b, c) "
                "for each batch item b and embedding channel c. During backward(), upstream gradient dL/d(pool)_{b, c} is routed exclusively "
                "to the winning entity slot m*(b, c) (subgradient of max), with zero gradient sent to masked/non-maximal slots."
            ),
        ],
    },
    {
        "module_id": "Phase 4",
        "title": "World Modeling & Counterfactual Lookahead Planning (MPC)",
        "code_files": [
            "evaluation/world_model_rollout.py",
            "tests/test_world_model_rollout.py",
            "experiments/phase4_experiments.py",
        ],
        "first_principles": (
            "A scalar reward/energy predictor only evaluates immediate 1-step consequences. A true world model predicts the full state transition "
            "vector Delta_s_hat = [Delta_x_hat, Delta_y_hat, Delta_E_hat] = M_theta(O_t, A_t). Given a horizon H and candidate action sequence "
            "a_{0:H-1}, open-loop rollout recursively updates virtual agent coordinates (x_hat_{k+1} = x_hat_k + Delta_x_hat_k), recomputes "
            "relative entity distances d_hat_{k+1}, and accumulates predicted discounted state changes sum_{k=0}^{H-1} gamma^k Delta_E_hat_k. "
            "Model Predictive Control (MPC) selects a_0* = argmax_{a_0} max_{a_{1:H-1}} V_hat(O_t, a_{0:H-1}) and replans at t+1."
        ),
        "empirical_link": (
            "Report CSP-P4-E001 demonstrated accurate 3D transition prediction [Delta_x, Delta_y, Delta_E] and showed short-horizon MPC "
            "lookahead outperforming myopic 1-step reactive selection when beneficial entities require multi-step navigation."
        ),
        "defense_qa": [
            (
                "Why does open-loop world-model rollout degrade at long horizons H, and why use receding-horizon MPC?",
                "Single-step prediction errors epsilon_k compound auto-regressively over H steps (roughly O(H * epsilon) or exponential in "
                "Lipschitz constant L_M^H). Receding-horizon MPC executes only the first action a_0* and re-anchors on real sensory observation "
                "O_{t+1} at the next step, preventing open-loop drift from accumulating unchecked."
            ),
        ],
    },
    {
        "module_id": "Phase 5",
        "title": "Emergent Functional Categories & The Index-Encoding Representation Limit",
        "code_files": [
            "experiments/phase5_experiments.py",
            "tests/test_entity_properties.py",
        ],
        "first_principles": (
            "When do internal hidden states S_t form genuine functional categories? Phase 5 tested five quantitative criteria: "
            "(1) functional cluster separation (silhouette / within-vs-between cosine similarity of S_t for positive vs negative Delta_E entities), "
            "(2) stability across seeds, (3) compression, (4) causal reorganization when an entity type's Delta_E sign is flipped, and "
            "(5) zero-shot generalisation to an unseen entity type. "
            "First-Principles Limit Derived: If entity types are represented as discrete index codes or one-hot vectors e_k, an unseen type k_new "
            "activates an untrained input column W_{1, k_new,:} (which remains at random initialization). Therefore, discrete type IDs CANNOT "
            "generalize zero-shot; zero-shot category formation requires continuous physical property channels p in R^K shared across types."
        ),
        "empirical_link": (
            "Report CSP-P5-E001: Experiments E002-E004 proved that index/one-hot encodings clustered trained types and reorganized under "
            "sign flips, but failed zero-shot transfer (refuted as predicted by theory). Experiment E007 introduced continuous property channels "
            "and achieved zero-shot functional clustering on held-out entity types."
        ),
        "defense_qa": [
            (
                "Why is the failure of E002-E004 on unseen entity type indices considered a central scientific success of Phase 5?",
                "Because it falsified naive category claims and proved mathematically and empirically that zero-shot ontology formation is "
                "impossible on nominal type IDs (since unseen columns receive zero gradient during training), directly motivating the continuous "
                "property representations investigated in Phases 6-13."
            ),
        ],
    },
    {
        "module_id": "Phase 6",
        "title": "Non-Stationary Environments, Surprise Detection & Online Adaptation",
        "code_files": [
            "learning/online_trainer.py",
            "tests/test_online_trainer.py",
            "experiments/phase6_experiments.py",
        ],
        "first_principles": (
            "When environmental rules change mid-stream at step t_flip (e.g., Delta_E -> -Delta_E), a frozen model suffers catastrophic prediction "
            "error. OnlineAdaptationTrainer monitors an exponentially weighted moving average (EWMA) of prediction residuals e_t = |y_hat_t - y_t|. "
            "When e_t exceeds baseline variance by a threshold tau_surprise, the trainer triggers online gradient updates over a sliding replay "
            "buffer of recent transitions, adapting weights theta_t without full offline retraining from scratch."
        ),
        "empirical_link": (
            "Report CSP-P6-E001: Surprise spikes reliably detected mid-stream rule inversions, and OnlineAdaptationTrainer recovered prediction "
            "accuracy within tens of post-flip interactions while frozen pre-change controls remained permanently inverted."
        ),
        "defense_qa": [
            (
                "Why compare online adaptation against both a frozen pre-change model and a reset-from-scratch model?",
                "The frozen control proves the environment shift genuinely invalidated old weights, while the reset-from-scratch control measures "
                "whether retaining shared representation structure accelerates recovery or suffers from negative transfer."
            ),
        ],
    },
    {
        "module_id": "Phase 7",
        "title": "Spurious Correlation, Spatial Confounding & Active Intervention",
        "code_files": [
            "experiments/phase7_experiments.py",
            "tests/test_phase7_helpers.py",
        ],
        "first_principles": (
            "In observational data, if entity type A always spawns in the northern quadrant (y > 3) and type B in the southern quadrant (y < 2), "
            "spatial position y and entity property p are collinear: P_obs(p, y) factors such that E[Delta_E | p, y] can be fit equally well by "
            "w_y y or w_p p. Passive observational risk R_obs(theta) cannot distinguish the true causal parent p from the spatial confounder y. "
            "Under an intervention do(position = swap) or active exploration that breaks the P(p | y) coupling, a spatially confounded predictor "
            "collapses whereas a property-grounded predictor remains invariant."
        ),
        "empirical_link": (
            "Report CSP-P7-E001: Under spatial-swap interventions (E002), actively de-confounded training maintained R^2 approx 0.99 vs passive "
            "confounded training R^2 approx 0.48. Later in Phase 10, a deeper audit revealed that balanced combination exposure coverage accounted "
            "for much of the active-vs-passive difference—a critical methodological lesson."
        ),
        "defense_qa": [
            (
                "What did Phase 10 later reveal about Phase 7's active vs. passive comparison?",
                "Phase 10 showed that when passive data collection is balanced to have the exact same combination exposure distribution as "
                "active collection, the gap between active and passive policies largely disappears—proving that state-space coverage balance, "
                "not policy agency per se, was the primary driver."
            ),
        ],
    },
    {
        "module_id": "Phase 8 & Phase 9",
        "title": "Cross-World Distribution Shifts (Phase 8) & Scaling Laws of Capacity vs. Data (Phase 9)",
        "code_files": [
            "experiments/phase8_experiments.py",
            "experiments/phase9_experiments.py",
            "tests/test_phase8.py",
            "tests/test_phase9.py",
        ],
        "first_principles": (
            "Phase 8 systematically varied 6 structural axes of the world (geometry, appearance, dynamics, rules, resources, actions) comparing "
            "zero-shot transfer, fine-tuning, training from scratch, and shuffled-weight pretraining controls.\n"
            "Phase 9 investigated the neural scaling law across model capacity P in [157, 13185] parameters, data budget N in [500, 96000] steps, "
            "and world complexity C1 (linear additive), C2 (nonlinear multi-entity), and C3 (high-order compositional/temporal). "
            "By statistical learning theory, total risk decomposes into approximation error (governed by function class capacity P and inductive bias) "
            "plus estimation error O(sqrt(P / N))."
        ),
        "empirical_link": (
            "Reports CSP-P8-E001 & CSP-P9-E001: Data budget N dominated generalisation-gap shrinkage from 500 to 96,000 steps; capacity thresholds "
            "scaled from 313 params (C1) to 1,761 params (C2), whereas C3 remained below R^2 = 0.90 even at 13,185 params and 96,000 steps—showing "
            "that brute-force MLP scaling cannot solve compositional structure."
        ),
        "defense_qa": [
            (
                "Why did scaling the MLP to 13,185 parameters and 96,000 steps still fail to master complexity level C3?",
                "Because an unconstrained MLP lacks structural inductive bias: as input dimensionality and interaction order grow, the number of "
                "conjunctive hypercube corners grows exponentially, so local ReLU interpolation fails on held-out combinations regardless of width."
            ),
        ],
    },
    {
        "module_id": "Phase 10",
        "title": "The Compositional Audit — Why Probe Decodability != Compositional Understanding",
        "code_files": [
            "experiments/phase10_experiments.py",
            "docs/phase10/REPRODUCTION_REPORT.md",
            "docs/phase10/KNOWN_ISSUES.md",
        ],
        "first_principles": (
            "Phase 10 audited whether standard MLPs autonomously discover compositional ontology. "
            "Fundamental Theorem Demonstrated: A linear ridge probe W_probe fit on hidden layer S_t (or even directly on raw input X!) can decode "
            "ground-truth properties p_1, p_2, p_3 with R^2 in [0.96, 1.00], because any invertible linear/smooth map preserves linear subspace "
            "information. Yet the network's own prediction head W_out fails to extrapolate when held-out combinations (e.g., A=1, B=1) are tested! "
            "Why? Because on training combinations where (A=1, B=1) is absent, infinitely many functions f(A, B, C) = 6A - 4B + 2C + gamma * A * B "
            "(for ANY scalar gamma in R!) have ZERO training error! An unconstrained ReLU MLP learns non-zero spurious interaction gamma != 0."
        ),
        "empirical_link": (
            "Report CSP-P10-E001 (Refuted/Diagnostic): Latent probes achieved R^2 = 0.96-1.00, but held-out compositional prediction R^2 dropped "
            "to 0.65-0.83 vs oracle 1.00. Exposed and documented 15 methodological issues in docs/phase10/KNOWN_ISSUES.md."
        ),
        "defense_qa": [
            (
                "If a linear probe can decode property A and property B from hidden layer S_t with R^2 = 0.99, why doesn't that prove the model understands A and B?",
                "A linear probe can also decode A and B from the raw input layer with R^2 = 1.00! Probe decodability only measures whether "
                "information is preserved (not destroyed) by the encoder; it says nothing about whether the downstream readout head composes "
                "A and B additively rather than memorizing a conjunctive lookup table."
            ),
        ],
    },
    {
        "module_id": "Phase 11",
        "title": "Architectural Inductive Bias — How Function-Class Structure Governs Extrapolation",
        "code_files": [
            "models/compositional.py",
            "experiments/phase11_experiments.py",
            "experiments/analyze_phase11.py",
            "docs/phase11/EXPERIMENT_REGISTRY.md",
            "tests/test_phase11.py",
        ],
        "first_principles": (
            "To resolve the Phase 10 identifiability problem on held-out combinations, Phase 11 compared five architectures on pre-separated "
            "property channels p = (p_1, ..., p_K): (1) mlp_small (673 params), (2) mlp_large (2,369 params), (3) factorised (per-channel encoders "
            "concatenated into a joint MLP head, 921 params), (4) additive_mlp (per-channel embeddings summed into a nonlinear MLP head, 665 params), "
            "and (5) strictly additive (per-channel encoders summed into a linear readout: f(p) = b + sum_k f_k(p_k), 513 params).\n"
            "First-Principles Proof of Identifiability: If the hypothesis class is restricted to H_add = {b + sum_k f_k(p_k)}, then the mixed "
            "partial derivative d^2 f / (dp_i dp_j) = 0 identically for all i != j. Provided each individual level of every property p_k appears "
            "at least once in training alongside a reference baseline (e.g., 000, 100, 010, 001), the univariate effects f_k(p_k) are 100% uniquely "
            "identified on ALL 2^K combinations, including unseen corners (110, 111)!"
        ),
        "empirical_link": (
            "Report CSP-P11-E001 (10 seeds, W1 & W2): Strictly additive model achieved held-out nRMSE = 0.001 (W1) and 0.000 (W2) vs mlp_small "
            "0.183 and mlp_large 0.115 (H1 & H5 MET in 10/10 seeds). As predicted by theory (H4 negative control), when an unidentifiable +5AB "
            "interaction was injected on the held-out corner only, the additive model erred by 0.417 nRMSE."
        ),
        "defense_qa": [
            (
                "Why did 'factorised' (separate per-property encoders concatenated into a shared MLP head) not match the strictly 'additive' model?",
                "Because although 'factorised' separates properties at the first encoding layer, concatenating the embeddings [z_1; z_2; z_3] into "
                "a hidden ReLU readout head still allows the readout head to form arbitrary cross-property conjunctions ReLU(W_1 z_1 + W_2 z_2 + b). "
                "Only summing the per-property branch outputs restricts the function class to zero cross-derivatives."
            ),
        ],
    },
    {
        "module_id": "Phase 12",
        "title": "Identifiable Non-Additive Interactions (W3), Additive-Residual Architecture & Optimiser Sensitivity",
        "code_files": [
            "models/compositional.py",
            "experiments/phase12_experiments.py",
            "experiments/analyze_phase12.py",
            "docs/phase12/EXPERIMENT_REGISTRY.md",
            "tests/test_phase12.py",
        ],
        "first_principles": (
            "What happens when the world genuinely contains a non-additive interaction Y = 6A - 4B + 2C + 5AB that IS visible in training "
            "(W3: train combos 000, 100, 010, 110, 001, 111; held-out 101, 011)? "
            "1. The strictly additive model f_A(A) + f_B(B) + f_C(C) cannot fit the training set because no additive function satisfies "
            "f(1,1,0) - f(1,0,0) - f(0,1,0) + f(0,0,0) = 5 != 0 (least-squares projection onto H_add distributes the +5AB residual as bias "
            "across main effects, giving in-dist nRMSE approx 0.08 and held-out nRMSE approx 0.19).\n"
            "2. AdditivePlusResidual ('additive_residual', 1,434 params) decomposes prediction into an additive main-effect trunk plus a "
            "concatenated factorised residual branch: y_hat = f_add(p) + f_res(p). Under Adam with weight decay (1e-4), main effects are "
            "absorbed by the low-complexity additive trunk while f_res only needs to fit the sparse interaction residual +5AB."
        ),
        "empirical_link": (
            "Report CSP-P12-E001 (disjoint seeds 11-20, 720 sensitivity trainings): On W3, additive_residual achieved held-out nRMSE = 0.037 "
            "vs additive 0.192 (P12-H2a MET, 10/10 seeds) and mlp_small 0.179, while retaining the additive advantage on W1 (P12-H2b MET). "
            "Across all 6 (lr in {0.003, 0.01, 0.03} x epochs in {200, 400}) settings on W1 and W2, architecture rankings remained invariant (P12-H4 & H5 MET)."
        ),
        "defense_qa": [
            (
                "Why did P12-H1 ('mlp_small beats additive on W3 held-out') fail even though additive could not fit W3?",
                "Because although the strictly additive model suffered a deterministic approximation bias (held-out nRMSE = 0.192), the unconstrained "
                "mlp_small suffered an equally large variance/extrapolation error (0.179 +/- 0.080) on held-out combinations 101 and 011. "
                "Both failed for opposite bias-variance reasons, whereas additive_residual (0.037) solved both."
            ),
        ],
    },
    {
        "module_id": "Phase 13",
        "title": "Autonomous Property Discovery & Representation Learning from Raw Entangled Sensors",
        "code_files": [
            "models/discovery.py",
            "experiments/phase13_experiments.py",
            "experiments/analyze_phase13.py",
            "experiments/investigation.py",
            "docs/phase13/EXPERIMENT_REGISTRY.md",
            "docs/phase13/INVESTIGATION.md",
            "tests/test_phase13.py",
            "tests/test_investigation.py",
        ],
        "first_principles": (
            "Phase 13 removed pre-separated property channels. The agent receives a 12D raw sensory vector x = z_scaled M in R^12, where "
            "z_scaled = [p_1, p_2, p_3, 2 u_1, 2 u_2, 2 u_3] mixes 3 task-relevant properties (amplitude 1.0) and 3 nuisance factors "
            "(amplitude 2.0 -> 4x variance, so 80% of raw sensor variance is task-irrelevant nuisance!) via a dense 6x12 row-orthonormal "
            "matrix M (M M^T = I_6).\n"
            "1. Why Variance-Driven PCA ('pca_statistical') Fails: Top-3 PCA extracts the 3 eigenvectors of maximum sensor variance, which are "
            "100% pure nuisance factors (2 u_1, 2 u_2, 2 u_3), discarding the task-relevant properties (slot_match_r2 = 0.006)!\n"
            "2. Why Raw-Sensor Additive ('raw_naive_additive') Fails on Nonlinear Worlds: In W2_raw (Y = 3u - 4v + w^2), each raw sensor x_j "
            "mixes w with u and nuisance factors. Applying nonlinear univariate MLPs f_j(x_j) directly to raw sensors creates spurious cross-terms "
            "(alpha w + beta u_1)^2 = alpha^2 w^2 + 2 alpha beta w u_1 + beta^2 u_1^2, inflating held-out error and distractor sensitivity.\n"
            "3. First-Principles Solution ('OrthogonalUnmixingLayer' + Correlation Non-Duplication Guard): Let V_sub in R^{12x6} be the top-6 "
            "right singular vectors of uncentered X_train. Because M M^T = I_6 and V_sub spans rowspan(M), Q* = M V_sub is an exact 6x6 orthogonal "
            "matrix in O(6) regardless of missing training corners! Since physical properties and nuisances are bounded sub-Gaussian variables "
            "(kurtosis kappa = E[z^4]/(E[z^2])^2 in {1.0, 1.5} < 3.0), by Jensen's inequality and Comon's ICA theorem, minimizing scale-invariant "
            "fourth-moment kurtosis L_kurt(W) = (1/4K) sum_m E[Z_m^4]/(E[Z_m^2])^2 over W in O(6)—augmented with the non-duplication correlation "
            "guard sum_{m!=m'} max(0, |Corr(Z_m, Z_{m'})| - 0.52)^2 derived in Stage C Investigation—uniquely recovers the 6 pure underlying "
            "factors without labels! The downstream additive/residual head then zeroes out the 3 nuisance slots via supervised consequence gradients."
        ),
        "empirical_link": (
            "Report CSP-P13-E001 & INVESTIGATION.md (disjoint seeds 21-30, 540 trainings): Forensic audit verified LEGIT status across all 5 checks. "
            "latent_additive matched the privileged clean-channel oracle on W1_raw (0.00012 vs raw_mlp_small 0.1081 and pca_statistical 0.2568, 10/10 seeds) "
            "and W2_raw (0.0036 vs raw_mlp_small 0.0412 and raw_naive_additive 0.0478), while latent_residual recovered W3_raw interactions (0.0409 vs "
            "latent_additive 0.1581). Stage C First-Principles Investigation diagnosed and resolved the 2-seed variance-asymmetric nuisance duplication "
            "in W2_raw and 45-degree polarization saddle in W3_raw, bringing P13-H4 to 10/10 seeds (mean R^2 = 0.9950), P13-H5 CKA to 0.9849, and P13-H7 to 9/10."
        ),
        "defense_qa": [
            (
                "Why did you use uncentered SVD for V_sub instead of centering and whitening X_train by Cov(X_train)^{-1/2}?",
                "Because on a compositional split where a corner like (A=1, B=1) is held out from training, A and B have empirical correlation "
                "Corr_train(A, B) = -0.50 and non-zero sample mean (-1/3). Centering and whitening by Cov_train(X)^{-1/2} shears the Euclidean "
                "angle between physical sensor axes m_A and m_B so they are no longer orthogonal! Keeping the natural sensor origin and projecting "
                "via orthonormal V_sub preserves Q* = M V_sub in O(6) exactly."
            ),
            (
                "What caused the 2-seed anomaly in W2_raw during the initial confirmatory run, and how did first-principles math solve it?",
                "In W2_raw, the 3-level property u has variance 0.57 and kurtosis 1.65, whereas binary nuisance 2u_j has 7x larger variance (4.0) "
                "and lower kurtosis (1.00). In unwhitened Euclidean coordinates, a 36.8-degree rotation Z_1 = 0.8u + 0.6(2u_j), Z_2 = -0.6u + 0.8(2u_j) "
                "allowed the loud binary nuisance 2u_j to dominate BOTH slots simultaneously (|Corr(Z_1, Z_2)| = 0.74), giving a slightly lower "
                "unweighted kurtosis sum (0.2957 < 0.2967) than the true unmixing W*. Adding the correlation guard penalizing |Corr(Z_i, Z_j)| > 0.52 "
                "eliminated factor duplication and raised W2_raw single-slot recovery to 10/10 seeds (mean R^2 = 0.9950)."
            ),
        ],
    },
    {
        "module_id": "Phase 14",
        "title": "Interaction Discovery & Structured Relationships — Functional ANOVA, Mobius Contrasts & Sparse Recovery",
        "code_files": [
            "models/interactions.py",
            "experiments/phase14_experiments.py",
            "experiments/analyze_phase14.py",
            "experiments/investigation.py",
            "docs/phase14/EXPERIMENT_REGISTRY.md",
            "docs/phase14/INVESTIGATION.md",
            "tests/test_phase14.py",
        ],
        "first_principles": (
            "As the number of environmental properties grows from K = 3 (Phase 12) to K = 5 (Phase 14: 2^5 = 32 combinations, C(5,2) = 10 pairs, "
            "C(5,3) = 10 triplets), why does Phase 12's dense 'additive_residual' degrade while 'sparse_interaction' succeeds?\n"
            "1. Why Dense Residual Networks Hallucinate False Interactions at K = 5: In 'additive_residual', the residual branch concatenates "
            "all K = 5 property embeddings into a 40D vector passed into a dense 16-unit ReLU layer. When an interaction +6 p_0 p_1 is observed "
            "in training only when p_3 = 0 (because (p_0=1, p_1=1, p_3=1) is held out), a dense 5-variable ReLU network cannot distinguish the "
            "2-way interaction +6 p_0 p_1 from the 3-way conjunction +6 p_0 p_1 (1 - p_3), inventing 3 to 5 false interactions on held-out contexts!\n"
            "2. First-Principles Functional-ANOVA / Mobius Decomposition ('SparseInteractionDiscoveryModel'): Any function on {0, 1}^K decomposes "
            "uniquely into orthogonal orders of interaction: f(A) = f_0 + sum_i f_i(A_i) + sum_{i<j} w_{ij} A_i A_j + sum_{i<j<k} w_{ijk} A_i A_j A_k. "
            "By the Frisch-Waugh-Lovell Theorem, projecting both the candidate interaction dictionary Psi(A) = [A_i A_j, A_i A_j A_k] in R^{N x 20} "
            "and target Y onto the orthogonal complement of the main-effect space M_main = [1, A] (via QR projection I - Q_m Q_m^T) isolates the "
            "pure non-additive residual without penalizing main effects. Iterative Soft-Thresholding (ISTA) followed by Gauss-Lasso debiasing "
            "recovers the exact sparse interaction support S* with zero shrinkage bias.\n"
            "3. Model-Agnostic Discrete Mixed Partial Derivatives (Mobius Probing): Any black-box model f_hat can be audited for learned interactions "
            "without inspecting internal weights by evaluating its discrete 2nd-order mixed difference Delta_{ij} f_hat = f_hat(1,1) - f_hat(1,0) - "
            "f_hat(0,1) + f_hat(0,0) and 3rd-order mixed difference Delta_{ijk} f_hat across background contexts."
        ),
        "empirical_link": (
            "Report CSP-P14-E001 & docs/phase14/INVESTIGATION.md (disjoint seeds 31-40, 5 worlds x 6 architectures x 2 levels = 600 trainings): "
            "sparse_interaction achieved F1 = 1.000 and 0 false interactions in 10/10 seeds across all 5 worlds (W14_indep, W14_sparse_pair, "
            "W14_multi_pair, W14_higher_order, W14_noisy_pair), while mlp_small/large hallucinated ~10.8 false interactions and additive_residual "
            "hallucinated ~3.9 false interactions (P14-H6 MET, 10/10 seeds). Stage C Investigation proved 100% LEGIT status, explained the "
            "Zero-Error Floor Effect (RER >= 92% in 10/10 seeds on W14_indep and >= 99.7% in 10/10 seeds on W14_multi_pair), and derived the "
            "Midpoint-Split 2-Mode Conditional Mean Estimator to eliminate tail-percentile noise attenuation in W14_noisy_pair (cutting noisy "
            "held-out nRMSE in half from 0.01037 to 0.00537, beating additive_residual in 9/10 seeds)."
        ),
        "defense_qa": [
            (
                "Why did you use Frisch-Waugh-Lovell projection before ISTA instead of running L1 Lasso on [A, Psi(A)] jointly?",
                "Because if main effects A_i are L1-penalized alongside product terms A_i A_j (which are positively correlated with A_i on {0,1}^K), "
                "Lasso shrinkage on A_i leaks main-effect variance into the interaction coefficients w_{ij} (violating the statistical principle "
                "of strong heredity). Projecting out M_main = [1, A] via QR ensures main effects are 100% unpenalized and w_int fits only "
                "variance orthogonal to all additive functions."
            ),
            (
                "In Stage C of Phase 14, why did splitting at the sample median fail on p_3 in W14_noisy_pair whereas splitting at the range midpoint succeeded?",
                "Because 10 of the 16 combinations with p_3 = 1 were held out from the 22 training combinations, leaving 72.7% of training "
                "samples at p_3 = 0 (0.2) and only 27.3% at p_3 = 1 (0.8). When > 50% of samples belong to the lower mode, the sample median "
                "falls inside the lower mode (0.20) rather than between the two modes! Splitting at the 5th/95th percentile midpoint (~0.50) "
                "is invariant to class-ratio imbalance."
            ),
        ],
    },
    {
        "module_id": "Phase 15",
        "title": "Causal Discovery & Intervention Learning — Confounding, Hidden Variables & Counterfactuals",
        "code_files": [
            "models/causal.py",
            "experiments/phase15_experiments.py",
            "experiments/analyze_phase15.py",
            "experiments/investigation.py",
            "docs/phase15/EXPERIMENT_REGISTRY.md",
            "docs/phase15/INVESTIGATION.md",
            "tests/test_phase15.py",
        ],
        "first_principles": (
            "Predictive correlation P(Y | X) is fundamentally different from causal intervention P(Y | do(X = x)).\n"
            "1. Observational Backdoor Adjustment vs. Unobserved Confounding: When a confounder C is observed (e.g., C -> X_1 and C -> Y) "
            "with independent noise, conditioning on all observed variables in OLS (Frisch-Waugh-Lovell) blocks the backdoor path. However, "
            "when an unobserved latent variable U drives both X_0 and Y (W15_hidden_confounder: X_0 = 0.5 + 0.28U, Y = 6X_1 - 4X_2 + 3.5U), "
            "the backdoor path X_0 <- U -> Y CANNOT be blocked by any observational estimator! Only active intervention do(X_0 = x_0) severs "
            "the arrow U -> X_0 and reveals the true causal effect (ATE_0 = 0).\n"
            "2. Sparse Causal Parent Discovery ('CausalStructuralModel'): Using standardized ISTA + Gauss-Lasso debiasing on interventional "
            "transitions identifies the exact direct causal parents Pa(Y) with zero false causal edges.\n"
            "3. Pearl's 3-Step Counterfactual Inference (Abduction-Action-Prediction): Given a factual episode (X_obs, Y_obs) containing "
            "unobserved latent noise U, an interventional predictor E[Y | do(X)] alone cannot predict individual counterfactuals Y_{X_k <- x'}. "
            "CausalStructuralModel computes: (i) Abduction u_hat = Y_obs - f_causal(X_obs) (recovering 3.5U!), (ii) Action X_cf = X_obs[k <- x'], "
            "and (iii) Prediction Y_cf = f_causal(X_cf) + u_hat.\n"
            "4. Joint Invariant Causal Fusion (Stage C First-Principles Solution): Rather than discarding passive observational data, "
            "fit_joint_causal_structure() uses scarce interventions to discover Pa(Y), runs a Chow-type coefficient invariance test "
            "(z_diff < 2.5) between obs and int restricted to Pa(Y), and pools obs + int on the invariant causal parent set—cutting "
            "W15_hidden_confounder error from 0.0512 to 0.0425 and achieving 3x lower ATE error than mlp_intervention (0.0412 vs 0.1201) "
            "under scarce interventions (N_int = 80, N_obs = 480)."
        ),
        "empirical_link": (
            "Report CSP-P15-E001 & docs/phase15/INVESTIGATION.md (disjoint seeds 41-50, 4 worlds x 6 models x 2 levels = 480 trainings): "
            "causal_intervention achieved causal_f1 = 1.000 in 40/40 world-seed cells (0 false causal edges), beat observational_mlp and "
            "observational_linear on W15_hidden_confounder by 0.55 nRMSE (10/10 seeds, P15-H2 MET), beat all baselines on multi-variable "
            "interventions (P15-H3 MET), beat observational_mlp and mlp_intervention on counterfactuals by > 0.51 nRMSE (P15-H4 MET), and "
            "cut ATE error vs mlp_intervention by 65.3% RER across all 4 worlds (10/10 seeds)."
        ),
        "defense_qa": [
            (
                "Why did observational_linear succeed on W15_obs_confounder yet fail catastrophically (0.604 nRMSE) on W15_hidden_confounder?",
                "Because in W15_obs_confounder the common cause X_0 was observed with independent noise on X_1, so OLS backdoor-adjusted for X_0 "
                "automatically. In W15_hidden_confounder, the common cause U was unobserved (not in Observation), making the backdoor path "
                "mathematically unidentifiable from passive observations."
            ),
            (
                "Why can't an unstructured MLP trained on interventional data (mlp_intervention) answer counterfactual queries accurately?",
                "Because mlp_intervention learns only the population interventional expectation E[Y | do(X)] (~0.12 nRMSE), whereas Pearl's "
                "Abduction-Action-Prediction in CausalStructuralModel abducts the individual latent U = Y_obs - f_causal(X_obs) from the "
                "factual outcome, reducing counterfactual error from ~0.58 down to 0.051 nRMSE."
            ),
        ],
    },
    {
        "module_id": "Phase 16",
        "title": "Cross-World Transfer & Structural Generalisation — Modularity, O(K) Sensor Alignment & Negative-Transfer Gating",
        "code_files": [
            "models/transfer.py",
            "experiments/phase16_experiments.py",
            "experiments/analyze_phase16.py",
            "experiments/investigation.py",
            "docs/phase16/EXPERIMENT_REGISTRY.md",
            "docs/phase16/INVESTIGATION.md",
            "tests/test_phase16.py",
        ],
        "first_principles": (
            "Transfer across independent worlds fails when a monolithic network entangles world-specific sensor projections with reusable "
            "structural rules (causing catastrophic forgetting on source worlds and negative transfer on inverted target worlds).\n"
            "1. Modular Decomposition ('ModularTransferModel'): Factors prediction into three distinct components:\n"
            "   Z = (X - x_mean) W_adapter + b_adapter,\n"
            "   y_hat = core_gate * (Phi(Z) w_core + b_core) + (Phi(Z) w_world + b_world).\n"
            "   Keeping (w_core, b_core) and the source sensor adapter frozen guarantees near-zero catastrophic forgetting on the source world.\n"
            "2. O(K) Rotational Invariance of the Degree-2 Basis (Stage C Discovery #1): Because SVD of an isotropic latent grid P in {-1,+1}^K "
            "recovers the active subspace up to an arbitrary orthogonal rotation Q in O(K) (Z = P Q), cross-terms p_0*p_1 project onto diagonal "
            "quadratic terms z_k^2 (sum_k Q_{0k} Q_{1k} z_k^2). Omitting z_k^2 breaks rotational invariance (up to 75x source retention error!). "
            "Completing Phi_full(Z) = [z_k, z_i*z_j for 0 <= i <= j < K] (14 features, 66 total params vs 833-param MLP) makes P_2(R^K) strictly "
            "closed under all rotations Q in O(K), cutting source retention error 17x (0.0187 -> 0.0011).\n"
            "3. Subspace-Restricted O(K) Sensor Alignment (Stage C Discovery #2): Under a rotated/shifted sensor matrix M_shift, the target's "
            "top-K singular vectors V_tgt span the exact latent subspace, so W_adapter = V_tgt R reduces alignment from 32 to 6 DOF (R in O(4)). "
            "Optimizing R via Adam + polar SVD retraction across restarts balanced between det(R) = +1 (SO(4)) and det(R) = -1 (O(4)\\SO(4)) "
            "cuts W16_obs_shift 20-shot error 6x (0.0892 -> 0.0150, 10/10 gate ON).\n"
            "4. Deduplicated Sufficient-Statistic Unique-State LOOCV (Stage C Discovery #3): With n=20 draws with replacement from 16 corners "
            "(~11 unique states), ordinary LOOCV leaks across duplicate rows and fixed lambda=0.05 explodes on unseen corners. Grouping identical "
            "inputs into sufficient statistics (Phi_u, y_mean, count) and running exact closed-form weighted Leave-One-Group-Out CV jointly selects "
            "optimal ridge shrinkage and the negative-transfer gate (10/10 gate OFF on W16_negative_control)."
        ),
        "empirical_link": (
            "Report CSP-P16-E001 & CSP-P16B-E001 (Phase 16B Independent Replication on fresh seeds 101-110, frozen models/transfer.py, "
            "standalone harness, 0 leaks, 0.0 subprocess reproducibility diff): Verdict PARTIAL PASS (Gates A, B, E, F PASS; Gates C, D FAIL "
            "on strictest sub-checks). Confirmed: 0.0012 source retention (10/10 < 0.02, 154x less forgetting), 10/10 negative-transfer gate "
            "rejection, 40/40 autonomous shift detection, 48-shot wins over both MLPs on 4/4 worlds, and 1.5x-3.2x transfer gains over fair "
            "66-param v2 scratch_structural in underdetermined (8-16 shot) and duplicated regimes. Exposed honestly: low-coverage outlier tail "
            "(seed 109 = 0.2013 on W16_negative_control), 20-shot tie with fair v2 scratch_structural, and boundary sensitivities (c=0.5 sensor "
            "offset, in-subspace rotation, W16_obs_shift sample ordering)."
        ),
        "defense_qa": [
            (
                "Why did omitting z_k^2 from Phi(Z) break source retention even though p_k^2 = 1 is constant on {-1,+1}^4?",
                "Because SVD of isotropic P in {-1,+1}^4 returns a rotated basis Z = P Q (Q in O(4)). Under rotation, z_k^2 = (sum_m P_m Q_{mk})^2 "
                "= 1 + 2 sum_{m<n} Q_{mk} Q_{nk} P_m P_n is NOT constant! Without z_k^2, the rotated cross-terms cannot span p_0*p_1, inflating "
                "source error up to 75x on non-axis-aligned seeds."
            ),
            (
                "Why did ordinary Leave-One-Out CV fail to prevent overfitting on 20-shot draws from a 16-state grid?",
                "Because 20 draws with replacement contain ~8 duplicate states. Leaving out one duplicate row keeps its identical twin in the training "
                "set (H_ii <= 0.5 even at lambda -> 0), leaking the state. Grouping duplicates into sufficient statistics (Phi_u, y_mean, n_g) and "
                "running weighted Leave-One-Group-Out CV tests genuine out-of-state generalization."
            ),
        ],
    },
    {
        "module_id": "Phase 17",
        "title": "Continual Learning & Persistent Environmental Memory — Zero-Privilege Retrieval, Anti-Forgetting & Outdated-Memory Detection",
        "code_files": [
            "models/memory.py",
            "models/transfer_v3.py",
            "experiments/phase17_experiments.py",
            "experiments/analyze_phase17.py",
            "experiments/investigation.py",
            "docs/phase17/EXPERIMENT_REGISTRY.md",
            "docs/phase17/INVESTIGATION.md",
            "tests/test_phase17.py",
        ],
        "first_principles": (
            "Monolithic neural networks suffer catastrophic forgetting when trained sequentially across distinct worlds (naive MLP), "
            "while replay buffers store raw historical transitions and Fisher-information EWC trades plasticity for stability.\n"
            "1. Compact Parametric Engram Bank ('PersistentWorldMemory'): Stores each distinct world as a 66-parameter ModularTransferModelV3 "
            "engram (x_mean, W_adapter, b_adapter, w_core, b_core, w_world, b_world, sigma2_ref) with ZERO raw replay samples.\n"
            "2. Autonomous Zero-world_id Retrieval: Given an 8-sample interaction probe (X_probe, Y_probe) from an unknown environment, "
            "evaluates predictive MSE against every stored engram and selects the minimum-MSE match with a noise-floor confidence check.\n"
            "3. Outdated-Memory Detection (Exp 17.4): When a previously encountered sensor subspace (r_subspace < 0.12) suddenly yields high "
            "predictive surprise (MSE > max(10*sigma2_ref, 0.10*Var(Y))), flags the stored engram as outdated and updates it cleanly without "
            "corrupting other worlds in memory.\n"
            "4. Occam-Hierarchy Forward Transfer (Stage C Discovery): Fitting 10 DOF (6-DOF R in O(4) + 4-DOF b_adapter) on G ~ 7 unique "
            "corners (N=10 shots) overfits multiple stored cores to spurious low training loss. Attempting 6-DOF pure O(K) alignment first and "
            "unlocking b_adapter only when 6-DOF fails the noise floor eliminates ultra-few-shot overfitting while preserving additive-offset invariance."
        ),
        "empirical_link": (
            "Report CSP-P17-E001 & docs/phase17/INVESTIGATION.md (disjoint seeds 71-80, 5-stage multi-world stream, 0 world_id privilege, 0 leaks): "
            "P17-H2 (95.0% autonomous 8-probe retrieval, 38/40), P17-H4 (10/10 outdated-memory detection on W17_beta_mutated, 0.0040 nRMSE, "
            "W17_alpha retained at 0.0019), and P17-H5 (264 total params, 0 raw replay) all MET with exact 0.0000 forgetting on W17_alpha & W17_beta. "
            "P17-H1 and P17-H3 missed in Stage B due to 10-DOF alignment overfitting on 10-shot W17_gamma_shared (0.1764), resolved in Stage C via "
            "Occam-Hierarchy 6-DOF-first alignment."
        ),
        "defense_qa": [
            (
                "How does PersistentWorldMemory distinguish two worlds that share the exact same sensor subspace (W17_alpha vs W17_delta_inverted) without world_id?",
                "Because retrieve(X_probe, Y_probe) evaluates predictive MSE against actual interaction consequences Y_probe, not just observation geometry X_probe. "
                "Even though M_1 is identical, W17_alpha's engram predicts +y while W17_delta_inverted's engram predicts -y, giving 95%+ autonomous retrieval from 8 probes."
            ),
            (
                "Why did 10-DOF alignment (R + b_adapter) fail on 10-shot W17_gamma_shared even though it worked on 20-shot W16_obs_shift?",
                "Because 10 draws with replacement from 16 hypercube corners hit only ~7 unique states. With 10 DOF on 7 points, Adam overfits BOTH W17_alpha and W17_beta "
                "to near-zero training loss. Occam-Hierarchy Alignment tries 6-DOF pure O(4) first and unlocks b_adapter only if 6-DOF fails the noise-floor test."
            ),
        ],
    },
    {
        "module_id": "Phase 18–18D",
        "title": "Integrated Predictive World Model, Orthogonal Box-Projection Dynamics & Selective Component Transfer",
        "code_files": [
            "models/world_model.py",
            "models/planner.py",
            "experiments/phase18_experiments.py",
            "experiments/phase18d_experiments.py",
            "docs/CSP-P18D-E001.docx",
        ],
        "first_principles": (
            "Phase 18–18D unified Caspian's persistent memory with action-conditioned Bayesian dynamics and receding-horizon MPC planning:\n"
            "1. Atomic Affine-Orthogonal Basis Synchronization (Phase 18B): When memory engram coordinates shift by z_new = z_old Q + c, "
            "transition matrices, epistemic covariances, noise covariances, and boundary boxes transform covariantly via T_inv @ theta @ Q, "
            "achieving 1.78e-15 mean and 2.17e-17 covariance equivalence.\n"
            "2. Unsupervised Orthogonal Box-Projection Dynamics (Phase 18C): Robust per-action IRLS separates interior linear drift from boundary "
            "clipping impulses; L4 maximization on O(K) recovers boundary face normals U_box and exact post-clip MSE refines (U_box, l_box, u_box), "
            "cutting 1-step boundary prediction RMSE 4.08x vs fair MLP (0.01496 vs 0.06096).\n"
            "3. Uncertainty-Guided Selective Component Transfer (Phase 18D): Leave-One-Action-Out Orthogonal Procrustes aligns source dynamics into "
            "target latent coordinates, followed by a 35th-percentile Bayesian Mahalanobis gate m_a^2 per action (TRANSFER <= 4.5, ADAPT <= 14.0, "
            "RECONSTRUCT > 14.0) and a boundary violation/tightening test."
        ),
        "empirical_link": (
            "Report CSP-P18D-E001 (15 disjoint seeds 231–245 across Regimes A/B/C/D): 7/7 pre-registered hypotheses MET, 95.0% per-action "
            "transfer decision accuracy, 88.3% boundary decision accuracy, and 0.0% harmful transfer on non-isomorphic Regime D."
        ),
        "defense_qa": [
            (
                "Why use the 35th percentile of Bayesian Mahalanobis squared residuals instead of the mean to gate action transfer?",
                "Under boundary-tightening shifts (Regime B), up to ~50% of transitions clip at the new walls even when the underlying interior "
                "linear dynamics are identical. The mean is dominated by clipped outliers, whereas the 35th percentile evaluates strictly interior "
                "transitions and preserves valid dynamics while letting the boundary test adapt the walls."
            ),
        ],
    },
    {
        "module_id": "Phase 19 & Phase 19B",
        "title": "Bounded Operational Prototype, Learning-Curve Sample Efficiency & Mixed-Precision Uncertainty Analysis",
        "code_files": [
            "prototype/ops_env.py",
            "prototype/caspian_ops_agent.py",
            "experiments/phase19_experiments.py",
            "experiments/phase19b_experiments.py",
            "docs/CSP-P19-E001.docx",
            "docs/CSP-P19B-E001.docx",
        ],
        "first_principles": (
            "Phase 19 wrapped the unmodified Phase 18D world model and planner into a bounded cloud-cluster decision-support agent with strict "
            "action permissions, zero-raw-telemetry privacy, and subspace-OOD human-oversight escalation (5/6 MET; P19-H2 missed only on "
            "score_vs_scratch at single saturated budget N=60).\n"
            "Phase 19B Stage A forensic analysis revealed that P19-H2 suffered from (1) ceiling compression at N=60 (scratch already at 94.8% "
            "of oracle) and (2) mixed-precision epistemic covariance asymmetry on outlier seed 257 (reconstructed action a=3 had 60x higher "
            "covariance trace than transferred actions, causing beta=0.5 planning to avoid a=3).\n"
            "Phase 19B Stage B/C evaluated the unmodified architecture across N in {15, 25, 40, 60, 100}, matched equal-compute scratch ensembles, "
            "and 3 shift regimes (S1 repr, S2 boundary+partial action, S3 incompatible) on 20 fresh disjoint seeds (271–290), alongside an isolated "
            "balanced-covariance ablation (P19B-ABL1)."
        ),
        "empirical_link": (
            "Report CSP-P19B-E001 (seeds 271–290, n=20): Primary unmodified architecture 5/6 MET — P19B-H1 (+135.82 at N=15, Holm p=0.005), "
            "P19B-H2 (AULC 0.9629 vs 0.8675 20/20 wins, median N_90 15.0 vs 29.25 = 0.513x), P19B-H3 (beats scratch at N=60 +20.13 p=0.0001 "
            "& N=100 +9.52 p=0.0104, 20/20 nRMSE wins, and beats equal-compute scratch at 4/5 budgets), P19B-H5 (0.0000 forgetting, 100% 4-cluster "
            "retrieval), P19B-H6 (4.15 ms/step, 9.33x adapt compute ratio disclosed, 0 AST violations). P19B-H4 NOT MET solely on S2_partial_bnd "
            "(104.30 vs 110.54); separate ablation P19B-ABL1 MET (+6.20 pts on S2, 95% CI [+0.16, +16.01], closing the gap to 110.50)."
        ),
        "defense_qa": [
            (
                "Why did Phase 19B confirm a statistically significant operational advantage over scratch Caspian at N=60 (+20.13, p=0.0001) when Phase 19 missed (p=0.602)?",
                "Phase 19 tested only n=15 seeds with 3 episodes/seed, allowing a single mixed-precision episode collapse (seed 257 ep 0: -296.21) "
                "to inflate SD to 33.60. With n=20 disjoint seeds and 6 episodes/seed, transfer beat scratch on 18/20 seeds at N=60 (dz=0.921) and "
                "even beat equal-compute bootstrap-ensembled scratch (+13.71, 19/20, p=0.0001)."
            ),
            (
                "What exact failure mode did S2_partial_bnd expose, and how did P19B-ABL1 test it?",
                "Combining boundary tightening (1.15) with partial action mutation (a=3) at N=40 caused both mixed-precision covariance asymmetry "
                "and boundary-clipped Procrustes distortion on a=2. The isolated P19B-ABL1 ablation capped reconstructed-action covariance at <=4x "
                "median transferred covariance and recovered +6.20 points on S2 (95% CI [+0.16, +16.01]) with zero side effects on S1 or S3."
            ),
        ],
    },
    {
        "module_id": "Phase 19C",
        "title": "First-Principles 2x2 Factorial Study of Boundary-Aware Procrustes & Mixed-Precision Uncertainty Calibration",
        "code_files": [
            "models/world_model.py",
            "experiments/phase19c_experiments.py",
            "tests/test_phase19c.py",
            "docs/phase19c/FIRST_PRINCIPLES_ANALYSIS.md",
            "docs/CSP-P19C-E001.docx",
        ],
        "first_principles": (
            "Phase 19C decomposed Phase 19B's S2 failure from first principles and proved three exact mathematical mechanisms:\n"
            "1. Rank-Deficiency Reflection Ambiguity: In K=4 with A-1=4 interventional actions, leave-one-out leaves rank(M_p)<=3 (sigma_4=0), "
            "making Up @ Vtp blind to the orientation sign +/- u_4 v_4^T. Testing both det=+/-1 completions resolves reflections using coupled drift A_dyn.\n"
            "2. Median Breakdown Under >50% Boundary Clipping: At state_bound=1.15, action a=2 clips on 74.0% of transitions, breaking the 50% "
            "breakdown point of the sample median and contaminating 60th-percentile candidate scoring. Unsupervised interiority-filtered shifts + "
            "30th-percentile interior scoring (Correction A) eliminates this bias.\n"
            "3. Myopia-Inverted Benchmark Discovery: On Phase 19B's Cluster_C, even the exact H=3 oracle is trapped at ~124.9 on 3/6 episodes, "
            "proving why raw H=3 score was non-monotone in model accuracy and motivating controllable S2b alongside S2."
        ),
        "empirical_link": (
            "Report CSP-P19C-E001 (2x2 factorial V0/V1/V2/V3 across S1/S2/S2b/S3/S4, disjoint seeds 301–320, n=20): 2/6 MET (P19C-H1 & H6 MET). "
            "Correction A reduced S2 Procrustes error 77.7% (0.8629->0.1926), eliminated S2 reflection flips (4->0), cut false RECONSTRUCT 72.2%, "
            "cut S2 nRMSE 31.1% (0.1959->0.1349, p=0.0024), boosted S4 mean +12.91 and CVaR-20% +56.37 (222.70 vs 166.33), and improved S1 (+1.62). "
            "Correction B was a benign zero-harm tail safeguard (+0.36 on S2). Caught a 0.79-pt S3 false-positive transfer edge case (199.62 vs 210.41) "
            "pointing to a clean Phase 20 global rejection guard (n_interventional_transferred < 2 -> reject all)."
        ),
        "defense_qa": [
            (
                "Why did a more accurate world model (V1, -31% nRMSE) score lower than a broken reflected model (V0) on Cluster_C (S2)?",
                "Because mutating a=3 to [-0.35, +0.35] makes escaping the bistable (-0.65, -0.65) basin require >3 steps on 3/6 initial states, so "
                "even the exact ground-truth H=3 oracle scores only 124.9. An inaccurate model that hallucinates stronger cooling accidentally escapes "
                "the H=3 horizon myopia trap and beats the H=3 oracle—proving model fidelity (nRMSE/Procrustes) and controllable tasks (S2b) must be separated."
            ),
        ],
    },
    {
        "module_id": "Phase 19D",
        "title": "Transfer Acceptance, Label-Free Environmental Change Diagnosis & Calibrated Decision Reliability",
        "code_files": [
            "models/transfer_decision.py",
            "experiments/phase19d_experiments.py",
            "tests/test_phase19d.py",
            "docs/phase19d/FIRST_PRINCIPLES_ANALYSIS.md",
            "docs/CSP-P19D-E001.docx",
        ],
        "first_principles": (
            "Phase 19D derived a unified decision-theoretic transfer engine (TransferDecisionEngine) operating strictly on neutral transitions O_t:\n"
            "1. Identifiability Theorems (Zero Semantic Labels): Four orthogonal neutral invariants separate representation (subspace OOD r_sub + "
            "dynamics-verified Q != I), dynamics (Correction A Procrustes + Mahalanobis f_compat), reward (source R_s evaluated at observed X_next "
            "to condition out T_t, fixing memory.retrieve's silent dynamics-shift blindness), and boundary (compatible-action clipping gain, conditionally "
            "identifiable when wall contacts occur).\n"
            "2. Expected-Utility 4-Way Decision Selection: D* = argmax_{PRESERVE, ADAPT, RECONSTRUCT, REJECT} E[U(D) | O_t, M_s] via 3-fold stratified "
            "internal cross-validation strictly inside O_t, combined with a global compatibility safety guard (f_compat >= 0.50).\n"
            "3. Calibrated Transfer Confidence: p_accept = Phi(z_cv) * I[globally_compatible] estimates P(transfer beats scratch on held-out data)."
        ),
        "empirical_link": (
            "Report CSP-P19D-E001 (11 conditions across 8 shift dimensions, disjoint seeds 331–350, n=20): 5/6 MET — P19D-H1 (95.0% acceptance acc, "
            "0.00 negative transfer on C7), P19D-H2 (macro-F1 0.8047, 100% C3 dyn-only recall, 1.67% single-shift confusion), P19D-H3 (89.38% exact "
            "4-way acc, +26.94 pts vs scratch p=0.0003, +11.84 pts vs Phase 19C p=0.02), P19D-H4 (AUROC 0.8505, Brier 0.1466, ECE 0.1178), P19D-H6 "
            "(4.58 ms/step, 0.0 det_diff, 0 AST violations). P19D-H5 NOT MET solely on static human labels for held-out U1/U2 where ADAPT was genuinely "
            "harmful (28.12 vs 75.95 on U1; 174.41 vs 199.85 on U2) and the engine correctly chose RECONSTRUCT (75.30 & 198.61), beating Phase 19C by +47.2 & +24.2 pts."
        ),
        "defense_qa": [
            (
                "Why did TransferDecisionEngine disagree with the static human 'ADAPT' label on held-out U1 and U2, and what does that prove?",
                "Because structural partial similarity does not guarantee downstream decision utility: combining a novel telemetry schema with a shifted "
                "consequence rule (U1) or mutating 2 actions + reward (U2) caused Phase 19C's always-adapt policy to drop -47.8 pts and -25.4 pts below "
                "scratch. Internal CV detected this negative transfer risk (p=0.13–0.16) and autonomously selected RECONSTRUCT, preserving full operational score."
            ),
        ],
    },
    {
        "module_id": "Phase 19E",
        "title": "Decoupled T/R Component Transfer & Identity-First Action-Contrast Alignment",
        "code_files": [
            "models/transfer_decision.py",
            "experiments/phase19e_experiments.py",
            "tests/test_phase19e.py",
            "docs/CSP-P19E-E001.docx",
        ],
        "first_principles": (
            "Phase 19E diagnosed WHY Phase 19D's ADAPT path failed on unseen U1_repr_rew_bnd and U2_dyn_rew, synthesizing first principles with "
            "Yann LeCun, Randall Balestriero & Kerda Varaku's 'Counterfactual World Models: JEPAs That Reason About What If' (arXiv:2611.24778, Nov 2026):\n"
            "1. Decoupled T-Transfer + Fresh R-Reconstruction (decoupled_tr_adapt=True): When rew_shift=True and dynamics remain compatible (f_compat >= 0.50), "
            "coupling representation alignment to a stale consequence core w_core corrupts reward prediction (U1). Fitting a fresh EB consequence head "
            "(core_gate=0.0) while transferring compatible dynamics Theta_trans and boundary box (U_box, l, u) unlocks 100% of T_s without contaminating R_t.\n"
            "2. Identity-First Action-Contrast Compatibility (identity_first_align=True): Inspired by action-contrast invariance in arXiv:2611.24778, when "
            "r_sub <= 0.12 (exact same observation subspace), evaluating per-action Mahalanobis directly at (Q=I, c=0) first prevents >=2 mutated actions "
            "(U2) from corrupting Leave-One-Action-Out Procrustes into rotating away from the identity frame."
        ),
        "empirical_link": (
            "Report CSP-P19E-E001 (disjoint confirmatory seeds 361–380, n=20): 5/6 MET — P19E-H1 MET (unseen U1–U3 acceptance acc jumped from 45.0% "
            "to 90.0%, beating Phase 19D by +13.05 pts Holm p=0.0011, U3 19/20 REJECT with 0 negative transfer), P19E-H2 MET (U1 +31.64 vs P19C & -39.9% "
            "loss vs scratch; U2 +39.12 vs P19C 20/20 wins & -55.4% loss vs scratch), P19E-H3 MET (core 89.4% bin, 85.6% 4-way, 20/20 wins vs scratch +25.07), "
            "P19E-H5 MET (AUROC 0.8760, Brier 0.1276, ECE 0.1131), P19E-H6 MET (692 ms total — 42% faster than 19D, 0.0 det_diff, 0 AST violations). "
            "P19E-H4 NOT MET solely on sparse-contact bnd_shift F1=0.2692 (confirming Theorem 4 conditional boundary identifiability)."
        ),
        "defense_qa": [
            (
                "How does Yann LeCun's boat-and-current paper (arXiv:2611.24778) relate to Phase 19E, and where does it NOT apply?",
                "Its core insight—that action contrasts f(z_t, a') - f(z_t, a) remain invariant under additive environmental shifts—directly motivates "
                "decoupling dynamics transfer from shifted reward heads (U1) and checking identity-frame action-contrast compatibility before Procrustes (U2). "
                "However, Residual Reuse alone cannot handle non-isomorphic action-contrast changes (U3), where global REJECT remains mathematically necessary."
            ),
        ],
    },
    {
        "module_id": "Phase 19F",
        "title": "Decoupled Constraint Inference, Dynamics vs. Constraints Separation & Insufficient-Evidence Abstention",
        "code_files": [
            "models/constraint_inference.py",
            "experiments/phase19f_stage_bc.py",
            "experiments/phase19f_stage_e.py",
            "tests/test_phase19f.py",
            "docs/CSP-P19F-E001.docx",
        ],
        "first_principles": (
            "Phase 19F investigated constraint discovery from first principles (Dynamics != Constraints; g(s) <= 0):\n"
            "1. Stage A Forensic Diagnosis disproved the sparse-contact assumption on Phase 19E C5/C6 (median 17–21 wall contacts/40) and isolated "
            "a discontinuous global MSE gate (mse_src_bnd > 0.012) plus dynamics/constraint conflation.\n"
            "2. Stage B/C Observability & Mechanism Comparison proved pure reachability support (M3) fails (45–73% FPR, 0% zero-contact abstention), "
            "while face-level one-sided residual (M2) and wall-directed action-contrast truncation (M4) are strongly correlated (r=0.885) yet complementary.\n"
            "3. Stage D/E implemented standalone ConstraintInferenceModule (M5) decoupling per-face constraint inference (mutated-action filtering via "
            "25th-percentile interior residual + wall-pileup consistency) from 3-way comparative diagnosis {CHANGED, UNCHANGED, INSUFFICIENT_EVIDENCE} "
            "gated on probe count, face coverage, and action diversity."
        ),
        "empirical_link": (
            "Report CSP-P19F-E001 (locked confirmatory seeds 391–410, n=20): 5/6 MET — P19F-H1 (Stage C F1=0.9508 vs M0 0.4337, Recall=96.7%, "
            "latency=12.2 steps), P19F-H2 (FPR=10.0%, C01_dyn_only 2/20), P19F-H3 (40/40 = 100% zero-contact INSUFFICIENT_EVIDENCE, Stage B F1=0.9639, "
            "Brier=0.0463), P19F-H4 (Stage C Brier=0.0460, ECE=0.0765), P19F-H6 (0.982 ms overhead, 0.0 det_diff, 0 AST violations). P19F-H5 NOT MET "
            "solely because M5 ran on non-isomorphic C7 before the f_compat < 0.50 gate (18/20 FP on C7), while hitting 20/20 on C5, 18/20 on C6, "
            "raising bnd_shift F1 2.69x (0.2692->0.7238), Macro-F1 to 0.8596, and maintaining 0.00 C7 negative transfer."
        ),
        "defense_qa": [
            (
                "Why did pure reachability support (M3) fail so badly on both Stage B and Stage C?",
                "Because finite 40-step trajectories rarely visit every extreme corner of a 4D state space. Reachability support alone cannot distinguish "
                "unvisited permitted space (zero contact) from prohibited space (a wall), causing 72.5% FPR in Stage B and 45.0% FPR in Stage C."
            ),
        ],
    },
    {
        "module_id": "Phase 19F — Stage F",
        "title": "Compatibility-Gated Constraint Diagnosis & Mechanism Integration (M6)",
        "code_files": [
            "models/constraint_inference.py",
            "models/transfer_decision.py",
            "experiments/phase19f_stage_f.py",
            "tests/test_phase19f_stage_f.py",
            "docs/CSP-P19F-E002.docx",
        ],
        "first_principles": (
            "Stage F investigated when two internal world representations are sufficiently compatible to permit comparative constraint diagnosis:\n"
            "1. Structural Identifiability Precondition (M6): Comparative constraint inference via Procrustes alignment (Q, c) is only well-defined when "
            "f_compat >= min_compat_frac (0.50). When f_compat < 0.50, M6 skips comparative inference and returns INSUFFICIENT_EVIDENCE explicitly "
            "(never collapsing to UNCHANGED), routing downstream transfer safely to REJECT/RECONSTRUCT.\n"
            "2. Boundary-Induced Compatibility Collapse (Smoke Discovery): Tightened boundaries clip 30-50% of transitions, inflating mean Mahalanobis "
            "residuals and falsely collapsing naive f_compat on C6/B1. Stage F introduced interior-median compatibility, while confirmatory forensics "
            "proved that an unnormalized MSE threshold (0.025) leaks 8/20 C7 and 6/20 C7b seeds—establishing that Phase 20 must use variance-normalized "
            "interior-median Mahalanobis compatibility (Q_epi + cov_trans) plus Procrustes alignment-error inflation on C2_repr_only."
        ),
        "empirical_link": (
            "Report CSP-P19F-E002 (locked confirmatory seeds 421–440, n=20): 4/6 MET — P19F-F-H3 MET (Stage B F1=0.9877, FPR=0.025, 40/40=100% "
            "zero-contact INSUFFICIENT_EVIDENCE), P19F-F-H4 MET (Stage C Brier=0.0829, ECE=0.1182, latency=16.55 steps), P19F-F-H5 MET (+23.17 vs "
            "scratch, 95% CI [+16.62, +30.33], Cohen's d=+1.465, Holm p=0.00040, 0/20=0.0% C7 negative transfer), P19F-F-H6 MET (2.77 ms diag, "
            "1401 ms adapt, 7.95 ms/step infer, 0.0 det_diff, 0 AST violations). M6 outperformed M0, M2, M4, M5, and M6_m2 on integrated bnd_shift F1 "
            "(0.6981) and Macro-F1 (0.8109), cutting C7 FPs from 20/20 to 8/20, while P19F-F-H1 and H2 were NOT MET due to the unnormalized 0.025 MSE "
            "gate override (14 FPs on C7/C7b) and 40-step Procrustes jitter on C2_repr_only (11 FPs)."
        ),
        "defense_qa": [
            (
                "Why must INSUFFICIENT_EVIDENCE never be silently collapsed into UNCHANGED on non-isomorphic worlds?",
                "Because UNCHANGED asserts positive evidence that target constraints equal source constraints, whereas non-isomorphic worlds lack a "
                "valid latent correspondence (Q, c), making comparative boundary testing mathematically unidentifiable. Preserving INSUFFICIENT_EVIDENCE "
                "explicitly maintains epistemic honesty and routes the agent to safe local reconstruction (0% negative transfer)."
            ),
        ],
    },
    {
        "module_id": "Phase 19G",
        "title": "Foundational Consolidation: Unified Probabilistic Inference, Joint Alignment Uncertainty & Exact ECM",
        "code_files": [
            "models/probabilistic_diagnostics.py",
            "models/transfer_decision.py",
            "models/world_model.py",
            "experiments/phase19g_stage_d.py",
            "tests/test_phase19g.py",
            "docs/CSP-P19G-E001.docx",
        ],
        "first_principles": (
            "Phase 19G resolved the three foundational Phase 19 architectural weaknesses (sequential point-estimate pipelining, raw coordinate "
            "thresholds, and unmodeled alignment/source-boundary uncertainty) through four audited stages:\n"
            "1. Stage A Audit disproved three prior assumptions: Q_epi is an orthogonal rotation matrix (not a covariance), C01_dyn_only FPs came "
            "from unverified unvisited source faces in Cluster_A (4 of 8 faces have 0 contacts), and C2_repr_only FPs came from ill-conditioned "
            "Procrustes offset c_hat solved through D_a = A_dyn - I ~ -0.14 I (amplifying noise 7.1x into boundary positions).\n"
            "2. Stage B implemented exact scale-invariant Cholesky Mahalanobis compatibility (0.1x/1x/10x exact to 1e-14), honest source-face "
            "uncertainty (UNVERIFIED_SOURCE_FACE when n_contacts < 3), and source-noise-derived Fisher/Sandwich alignment covariance.\n"
            "3. Stage C/C.1/C.2b implemented full (K+d)x(K+d) joint Fisher alignment covariance I([c, omega]) (max |corr|=0.371), Davis-Kahan PCA "
            "variance, translation-invariant span diagnostics, fixed inner-loop covariance, and exact float64 Dirichlet-MAP (alpha=1.02) ECM "
            "guaranteeing L_MAP^{(t+1)} >= L_MAP^{(t)} - 1e-10 while tracking L_observed independently."
        ),
        "empirical_link": (
            "Report CSP-P19G-E001 (locked confirmatory seeds 451–470, n=20, 0 prior evaluations): 7/8 MET — H1 (scale invariance 8.5e-14), "
            "H2 (C7 & C7b FPR=0/20, 100% rejection, 0% C7 negative transfer), H3 (C2_repr_only FPR=1/20=5% vs A=40% & C=70%), H4 (C3 FPR=1/20=5%), "
            "H6 (N=40->80->120: sig_pos 0.134->0.076, C6 recall 0.15->0.75 [5x], F1 0.656->0.843, DecAcc 90.0%->97.5%), H7 (MC ratios 0.92-0.97, "
            "covered Brier=0.0692, ECE=0.0176 [13.2x better than A]), H8 (0/800 MAP monotonicity violations, 0% div/osc/sing, simplex err 2.22e-16). "
            "Downstream gain +37.24 vs scratch (Holm p=0.00020). H5 NOT MET solely at N=40 (covF1=0.7778 vs 0.80) due to finite-sample C6 offset "
            "uncertainty, rising to covF1=0.8657 at N=80 and F1=0.8434 at N=120."
        ),
        "defense_qa": [
            (
                "Why did neither Stage B alone (Config B) nor Stage C alone (Config C) solve C2_repr_only, whereas Config D cut FPR to 5%?",
                "Config B still suffered ridge bias in the one-shot Procrustes offset c_hat (35% FPR), while Config C removed ridge bias via ECM "
                "but omitted alignment covariance propagation (70% FPR). Only Config D combined unbiased weighted-interior ECM with joint Fisher "
                "alignment covariance, cutting C2_repr_only FPR to 1/20 (5%) without inflating uncertainty on C7/C7b (0/20 FPR)."
            ),
        ],
    },
    {
        "module_id": "Phase 19H",
        "title": "Uncertainty Adequacy, Mathematical Red-Teaming & MinUCD-C/D/E Architecture Evolution",
        "code_files": [
            "models/uncertainty_adequacy.py",
            "models/uncertainty_adequacy_fast.py",
            "models/caspian_min_ucd.py",
            "models/caspian_min_ucd_d.py",
            "models/caspian_min_ucd_e.py",
            "docs/reports/CSP-P19H-S4-E001.docx",
        ],
        "first_principles": (
            "Phase 19H systematically stress-tested and mathematically reconstructed Caspian's transfer-safety and calibration engine across Stages 4 through 4.6I:\n"
            "1. Stage 4 Confirmatory & Stage 4.3/4.4 Performance: Locked 880-seed validation of D2_sand proved 0/400 hard safety violations on non-isomorphic worlds, "
            "while exposing calibration shift under intermediate prevalence (S4-H3), C3 utility/CVaR regressions (S4-H5), and mild quadratic drift misses (S4-S4). "
            "Batched 3D Cholesky E-step, batched WLS sandwich, vectorized REML permutation, and pre-NumPy BLAS 1-thread pinning achieved identical numerical results at 3-4x lower wall-clock time.\n"
            "2. First-Principles Reconstruction & Adversarial Red-Teaming (Stages 4.5-4.6G.2): Independent mathematical audits replaced layered heuristic overrides with a "
            "unified four-action fail-closed engine (TRANSFER, PARTIAL_TRANSFER, RECONSTRUCT, ABSTAIN) built on a shared 9-parameter pooled representation, Allen Ridge-PRESS LOO-MSE, "
            "rotation-induced nuisance gating (cov_omega), Dependent Wild Bootstrap (DWB) projected ICM for omnibus nonlinear adequacy, and non-silent escalation sentinels "
            "(CALIBRATION_INVALID, MONDRIAN_CONFORMAL_ONLY, ICM_INSUFFICIENT_INTERIOR).\n"
            "3. MinUCD-E Hurdle Bayes & Non-Double-Trimmed Geometry (Stage 4.6I): Diagnosing why MinUCD-D failed F6 (repr_shift=True ECE=0.2235) and F3 (100% N=40 abstention) "
            "revealed two exact first-principles causes: (a) a Radon-Nikodym point-mass atom at Z <= 1e-6 where single-sigmoid Platt calibration cannot fit a non-monotonic atom + tail, "
            "solved by HurdleStratumPlattCalibrator (exact Beta-Binomial atom probability + continuous tail Platt + exact Bayes prior-odds transport); and (b) double-trimming of 5-fold "
            "target geometry bounds (fold-interior shrink + global margin), solved by direct non-double-trimmed 5-fold support estimation."
        ),
        "empirical_link": (
            "Stage 4.6E (MinUCD-C, seeds 32001-32100): 7/10 pass (F5, F6, F9 failed). Stage 4.6H (MinUCD-D, seeds 41001-41150): solved F9 (0/10 ICM FP vs MinUCD-C 50%) "
            "with 0 hard safety violations, but failed F3, F5, F6. Stage 4.6I (MinUCD-E, seeds 42001-42150, 184.48s): F6 ECE dropped 0.1765 -> 0.0721 (rs_True 0.2235 -> 0.0810), "
            "F5 improved 1/5 -> 4/5 passed, C1_N40 recall jumped 0% -> 95%, F3 jumped 0/10 -> 6/10 PARTIAL_TRANSFER, F9=0/10 FP, and 0 hard safety violations. "
            "Kept opt-in; Frozen Phase 19G (dcc4d68) remains the default baseline."
        ),
        "defense_qa": [
            (
                "Why did single-sigmoid Platt calibration fail on repr_shift=True (F6) even after per-stratum isolation?",
                "Because the geometric compatibility statistic Z exhibits a mixed distribution with a discrete point-mass atom at Z = 0 (exact interior/aligned zeros) "
                "plus a continuous positive tail Z > 0. A single monotonic logistic curve cannot simultaneously fit the atom probability and the continuous tail slope. "
                "Decomposing the likelihood via Radon-Nikodym into an exact atom model P(Y=1 | Z <= 1e-6) and a continuous tail Platt model P(Y=1 | Z > 1e-6) cut rs_True ECE from 0.2235 to 0.0810."
            ),
            (
                "Why did Caspian keep Frozen Phase 19G as default instead of silently promoting MinUCD-E?",
                "Because strict scientific governance requires complete end-to-end validation before changing production defaults. Frozen Phase 19G delivers the highest "
                "verified small-sample (N=40) transfer utility (+42.53 SLA gain) with 0% non-isomorphic negative transfer, while MinUCD-E serves as the validated opt-in "
                "diagnostic engine when nonlinear structural misspecification detection (100% F4-quad) or fail-closed calibration sentinels are required."
            ),
        ],
    },
    {
        "module_id": "Phase 20",
        "title": "Integrated System Validation, Clip-Aware Post-Transfer Circuit Breaker & Research Consolidation",
        "code_files": [
            "models/phase20_integrated_system.py",
            "experiments/phase20/phase20_experiments.py",
            "experiments/analyzers/analyze_phase20.py",
            "tests/phase20/test_phase20.py",
            "docs/reports/CSP-P20-E001.docx",
            "docs/phases/phase20/INVESTIGATION.md",
            "docs/security/README.md",
        ],
        "first_principles": (
            "Phase 20 unified Caspian's lifelong world model, transfer decision engines (Frozen Phase 19G default + MinUCD-E opt-in), and post-transfer runtime safety into "
            "a single audited lifecycle (CaspianIntegratedSystem):\n"
            "1. Zero-Forgetting Engram Isolation: Each adapted operational world (C1, C2_repr_only, C3_dyn_only) is stored as an isolated engram in CaspianWorldModel without "
            "mutating prior engram weights, mathematically guaranteeing retention_ratio = 1.0000 on Cluster_A after sequential multi-world adaptation.\n"
            "2. Clip-Aware Post-Transfer CUSUM Circuit Breaker: To defend against stealth post-transfer drift or adversarial data/memory poisoning (documented in docs/security/README.md), "
            "PostTransferCircuitBreaker computes standardized latent innovation residuals e_t = z_{t+1} - z_hat_{t+1} and tracks one-sided Page CUSUM S_t = max(0, S_{t-1} + ||e_t||^2/sigma^2 - k). "
            "Crucially, first-principles wall-contact analysis showed that unclipped linear predictions trigger false alarms at box walls (|u| = 1.60); projecting predictions into box coordinates "
            "u_pred = clip(z_pred_unc @ U_box, z_min, z_max) and mapping back z_pred = u_pred @ U_box^T eliminated all nominal false trips while preserving instant step-1 drift detection.\n"
            "3. Honest Governance & Raw-Decision Forensics: Stage C Investigation audited all 60 locked confirmatory seeds (50001-50060), verifying 0 leakage, 60/60 distinct trajectories, "
            "and documenting a runner string-whitelist bug on P20-H3 (omitting Phase 19G's native safe 'REJECT' label) while proving from immutable raw decisions that actual hard-safety violations were 0/20."
        ),
        "empirical_link": (
            "Report CSP-P20-E001 (locked confirmatory seeds 50001-50060, n=60, 198.84s): Locked runner verdicts 4/5 MET — P20-H1 MET (0 AST firewall violations, frozen SHA-256 intact), "
            "P20-H2 MET (20/20 seeds mean retention = 1.0000, min = 1.0000, 0 crashes/NaNs), P20-H4 MET (0/20 = 0.0% clean nominal false trips, max CUSUM 8.61 << 18.0; 20/20 = 100.0% stealth drift "
            "true trips detected at step 1, min CUSUM 36,906.8 >> 18.0), P20-H5 MET (100% bit-for-bit deterministic repeatability). P20-H3 was recorded NOT MET under the locked runner due to "
            "phase20_experiments.py:195 omitting 'REJECT' from its safe-label whitelist; raw-decision forensic audit proved +42.531 mean SLA gain over Scratch (95% CI [+28.164, +59.423]), "
            "0/20 (0.0%) true harmful transfers for both Phase 19G (12 REJECT + 8 RECONSTRUCT) and MinUCD-E (19 ABSTAIN + 1 RECONSTRUCT), and 20/20 (100.0%) MinUCD-E F4-quad nonlinear detection."
        ),
        "defense_qa": [
            (
                "Why did unclipped CUSUM trip on clean nominal trajectories, and why does box-coordinate clipping fix it without blinding the breaker to stealth drift?",
                "At physical environment walls (|u| = 1.60), the true next state is clipped to the boundary while an unclipped affine model predicts overshoot, producing huge spurious squared "
                "innovations (u_t = 40..95) on completely healthy trajectories. Clipping z_hat in the engram's learned box coordinates (U_box, z_min, z_max) matches the true boundary physics on "
                "clean trajectories (max CUSUM <= 8.61 << 18.0) while leaving stealth drift or dynamics poisoning completely exposed (tripping at step 1 on 20/20 seeds)."
            ),
            (
                "Why did you preserve P20-H3 as NOT MET in the locked confirmatory JSON instead of editing the runner and re-running seeds 50021-50040?",
                "Under Caspian's strict scientific governance, locked confirmatory logs and verdicts are immutable once confirmatory seeds are consumed. Editing the runner and overwriting the "
                "confirmatory JSON would violate pre-registration integrity. Instead, we preserved the locked JSON untouched, reported the exact locked runner verdict honestly, and proved "
                "directly from the immutable logged decision strings (12 REJECT, 8 RECONSTRUCT, 0 TRANSFER) in INVESTIGATION.md that true physical hard safety was 0/20 (0.0%)."
            ),
        ],
    },
]

FUTURE_PHASES_ROADMAP = [
    ("Phase 20 (Complete)", "Integrated System Validation & Research Consolidation", "research/architecture",
     "Completed: unified CaspianIntegratedSystem, clip-aware PostTransferCircuitBreaker, 60-seed confirmatory validation (CSP-P20-E001), Stage C forensic audit, and full Phases 0-20 curriculum consolidation."),
]


def generate_curriculum_docx_and_md(
    docx_path: str = "docs/monograph/Caspian_First_Principles_Study_Curriculum.docx",
    md_path: str = "docs/curriculum/CASPIAN_STUDY_CURRICULUM.md",
) -> str:
    doc = docx.Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8); sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.8); sec.right_margin = Inches(0.8)

    PRIMARY = RGBColor(24, 43, 73)
    SECONDARY = RGBColor(70, 80, 95)
    ACCENT = RGBColor(16, 124, 65)

    def h1(t):
        p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(14); p.paragraph_format.space_after = Pt(4)
        r = p.add_run(t); r.font.size = Pt(15); r.font.bold = True; r.font.color.rgb = PRIMARY

    def h2(t):
        p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(2)
        r = p.add_run(t); r.font.size = Pt(11.5); r.font.bold = True; r.font.color.rgb = SECONDARY

    def body(t, size=10, bold=False, color=None):
        p = doc.add_paragraph(); r = p.add_run(t); r.font.size = Pt(size); r.font.bold = bold
        if color is not None:
            r.font.color.rgb = color

    def table(headers, rows):
        t = doc.add_table(rows=1 + len(rows), cols=len(headers)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(headers):
            c = t.rows[0].cells[j]; r = c.paragraphs[0].add_run(h); r.font.bold = True; r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(255, 255, 255); _set_cell_background(c, "182B49"); _set_cell_margins(c)
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                c = t.rows[i + 1].cells[j]; r = c.paragraphs[0].add_run(str(v)); r.font.size = Pt(9)
                _set_cell_background(c, "FAFAFA" if i % 2 == 0 else "F0F4F8"); _set_cell_margins(c)
        doc.add_paragraph()

    # Title Header
    p = doc.add_paragraph(); r = p.add_run("PROJECT CASPIAN — LIVING STUDY & DEFENSE CURRICULUM"); r.font.size = Pt(20); r.font.bold = True; r.font.color.rgb = PRIMARY
    p = doc.add_paragraph(); r = p.add_run("First-Principles Mathematical Theory, Codebase Architecture, Empirical Ledger & Viva Defense Guide (Phases 0–20 Complete)"); r.font.size = Pt(12); r.font.bold = True; r.font.color.rgb = SECONDARY

    body("Purpose of this Living Document: This curriculum is designed so the researcher can master and defend every mathematical equation, algorithm, codebase module, positive finding, negative/refuted result, and forensic audit in Project Caspian from first principles. It is automatically updated after every phase completion.")

    h1("Overview Matrix: Completed Study Modules (Module 0 & Phases 0–20)")
    summary_rows = [
        [m["module_id"], m["title"], ", ".join(m["code_files"][:3])]
        for m in CURRICULUM_MODULES
    ]
    table(["Module / Phase", "Core Topic & First-Principles Focus", "Primary Codebase Files"], summary_rows)

    md_lines = [
        "# Project Caspian — Living First-Principles Study & Defense Curriculum",
        "",
        "> **Living Document:** Generated by `experiments/generate_curriculum.py` (`docs/Caspian_First_Principles_Study_Curriculum.docx`). Updated at the end of every phase so you can study and defend every equation, file, experiment, and forensic investigation from first principles.",
        "",
    ]

    for m in CURRICULUM_MODULES:
        header_text = f"{m['module_id']}: {m['title']}"
        h1(header_text)
        md_lines.append(f"## {header_text}")
        md_lines.append("")

        h2("1. Linked Codebase Modules & Artifacts")
        files_str = ", ".join(m["code_files"])
        body(f"Files to read alongside this module: {files_str}", size=9.5, bold=True)
        md_lines.append(f"**Linked Codebase Files:** `{files_str}`")
        md_lines.append("")

        h2("2. First-Principles Mathematical & Algorithmic Derivation")
        for para in m["first_principles"].split("\n"):
            body(para, size=10)
            md_lines.append(para)
            md_lines.append("")

        h2("3. Empirical Outcome & Scientific Record")
        body(m["empirical_link"], size=10)
        md_lines.append(f"**Empirical Evidence:** {m['empirical_link']}")
        md_lines.append("")

        h2("4. Viva / Defense Questions & Model Answers")
        md_lines.append("### Viva / Defense Q&A")
        for q, a in m["defense_qa"]:
            body(f"Q: {q}", size=10, bold=True, color=PRIMARY)
            body(f"A (Defense Answer): {a}", size=9.5, color=ACCENT)
            md_lines.append(f"- **Q: {q}**")
            md_lines.append(f"  - **A:** {a}")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")

    h1("Forward Curriculum Expansion Roadmap (Phases 18–20)")
    body("As each subsequent phase is implemented, tested, and audited via experiments/investigation.py, a new module will be appended to this document:")
    table(["Phase", "Title", "Target Branches", "Planned First-Principles Topic"], FUTURE_PHASES_ROADMAP)

    md_lines.append("## Forward Curriculum Expansion Roadmap (Phases 18–20)")
    md_lines.append("")
    for ph, title, br, desc in FUTURE_PHASES_ROADMAP:
        md_lines.append(f"- **{ph} — {title}** (`{br}`): {desc}")

    doc.save(docx_path)
    md_file = Path(md_path)
    md_file.parent.mkdir(parents=True, exist_ok=True)
    md_file.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return docx_path


if __name__ == "__main__":
    out = generate_curriculum_docx_and_md()
    print("Generated curriculum DOCX:", out)
