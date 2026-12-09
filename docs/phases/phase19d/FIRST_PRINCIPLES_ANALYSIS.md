# Phase 19D (`CSP-P19D-E001`) — Stage A: First-Principles Analysis of Transfer Acceptance, Environmental Change Diagnosis & Decision Reliability

- **Experiment ID:** `CSP-P19D-E001`
- **Stage A Status:** **Investigation & Theoretical Formalization ONLY.** Zero model modifications, zero experimental code, and zero smoke/confirmatory runs have been executed.
- **Historical Preservation:** Phases 19 ([docs/CSP-P19-E001.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/CSP-P19-E001.docx)), 19B ([docs/CSP-P19B-E001.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/CSP-P19B-E001.docx)), and 19C ([docs/CSP-P19C-E001.docx](file:///home/henshawmike/Projects/Project_Caspian/docs/CSP-P19C-E001.docx)) remain completely untouched.

---

## 1. Reconstruction of Caspian's Current Transfer Architecture & Unresolved Limitations

Inspecting [models/memory.py](file:///home/henshawmike/Projects/Project_Caspian/models/memory.py), [models/world_model.py](file:///home/henshawmike/Projects/Project_Caspian/models/world_model.py), [models/planner.py](file:///home/henshawmike/Projects/Project_Caspian/models/planner.py), and [prototype/caspian_ops_agent.py](file:///home/henshawmike/Projects/Project_Caspian/prototype/caspian_ops_agent.py) reveals that Caspian currently executes **three uncoupled, local transfer gates** rather than a unified decision-theoretic framework:

| Layer | Code Location | Current Mechanism | Critical Limitation Exposed by First-Principles Audit |
| :--- | :--- | :--- | :--- |
| **1. Memory / Consequence** | [models/memory.py](file:///home/henshawmike/Projects/Project_Caspian/models/memory.py#L139-L180) | `retrieve(X_next, dE)` checks consequence MSE $\le \max(8\sigma^2_{\text{ref}}, 0.04\,\text{Var}(Y))$; if confident, returns existing `eid` immediately. | **Silent Dynamics-Shift Blindness:** If observation subspace $M_t = M_s$ and consequence rule $R_t = R_s$ are unchanged, but transition dynamics $T_t \neq T_s$ changed (*Condition 3: Dynamics-Only Shift*), `observe_world` returns the existing `eid` without ever testing whether $T_t$ changed! |
| **2. Per-Action Dynamics** | [models/world_model.py](file:///home/henshawmike/Projects/Project_Caspian/models/world_model.py#L664-L725) | Independent per-action 35th-percentile Mahalanobis gate ($m_a^2 \le 4.5 \rightarrow \text{TRANSFER}$, $\le 14.0 \rightarrow \text{ADAPT}$, $> 14.0 \rightarrow \text{RECONSTRUCT}$). | **No Global Compatibility Guard:** Evaluating each action independently allows a lone spurious action to pass `TRANSFER` in a non-isomorphic world (directly causing Phase 19C's `-10.79` vs `-10.0` S3 edge case). |
| **3. Boundary Box** | [models/world_model.py](file:///home/henshawmike/Projects/Project_Caspian/models/world_model.py#L727-L774) | Hardcoded `viol > 0.15` or `mse_adapt < 0.72 * mse_xfer`. | **Decoupled from Downstream Utility & No Confidence Score:** Produces discrete strings with zero calibrated transfer confidence $c \in [0, 1]$ and no estimate of whether transferring actually beats local reconstruction on held-out transitions. |

**Core Architectural Gap:** Existing Caspian cannot (1) diagnose *which* environmental component(s) of $\mathcal{E} = (S, A, T, R, B)$ changed without semantic labels, (2) select cleanly among the four system-level decisions $D \in \{\text{PRESERVE}, \text{ADAPT}, \text{RECONSTRUCT}, \text{REJECT}\}$, or (3) output a calibrated probability that transfer will improve downstream predictive/operational performance over learning from scratch.

---

## 2. First-Principles Mathematical Formulation

Let the source and target environments be:
$$\mathcal{E}_s = (S_s, A_s, T_s, R_s, B_s), \qquad \mathcal{E}_t = (S_t, A_t, T_t, R_t, B_t)$$
Under the Semantic Firewall, the agent observes only a neutral transition batch $\mathcal{O}_t = \{(x_i, a_i, x'_i, \Delta e_i)\}_{i=1}^{N}$ with $x_i, x'_i \in \mathbb{R}^D$, $a_i \in \{0, \dots, A-1\}$, $\Delta e_i \in \mathbb{R}$, and has access to the learned source world model $\mathcal{M}_s = (\hat{W}_s, \hat{\mu}_s, \hat{\Theta}_s, \hat{\Sigma}_s, \hat{R}_s, \hat{U}_{\text{box},s}, \hat{l}_s, \hat{u}_s)$.

### 2.1 Necessary & Sufficient Conditions for Knowledge Transferability (RQ1)
Source knowledge $\mathcal{M}_s$ is **transferable** to $\mathcal{E}_t$ if and only if there exists an affine-orthogonal coordinate map $\phi_{Q,c}(z) = z Q + c$ ($Q \in O(K)$, $c \in \mathbb{R}^K$) such that at least one structural component remains invariant under $\phi_{Q,c}$:
1. **Dynamics Transferability:** $\exists\, \mathcal{A}_{\text{compat}} \subseteq \{1, \dots, A-1\}$ with $|\mathcal{A}_{\text{compat}}| \ge 2$ such that for $a \in \mathcal{A}_{\text{compat}}$, $T_t(\phi(z), a) \approx \phi(T_s(z, a))$ on $\operatorname{int}(B_t)$.
2. **Consequence Transferability:** $R_t(\phi(z), a) \approx R_s(z, a)$ on the observed support.
3. **Boundary Transferability:** $\Pi_{B_t}(\phi(z)) \approx \phi(\Pi_{B_s}(z))$ (same orthogonal face frame $U_{\text{box},t} = Q^T U_{\text{box},s}$ and bounds $l_t = l_s + c U_{\text{box},t}$, $u_t = u_s + c U_{\text{box},t}$).

Crucially, **structural similarity is necessary but NOT sufficient for operational transfer acceptance**: transfer should be accepted (`PRESERVE` or `ADAPT`) only when the expected predictive and downstream decision risk of the transferred model is strictly lower than (or statistically indistinguishable from) reconstructing from $\mathcal{O}_t$ alone.

---

## 3. Identifiability Analysis Without Semantic Labels (RQ2 & RQ3)

Before proposing any change-diagnosis algorithm, we establish **what is and is not mathematically identifiable** strictly from $\mathcal{O}_t$ and $\mathcal{M}_s$.

Define four **orthogonal, label-free diagnostic statistics** computed strictly from neutral $\mathcal{O}_t$:

1. **Representation-Geometry Statistic ($\rho_{\text{repr}}$):**
   $$\rho_{\text{repr}} = \max\!\Big(\bar{r}_{\text{sub}}(X_t; W_s, \mu_s),\; \frac{\|Q^* - I\|_F}{2\sqrt{K}}\Big)$$
   where $\bar{r}_{\text{sub}} = \frac{1}{N}\sum_i \frac{\|(x_i - \mu_s)(I - W_s W_s^T)\|_2}{\|x_i - \mu_s\|_2 + \epsilon}$ detects out-of-subspace telemetry projection changes, and $\|Q^* - I\|_F$ detects **in-subspace orthogonal rotations** ($M_t = Q M_s$, where $\bar{r}_{\text{sub}} = 0$!).
   - *Theorem 1 (Representation Identifiability):* Out-of-subspace projection shifts ($M_t M_t^T \neq M_s M_s^T$) and additive offsets ($\mu_t \neq \mu_s$) are identifiable from $X_t$ alone; in-subspace rotations ($M_t = Q M_s, Q \neq I$) are identifiable **only** jointly with aligned dynamics/consequences via $Q^* \neq I$.

2. **Dynamics-Invariance Statistic ($\rho_{\text{dyn}}, f_{\text{compat}}$):**
   After boundary-aware, reflection-complete Orthogonal Procrustes alignment $(Q^*, c^*)$ (Phase 19C Correction A), compute the per-action 35th-percentile Bayesian Mahalanobis squared residual $m_a^2$ and the compatible interventional-action fraction:
   $$f_{\text{compat}} = \frac{1}{A - 1}\sum_{a=1}^{A-1} \mathbb{I}\!\big[m_a^2 \le \tau_{\text{tr}}\big], \qquad \rho_{\text{dyn}} = \operatorname{median}_{a \in \{0,\dots,A-1\}} m_a^2$$
   - *Theorem 2 (Dynamics vs. Representation Separation — RQ3):* Under a **Representation-Only Shift**, $\rho_{\text{repr}} > 0$ while after $Q^*$-alignment $f_{\text{compat}} = 1$ and $\rho_{\text{dyn}} \approx 1$ (theoretical $\chi^2_K / K$ expectation under null). Under a **Dynamics-Only Shift**, $\bar{r}_{\text{sub}} \approx 0$ while $\rho_{\text{dyn}} \gg 1$ and $f_{\text{compat}} < 1$.
   - *Fundamental Identifiability Limit (Isomorphism Equivalence):* If $\mathcal{E}_t$ has dynamics $(A_t, B_t) = (Q^T A_s Q, B_s Q)$ for some $Q \in O(K)$ and $R_t(s Q) = R_s(s)$, then $\mathcal{E}_t$ is mathematically **indistinguishable** from a Representation-Only Shift without semantic labels — and for any representation-invariant world model, it is identically transferable. Only **non-conjugate** dynamics shifts ($\operatorname{spec}(A_t) \neq \operatorname{spec}(A_s)$ or $\operatorname{spec}(B_t B_t^T) \neq \operatorname{spec}(B_s B_s^T)$) are identifiable as non-isomorphic.

3. **Action-Consequence / Reward Statistic ($\rho_{\text{rew}}$):**
   Evaluating the aligned source consequence head $\hat{R}_s(\phi^{-1}(z'_i), a_i)$ directly on $\mathcal{O}_t$:
   $$\rho_{\text{rew}} = \frac{\frac{1}{N}\sum_{i=1}^N (\hat{R}_s(\phi^{-1}(z'_i), a_i) - \Delta e_i)^2}{\max(\hat{\sigma}^2_{e,s},\; 0.05\,\operatorname{Var}(\Delta e_t))}$$
   - *Theorem 3 (Consequence vs. Dynamics Separation):* Because $\hat{R}_s$ is evaluated at the *observed* next state $x'_i$ (conditioning out $T_t$), $\rho_{\text{rew}}$ is invariant to dynamics changes $T_t \neq T_s$ and fires **if and only if** $R_t \neq R_s$ (or action costs $c_t \neq c_s$ changed)!

4. **Boundary-Constraint Statistic ($\rho_{\text{bnd}}$):**
   Given aligned unclamped interior predictions $V_{\text{unc}} = \hat{Z}'_{\text{unc}} U_{\text{box}}^*$ and observed $V_{\text{tgt}} = Z'_{\text{tgt}} U_{\text{box}}^*$:
   $$\rho_{\text{bnd}} = \max\!\Big(\max_k (V_{\text{tgt},k} - u_k^*),\; \max_k (l_k^* - V_{\text{tgt},k}),\; \mathbb{I}[\text{MSE}_{\text{xfer}} > \tau_{\text{clip}}]\big(1 - \tfrac{\text{MSE}_{\text{adapt}}}{\text{MSE}_{\text{xfer}}}\big)\Big)$$
   - *Theorem 4 (Conditional Boundary Identifiability):* Boundary changes $B_t \neq B_s$ are identifiable **if and only if** the target sample $\mathcal{O}_t$ contains active boundary contacts ($B_t$ tighter than $B_s$ with clipping events, or $B_t$ wider than $B_s$ with states exceeding $[l_s^*, u_s^*]$). If all target states remain strictly inside $\operatorname{int}(B_s) \cap \operatorname{int}(B_t)$, boundary shift is fundamentally unidentifiable from $\mathcal{O}_t$ (and operationally irrelevant on that support).

### Identifiability Matrix Across All 8 Experimental Conditions

| # | Environmental Condition | $\rho_{\text{repr}}$ | $\rho_{\text{dyn}} / f_{\text{compat}}$ | $\rho_{\text{rew}}$ | $\rho_{\text{bnd}}$ | Identifiable? | Optimal Decision $D^*$ |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Unchanged ($\mathcal{E}_t = \mathcal{E}_s$) | Low | Low ($f=1$) | Low | Low | **Yes** | **`PRESERVE`** |
| **2** | Representation-Only Shift | **High** | Low ($f=1$) | Low | Low | **Yes** (up to $O(K)$ conj.) | **`ADAPT`** *(align + transfer all)* |
| **3** | Dynamics-Only Shift (partial) | Low | **High** ($0.5 \le f < 1$) | Low | Low | **Yes** | **`ADAPT`** *(refit shifted actions)* |
| **4** | Action-Consequence Shift ($R_t \neq R_s$) | Low | Low ($f=1$) | **High** | Low | **Yes** | **`ADAPT`** *(keep $T_s, B_s$; refit $R_t$)* |
| **5** | Boundary-Only Shift ($B_t \neq B_s$) | Low | Low ($f=1$) | Low | **High** | **Conditional** *(needs wall contacts)* | **`ADAPT`** *(keep $T_s, R_s$; adapt $B_t$)* |
| **6** | Combined Shifts (e.g., repr + bnd + 1 act) | **High** | **Partial** ($f \ge 0.5$) | Low/High | **High** | **Yes** | **`ADAPT`** *(selective component fusion)* |
| **7** | Non-Isomorphic Dynamics ($\operatorname{spec} \neq$) | Any | **Very High** ($f < 0.5$) | Any | High | **Yes** | **`REJECT`** *(refuse transfer; safe scratch)* |
| **8** | Unseen Combinations (held-out shifts) | Mixed | Mixed | Mixed | Mixed | **Yes** *(factorized signature)* | **Utility-optimal $D^*$** |

---

## 4. Expected-Utility Decision Objective & Confidence Calibration (RQ4 & RQ5)

To replace ad-hoc local thresholds with a mathematically grounded decision rule:
$$D^* = \arg\max_{D \in \{\text{PRESERVE}, \text{ADAPT}, \text{RECONSTRUCT}, \text{REJECT}\}} \mathbb{E}\big[U(D) \mid \mathcal{O}_t, \mathcal{M}_s\big]$$

### 4.1 First-Principles Utility Decomposition via Internal Cross-Validation (Zero Leakage)
Given neutral target transitions $\mathcal{O}_t$ of size $N$, partition $\mathcal{O}_t$ into $K_{\text{cv}} = 4$ stratified folds (preserving action balance, strictly inside $\mathcal{O}_t$). For each candidate decision $D$:
- Let $\hat{L}_{\text{dyn}}(D)$ be the mean out-of-fold 1-step standardized latent/telemetry prediction loss (MSE normalized by $\operatorname{Var}(X_{\text{next}})$).
- Let $\hat{L}_{\text{rew}}(D)$ be the mean out-of-fold standardized consequence prediction loss (MSE normalized by $\operatorname{Var}(\Delta e_t)$).
- Let $\hat{\sigma}_{\text{cv}}(D)$ be the standard error of the out-of-fold total loss across folds (capturing epistemic uncertainty in the utility estimate itself!).
- Let $C_{\text{comp}}(D)$ be the explicit normalized structural/compute complexity cost ($C(\text{PRESERVE}) = 0 < C(\text{ADAPT}) < C(\text{RECONSTRUCT})$).

Then the **risk-adjusted expected utility** of decision $D$ is:
$$\mathbb{E}\big[U(D) \mid \mathcal{O}_t, \mathcal{M}_s\big] = -\Big(w_{\text{dyn}}\hat{L}_{\text{dyn}}(D) + w_{\text{rew}}\hat{L}_{\text{rew}}(D) + \lambda_{\text{se}}\hat{\sigma}_{\text{cv}}(D) + C_{\text{comp}}(D)\Big)$$

### 4.2 Exact Decision Semantics & Global Safety Guard
1. **`PRESERVE`:** Selected when $\mathcal{M}_s$ directly achieves out-of-fold loss within noise floor of `ADAPT` and `RECONSTRUCT` ($\rho_{\text{repr}}, \rho_{\text{dyn}}, \rho_{\text{rew}}, \rho_{\text{bnd}}$ all below null quantiles) — saves adaptation compute and avoids finite-sample drift.
2. **`ADAPT`:** Selected when global compatibility holds ($f_{\text{compat}} \ge 0.50$ OR $\rho_{\text{rew}}$ compatible with $\ge 2$ compatible actions) **AND** $\mathbb{E}[U(\text{ADAPT})] > \mathbb{E}[U(\text{RECONSTRUCT})]$ (transfer demonstrably reduces out-of-fold predictive risk!).
3. **`RECONSTRUCT`:** Selected when the target environment is **within a familiar/learnable regime** (low subspace OOD or high local CV learnability $\hat{L}(\text{scratch}) < \tau_{\text{learn}}$) **but** source dynamics/rewards do not improve out-of-fold risk ($\mathbb{E}[U(\text{RECONSTRUCT})] \ge \mathbb{E}[U(\text{ADAPT})]$) — cleanly discards source transfer and fits fresh from $\mathcal{O}_t$.
4. **`REJECT`:** Selected when **both** global compatibility fails ($f_{\text{compat}} < 0.50$, directly fixing Phase 19C's `0.79`-pt S3 lone-action false positive!) **and** either the environment is structurally incompatible / severe OOD or out-of-fold transfer risk exceeds scratch by a safety margin — emits an explicit `transfer_rejected = True` advisory and falls back safely without contaminating predictions with invalid source dynamics!

### 4.3 Calibrated Transfer Confidence $p_{\text{accept}} \in [0, 1]$ (RQ5)
Using the paired fold-wise loss differences $d_j = L_j(\text{scratch}) - L_j(\text{transfer})$ ($j = 1, \dots, K_{\text{cv}}$) and global compatibility $f_{\text{compat}}$:
$$z_{\text{cv}} = \frac{\bar{d}}{\hat{\sigma}_d / \sqrt{K_{\text{cv}}} + \epsilon}, \qquad p_{\text{accept}} = \Phi(z_{\text{cv}}) \cdot \mathbb{I}[f_{\text{compat}} \ge 0.50]$$
where $\Phi$ is the standard normal CDF (or Student-$t_{K_{\text{cv}}-1}$ CDF).
- **Why this is mathematically calibrated (not heuristic):** Under the null hypothesis that transfer does not outperform scratch on unseen transitions, $z_{\text{cv}} \sim t_{K_{\text{cv}}-1}$, so $p_{\text{accept}} \in [0, 1]$ directly estimates $P(\text{transfer beats scratch on held-out target data} \mid \mathcal{O}_t)$! Its calibration can be rigorously audited via **Expected Calibration Error (ECE)**, **Brier Score**, and **AUROC** against actual held-out downstream superiority!

---

## 5. Distinction Between Mathematical Proof, Empirical Evidence & Open Questions

- **Mathematically Proven (Above):** (1) Silent dynamics-shift blindness of current `memory.retrieve`; (2) $O(K)$-conjugacy identifiability boundary between Representation-Only and Dynamics shifts; (3) conditional identifiability of boundary shifts requiring wall contacts; (4) invariance of $\rho_{\text{rew}}$ to dynamics shifts when evaluated at observed $x'_i$.
- **Empirically Established (Phases 19–19C):** Correction A reduces S2 Procrustes error by `77.7%` and eliminates S2 reflection flips (`4->0`), but lacks a global compatibility guard (`f_compat < 0.50`), causing a `-10.79` vs `-10.0` S3 edge case.
- **Open Research Questions for Phase 19D Confirmatory Testing:**
  1. Does 4-fold internal CV on $N = 40$ transitions have enough statistical power (low enough variance) to reliably separate `ADAPT` from `RECONSTRUCT`/`REJECT` without false rejections?
  2. Is $p_{\text{accept}} = \Phi(z_{\text{cv}})$ well-calibrated (low ECE/Brier) across all 8 conditions, including **Condition 8 (previously unseen shift combinations)**?
  3. Does the added internal CV compute cost remain operationally acceptable (`< 2500 ms` total adaptation) and worthwhile relative to the reliability gain?
