# Project Caspian — Phase 19H Stage 4.6B: First-Principles Problem Formulation
## Scientific Ground Truth, Observability Boundaries & Fundamental Impossibility Conditions

**Document:** `reports/phase19h/stage4_6b/FIRST_PRINCIPLES_PROBLEM_FORMULATION.md`  
**Branch:** `research/phase-19h-stage4-6-first-principles`  
**Preservation Status:** All `6` prior manifests verified (`Stage 3.1: 14/14`, `Stage 4: 22/22`, `Stage 4.4: 13/13`, `Stage 4.5: 12/12`, `Stage 4.6: 14/14`, `Stage 4.6A: 8/8`); frozen `19G` untouched; `0` seeds consumed.

---

## 1. Formal Problem Definition (`[VERIFIED-MATH]`)

An agent operates under a strict **Semantic Firewall** (zero semantic labels, zero oracle state access):
- **Source Environment $\mathcal{M}_S$:** Latent state $s_t \in \mathcal{B}_S \subset \mathbb{R}^K$ ($K=4$), discrete permitted actions $a_t \in \mathcal{A} = \{0,\dots,A-1\}$ ($A=5$), transition kernel $s_{t+1} = \Pi_{\mathcal{B}_S}(A_S s_t + B_{S,a_t} + \varepsilon_t)$ with $\varepsilon_t \sim \mathcal{N}(0, \Sigma_{\varepsilon,S})$, neutral telemetry $x_t = s_t W_S + \mu_S \in \mathbb{R}^D$ ($D=8$, $W_S W_S^\top = I_K$), scalar consequence $\Delta e_t = \psi_S(s_{t+1}, a_t) + \eta_t$. From $N_{\text{src}}$ steps $\mathcal{D}_S$, the agent holds a posterior belief $p(\Theta_S, \mathcal{B}_S, \psi_S \mid \mathcal{D}_S)$.
- **Target Environment $\mathcal{M}_T$:** Unknown latent space $\mathcal{S}_T$, unknown transition kernel $P_T$, unknown constraint set $\mathcal{B}_T$, unknown telemetry map $\phi_T$, unknown consequence $\psi_T$. Available evidence is **strictly** a finite open-loop target log $\mathcal{D}_T = \{(x_i, a_i, x'_i, \Delta e_i)\}_{i=1}^N$ ($N \in [40, 120]$).

## 2. Observability & Identifiability Partition

| Category | Exact Quantities |
| :--- | :--- |
| **Directly Observable** | Telemetry subspace $\operatorname{span}(W_T)$, sample covariance, neutral transitions $(x_i, a_i, x'_i, \Delta e_i)$, empirical extreme support $\min/\max$ along visited axes. |
| **Partially Observable / Identifiable Up to Gauge $\mathcal{G} = O(K) \times \mathbb{R}^K$** | Latent dynamics $(A_T, B_{T,a})$ on visited interior regions; boundary faces $\partial\mathcal{B}_T$ hit by trajectories; per-action compatibility mask $S_{\text{dyn}}$; reward $\psi_T$ on visited states. |
| **Fundamentally Unidentifiable From $\mathcal{D}_T$** | (1) Unvisited state regions (cliffs outside visited hull); (2) nonlinearities concentrated strictly inside the wall-clipping band (`dist <= 2.5σ`); (3) rotation $Q \in O(K)$ when dynamics are isotropic ($A = \alpha I, B = 0$); (4) exact closed-loop target `CVaR_0.20` without target rollouts; (5) single-shot target prevalence $\pi_T$ when $n_{\text{deploy}} = 1$. |

## 3. Structural Equivalence, Approximate Equivalence & Non-Isomorphism

- **Exact Structural Equivalence ($\mathcal{M}_T \cong_{\mathcal{G}} \mathcal{M}_S$):** $\exists (Q, c) \in O(K) \times \mathbb{R}^K$ such that $P_T = g_\# P_S$, $\mathcal{B}_T = g(\mathcal{B}_S)$, and $\psi_T = \psi_S \circ g^{-1}$.
- **Approximate / Partial Equivalence ($\mathcal{M}_T \approx_{M, \epsilon} \mathcal{M}_S$):** $\exists (Q, c)$ and non-empty invariant mask $M = (m_{\text{repr}}, S_{\text{dyn}}, m_{\text{bnd}}, m_{\text{rew}})$ such that for all $a \in S_{\text{dyn}}$, $\sup_{z \in \mathcal{D}_{\text{int}}} \|\mathbb{E}_T[\Delta z \mid z, a] - \mathbb{E}_S^{(Q,c)}[\Delta z \mid z, a]\| \le \epsilon$, where $\epsilon$ is smaller than the scratch-learning RMSE floor at budget $N$.
- **Non-Isomorphism ($\mathcal{M}_T \not\cong \mathcal{M}_S$):** No $(Q, c) \in \mathcal{G}$ maps $\mathcal{M}_S$ to $\mathcal{M}_T$ within $\epsilon$ (distinct latent dimension, reversed/permuted topology, anisotropic shear, or strong nonlinearity).

## 4. Fundamental Impossibility Conditions (`[VERIFIED-MATH]`)
1. **No Deterministic Safety Oracle From Finite Data:** From $N < \infty$ samples, no test can simultaneously guarantee $0$ Type-I error and $0$ Type-II error against arbitrary unvisited or localized structural departures; safety guarantees are **inherently probabilistic** (bounded via exact Clopper-Pearson intervals).
2. **SNR Identifiability Floor:** Any boundary expansion $\Delta b < 2\sqrt{\operatorname{Var}(\hat c) + \hat\sigma_{\text{geo}}^2}$ is statistically unidentifiable at budget $N$ (`C2_exp_205` at $N=40$).
3. **No Distribution-Free Object-Conditional Conformal Coverage:** Split-conformal guarantees marginal or group-conditional coverage under exchangeability, never pointwise $P(\cdot \mid z_{\text{test}})$.
