# Project Caspian — Phase 19H Stage 4.6: First-Principles Foundations & Forensic Baseline
## Part I (Preservation Baseline) & Part II (First-Principles Reconstruction of Safe Knowledge Transfer)

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6_FIRST_PRINCIPLES_FOUNDATIONS.md`  
**Branch:** `research/phase-19h-stage4-6-first-principles`  
**Governance Principle:** Every new architecture in every new phase is questioned and reviewed from a first-principles and holistic systems point of view (`AGENTS.md`, `.agents/rules/first-principles-architecture-review.md`).

---

## 1. Part I — Verified Forensic Baseline & Preservation Ledger (`[EXP-SUPPORTED]`)

- **Manifest Integrity:** `Stage 3.1` (`14/14`), `Stage 4` (`22/22`), `Stage 4.4` (`13/13`), and `Stage 4.5` (`12/12`) all verified bit-for-bit intact. Frozen Phase 19G (`dcc4d68`) and locked Stage 4 confirmatory results (`4006c5ba...`) are untouched.
- **Seed Provenance Ledger:**
  - *Permanently Retired:* Phases 0–19G (`0–470`, `551–625`, `1901–1902`, `9001–9003`), Stage 2/2.1 (`7101–7940`), Stage 3 (`501–530`, `1101–1150`, `1201–1260`, `1401–1950`), Stage 3.1 (`8001–8460`), Stage 4 (`10001–11350`), Stage 4 smoke (`9901–9920`), Stage 4.3 profiling (`19901–19920`), Stage 4.4 validation (`31001–31060`).
  - *Fresh Verified Exploratory Block for Stage 4.6 Falsification Plan:* **`32001–32100`** (`0` repository collisions; `0` seeds consumed in Stage 4.6).
- **Baseline Performance & Scientific Standing:**
  - Frozen `19G` (`dcc4d68`): fails shared-source uncertainty (`cov95 = 0.85–0.89`), `5.75%` `C1–C4` FPs at $N=120$, `3/300` `C7` failures in Stage 3.
  - `D2_sand` (Stage 4): `S4-H1` MET, `S4-H2` MET, `S4-H4` Hard Safety MET (`0/450` harmful), `S4-H3` NOT MET (`pi=0.30/0.50`), `S4-H5` NOT MET (`C3_dyn_only -3.521`, `CVaR -1.974`), `S4-S1` Inconclusive (harness bug), `S4-S4` NOT MET (`14%` nonlinear detection).
  - Runtime: `68.5 min` (Stage 4 original) → `~43.7–46.7 min` (Stage 4.4 `1.59×` actual speedup under 19G freeze).

---

## 2. Part II — Reconstructing Safe Knowledge Transfer From First Principles (`[VERIFIED-MATH]`)

### 2.1 The Fundamental Probabilistic Model
Consider a source MDP $\mathcal{M}_S = (\mathcal{X}, \mathcal{A}, \mathcal{S}_S, P_S, R_S, \phi_S)$ and a target MDP $\mathcal{M}_T = (\mathcal{X}, \mathcal{A}, \mathcal{S}_T, P_T, R_T, \phi_T)$ observed strictly through neutral telemetry $x_t \in \mathbb{R}^D$ (Semantic Firewall: zero semantic labels).
- In each environment $e \in \{S, T\}$, an unobserved latent state $s_t \in \mathcal{B}_e \subset \mathbb{R}^K$ evolves under a Markov transition kernel $P_e(s_{t+1} \mid s_t, a_t)$ and emits $x_t = \phi_e(s_t) + \eta_t$.
- From $N_{\text{src}}$ source transitions $\mathcal{D}_S$, the agent holds a **posterior belief** $p(\Theta_S, \mathcal{B}_S, \psi_S \mid \mathcal{D}_S)$ over latent dynamics $\Theta_S$, geometric constraint set $\mathcal{B}_S$, and consequence model $\psi_S$.
- Given $N$ target transitions $\mathcal{D}_T = \{(x_i, a_i, x'_i, \Delta e_i)\}_{i=1}^N$, the fundamental transfer problem is **NOT** *"does target equal source?"* — it is:

> **Fundamental Problem:** Find a gauge transformation $g = (Q, c) \in \mathcal{G} = O(K) \times \mathbb{R}^K$ and a **component transfer mask** $M = (m_{\text{repr}}, \{m_{\text{dyn},a}\}_{a=0}^{A-1}, m_{\text{bnd}}, m_{\text{rew}}) \in \{0,1\}^{A+3}$ that minimizes worst-case target control regret subject to a **hard structural-safety constraint** against transferring invalid causal structure.

### 2.2 Rigorous Decomposition of Compatibility (Challenging Existing Definitions)
Existing Phase 19G/19H conflated five distinct mathematical relations into two noisy gates (`f_compat` and `c_compat`). From first principles, compatibility decomposes into **five orthogonal equivalence relations**:
1. **Structural / Model-Class Compatibility ($\mathcal{H}_{\text{struct}}$):** Does $P_T$ belong to the same functional family as the source model class (e.g., clipped affine-Gaussian dynamics on a $K$-dimensional manifold)? *If false (e.g., non-isomorphic dimension/topology `C7`, or smooth nonlinear drift `S4-S4`), no affine gauge $g \in \mathcal{G}$ can make source dynamics valid.*
2. **Gauge / Representation Compatibility ($\mathcal{H}_{\text{gauge}}$):** Does there exist $(Q, c) \in O(K) \times \mathbb{R}^K$ mapping target latent coordinates $z_T$ to source coordinates $z_S = (z_T - c) Q^\top$?
3. **Per-Action Causal / Dynamical Compatibility ($\mathcal{H}_{\text{dyn},a}$):** For each individual action $a \in \mathcal{A}$, does $P_T(\cdot \mid z, a) = g_\# P_S(\cdot \mid g^{-1}(z), a)$ on the interior domain $\mathcal{D}_{\text{int}}$? **Crucial insight:** Compatibility is *per-action*, not all-or-nothing!
4. **Geometric Boundary Compatibility ($\mathcal{H}_{\text{bnd}}$):** Does the transported constraint set $g(\mathcal{B}_S)$ equal $\mathcal{B}_T$?
5. **Consequence / Reward Compatibility ($\mathcal{H}_{\text{rew}}$):** Does $R_T(z', a) = R_S(g^{-1}(z'), a)$?

### 2.3 Evidence Sufficiency vs. Abstention
Safe transfer is **impossible to establish** whenever the Fisher/sandwich information matrix $I_{\mathcal{D}_T}(g, \Delta)$ has insufficient signal-to-noise ratio to distinguish $\mathcal{H}_0$ (compatible) from a risk-relevant alternative $\mathcal{H}_1(\delta_{\text{min}})$ at target error $(\alpha, \beta)$. Abstention (`ABSTAIN` / `INSUFFICIENT_EVIDENCE`) is therefore **not** a heuristic threshold — it is the region where the posterior probability of safe transfer lies strictly inside $(\tau_{\text{reject}}, \tau_{\text{accept}})$.
