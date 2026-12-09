# Project Caspian — Phase 19H Stage 4.6A: Red-Team Audit of Stage 0 Gauge-Invariant Screen
## Independent Mathematical Verification of the Action-Contrast Gram Invariant

**Document:** `reports/phase19h/PHASE_19H_STAGE4_6A_GAUGE_INVARIANT_AUDIT.md`  
**Preservation Baseline:** All 5 prior manifests verified (`Stage 3.1: 14/14`, `Stage 4: 22/22`, `Stage 4.4: 13/13`, `Stage 4.5: 12/12`, `Stage 4.6: 14/14`); reserved seeds `32001–32100` untouched (`0` runners/logs).  
**Audit Classification:** **`INVALID AS FORMULATED (CONFOUNDED BY STATE MEAN & NON-SUFFICIENT)`** — Must be revised and downgraded to *"necessary-condition pre-screen heuristic"*.

---

## 1. Independent Derivation of the Proposed Gram Invariant

Stage 4.6 proposed defining $\mu_a = \mathbb{E}[\Delta z \mid a, z \approx \bar z]$ and forming the $A \times A$ action-contrast Gram matrix $G_\mu[a, a'] = \langle \mu_a, \mu_{a'} \rangle = M M^\top$ (where row $a$ of $M \in \mathbb{R}^{A \times K}$ is $\mu_a^\top$), claiming $G_T = G_S$ under $z_T = z_S Q + c$ ($Q \in O(K)$).

### What It Actually Preserves vs. Discards:
- **Transformations leaving $G_\mu = M M^\top$ unchanged:** ANY orthogonal transformation $Q \in O(K)$ (including improper reflections $\det Q = -1$), AND any change to the state-transition drift matrix $A_{\text{dyn}}$ that leaves $(A_{\text{dyn}} - I)\bar z$ invariant, AND any nonlinear dynamics $\delta(z)$ with $\mathbb{E}[\delta(z) \mid a] = 0$, AND any change to boundary geometry $\mathcal{B}$ or reward $\psi$!
- **Information discarded:**
  1. The entire **state-dependent drift matrix $A_{\text{dyn}}$** (eigenvalues, coupling, stability)!
  2. All **higher-order moments** and **nonlinearities** $\delta(z)$ with zero conditional mean!
  3. All **boundary constraints** $\mathcal{B}_T$ and **reward/SLA** functions!

---

## 2. Two Mathematical Defects Exposed by Red-Team Audit

### Defect 1 — Neither Sufficient NOR a Safety Guarantee (Explicit Counterexample)
Let source have $s' = A_S s + B_a + \varepsilon$ with $\bar s = 0$, and target have **$A_T = -A_S$** (completely inverted, unstable/reversed drift!) with identical $B_a$ and $\bar s = 0$.
- Then $\mu_{T,a} = \mathbb{E}[\Delta s_T \mid a, s \approx 0] = B_a = \mu_{S,a}$, so **$G_T = B B^\top = G_S$ EXACTLY** (`T_inv = 0.0`!), even though $A_T = -A_S$ is catastrophically incompatible!
- **Does Support Excursion (`<= 2.0`) fix this?** **NO.** If both environments are bounded in $[-1.6, 1.6]^4$, support excursion is `~1.0 <= 2.0`, so **both** Stage 0 checks pass on a catastrophically reversed-drift environment!

### Defect 2 — Even Necessity Fails Under State-Distribution Shift (`C2_repr_only` False Rejection!)
In a linear system $\Delta z = (A - I)z + b_a + \varepsilon$, the raw conditional mean is:
$$\mathbb{E}_T[\Delta z \mid a] = (A_T - I)\,\mathbb{E}_T[z \mid a] + b_{T,a}$$
Under $z_T = z_S Q + c$, $\Delta z_T = \Delta z_S Q$, so $G_T = G_S$ holds **ONLY IF** $\mathbb{E}_T[z_S \mid a] = \mathbb{E}_S[z_S \mid a]$! At small target budget $N = 40$ (`~8` samples per action) or under any exploration/clipping shift, $\hat{\mathbb{E}}_T[z_S \mid a] \ne \hat{\mathbb{E}}_S[z_S \mid a]$, so raw $\hat G_T \ne \hat G_S$ **even when the two worlds are 100% isomorphic**!

---

## 3. Classification & Smallest Defensible Correction

| Property | Classification |
| :--- | :--- |
| Raw $\mathbb{E}[\Delta z \mid a]$ Gram equality under $Q \in O(K)$ | **INVALID** (confounded by $\mathbb{E}[z \mid a]$) |
| Regression-adjusted $(\hat b_a - \hat b_0)$ Gram + $\lambda(\hat A_a)$ spectrum equality | **NECESSARY CONDITION ONLY** (never sufficient; never a safety guarantee) |
| Stage 0 Thresholds | **EXPERIMENTALLY UNVERIFIED** (no closed-form finite-sample threshold derived at $N=40$) |

**Smallest Defensible Correction:** Replace raw $\mathbb{E}[\Delta z \mid a]$ with **OLS-adjusted action-contrast intercepts** $\hat\delta_a = \hat b_a - \hat b_0$ (after regressing out $z_t$) paired with the **singular-value spectrum** $\sigma(\hat A_0)$ of NOOP drift, and classify Stage 0 strictly as a **compute-saving necessary-condition pre-screen heuristic** (never a safety guarantee).
