# Project Caspian — Phase 19H Stage 4.6H
## Limitations & Epistemic Boundaries (`PHASE_19H_STAGE4_6H_LIMITATIONS.md`)

1. **Exploratory vs. Confirmatory Separation:** Stage 4.6H (`41001–41150`) is a fresh-seed exploratory empirical falsification stage, strictly separated from Stage 4 confirmatory seeds (`10001–11350`) and Stage 4.6E (`32001–32100`).
2. **Finite-Sample Binomial CI Widths:** Observing `0/20` harmful transfers (`F2`) gives 95% Clopper-Pearson upper bound `0.1684` (it does NOT prove true risk is zero); `0/10` (`F9`) gives upper bound `0.3085`; `0/5` (`F8`, `F10`) gives upper bound `0.5218`.
3. **Seed-Level Clustering in `F5`/`F6` Bootstrap CIs:** Resampling 200 queries from `20` test seeds (`120` `N=40` rows) creates seed-level clustering; bootstrap ECE CIs reflect resampling variability on the 20-seed pool, not independent episodes across 200 distinct worlds.
4. **No Post-Hoc Fixes Applied:** Both root causes discovered in Stage 4.6H (4D `N=40` interior collapse and `rs_True` non-monotonic `z=0` point mass) are documented transparently without modifying `models/caspian_min_ucd_d.py` or re-running any seeds.
