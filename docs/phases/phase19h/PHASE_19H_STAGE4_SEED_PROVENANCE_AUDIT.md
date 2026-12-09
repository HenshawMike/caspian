# Project Caspian — Phase 19H Stage 4 Seed Provenance Audit
## Complete Repository-Wide Collision Scan & Firewall Allocation (`880` Fresh Seeds)

**Document:** `docs/phase19h/PHASE_19H_STAGE4_SEED_PROVENANCE_AUDIT.md`  
**Branch:** `feature/phase-19h-stage4-confirmatory`  
**Audit Date:** `2026-12-03`  
**Audit Scope:** `368` repository JSON logs + all `experiments/*.py` and `tests/*.py` files (`2,491` unique historical seeds extracted; range `[0, 202617]`)

---

## 1. Repository-Wide Historical Seed Inventory (`[VERIFIED-MATH]`)

An exhaustive automated scan across the entire Project Caspian repository identified **`2,491`** unique previously used seeds:
- **Phases 0–19F & 19G Spent Seeds:** `0–470`, `551–625` (including retired `555`), `1901–1902`, `9001–9003` (exploratory smoke), plus `7` high-range seeds (`16412, 20045, 20046, 39632, 86950, 202616, 202617`).
- **Phase 19H Stage 2 & Stage 2.1 Exploratory Seeds:** `7101–7940`.
- **Phase 19H Stage 3 Locked Confirmatory Seeds (Permanently Retired):** `501–530`, `1101–1150`, `1201–1260`, `1401–1950`.
- **Phase 19H Stage 3.1 Exploratory Seeds (Permanently Retired):** `8001–8460`.
- **Verified Clean Block:** **`10001–13000`** — **`0` overlaps (`[]`)** with any historical JSON, Python script, or test file in the entire repository.

---

## 2. Stage 4 Disjoint Seed Allocation Table (`880` Seeds Inside `10001–11350`)

Every split below is pairwise disjoint, separated by explicit guard bands (`>= 10` unused integers), and strictly partitioned by role:

| Split ID | Seed Range | Count | Role & Strict Firewall Rule |
| :--- | :---: | :---: | :--- |
| `s4_h1_ca_src` | `10001–10030` | `30` | `S4-H1` `Cluster_A` nested source engrams (`S = 30`). |
| `s4_h1_ca_tgt` | `10051–10060` | `10` | `S4-H1` `Cluster_A` nested target logs (`30 × 10 = 300` pairs/N). |
| `s4_h1_gen_src` | `10101–10130` | `30` | `S4-S1` unseen `Cluster_C_alt` nested source engrams (`S = 30`). |
| `s4_h1_gen_tgt` | `10151–10160` | `10` | `S4-S1` unseen `Cluster_C_alt` nested target logs (`30 × 10 = 300` pairs/N). |
| `s4_h2_geom` | `10201–10300` | `100` | `S4-H2` & `S4-S2` geometric FP (`400` `C1–C4` trials/N) & positive-control recall (`C5`, `C_exp_205`, `C2_exp_205`, `C6`). |
| `s4_h3_cal_fit` | `10401–10450` | `50` | **`S4-H3` Calibration-Fit Split ONLY** (`PriorOddsPlattCalibrator` + `MondrianConformal` fit; frozen immediately after fit). |
| `s4_h3_cal_val` | `10451–10480` | `30` | **`S4-H3` Calibration-Validation Split ONLY** (diagnostic sanity & conformal quantile check; zero parameter updates). |
| `s4_h3_cal_test` | `10501–10560` | `60` | **`S4-H3` & `S4-S5` Locked Confirmatory Calibration Test Split** (`5` unseen base-rate shifts + `U1–U3`). |
| `s4_h4_c7` | `10601–10750` | `150` | `S4-H4` Hard Safety Arm 1: `C7_non_isomorphic` (independent source engrams). |
| `s4_h4_c7b` | `10801–10950` | `150` | `S4-H4` Hard Safety Arm 2: `C7b_reconstruct` (zero shared sources with `C7`). |
| `s4_h4_u3` | `11001–11150` | `150` | `S4-H4` Hard Safety Arm 3: `U3_noniso_bnd` (zero shared sources with `C7`/`C7b`). |
| `s4_h5_util` | `11201–11260` | `60` | `S4-H5` Integrated downstream decision utility (`8` conditions = `480` trials at $N=40$). |
| `s4_sec_stress` | `11301–11350` | `50` | `S4-S2`, `S4-S3`, `S4-S4` stress tests (heavy wall-clipping `state_bound=1.05`, nonlinear `+0.12*s^2` misspecification). |
| **TOTAL** | **`10001–11350`** | **`880`** | **`0` internal overlaps; `0` historical collisions; `0` seeds consumed during Stage 4.1/4.2.** |

---

## 3. Firewall & Non-Consumption Guarantee

- **Zero Consumption in Stage 4.1/4.2:** None of the `880` seeds above have been instantiated, simulated, or inspected.
- **Zero Reuse Policy:** Once Stage 4 execution is authorized and run, all `880` seeds (`10001–11350`) are permanently retired from any future confirmatory or exploratory use.
