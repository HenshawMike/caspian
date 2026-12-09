# Project Caspian — Phase 19H Stage 4.6H
## Performance & Reproducibility Report

**Raw Results:** [p19h_stage4_6h_falsification_results.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_6h_falsification_results.json) (`SHA-256: cd29d480428f434546dcf9944bebfc06f6a8eba80332e36f0689c78da30e5b37`)  
**Smoke Results:** [p19h_stage4_6h_smoke.json](file:///home/henshawmike/Projects/Project_Caspian/logs/phase19h/p19h_stage4_6h_smoke.json)

---

## 1. Execution & Computational Telemetry

| Metric | Value |
| :--- | :--- |
| **Start UTC / End UTC** | `2026-12-04T14:51:19Z` / `2026-12-04T14:54:55Z` |
| **Total Wall-Clock Runtime** | **`216.22 s`** (`3.60 min`) for all `150` fresh seeds (`41001–41150`) + repeatability check |
| **Section Timings** | `F56_pool`: `100.24s` \| `F1`: `45.37s` \| `F7/F8/F10`: `17.72s` \| `F2`: `15.86s` \| `F3`: `15.41s` \| `F4`: `12.79s` \| `F9`: `4.23s` |
| **Workers / Threading** | `ProcessPoolExecutor(max_workers=4)` + pre-NumPy BLAS 1-thread pinning (`OPENBLAS/OMP/MKL/BLIS/VECLIB/NUMEXPR = 1`) |
| **Peak Main-Process RSS** | `139.01 MB` |
| **Environment** | Python `3.14.7`, NumPy `2.5.2`, `Linux-6.12.108-1-MANJARO-x86_64` |
| **Frozen Model Hashes Verified** | `models/caspian_min_ucd_d.py`: `3a3f6264b7d1849bc40c2c8a6568a1f8b4e620327f9d92c35f77ed76b90639b1`<br>`models/caspian_min_ucd.py`: `3db764b842c23b3fb2104832fd0b10748a7ab28b94b5181fa7be7eb26f415686` |
| **Failed Runs / Crashes** | `0` (`100%` finite across all 150 seeds) |
| **Bit-for-Bit Repeatability** | **`repeatability_exact_match = true`** (seed `41021` + smoke seed `49001`) |

---

## 2. Exact Read-Only Reproduction Commands
```bash
.venv/bin/python -m experiments.phase19h_stage4_6h_falsification --dry-run-audit
.venv/bin/python -m experiments.phase19h_stage4_6h_falsification --smoke-test
```
*(Re-executing `--execute-stage4-6h` is intentionally blocked by overwrite protection on `logs/phase19h/p19h_stage4_6h_falsification_results.json`.)*
