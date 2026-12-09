"""Unit & governance contract tests for Phase 19H Stage 4.4 optimized execution path
(tests/test_phase19h_stage4_4.py).

Verifies BLAS thread pinning inspection, strict refusal of Stage 4 confirmatory seeds,
seed disjointness, and scale-invariant batched covariance validation.
"""
import os
import subprocess
import sys
import numpy as np
import pytest

from experiments.phase19h_stage4_confirmatory import ALL_STAGE4_CONFIRMATORY_SEEDS
from experiments.phase19h_stage4_4_optimized import (
    ALLOWED_STAGE4_4_SEEDS,
    STAGE4_4_SPLITS,
    assert_stage4_4_seeds,
    verify_runtime_threads,
)
from models.probabilistic_diagnostics import validate_and_symmetrize_cov
from models.uncertainty_adequacy_fast import _batch_validate_sym_cov


def test_stage4_4_seed_isolation_and_confirmatory_guard():
    flat = [s for v in STAGE4_4_SPLITS.values() for s in v]
    assert len(flat) == len(set(flat))
    assert len(ALLOWED_STAGE4_4_SEEDS.intersection(ALL_STAGE4_CONFIRMATORY_SEEDS)) == 0
    with pytest.raises(PermissionError):
        assert_stage4_4_seeds([10001])
    with pytest.raises(PermissionError):
        assert_stage4_4_seeds([9901])
    assert_stage4_4_seeds([31001, 31060])


def test_stage4_4_blas_pinning_enforced_in_subprocess():
    env = dict(os.environ)
    env["CASPIAN_STAGE4_4_PIN_BLAS"] = "1"
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[k] = "1"
    code = (
        "import json; from experiments.phase19h_stage4_4_optimized import verify_runtime_threads; "
        "print(json.dumps(verify_runtime_threads()))"
    )
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    import json
    info = json.loads(out.stdout.strip().splitlines()[-1])
    assert info["os_proc_threads"] == 1
    for pool in info["openblas_runtime_pools"]:
        assert pool["threads"] == 1


def test_batch_validate_sym_cov_matches_scalar_reference():
    rng = np.random.default_rng(31001)
    mats = []
    for scale in (1e-6, 1.0, 1e4):
        A = rng.standard_normal((4, 4))
        S = scale * (A @ A.T + 0.05 * np.eye(4))
        mats.append(S)
    # Add borderline tiny negative roundoff and an ill-conditioned matrix
    mats.append(np.diag([1.0, 1.0, 1.0, -1e-12]))
    mats.append(np.diag([1e10, 1.0, 1.0, 1.0]))
    batch = np.stack(mats, axis=0)
    C_sym, valid_b, cond_b = _batch_validate_sym_cov(batch, max_cond=1e8)
    for i, S in enumerate(mats):
        vr = validate_and_symmetrize_cov(S, max_cond=1e8)
        assert bool(valid_b[i]) == bool(vr.valid)
        if vr.valid:
            assert np.max(np.abs(C_sym[i] - vr.matrix)) < 1e-12
