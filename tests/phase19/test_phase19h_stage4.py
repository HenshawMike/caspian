"""Unit & pre-execution contract tests for Phase 19H Stage 4 confirmatory runner.

Strictly uses synthetic smoke seeds (9901..9920) and NEVER touches any of the 880
reserved Stage 4 confirmatory seeds (10001..11350).
"""
import numpy as np
import pytest

from experiments.phase19h_stage4_confirmatory import (
    ALL_STAGE4_CONFIRMATORY_SEEDS,
    CLUSTER_C_ALT_MIGRATED,
    CLUSTER_C_ALT_SOURCE,
    CLUSTER_HEAVY_CLIP_105,
    CLUSTER_NONLINEAR_MISSPEC,
    SMOKE_ONLY_SEEDS,
    STAGE4_SPLITS,
    _assert_seed_mode,
    exact_mcnemar_one_sided,
    preflight_integrity_check,
    reml_cluster_permutation_test,
    run_stage4,
)


def test_stage4_seed_splits_disjoint_and_exact_count():
    flat = [s for v in STAGE4_SPLITS.values() for s in v]
    assert len(flat) == 880
    assert len(set(flat)) == 880
    assert min(flat) == 10001
    assert max(flat) == 11350
    assert len(ALL_STAGE4_CONFIRMATORY_SEEDS.intersection(SMOKE_ONLY_SEEDS)) == 0


def test_stage4_smoke_mode_blocks_confirmatory_seeds():
    with pytest.raises(PermissionError):
        _assert_seed_mode([10001], smoke=True)
    with pytest.raises(PermissionError):
        _assert_seed_mode([9901], smoke=False)


def test_stage4_generalization_and_stress_envs_semantic_purity():
    for env in (CLUSTER_C_ALT_SOURCE, CLUSTER_C_ALT_MIGRATED, CLUSTER_HEAVY_CLIP_105, CLUSTER_NONLINEAR_MISSPEC):
        rng = np.random.default_rng(9901)
        s0 = np.array([0.5, -0.4, 0.3, -0.2], dtype=float)
        sn, de, _ = env.step(s0, 1, rng=rng)
        assert sn.shape == (4,)
        assert np.all(np.isfinite(sn)) and np.isfinite(de)
        obs = env.make_neutral_observation(sn, de, 0, 1)
        obs.assert_semantic_purity()
    # Heavy-clipping env must actually clip frequently
    lt = CLUSTER_HEAVY_CLIP_105.collect_telemetry_log(200, 9902)
    clip_frac = float(np.mean(np.any(np.abs(lt["S_next"]) >= 1.049, axis=1)))
    assert clip_frac >= 0.30


def test_stage4_exact_mcnemar_and_reml_permutation():
    # 7 discordant pairs all favoring candidate => 2^-7 = 0.0078125 < 0.01
    assert abs(exact_mcnemar_one_sided(7, 0) - (1.0 / 128.0)) < 1e-12
    assert exact_mcnemar_one_sided(0, 0) == 1.0
    # REML permutation test detects strong between-cluster variance
    rng = np.random.default_rng(9903)
    clusters = [rng.normal(loc=float(i) * 2.0, scale=0.1, size=8) for i in range(6)]
    res = reml_cluster_permutation_test(clusters, n_perm=300, seed=9904)
    assert res["tau2_src"] > 1.0
    assert res["perm_p"] < 0.01


def test_stage4_preflight_and_smoke_end_to_end():
    pf = preflight_integrity_check()
    assert pf["ast_passed"] is True
    assert pf["n_confirmatory_seeds"] == 880

    out = run_stage4(smoke=True, max_workers=2)
    assert out["mode"] == "SMOKE_ONLY"
    assert out["confirmatory_seeds_consumed"] == 0
    assert out["arm1_cluster_a"]["summary_by_N"]["N_120"]["wls_sandwich"]["psd_all_valid"] is True
    assert out["arm1_cluster_c_alt"]["summary_by_N"]["N_120"]["wls_sandwich"]["psd_all_valid"] is True
    assert 0.0 <= out["arm3_calibration"]["mondrian_cov_95"] <= 1.0
    assert out["arm6_stress"]["heavy_clip_mean_frac"] >= 0.25
