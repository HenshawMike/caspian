"""Phase 19H Stage 4.6I — Isolated Opt-In Implementation of Caspian-MinUCD-E
(models/caspian_min_ucd_e.py).

Carries forward all Stage 4.6G.2 fail-closed repairs (F-01..F-04) and applies strictly
the two first-principles mathematical upgrades derived from Stage 4.6H:
  1. HurdleStratumPlattCalibrator: exact mixed discrete-continuous Radon-Nikodym
     decomposition for zero-inflated boundary scores (atom Z <= 1e-6 + continuous
     positive tail Z > 1e-6), preserving every non-overridable Stage 4.6G.2 gate.
  2. estimate_cross_fitted_target_interior_e: eliminates 4D double-shrinking at small
     N <= 60 (out-of-fold empirical extrema for N <= 60, tau=0.025 for N > 60,
     budget-scaled min_interior_n = max(12, min(20, N // 3))), preserving 100% of
     apply_non_silent_escalation_guard fail-closed safety invariants.

STRICT ISOLATION: ZERO edits to frozen Phase 19G (dcc4d68), immutable MinUCD-C
(models/caspian_min_ucd.py), or frozen Stage 4.6H MinUCD-D (models/caspian_min_ucd_d.py).
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, Final, List, Optional, Tuple
import numpy as np

from scipy.optimize import minimize

from models.caspian_min_ucd_d import (
    CalibrationResult,
    CalibrationStatus,
    MinUCDDDecisionReport,
    NonNumericSentinel,
    StratumPlattConformalCalibrator,
    TargetInteriorReport,
    _logit,
    _sigmoid,
    _use_stage4_4_fast_estep,
    apply_non_silent_escalation_guard,
    compute_dwb_geo_interior_icm,
    evaluate_paired_action_mask_d,
    fit_pooled_target_sufficient_stats_d,
    screen_stage0_gauge_invariants_d,
)
from models.probabilistic_diagnostics import (
    engram_to_dyn_dict,
    run_iterative_probabilistic_inference,
)
from models.uncertainty_adequacy import (
    compare_constraints_adequacy,
    evaluate_clip_aware_compatibility,
)
from models.uncertainty_adequacy_fast import estimate_shared_source_alignment_uncertainty_fast
from models.world_model import BayesianDynamicsEngram, CaspianWorldModel


# ---------------------------------------------------------------------------
# 1. Exact Mixed Discrete-Continuous Hurdle Bayes Calibrator (F5 & F6 Fix)
# ---------------------------------------------------------------------------

@dataclass
class HurdleStratumState:
    repr_shift: bool
    n0_total: int
    n1_total: int
    n0_cov: int
    n1_cov: int
    n0_pos: int
    n1_pos: int
    q0_hat: float
    q1_hat: float
    r0_zero: float          # P(Z <= eps0 | Y=0, C=1, S=s)
    r1_zero: float          # P(Z <= eps0 | Y=1, C=1, S=s)
    r0_pos: float           # P(Z >  eps0 | Y=0, C=1, S=s)
    r1_pos: float           # P(Z >  eps0 | Y=1, C=1, S=s)
    delta_q_se: float
    pi_cal_pos: float       # P_cal(Y=1 | Z > eps0, C=1, S=s)
    platt_fitted: bool
    platt_reason: str
    alpha_hat: float
    beta_hat: float
    gamma_hat: float
    beta_wald_z: float
    hessian_cond: float
    z_max_cal: float
    null_cov_scores: np.ndarray


class HurdleStratumPlattCalibrator:
    """Per-stratum exact Radon-Nikodym Hurdle Bayes calibrator + Mondrian conformal fallback.

    Decomposes covered scores Z >= 0 into:
      - Discrete atom E_0 = {Z <= ZERO_ATOM_EPS} with exact prior-odds Bayes posterior
        using Laplace-smoothed r_{y,0}(s) = P(Z <= eps | Y=y, C=1, S=s).
      - Strictly continuous positive tail E_+ = {Z > ZERO_ATOM_EPS} with per-stratum
        Platt MLE fitted exclusively on E_+ and exact Bayes positive-tail prevalence
        pi_{cov,+,tgt}(s).

    Preserves all non-overridable Stage 4.6G.2 gates & typed NonNumericSentinel.
    """

    ZERO_ATOM_EPS: Final[float] = 1e-6
    MIN_COVERED_CLASS_N: Final[int] = 25
    MAX_DELTA_Q_SE: Final[float] = 0.20
    MIN_PLATT_WALD_Z: Final[float] = 2.0
    MAX_HESSIAN_COND: Final[float] = 1e8
    MIN_CONFORMAL_NULL_N: Final[int] = 19
    VALID_PRIOR_TYPES: Final[Tuple[str, ...]] = ("unconditional", "covered")

    def __init__(self, l2_reg: float = 1e-2):
        self.l2_reg = float(l2_reg)
        self.strata: Dict[bool, HurdleStratumState] = {}
        self._is_fitted: bool = False

    @classmethod
    def _fit_positive_platt(
        cls, z: np.ndarray, log_n: np.ndarray, y: np.ndarray, l2_reg: float
    ) -> Tuple[bool, str, float, float, float, float, float]:
        """L2-regularized logistic MLE on the continuous positive tail Z > 0.
        Handles clean high-SNR separation cleanly via convex L2 regularization while
        enforcing beta > 0, Hessian conditioning <= 1e8, and Wald z(beta) > 2.0.
        """
        if len(y) < 4 or not (np.all(np.isfinite(z)) and np.all(np.isfinite(log_n)) and np.all(np.isfinite(y))):
            return False, "non_finite_or_too_few", 0.0, 0.0, 0.0, 0.0, float("inf")
        if np.std(z) < 1e-10 or len(np.unique(y)) < 2:
            return False, "degenerate_or_single_class", 0.0, 0.0, 0.0, 0.0, float("inf")

        use_log_n = bool(np.std(log_n) > 1e-10)
        X = np.column_stack([np.ones_like(z), z, log_n]) if use_log_n else np.column_stack([np.ones_like(z), z])
        y_f = y.astype(float)
        n = float(len(y_f))
        p_dim = X.shape[1]

        def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
            eta = np.clip(X @ w, -40.0, 40.0)
            loss = float(np.mean(np.logaddexp(0.0, eta) - y_f * eta)) + 0.5 * l2_reg * float(np.sum(w[1:] ** 2))
            p = _sigmoid(eta)
            grad = (X.T @ (p - y_f)) / n
            grad[1:] += l2_reg * w[1:]
            return loss, grad

        res = minimize(loss_and_grad, np.zeros(p_dim, dtype=float), jac=True, method="L-BFGS-B")
        w = res.x
        a_h, b_h, g_h = float(w[0]), float(w[1]), (float(w[2]) if use_log_n else 0.0)
        if (not res.success) or (not np.all(np.isfinite(w))):
            return False, f"optimizer_failed_{res.message}", 0.0, 0.0, 0.0, 0.0, float("inf")
        if b_h <= 0.0:
            return False, f"non_positive_platt_slope_{b_h:.6f}", a_h, b_h, g_h, 0.0, float("inf")

        eta = np.clip(X @ w, -40.0, 40.0)
        p = _sigmoid(eta)
        v = p * (1.0 - p)
        reg_diag = np.zeros(p_dim, dtype=float)
        reg_diag[1:] = n * l2_reg
        H = 0.5 * (((X.T * v) @ X + np.diag(reg_diag)) + ((X.T * v) @ X + np.diag(reg_diag)).T)
        eigs = np.linalg.eigvalsh(H)
        min_eig, max_eig = float(np.min(eigs)), float(np.max(eigs))
        cond_h = (max_eig / min_eig) if min_eig > 1e-12 else float("inf")
        if min_eig <= 1e-10 or not math.isfinite(cond_h) or cond_h > cls.MAX_HESSIAN_COND:
            return False, f"ill_conditioned_hessian_cond={cond_h:.2e}", a_h, b_h, g_h, 0.0, cond_h

        se_beta = math.sqrt(max(float(np.linalg.inv(H)[1, 1]), 1e-16))
        wald_z = b_h / se_beta
        if not math.isfinite(wald_z) or wald_z <= cls.MIN_PLATT_WALD_Z:
            return False, f"insignificant_platt_slope_wald_z={wald_z:.4f}_le_{cls.MIN_PLATT_WALD_Z}", a_h, b_h, g_h, wald_z, cond_h
        return True, "ok", a_h, b_h, g_h, wald_z, cond_h

    def fit(
        self,
        z_all: np.ndarray,
        N_all: np.ndarray,
        y_all: np.ndarray,
        covered_all: np.ndarray,
        repr_shift_all: np.ndarray,
    ) -> "HurdleStratumPlattCalibrator":
        z = np.asarray(z_all, dtype=float).reshape(-1)
        N_arr = np.asarray(N_all, dtype=float).reshape(-1)
        y = np.asarray(y_all, dtype=int).reshape(-1)
        cov = np.asarray(covered_all, dtype=bool).reshape(-1)
        rs = np.asarray(repr_shift_all, dtype=bool).reshape(-1)
        if not (len(z) == len(N_arr) == len(y) == len(cov) == len(rs)):
            raise ValueError("All calibration input arrays must have identical length.")

        self.strata = {}
        for flag in (False, True):
            m0 = (rs == flag) & (y == 0)
            m1 = (rs == flag) & (y == 1)
            n0_tot, n1_tot = int(np.sum(m0)), int(np.sum(m1))
            k0_cov = int(np.sum(cov[m0]))
            k1_cov = int(np.sum(cov[m1]))

            q0 = float((k0_cov + 1.0) / (n0_tot + 2.0))
            q1 = float((k1_cov + 1.0) / (n1_tot + 2.0))
            if n0_tot > 0 and n1_tot > 0:
                var_dq = (1.0 - q1) / max(n1_tot * q1, 1e-12) + (1.0 - q0) / max(n0_tot * q0, 1e-12)
                dq_se = math.sqrt(max(var_dq, 0.0))
            else:
                dq_se = float("inf")

            m0_cov = m0 & cov
            m1_cov = m1 & cov
            k0_zero = int(np.sum(z[m0_cov] <= self.ZERO_ATOM_EPS))
            k1_zero = int(np.sum(z[m1_cov] <= self.ZERO_ATOM_EPS))
            # Laplace-smoothed atom & positive-tail probabilities within (C=1, S=s)
            r0_zero = float((k0_zero + 0.5) / (k0_cov + 1.0)) if k0_cov > 0 else 0.5
            r1_zero = float((k1_zero + 0.5) / (k1_cov + 1.0)) if k1_cov > 0 else 0.5
            r0_pos = max(1.0 - r0_zero, 1e-6)
            r1_pos = max(1.0 - r1_zero, 1e-6)

            m_pos = (rs == flag) & cov & (z > self.ZERO_ATOM_EPS) & np.isfinite(z)
            k0_pos = int(np.sum(m_pos & (y == 0)))
            k1_pos = int(np.sum(m_pos & (y == 1)))
            pi_cal_pos = float(np.clip(np.mean(y[m_pos]), 1e-4, 1.0 - 1e-4)) if int(np.sum(m_pos)) > 0 else 0.5

            null_scores = z[m0_cov]
            null_scores = null_scores[np.isfinite(null_scores)]
            z_cov_fin = z[(rs == flag) & cov]
            z_cov_fin = z_cov_fin[np.isfinite(z_cov_fin)]
            z_max_c = float(np.max(z_cov_fin)) if len(z_cov_fin) > 0 else float("-inf")

            if k0_cov < self.MIN_COVERED_CLASS_N or k1_cov < self.MIN_COVERED_CLASS_N:
                platt_ok, platt_reason, a_h, b_h, g_h, wz, ch = (
                    False, f"insufficient_covered_counts_n0={k0_cov}_n1={k1_cov}_min={self.MIN_COVERED_CLASS_N}",
                    0.0, 0.0, 0.0, 0.0, float("inf"),
                )
            elif k0_pos < self.MIN_COVERED_CLASS_N or k1_pos < self.MIN_COVERED_CLASS_N:
                platt_ok, platt_reason, a_h, b_h, g_h, wz, ch = (
                    False, f"insufficient_positive_tail_counts_n0p={k0_pos}_n1p={k1_pos}_min={self.MIN_COVERED_CLASS_N}",
                    0.0, 0.0, 0.0, 0.0, float("inf"),
                )
            else:
                log_n = np.log(np.maximum(N_arr[m_pos], 1.0))
                platt_ok, platt_reason, a_h, b_h, g_h, wz, ch = self._fit_positive_platt(
                    z[m_pos], log_n, y[m_pos], self.l2_reg
                )

            self.strata[flag] = HurdleStratumState(
                repr_shift=flag, n0_total=n0_tot, n1_total=n1_tot,
                n0_cov=k0_cov, n1_cov=k1_cov, n0_pos=k0_pos, n1_pos=k1_pos,
                q0_hat=q0, q1_hat=q1, r0_zero=r0_zero, r1_zero=r1_zero,
                r0_pos=r0_pos, r1_pos=r1_pos, delta_q_se=dq_se,
                pi_cal_pos=pi_cal_pos, platt_fitted=platt_ok, platt_reason=platt_reason,
                alpha_hat=a_h, beta_hat=b_h, gamma_hat=g_h,
                beta_wald_z=wz, hessian_cond=ch, z_max_cal=z_max_c,
                null_cov_scores=np.sort(null_scores),
            )
        self._is_fitted = True
        return self

    def _conformal_fallback(
        self, st: HurdleStratumState, z_val: float, alpha_conf: float, fail_reason: str, prior_type: Optional[str], out_of_support: bool = False
    ) -> CalibrationResult:
        counts = {"n0_total": st.n0_total, "n1_total": st.n1_total, "n0_cov": st.n0_cov, "n1_cov": st.n1_cov, "n0_pos": st.n0_pos, "n1_pos": st.n1_pos}
        if (not math.isfinite(z_val)) or len(st.null_cov_scores) < self.MIN_CONFORMAL_NULL_N:
            inv_reason = f"{fail_reason};conformal_n0_cov={len(st.null_cov_scores)}_lt_{self.MIN_CONFORMAL_NULL_N}"
            return CalibrationResult(
                status=CalibrationStatus.CALIBRATION_INVALID, reason=inv_reason, repr_shift=st.repr_shift,
                prior_type=prior_type, prob_covered=NonNumericSentinel(CalibrationStatus.CALIBRATION_INVALID.value, inv_reason),
                pi_covered_target=None, conformal_p_value=None, conformal_prediction_set=None,
                stratum_counts=counts, delta_q_se=st.delta_q_se, confidence_certified=False, out_of_support=out_of_support,
            )
        n0 = len(st.null_cov_scores)
        p_conf = float((1 + int(np.sum(st.null_cov_scores >= z_val))) / (1 + n0))
        pred_set: Tuple[int, ...] = (0, 1) if p_conf > float(alpha_conf) else (1,)
        return CalibrationResult(
            status=CalibrationStatus.MONDRIAN_CONFORMAL_ONLY, reason=fail_reason, repr_shift=st.repr_shift,
            prior_type=prior_type, prob_covered=NonNumericSentinel(CalibrationStatus.MONDRIAN_CONFORMAL_ONLY.value, fail_reason),
            pi_covered_target=None, conformal_p_value=round(p_conf, 6), conformal_prediction_set=pred_set,
            stratum_counts=counts, delta_q_se=st.delta_q_se, confidence_certified=False, out_of_support=out_of_support,
        )

    def predict(
        self,
        z_val: float,
        N_val: float,
        repr_shift: bool,
        deploy_prior: Optional[float] = None,
        prior_type: Optional[str] = None,
        alpha_conf: float = 0.05,
    ) -> CalibrationResult:
        if not self._is_fitted:
            raise RuntimeError("HurdleStratumPlattCalibrator must be fitted before predict().")
        if prior_type is not None and prior_type not in self.VALID_PRIOR_TYPES:
            raise ValueError(f"Invalid prior_type={prior_type!r}; must be one of {self.VALID_PRIOR_TYPES}.")
        if deploy_prior is not None and prior_type is None:
            raise ValueError("Explicit prior_type ('unconditional' or 'covered') is mandatory whenever deploy_prior is supplied.")

        st = self.strata[bool(repr_shift)]
        zf = float(z_val)
        Nf = float(N_val)
        if not (math.isfinite(zf) and math.isfinite(Nf) and Nf > 0.0):
            return self._conformal_fallback(st, float("nan"), alpha_conf, "non_finite_query_inputs", prior_type)
        if deploy_prior is None:
            return self._conformal_fallback(st, zf, alpha_conf, "deploy_prior_unspecified", prior_type)

        pi_in = float(deploy_prior)
        if not (math.isfinite(pi_in) and 0.0 < pi_in < 1.0):
            return self._conformal_fallback(st, zf, alpha_conf, f"invalid_deploy_prior_{pi_in}", prior_type)
        if not st.platt_fitted:
            return self._conformal_fallback(st, zf, alpha_conf, st.platt_reason, prior_type)
        if zf < -1e-9 or zf > st.z_max_cal:
            return self._conformal_fallback(
                st, zf, alpha_conf, f"out_of_calibration_support_z={zf:.4f}_outside_[0.0,{st.z_max_cal:.4f}]",
                prior_type, out_of_support=True,
            )

        if prior_type == "unconditional":
            if not math.isfinite(st.delta_q_se) or st.delta_q_se > self.MAX_DELTA_Q_SE:
                return self._conformal_fallback(st, zf, alpha_conf, f"delta_q_se_{st.delta_q_se:.4f}_gt_{self.MAX_DELTA_Q_SE}", prior_type)
            pi_cov_t = (pi_in * st.q1_hat) / max(pi_in * st.q1_hat + (1.0 - pi_in) * st.q0_hat, 1e-12)
        else:
            pi_cov_t = pi_in

        # Exact Radon-Nikodym Hurdle Bayes posterior
        if zf <= self.ZERO_ATOM_EPS:
            num = pi_cov_t * st.r1_zero
            den = max(num + (1.0 - pi_cov_t) * st.r0_zero, 1e-12)
            prob = float(np.clip(num / den, 1e-6, 1.0 - 1e-6))
        else:
            pi_pos_t = (pi_cov_t * st.r1_pos) / max(pi_cov_t * st.r1_pos + (1.0 - pi_cov_t) * st.r0_pos, 1e-12)
            g_s = st.alpha_hat + st.beta_hat * zf + st.gamma_hat * math.log(Nf)
            llr_s = g_s - _logit(st.pi_cal_pos)
            prob = float(_sigmoid(np.array([llr_s + _logit(pi_pos_t)]))[0])

        if not math.isfinite(prob):
            return self._conformal_fallback(st, zf, alpha_conf, "non_finite_predicted_probability", prior_type)

        p_conf: Optional[float] = None
        pred_set: Optional[Tuple[int, ...]] = None
        if len(st.null_cov_scores) >= self.MIN_CONFORMAL_NULL_N:
            p_conf = round(float((1 + int(np.sum(st.null_cov_scores >= zf))) / (1 + len(st.null_cov_scores))), 6)
            pred_set = (0, 1) if p_conf > float(alpha_conf) else (1,)

        return CalibrationResult(
            status=CalibrationStatus.VALID_STRATUM_PLATT, reason="ok", repr_shift=st.repr_shift,
            prior_type=prior_type, prob_covered=round(prob, 6), pi_covered_target=round(float(pi_cov_t), 6),
            conformal_p_value=p_conf, conformal_prediction_set=pred_set,
            stratum_counts={"n0_total": st.n0_total, "n1_total": st.n1_total, "n0_cov": st.n0_cov, "n1_cov": st.n1_cov, "n0_pos": st.n0_pos, "n1_pos": st.n1_pos},
            delta_q_se=round(st.delta_q_se, 6) if math.isfinite(st.delta_q_se) else float("inf"),
            confidence_certified=True, out_of_support=False,
        )


# ---------------------------------------------------------------------------
# 2. Non-Double-Trimmed 5-Fold Cross-Fitted Target Interior (F3 & F1 N=40 Fix)
# ---------------------------------------------------------------------------

def estimate_cross_fitted_target_interior_e(
    Z_t: np.ndarray,
    A_t: np.ndarray,
    dyn_f: Dict[str, Any],
    sigma_align_box_diag: np.ndarray,
    sigma_eps_hat: np.ndarray,
    box_margin_sigma: float = 2.5,
    n_folds: int = 5,
    min_interior_ratio: float = 0.25,
    max_align_to_halfwidth: float = 0.25,
) -> TargetInteriorReport:
    """Strictly (Z_t, A_t)-measurable 5-fold cross-fitted target interior without 4D double-shrinking.

    - For N <= 60: uses out-of-fold empirical extrema (tau = 0.0) intersected with source box
      and budget-scaled floor min_interior_n = max(12, min(20, N // 3)) (= 13 at N=40), avoiding
      41% 4D quantile double-trimming while still excluding tighter target walls.
    - For N > 60: preserves tau = 0.025 trimmed quantiles and min_interior_n = 20 (unchanged on F9).
    - Alignment-dominance check compares sigma_align against the source box half-width.
    """
    Z = np.asarray(Z_t, dtype=float)
    act = np.asarray(A_t, dtype=int).reshape(-1)
    N, K = Z.shape
    min_interior_n = max(12, min(20, N // 3))

    theta_t = np.asarray(dyn_f["theta_trans"], dtype=float)
    U_box = np.asarray(dyn_f["U_box"], dtype=float)
    z_min_src = np.asarray(dyn_f["z_min"], dtype=float).reshape(1, K)
    z_max_src = np.asarray(dyn_f["z_max"], dtype=float).reshape(1, K)
    sig_cov = np.asarray(dyn_f["sigma_cov_trans"], dtype=float)
    sig_align = np.asarray(sigma_align_box_diag, dtype=float).reshape(1, K)
    S_eps = 0.5 * (np.asarray(sigma_eps_hat, dtype=float) + np.asarray(sigma_eps_hat, dtype=float).T)
    sig_eps_box_sq = np.maximum(np.diag(U_box.T @ S_eps @ U_box), 1e-8).reshape(1, K)
    sig_meas = np.sqrt(sig_eps_box_sq)

    if N < min_interior_n or not (np.all(np.isfinite(Z)) and np.all(np.isfinite(sig_align)) and np.all(np.isfinite(sig_meas))):
        empty = np.array([], dtype=int)
        zeros_nk = np.zeros((N, K), dtype=float)
        return TargetInteriorReport(
            valid=False, status="ICM_INSUFFICIENT_INTERIOR", reason="non_finite_or_n_below_min",
            n_total=N, n_int=0, idx_int=empty, fold_ids=np.arange(N, dtype=int) % n_folds,
            L_bounds=zeros_nk, U_bounds=zeros_nk, sigma_tot=zeros_nk,
            sigma_meas_box=sig_meas.reshape(-1), min_margin_sig=np.full(N, -np.inf), interior_ratio=0.0,
        )

    U_obs = Z @ U_box
    Psi = np.hstack([np.ones((N, 1), dtype=float), Z])
    Z_unc = np.zeros((N, K), dtype=float)
    sig_trans = np.zeros((N, K), dtype=float)
    for a in np.unique(act):
        ia = np.where(act == a)[0]
        Z_unc[ia] = Z[ia] + Psi[ia] @ theta_t[a]
        S_a = 0.5 * (sig_cov[a] + sig_cov[a].T) + 1e-8 * np.eye(K)
        sig_trans[ia] = np.sqrt(np.maximum(np.diag(U_box.T @ S_a @ U_box), 1e-8))
    U_unc = Z_unc @ U_box

    sigma_tot = np.sqrt(np.maximum(sig_trans ** 2, sig_eps_box_sq) + sig_align ** 2)

    # 5-fold cross-fitted target support (no double-trimming at N <= 60)
    fold_ids = np.arange(N, dtype=int) % int(n_folds)
    L_bounds = np.zeros((N, K), dtype=float)
    U_bounds = np.zeros((N, K), dtype=float)
    tau = 0.0 if N <= 60 else 0.025
    for f in range(int(n_folds)):
        in_f = (fold_ids == f)
        out_f = ~in_f
        q_lo = np.min(U_obs[out_f], axis=0) if tau == 0.0 else np.quantile(U_obs[out_f], tau, axis=0)
        q_hi = np.max(U_obs[out_f], axis=0) if tau == 0.0 else np.quantile(U_obs[out_f], 1.0 - tau, axis=0)
        L_bounds[in_f] = np.maximum(z_min_src, q_lo.reshape(1, K))
        U_bounds[in_f] = np.minimum(z_max_src, q_hi.reshape(1, K))

    margin_lo = U_unc - L_bounds
    margin_hi = U_bounds - U_unc
    min_margin_sig = np.min(np.minimum(margin_lo, margin_hi) / np.maximum(sigma_tot, 1e-8), axis=1)
    idx_int = np.where(min_margin_sig > float(box_margin_sigma))[0]
    n_int = int(len(idx_int))
    interior_ratio = float(n_int) / float(max(N, 1))

    src_halfwidth = 0.5 * (z_max_src - z_min_src).reshape(-1)
    if bool(np.any(sig_align.reshape(-1) > float(max_align_to_halfwidth) * np.maximum(src_halfwidth, 1e-8))):
        return TargetInteriorReport(
            valid=False, status="ICM_INSUFFICIENT_INTERIOR", reason="alignment_noise_dominates_box_halfwidth",
            n_total=N, n_int=n_int, idx_int=idx_int, fold_ids=fold_ids,
            L_bounds=L_bounds, U_bounds=U_bounds, sigma_tot=sigma_tot,
            sigma_meas_box=sig_meas.reshape(-1), min_margin_sig=min_margin_sig, interior_ratio=interior_ratio,
        )
    if n_int < min_interior_n:
        return TargetInteriorReport(
            valid=False, status="ICM_INSUFFICIENT_INTERIOR", reason=f"n_int_{n_int}_lt_{min_interior_n}",
            n_total=N, n_int=n_int, idx_int=idx_int, fold_ids=fold_ids,
            L_bounds=L_bounds, U_bounds=U_bounds, sigma_tot=sigma_tot,
            sigma_meas_box=sig_meas.reshape(-1), min_margin_sig=min_margin_sig, interior_ratio=interior_ratio,
        )
    if interior_ratio < float(min_interior_ratio):
        return TargetInteriorReport(
            valid=False, status="ICM_INSUFFICIENT_INTERIOR", reason=f"boundary_dominated_ratio_{interior_ratio:.3f}",
            n_total=N, n_int=n_int, idx_int=idx_int, fold_ids=fold_ids,
            L_bounds=L_bounds, U_bounds=U_bounds, sigma_tot=sigma_tot,
            sigma_meas_box=sig_meas.reshape(-1), min_margin_sig=min_margin_sig, interior_ratio=interior_ratio,
        )

    int_span = np.max(U_obs[idx_int], axis=0) - np.min(U_obs[idx_int], axis=0)
    mean_sig = np.mean(sigma_tot[idx_int], axis=0)
    if bool(np.any(int_span < 3.0 * mean_sig)):
        return TargetInteriorReport(
            valid=False, status="ICM_INSUFFICIENT_INTERIOR", reason="collapsed_interior_span",
            n_total=N, n_int=n_int, idx_int=idx_int, fold_ids=fold_ids,
            L_bounds=L_bounds, U_bounds=U_bounds, sigma_tot=sigma_tot,
            sigma_meas_box=sig_meas.reshape(-1), min_margin_sig=min_margin_sig, interior_ratio=interior_ratio,
        )

    return TargetInteriorReport(
        valid=True, status="ok", reason="ok",
        n_total=N, n_int=n_int, idx_int=idx_int, fold_ids=fold_ids,
        L_bounds=L_bounds, U_bounds=U_bounds, sigma_tot=sigma_tot,
        sigma_meas_box=sig_meas.reshape(-1), min_margin_sig=min_margin_sig, interior_ratio=interior_ratio,
    )


# ---------------------------------------------------------------------------
# 3. Unified Four-Action Engine Caspian-MinUCD-E (All Safety Invariants Intact)
# ---------------------------------------------------------------------------

class CaspianMinUCDE:
    """Isolated opt-in Stage 4.6I Caspian-MinUCD-E decision engine."""

    def __init__(self, alpha_fwer: float = 0.05, use_fast_kernels: bool = True, icm_n_boot: int = 500, tau_nuis: float = 0.25):
        self.alpha_fwer = float(alpha_fwer)
        self.alpha_icm = float(alpha_fwer) / 3.0
        self.use_fast_kernels = bool(use_fast_kernels)
        self.icm_n_boot = int(icm_n_boot)
        self.tau_nuis = float(tau_nuis)

    def diagnose(
        self,
        src_dyn: BayesianDynamicsEngram,
        Z_t: np.ndarray,
        A_t: np.ndarray,
        Z_next: np.ndarray,
        Q0: np.ndarray,
        c0: np.ndarray,
        repr_shift: bool,
        box_unc: Any,
        X_obs: Optional[np.ndarray] = None,
        seed: int = 0,
        calibrator: Optional[HurdleStratumPlattCalibrator] = None,
        deploy_prior: Optional[float] = None,
        prior_type: Optional[str] = None,
    ) -> MinUCDDDecisionReport:
        n_actions = src_dyn.theta_trans.shape[0]
        Z_arr_in = np.asarray(Z_t, dtype=float)
        Zn_arr_in = np.asarray(Z_next, dtype=float)
        A_arr_in = np.asarray(A_t)
        Q0_arr = np.asarray(Q0, dtype=float)
        c0_arr = np.asarray(c0, dtype=float)
        trace: List[Dict[str, Any]] = []

        x_bad = (X_obs is not None) and (not np.all(np.isfinite(np.asarray(X_obs, dtype=float))))
        if (
            Z_arr_in.ndim != 2
            or Zn_arr_in.shape != Z_arr_in.shape
            or A_arr_in.reshape(-1).shape[0] != Z_arr_in.shape[0]
            or Z_arr_in.shape[0] == 0
            or not (np.all(np.isfinite(Z_arr_in)) and np.all(np.isfinite(Zn_arr_in)) and np.all(np.isfinite(Q0_arr)) and np.all(np.isfinite(c0_arr)))
            or x_bad
        ):
            trace.append({"stage": "input_validation", "valid": False, "reason": "non_finite_or_malformed_input_telemetry"})
            return MinUCDDDecisionReport(
                action="ABSTAIN", safe_set=("RECONSTRUCT", "ABSTAIN"),
                action_mask=[False] * n_actions, boundary_decision="INSUFFICIENT_EVIDENCE",
                confidence_certified=False, stage0_report={"passed": False, "reason": "skipped_invalid_input"},
                interior_report={"valid": False, "status": "skipped_invalid_input"},
                icm_report={"valid": False, "status": "skipped_invalid_input"},
                paired_mask_report={}, calibration_result=None,
                pooled_stats_valid=False, psd_valid=False,
                reason="non_finite_or_malformed_input_telemetry", decision_trace=trace,
            )

        N, K = Z_arr_in.shape
        d = K * (K - 1) // 2

        pooled = fit_pooled_target_sufficient_stats_d(Z_t, A_t, Z_next, n_actions=n_actions)
        s0 = screen_stage0_gauge_invariants_d(src_dyn, pooled)
        trace.append({"stage": "stage0", "valid_pooled": pooled.valid_pooled, "screened_out": s0["screened_out"], "reason": s0["reason"]})
        if s0["screened_out"]:
            return MinUCDDDecisionReport(
                action="RECONSTRUCT", safe_set=("RECONSTRUCT", "ABSTAIN"),
                action_mask=[False] * n_actions, boundary_decision="INSUFFICIENT_EVIDENCE",
                confidence_certified=False, stage0_report=s0,
                interior_report={"valid": False, "status": "skipped_stage0"},
                icm_report={"valid": False, "status": "skipped_stage0"},
                paired_mask_report={}, calibration_result=None,
                pooled_stats_valid=pooled.valid_pooled, psd_valid=False,
                reason="stage0_gauge_pre_screen_reject", decision_trace=trace,
            )

        with _use_stage4_4_fast_estep(self.use_fast_kernels):
            em = run_iterative_probabilistic_inference(
                src_dyn, Z_t, A_t, Z_next, Q0, c0, repr_shift=repr_shift, max_iters=2,
                convergence_stopping=True, propagate_uncertainty=True, X_obs=X_obs,
                constraint_mode="combined", fix_inner_align_cov=True, dirichlet_alpha=1.02,
            )
        dyn_f = CaspianWorldModel._transform_dynamics_candidate(src_dyn, em.Q_final, em.c_final) if repr_shift else engram_to_dyn_dict(src_dyn)
        w = em.responsibilities[:, 0]
        sh = estimate_shared_source_alignment_uncertainty_fast(
            dyn_f, Z_t, A_t, em.Q_final, em.c_final, repr_shift, weights=w, method="wls_sandwich", X_obs=X_obs,
        )
        rep = sh.alignment_report
        ident_fail = (not sh.psd_valid) or (repr_shift and (rep.rank_info_c < K or rep.rank_info_omega < d)) or (float(np.sum(w)) < float(K + d))
        trace.append({"stage": "stage1_ident", "psd_valid": bool(sh.psd_valid), "n_eff": round(float(np.sum(w)), 3), "ident_fail": ident_fail})
        if ident_fail:
            return MinUCDDDecisionReport(
                action="ABSTAIN", safe_set=("RECONSTRUCT", "ABSTAIN"),
                action_mask=[False] * n_actions, boundary_decision="INSUFFICIENT_EVIDENCE",
                confidence_certified=False, stage0_report=s0,
                interior_report={"valid": False, "status": "skipped_unidentifiable"},
                icm_report={"valid": False, "status": "skipped_unidentifiable"},
                paired_mask_report={}, calibration_result=None,
                pooled_stats_valid=pooled.valid_pooled, psd_valid=bool(sh.psd_valid),
                reason="unidentifiable_alignment_or_low_evidence", decision_trace=trace,
            )

        c_compat, _, _ = evaluate_clip_aware_compatibility(
            src_dyn, Z_t, A_t, Z_next, em.Q_final, em.c_final, repr_shift, w, sh,
            enable_support_guard=True, adaptive_misspec_guard=True,
        )
        int_rep = estimate_cross_fitted_target_interior_e(Z_t, A_t, dyn_f, rep.sigma_pos_box_diag, pooled.sigma_eps_hat)
        icm = compute_dwb_geo_interior_icm(
            Z_t, A_t, Z_next, dyn_f, int_rep, pooled.sigma_eps_hat,
            cov_omega=rep.sigma_omega, c_hat=em.c_final, repr_shift=repr_shift,
            tau_nuis=self.tau_nuis, n_boot=self.icm_n_boot, seed=seed,
        )
        icm_reject = bool(icm["valid"] and icm["p_value"] < self.alpha_icm)
        int_summary = {"valid": int_rep.valid, "status": int_rep.status, "reason": int_rep.reason, "n_int": int_rep.n_int, "interior_ratio": round(int_rep.interior_ratio, 4)}
        trace.append({"stage": "stage2_tier1", "compat": bool(c_compat.compatible), "icm_status": icm["status"], "icm_p": icm["p_value"], "icm_reject": icm_reject})

        if (not c_compat.compatible) or icm_reject:
            return MinUCDDDecisionReport(
                action="RECONSTRUCT", safe_set=("RECONSTRUCT", "ABSTAIN"),
                action_mask=[False] * n_actions, boundary_decision="INSUFFICIENT_EVIDENCE",
                confidence_certified=False, stage0_report=s0,
                interior_report=int_summary, icm_report=icm, paired_mask_report={},
                calibration_result=None, pooled_stats_valid=pooled.valid_pooled, psd_valid=bool(sh.psd_valid),
                reason="tier1_icm_nonlinear_reject" if icm_reject else "tier1_compat_safety_reject",
                decision_trace=trace,
            )

        act_arr = np.asarray(A_t, dtype=int).reshape(-1)
        Psi = np.hstack([np.ones((N, 1), dtype=float), Z_arr_in])
        th_f = np.asarray(dyn_f["theta_trans"], dtype=float)
        src_errs_sq = np.zeros(N, dtype=float)
        for a in np.unique(act_arr):
            ia = np.where(act_arr == a)[0]
            diff_a = Zn_arr_in[ia] - (Z_arr_in[ia] + Psi[ia] @ th_f[a])
            src_errs_sq[ia] = np.sum(diff_a * diff_a, axis=1)

        pmask = evaluate_paired_action_mask_d(src_errs_sq, pooled.press_errs_sq, act_arr, n_actions=n_actions, valid_pooled=pooled.valid_pooled, alpha=self.alpha_fwer)
        bnd_rep = compare_constraints_adequacy(src_dyn, Z_t, A_t, Z_next, em.Q_final, em.c_final, c_compat, box_unc, expansion_mode="geo_hessian")

        cal_res: Optional[CalibrationResult] = None
        if calibrator is not None:
            cal_res = calibrator.predict(float(bnd_rep.max_z_stat), float(N), bool(repr_shift), deploy_prior=deploy_prior, prior_type=prior_type, alpha_conf=self.alpha_fwer)
            trace.append({"stage": "layer2_calibration", "status": cal_res.status.value, "reason": cal_res.reason})

        n_ok = pmask["n_transfer_actions"]
        if not pooled.valid_pooled:
            prop_action, prop_reason = "ABSTAIN", f"pooled_stats_invalid_{pooled.reason}"
        elif n_ok == n_actions:
            prop_action, prop_reason = "TRANSFER", "all_actions_certified"
        elif n_ok >= (n_actions + 1) // 2:
            prop_action, prop_reason = "PARTIAL_TRANSFER", f"partial_{n_ok}_of_{n_actions}_actions"
        else:
            prop_action, prop_reason = "RECONSTRUCT", f"too_few_invariant_actions_{n_ok}"

        action, bnd_dec, safe_set, conf_cert, override_reason = apply_non_silent_escalation_guard(
            prop_action, bnd_rep.decision, icm["status"], cal_res, trace
        )
        final_reason = override_reason if override_reason is not None else prop_reason
        trace.append({"stage": "final_decision", "action": action, "confidence_certified": conf_cert, "reason": final_reason})

        return MinUCDDDecisionReport(
            action=action, safe_set=safe_set, action_mask=pmask["action_mask"],
            boundary_decision=bnd_dec, confidence_certified=conf_cert,
            stage0_report=s0, interior_report=int_summary, icm_report=icm,
            paired_mask_report=pmask, calibration_result=cal_res,
            pooled_stats_valid=pooled.valid_pooled, psd_valid=bool(sh.psd_valid),
            reason=final_reason, decision_trace=trace,
            details={"max_z_stat": float(bnd_rep.max_z_stat), "sigma_pos": [float(v) for v in rep.sigma_pos_box_diag]},
        )
