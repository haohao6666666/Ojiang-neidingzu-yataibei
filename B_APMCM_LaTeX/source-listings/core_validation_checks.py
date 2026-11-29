"""Automated verification checks for causality and zero cross-heat leakage:
  1. Future-frame perturbation invariance (predictions for t <= t_cut unchanged)
  2. Held-out test-heat isolation (training basis and duct volume unchanged)
"""
from dataclasses import replace
import numpy as np


def verify_future_causality(
    heat, q2_recon, delay_params, q1_basis, o2_scale_m3,
    compute_streams_fn, build_map_fn, smith_fn, seed=42,
):
    """Verify bit-exact invariance of causal streams and outputs under future corruption."""
    rng = np.random.default_rng(seed)
    cut = len(heat.time_s) // 2

    s_orig = compute_streams_fn(
        heat.spectrum, heat.wavelengths, heat.o2_cum, heat.co2_raw, heat.co_raw,
        heat.dt, heat.heat_id, heat.heat_no, q1_basis=q1_basis, o2_scale_m3=o2_scale_m3,
    )
    m_orig = build_map_fn(s_orig, q2_recon, delay_params)

    spec_t = heat.spectrum.copy()
    o2_t = heat.o2_cum.copy()
    co2_t = heat.co2_raw.copy()
    co_t = heat.co_raw.copy()
    spec_t[cut:] = rng.uniform(0.0, 65535.0, size=spec_t[cut:].shape)
    o2_t[cut:] = o2_t[cut - 1] + np.cumsum(rng.uniform(0.0, 50.0, size=len(o2_t) - cut))
    co2_t[cut:] = rng.uniform(0.0, 99.0, size=len(co2_t) - cut)
    co_t[cut:] = rng.uniform(0.0, 99.0, size=len(co_t) - cut)

    s_tamp = compute_streams_fn(
        spec_t, heat.wavelengths, o2_t, co2_t, co_t,
        heat.dt, heat.heat_id, heat.heat_no, q1_basis=q1_basis, o2_scale_m3=o2_scale_m3,
    )
    m_tamp = build_map_fn(s_tamp, q2_recon, delay_params)

    feat_diff = float(np.max(np.abs(s_orig.x_m4[:cut] - s_tamp.x_m4[:cut])))
    ksrc_diff = int(np.max(np.abs(m_orig["k_src"][:cut] - m_tamp["k_src"][:cut])))
    w = rng.standard_normal(s_orig.x_m4.shape[1]) * 0.05
    p_o, _ = smith_fn(np.abs(s_orig.x_m4 @ w), np.abs(s_orig.x_m4 @ w),
                      s_orig.obs_co2_causal, s_orig.obs_co_causal, m_orig["k_src"], heat.dt, 0.5, 0.90)
    p_t, _ = smith_fn(np.abs(s_tamp.x_m4 @ w), np.abs(s_tamp.x_m4 @ w),
                      s_tamp.obs_co2_causal, s_tamp.obs_co_causal, m_tamp["k_src"], heat.dt, 0.5, 0.90)
    pred_diff = float(np.max(np.abs(p_o[:cut] - p_t[:cut])))
    assert feat_diff == 0.0 and ksrc_diff == 0 and pred_diff == 0.0
    return feat_diff, ksrc_diff, pred_diff


def verify_fold_isolation(q1_res, heats, q2_recons, basis_fn, pfd_fn, seed=42):
    """Verify training basis and calibrated dV_pipe are invariant to test-heat corruption."""
    rng = np.random.default_rng(seed)
    train_idx = list(range(1, len(heats)))
    mu_orig, vr_orig = basis_fn(q1_res, heats, train_idx)
    fd_orig = pfd_fn(q2_recons, train_idx, "FoldIsolation_Orig")

    q1_corr = list(q1_res)
    q1_corr[0] = replace(q1_res[0], spec_clean=rng.uniform(0.0, 99999.0, size=q1_res[0].spec_clean.shape))
    rec_corr = list(q2_recons)
    rec_corr[0] = replace(
        q2_recons[0],
        co2_cont=rng.uniform(0.0, 99.0, size=len(q2_recons[0].co2_cont)),
        co_cont=rng.uniform(0.0, 99.0, size=len(q2_recons[0].co_cont)),
    )
    mu_corr, vr_corr = basis_fn(q1_corr, heats, train_idx)
    fd_corr = pfd_fn(rec_corr, train_idx, "FoldIsolation_Corrupted")

    max_diff = max(
        float(np.max(np.abs(mu_orig - mu_corr))),
        float(np.max(np.abs(vr_orig - vr_corr))),
        abs(fd_orig.v_pipe_m3 - fd_corr.v_pipe_m3),
    )
    assert max_diff == 0.0
    return max_diff
