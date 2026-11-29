"""Core Task 2 algorithms: beat-free lance oxygen flow and gas reconstruction,
four-stage piecewise-linear modeling, and plug-flow delay (PFD) calibration.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator, make_smoothing_spline
from scipy.ndimage import median_filter
from scipy.optimize import minimize
from scipy.signal import lfilter, savgol_filter
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import r2_score


def update_points(x):
    """Indices where a sample-and-hold sensor channel changes value."""
    return np.r_[0, np.where(np.diff(x) != 0)[0] + 1]


def reconstruct_o2(t, o2, win_sec=24.0, dt=0.5):
    """Monotone reconstruction of V(t) and beat-free sliding-slope flow Q(t)."""
    iso = IsotonicRegression(increasing=True).fit_transform(t, o2)
    idx = update_points(iso)
    f = PchipInterpolator(t[idx], iso[idx], extrapolate=False)
    V = f(t)
    V = np.where(np.isnan(V), np.interp(t, t[idx], iso[idx]), V)
    V = np.maximum.accumulate(V)
    w = int(round(win_sec / dt)) | 1
    Q = np.clip(savgol_filter(iso, w, 1, deriv=1, delta=dt, mode="interp"), 0.0, None)
    return V, Q


def reconstruct_gas(t, c, Q, dt=0.5):
    """Remove stuck plateaus (>10 s) and isolated update spikes, then smooth."""
    c = np.clip(c.astype(float), 0.0, None)
    bad = np.zeros(len(c), dtype=bool)
    active = Q > 0.5 * np.median(Q[Q > 0])
    run_start = update_points(c)
    run_end = np.r_[run_start[1:], len(c)]
    for s, e in zip(run_start, run_end):
        if (e - s) * dt > 10.0 and active[s:e].mean() > 0.5:
            bad[s + 1:e] = True

    up = np.array([i for i in update_points(c) if not bad[i]])
    x = c[up]
    med = median_filter(x, size=11, mode="nearest")
    mad = median_filter(np.abs(x - med), size=11, mode="nearest")
    noise = 1.4826 * np.median(np.abs(np.diff(x))) / np.sqrt(2.0)
    sp_up = np.abs(x - med) > 4.0 * np.maximum(1.4826 * mad, noise)
    for i0, i1, flag in zip(up, np.r_[up[1:], len(c)], sp_up):
        if flag:
            bad[i0:i1] = True

    idx = np.array([i for i in update_points(c) if not bad[i]])
    f = PchipInterpolator(t[idx], c[idx], extrapolate=False)
    y = np.where(np.isnan(f(t)), np.interp(t, t[idx], c[idx]), f(t))
    return np.clip(make_smoothing_spline(t, y)(t), 0.0, None)


def fit_piecewise_stages(V, y_co, bps):
    """Fit three-breakpoint four-stage piecewise-linear model CO(V)."""
    A = np.column_stack([np.ones_like(V), V] + [np.clip(V - b, 0.0, None) for b in bps])
    coef, *_ = np.linalg.lstsq(A, y_co, rcond=None)
    rss = float(np.sum((A @ coef - y_co) ** 2))
    return rss, coef


def solve_pfd_kinetics(sub_items, t_mix_s=5.0, starts=None, maxiter=180, w_end_fixed=180.0):
    """Multi-start bounded L-BFGS-B fit of the plug-flow delay model in O(1) scale.

    Each item in sub_items is (o2_cont, dt_s, y_ox, valid_mask), where
    y_ox = y_CO2 + 0.5 * y_CO. Returns optimized [dV_pipe, eta, V_m, w_m, V_e]
    and the mean across-heat R^2.
    """
    if starts is None:
        starts = [
            [50.0, 0.06, 700.0, 230.0, 3380.0],
            [115.0, 0.16, 520.0, 160.0, 3650.0],
            [195.0, 0.28, 320.0, 95.0, 3950.0],
        ]
    precomp = [(o2, float(np.exp(-dt_s / t_mix_s)), yox, val) for o2, dt_s, yox, val in sub_items]
    scales = np.array([100.0, 0.20, 500.0, 150.0, 3500.0], dtype=np.float64)
    raw_bounds = [(25.0, 250.0), (0.01, 0.48), (160.0, 1150.0), (35.0, 420.0), (2950.0, 4600.0)]
    u_bounds = [(lo / s, hi / s) for (lo, hi), s in zip(raw_bounds, scales)]

    def loss_u(u):
        v_pipe, eta_ign, v_main, w_main, v_end = u * scales
        total_loss = 0.0
        for o2_c, a, yox, val in precomp:
            v_s = o2_c - v_pipe
            gate_on = 1.0 / (1.0 + np.exp(-np.clip(v_s / 3.5, -40.0, 40.0)))
            v_pos = np.maximum(v_s, 0.0)
            sig_m = 1.0 / (1.0 + np.exp(-np.clip((v_pos - v_main) / w_main, -40.0, 40.0)))
            sig_e = 1.0 / (1.0 + np.exp(np.clip((v_pos - v_end) / w_end_fixed, -40.0, 40.0)))
            u_sig = gate_on * (eta_ign + (1.0 - eta_ign) * sig_m) * sig_e
            y_sim = lfilter([1.0 - a], [1.0, -a], u_sig)
            ym, yt = y_sim[val], yox[val]
            scale_k = float(np.dot(ym, yt) / (np.dot(ym, ym) + 1e-12))
            total_loss += 1.0 - float(r2_score(yt, scale_k * ym))
        return total_loss / len(precomp)

    best_res = None
    for x0 in starts:
        res = minimize(
            loss_u,
            x0=np.asarray(x0, dtype=np.float64) / scales,
            method="L-BFGS-B",
            bounds=u_bounds,
            options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8, "eps": 1e-5},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    return (best_res.x * scales).copy(), 1.0 - float(best_res.fun)
