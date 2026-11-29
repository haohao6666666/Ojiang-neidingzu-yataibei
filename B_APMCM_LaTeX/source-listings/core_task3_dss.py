"""Core Task 3 algorithms: causal Wien temperature and multi-scale EMA features,
plug-flow target alignment, ridge-plus-GBDT hybrid predictor, causal soft-gated
heat combination, and online Smith-type bias observer.
"""
import numpy as np
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SEED = 42


def causal_ema(arr, tau_s, dt):
    """Strictly causal first-order exponential moving average."""
    alpha = 1.0 - np.exp(-dt / tau_s)
    out = np.empty_like(arr, dtype=np.float64)
    out[0] = arr[0]
    for k in range(1, len(arr)):
        out[k] = alpha * arr[k] + (1.0 - alpha) * out[k - 1]
    return out


def fit_wien_inverse_temp(s_grid, sat_grid, common_wl, c2_um=14387.77):
    """Per-frame Wien color-temperature slope over three line-free continuum bands."""
    cont_mask = (
        ((common_wl >= 480.0) & (common_wl <= 575.0))
        | ((common_wl >= 610.0) & (common_wl <= 750.0))
        | ((common_wl >= 785.0) & (common_wl <= 960.0))
    )
    wl_um = common_wl * 1e-3
    inv_wl = 1.0 / wl_um
    y_wien = np.log(s_grid + 1.0) + 5.0 * np.log(wl_um[None, :])
    n = s_grid.shape[0]
    inv_temp = np.zeros(n, dtype=np.float64)
    for k in range(n):
        use = cont_mask & (~sat_grid[k])
        if use.sum() < 8:
            use = ~sat_grid[k]
        if use.sum() >= 4:
            xu = inv_wl[use]
            xc = xu - xu.mean()
            slp = float((y_wien[k, use] @ xc) / (np.sum(xc ** 2) + 1e-12))
            inv_temp[k] = float(np.clip(-slp / c2_um, 1.0e-4, 1.2e-3)) * 1e4
        else:
            inv_temp[k] = inv_temp[k - 1] if k > 0 else 5.0
    return inv_temp


def build_arrival_targets_and_inverse_map(t, dt, o2_cont, o2_causal, co2_cont, co_cont, v_pipe):
    """Pair each frame t with y(t_arr(t)) and compute causal source index k_src[k] <= k."""
    n = len(t)
    o2_off = o2_cont + np.arange(n) * 1e-6
    t_arr = np.interp(o2_cont + v_pipe, o2_off, t, right=np.nan)
    valid = (~np.isnan(t_arr)) & (t_arr <= t[-1])

    y_co2 = np.full(n, np.nan)
    y_co = np.full(n, np.nan)
    y_co2[valid] = np.interp(t_arr[valid], t, co2_cont)
    y_co[valid] = np.interp(t_arr[valid], t, co_cont)

    o2_c_u = o2_causal + np.arange(n) * 1e-6
    k_src = np.full(n, -1, dtype=int)
    for k in range(n):
        target_o2 = o2_c_u[k] - v_pipe
        if target_o2 >= o2_c_u[0]:
            ts = float(np.interp(target_o2, o2_c_u[:k + 1], t[:k + 1]))
            k_src[k] = min(k, int(round(ts / dt)))
    return dict(t_arr=t_arr, valid=valid, y_co2=y_co2, y_co=y_co, k_src=k_src)


def compute_causal_heat_weights(desc_tr, conv_tr, desc_te, conv_te):
    """Soft-gated training-heat weights from first-60 s fingerprints and converter group."""
    sc = StandardScaler().fit(desc_tr)
    z_tr = sc.transform(desc_tr)
    z_te = sc.transform(desc_te[None, :])[0]
    sq_dists = np.sum((z_tr - z_te[None, :]) ** 2, axis=1)
    same_conv = np.array([1.0 if c == conv_te else 0.0 for c in conv_tr])
    scale_d = max(float(np.median(sq_dists)), 1.0)
    logits = -0.65 * (sq_dists / scale_d) + 0.55 * same_conv
    logits -= logits.max()
    pi = np.exp(logits)
    pi /= pi.sum()
    return 0.55 + 0.45 * (len(desc_tr) * pi)


def fit_predict_linear_tree(
    x_tree_tr, x_lin_tr, y_tr, x_tree_te, x_lin_te,
    blend=0.5, sample_weight=None, ridge_alpha=120.0,
    depths=(3, 4, 5), seeds=(42, 1042, 2042),
):
    """Ridge linear head on tanh-bounded features plus multi-depth XGBoost residuals."""
    pure_preds = []
    for depth, seed in zip(depths, seeds):
        kw = dict(
            n_estimators=180, max_depth=depth, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.65, reg_lambda=8.0,
            tree_method="hist", random_state=seed, n_jobs=4,
        )
        pure_preds.append(xgb.XGBRegressor(**kw).fit(x_tree_tr, y_tr, sample_weight=sample_weight).predict(x_tree_te))
    p_pure = np.mean(pure_preds, axis=0)
    if blend <= 0.0:
        return np.clip(p_pure, 0.0, None)

    sc = StandardScaler().fit(x_lin_tr)
    xl_tr = 3.0 * np.tanh(sc.transform(x_lin_tr) / 3.0)
    xl_te = 3.0 * np.tanh(sc.transform(x_lin_te) / 3.0)
    lin = Ridge(alpha=ridge_alpha).fit(xl_tr, y_tr, sample_weight=sample_weight)
    kw_res = dict(
        n_estimators=180, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.65, reg_lambda=8.0,
        tree_method="hist", random_state=SEED, n_jobs=4,
    )
    res_hat = xgb.XGBRegressor(**kw_res).fit(
        x_tree_tr, y_tr - lin.predict(xl_tr), sample_weight=sample_weight
    ).predict(x_tree_te)
    p_hyb = lin.predict(xl_te) + res_hat
    return np.clip((1.0 - blend) * p_pure + blend * p_hyb, 0.0, None)


def apply_causal_smith_observer(p_base, obs_causal, k_src, dt, interval_s, gain, tau_s=8.0):
    """Online Smith-type bias correction updated only when a probe reading arrives."""
    if interval_s is None or gain <= 0.0:
        return p_base.copy()
    n = len(p_base)
    period = max(1, int(round(interval_s / dt)))
    nu = (1.0 - np.exp(-dt / tau_s)) if period == 1 else 0.85
    bias = np.zeros(n, dtype=np.float64)
    for k in range(n):
        ks = k_src[k]
        if ks >= 0 and (k % period == 0):
            err = obs_causal[k] - p_base[ks]
            bias[k] = nu * err + (1.0 - nu) * (bias[k - 1] if k > 0 else err)
        else:
            bias[k] = bias[k - 1] if k > 0 else 0.0
    return np.clip(p_base + gain * bias, 0.0, None)
