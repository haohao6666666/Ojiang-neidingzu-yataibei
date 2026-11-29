"""Core Task 1 algorithms: rank-constrained robust low-rank (RLR) spectral
decomposition, outlier detection, continuous spline surface construction, and
cross-heat spectral basis extraction.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, make_smoothing_spline
from sklearn.utils.extmath import randomized_svd

SEED = 42


def robust_lowrank(X, obs, r=3, k=4.0, n_iter=25):
    """Alternating rank-r SVD and hard thresholding on observed log spectra."""
    Xf = pd.DataFrame(np.where(obs, X, np.nan)).interpolate(limit_direction="both").values
    S = np.zeros_like(Xf)
    for _ in range(n_iter):
        M = Xf - S
        mu = M.mean(axis=0)
        U, s, Vt = randomized_svd(M - mu, n_components=r, random_state=SEED)
        L = mu + (U * s) @ Vt
        R = Xf - L
        sig = 1.4826 * np.median(np.abs(R[obs] - np.median(R[obs])))
        S_new = np.where(obs & (np.abs(R) > k * sig), R, 0.0)
        Xf = np.where(obs, X, L)
        if np.array_equal(S_new != 0, S != 0):
            S = S_new
            break
        S = S_new
    return L, S


def rpca_detect(X, miss, L, k=5.0, frame_z=5.0):
    """Pixel-level (|z| > k) and frame-level (Z_t > frame_z) outlier rules.

    Whole-frame brightness flicker is absorbed into L rather than flagged.
    Runs longer than 10 frames (5 s) indicate process transitions, not glitches.
    """
    R = np.where(miss, np.nan, X - L)
    sig = 1.4826 * np.nanmedian(np.abs(R - np.nanmedian(R, axis=0)), axis=0) + 1e-9
    Z = np.abs(R) / sig
    out = np.nan_to_num(Z) > k

    e = np.nanmean(np.minimum(Z, 10.0), axis=1)
    med = np.median(e)
    mad = 1.4826 * np.median(np.abs(e - med)) + 1e-9
    bad_frame = (e - med) / mad > frame_z

    runs = np.split(
        np.arange(len(bad_frame)),
        np.where(np.diff(bad_frame.astype(int)) != 0)[0] + 1,
    )
    for rr in runs:
        if bad_frame[rr[0]] and len(rr) > 10:
            bad_frame[rr] = False
            out[rr, :] = np.nan_to_num(Z[rr, :]) > 2.0 * k

    out[bad_frame, :] = np.nan_to_num(Z[bad_frame, :]) > 2.5
    out &= ~miss
    return out, bad_frame


def lowrank_complete(X, obs, r=3, n_iter=40):
    """Iterative rank-r matrix completion on retained non-outlier pixels."""
    Xf = pd.DataFrame(np.where(obs, X, np.nan)).interpolate(limit_direction="both").values
    for _ in range(n_iter):
        mu = Xf.mean(axis=0)
        U, s, Vt = randomized_svd(Xf - mu, n_components=r, random_state=SEED)
        Lr = mu + (U * s) @ Vt
        Xf = np.where(obs, X, Lr)
    return Lr, mu, U * s, Vt


def build_continuous_surface(t, wl, mu, scores, loadings, lam_trend=1e4):
    """Construct positive continuous surface I_hat(t, lambda) via splines."""
    mu_sp = CubicSpline(wl, mu)
    phi_sp = [CubicSpline(wl, loadings[j]) for j in range(loadings.shape[0])]
    a_sp = [make_smoothing_spline(t, scores[:, j], lam=lam_trend) for j in range(scores.shape[1])]

    def evaluate(t_query, wl_query):
        log_surface = mu_sp(wl_query)[None, :]
        for j in range(len(a_sp)):
            log_surface = log_surface + np.outer(a_sp[j](t_query), phi_sp[j](wl_query))
        return np.exp(log_surface)

    return evaluate


def extract_fold_spectral_basis(train_spectra, train_wls, common_wl, dark_max=385.0, n_modes=8):
    """Learn an orthogonal cross-heat spectral shape basis on training heats only."""
    blocks = []
    for spec_clean, wl in zip(train_spectra, train_wls):
        dark = np.median(spec_clean[:, wl < dark_max], axis=1, keepdims=True)
        s_net = np.maximum(spec_clean - dark, 1.0)
        idx_hi = np.clip(np.searchsorted(wl, common_wl), 1, len(wl) - 1)
        idx_lo = idx_hi - 1
        w_hi = (common_wl - wl[idx_lo]) / (wl[idx_hi] - wl[idx_lo])
        s_grid = s_net[:, idx_lo] * (1.0 - w_hi[None, :]) + s_net[:, idx_hi] * w_hi[None, :]
        y_grid = np.log1p(s_grid)
        blocks.append(y_grid - y_grid.mean(axis=1, keepdims=True))

    mat_tr = np.vstack(blocks)
    mu_shape = mat_tr.mean(axis=0)
    _, _, vt = np.linalg.svd(mat_tr - mu_shape[None, :], full_matrices=False)
    v_r = vt[:n_modes, :].T.copy()
    for m in range(n_modes):
        if v_r[np.argmax(np.abs(v_r[:, m])), m] < 0:
            v_r[:, m] *= -1.0
    return mu_shape, v_r
