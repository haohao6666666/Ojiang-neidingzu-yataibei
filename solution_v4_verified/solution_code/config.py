"""Configuration and physical constants for the dual-modal converter modeling pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import matplotlib as mpl
import numpy as np

# Suppress benign BLAS floating-point flags on ARM Accelerate while preserving Python warnings.
np.seterr(divide="ignore", over="ignore", invalid="ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent


def _resolve_data_dir() -> Path:
    """Locate the directory containing the ten .xlsb attachment files."""
    candidates = [
        ROOT_DIR / "data",
        ROOT_DIR.parent / "data",
        ROOT_DIR.parent / "B_results" / "data_raw" / "xlsb",
        ROOT_DIR / "B_results" / "data_raw" / "xlsb",
        ROOT_DIR / "Data",
    ]
    for cand in candidates:
        if cand.exists() and len(list(cand.glob("*.xlsb"))) == 10:
            return cand
    return candidates[0]


DATA_DIR = _resolve_data_dir()
OUTPUT_DIR = ROOT_DIR / "solution_outputs"
CACHE_DIR = OUTPUT_DIR / "cache"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

SEED = 42
# Heat 5 (6C02057) has a 1.0 s sampling step; all other heats use 0.5 s.
HEAT_DT: Dict[int, float] = {k: (1.0 if k == 5 else 0.5) for k in range(1, 11)}


@dataclass(frozen=True)
class PhysicsConstants:
    """Physical and optical constants for converter steelmaking."""
    adc_saturation: float = 65530.0     # 16-bit CCD saturation threshold (counts)
    adc_rec_upper: float = 105000.0     # upper soft bound for saturated reconstruction (counts)
    hc_over_kb: float = 0.01438777      # second radiation constant c2 = hc/k_B (m*K)
    dark_wl_max: float = 385.0          # upper wavelength limit for UV dark baseline (nm)
    common_wl_min: float = 380.0        # lower bound of common wavelength grid (nm)
    common_wl_max: float = 1010.0       # upper bound of common wavelength grid (nm)
    common_wl_points: int = 127         # 5.0 nm spacing across [380, 1010] nm
    typical_o2_total: float = 3400.0    # reference total O2 scale (m3); replaced per fold by training mean
    o2_gap_jump_m3: float = 14.5        # threshold for single-step oxygen counter jumps (m3)
    max_phys_o2_rate: float = 8.5       # physical upper bound on lance oxygen flow (m3/s)


@dataclass(frozen=True)
class Q1Config:
    """Parameters for censoring-aware low-rank spectral cleaning and spline surfaces."""
    spike_temporal_win: int = 5
    spike_spectral_win: int = 5
    spike_z_t: float = 10.0
    spike_z_l: float = 6.0
    frame_med_win: int = 11
    frame_z_thresh: float = 4.5
    frame_log_floor: float = 0.65
    svd_rank: int = 12
    svd_iters: int = 6
    svd_shrink: float = 0.3
    q3_modal_rank: int = 8              # cross-heat spectral basis dimension passed to Task 3
    sg_wl_win: int = 7                  # ~2.2 nm Savitzky-Golay window preserving K doublet
    sg_wl_poly: int = 3
    sg_t_win: int = 7
    sg_t_poly: int = 2
    masked_cv_frac: float = 0.05        # 5% random pixel hold-out fraction


@dataclass(frozen=True)
class Q2Config:
    """Parameters for process-signal reconstruction and plug-flow delay calibration."""
    o2_sg_win_s: float = 7.5
    flow_slope_win_s: float = 24.0      # ~2 beat periods of the 11-s counter drift
    gas_sg_win_s: float = 7.5
    stuck_plateau_s: float = 10.0       # constant run threshold for stuck analyzer readings
    gas_cliff_thresh: float = 8.0       # step threshold protecting end-of-blow shutoff
    t_mix_fixed_s: float = 5.0          # baseline mixing time constant (s)
    t_mix_sens_grid: Tuple[float, ...] = (2.0, 5.0, 10.0)
    bootstrap_iters: int = 250          # heat-level full-refit bootstrap resamples
    flow_query_grid: Tuple[float, ...] = (2.35, 3.0, 3.5, 4.0, 4.35, 4.75, 5.0, 5.5, 6.0, 6.5, 7.0)


@dataclass(frozen=True)
class Q3Config:
    """Parameters for the causal Dual-Modal Soft Sensor (DSS), Smith correction, and conformal bands."""
    heat_baseline_s: float = 60.0       # causal initial window for heat baseline and fingerprint
    ema_scales_s: Tuple[float, ...] = (5.0, 25.0, 80.0, 200.0)
    flicker_scale_s: float = 15.0
    ridge_alpha: float = 600.0          # ridge regularization for bounded linear trend head
    linear_blend_co2: float = 0.18      # linear-tree blend weight for CO2
    linear_blend_co: float = 0.32       # linear-tree blend weight for CO
    expert_gate_weight: float = 0.22    # similarity gating weight
    xgb_depths: Tuple[int, ...] = (3, 4, 5)
    xgb_seeds: Tuple[int, ...] = (42, 102, 202)
    xgb_n_estimators: int = 180
    xgb_lr: float = 0.045
    xgb_reg_lambda: float = 12.0
    smith_tau_s: float = 5.0
    smith_gain_candidates: Tuple[float, ...] = (0.65, 0.75, 0.85, 0.90, 0.95)
    conformal_alpha: float = 0.10       # 90% locally scaled split conformal intervals
    probe_intervals_s: Tuple[Tuple[str, float | None], ...] = (
        ("ZeroProbe_100pctSave", None),
        ("Pulse_120s_99.6pctSave", 120.0),
        ("Pulse_60s_99.2pctSave", 60.0),
        ("Pulse_30s_98.3pctSave", 30.0),
        ("Pulse_15s_96.7pctSave", 15.0),
        ("Continuous_DualModal", 0.5),
    )


PHYSICS = PhysicsConstants()
Q1_CFG = Q1Config()
Q2_CFG = Q2Config()
Q3_CFG = Q3Config()


def ensure_dirs() -> None:
    for d in (OUTPUT_DIR, CACHE_DIR, FIG_DIR, TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def setup_plot_style() -> None:
    """Set default Matplotlib formatting for diagnostic outputs."""
    mpl.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.labelsize": 10.0,
        "axes.titlesize": 11.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.framealpha": 0.88,
    })


def save_figure(fig, stem: str) -> None:
    """Export figure as 300-DPI PNG and vector PDF."""
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
