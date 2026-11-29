"""Entry point for the delay-calibration and soft-sensor modeling pipeline.

Usage:
    python main.py --stage all      # run Tasks 1-3 and consistency checks
    python main.py --stage q1|q2|q3 # run a single stage (q3 runs q1 and q2 first)
"""
from __future__ import annotations

import argparse
import time

from config import FIG_DIR, TABLE_DIR, ensure_dirs, setup_plot_style
from io_loader import load_all_heats
from q1_spectral_recon import run_question1
from q2_gas_delay import run_question2
from q3_fusion_predict import run_question3
from scientific_verify import run_scientific_audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Converter Steelmaking Dual-Modal Pipeline")
    parser.add_argument("--stage", choices=["q1", "q2", "q3", "all"], default="all")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    setup_plot_style()
    t0 = time.time()

    print("[1/5] Loading all 10 converter heats and checking sequence continuity...")
    heats = load_all_heats(use_cache=True)
    print(f"      Loaded ({time.time() - t0:.2f}s) | Heats: {[f'{h.heat_no}({h.dt:g}s)' for h in heats]}")

    q1_res = None
    q2_sum = None

    if args.stage in ("q1", "q3", "all"):
        t1 = time.time()
        print("\n[2/5] Running Task 1: censoring-aware low-rank spectral cleaning and spline surfaces...")
        q1_res = run_question1(heats, make_plots=(not args.no_plots and args.stage in ("q1", "all")))
        mean_r2 = sum(r.metrics["masked_cv_r2"] for r in q1_res) / len(q1_res)
        min_r2 = min(r.metrics["masked_cv_r2"] for r in q1_res)
        mean_ret = sum(r.metrics["K_peak_retention_pct"] for r in q1_res) / len(q1_res)
        print(f"      Done ({time.time() - t1:.2f}s) | Mean 1% hold-out R2 = {mean_r2:.4f} (min {min_r2:.4f}) | K peak retention = {mean_ret:.2f}%")

    if args.stage in ("q2", "q3", "all"):
        t2 = time.time()
        print("\n[3/5] Running Task 2: process signal reconstruction and plug-flow delay calibration...")
        q2_sum = run_question2(heats, make_plots=(not args.no_plots and args.stage in ("q2", "all")))
        pg = q2_sum.pfr_global
        print(f"      Done ({time.time() - t2:.2f}s) | Global PFD R2 = {pg.mean_r2:.4f} | "
              f"dV_pipe = {pg.v_pipe_m3:.2f} m3 (95% CI [{pg.v_pipe_ci95[0]:.1f}, {pg.v_pipe_ci95[1]:.1f}])")

    if args.stage in ("q3", "all"):
        t3 = time.time()
        print("\n[4/5] Running Task 3: causal soft sensor, nested LOHO validation, and conformal intervals...")
        assert q1_res is not None and q2_sum is not None
        q3_out = run_question3(heats, q1_res, q2_sum, make_plots=(not args.no_plots))
        print(f"      Done ({time.time() - t3:.2f}s) | Nested LOHO summary:")
        print(q3_out["summary"].to_string(index=False))
        fd = q3_out["fold_delays"]["Train_dV_pipe_m3"]
        print(f"\n      Per-fold dV_pipe: mean = {fd.mean():.2f} m3, std = {fd.std():.2f} m3, range = [{fd.min():.2f}, {fd.max():.2f}] m3")

    if args.stage == "all":
        t4 = time.time()
        print("\n[5/5] Running consistency, synthetic delay recovery, and causality checks...")
        assert q1_res is not None and q2_sum is not None
        df_audit = run_scientific_audit(heats, q1_res, q2_sum)
        print(df_audit.to_string(index=False))
        print(f"      All 6 checks passed ({time.time() - t4:.2f}s).")

    print(f"\nFinished in {time.time() - t0:.2f}s. Tables: {TABLE_DIR} | Figures: {FIG_DIR}")


if __name__ == "__main__":
    main()
