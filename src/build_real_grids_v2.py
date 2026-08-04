#!/usr/bin/env python3
"""
Runs the real Poisson-rate redesign fits/shapes (toy_efficiency_inputs.py's
v2 loaders) against the freshly merged real data, and caches the results to
an .npz file so downstream scripts (Stage 1 rebuild, sanity checks) don't
need to re-touch ROOT/ re-fit every time.

Usage: python3 build_real_grids_v2.py [--out build_real_grids_v2.npz]
"""

import argparse
import os

import numpy as np

import toy_efficiency_inputs as ti

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")
RUNS_TAG     = "517009_516999_516749"

NOISE_PATH    = os.path.join(EOS_DATA_DIR, f"art_noise_multirun_{RUNS_TAG}.root")
SIGNAL_PATH   = os.path.join(EOS_DATA_DIR, f"art_signal_mmfe8_multirun_{RUNS_TAG}.root")
RESIDUAL_PATH = os.path.join(EOS_DATA_DIR, f"art_signal_relbcid_dist_residual_multirun_{RUNS_TAG}.root")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(COATTO_DIR, "real_grids_v2.npz"))
    args = ap.parse_args()

    print(f"Fitting noise rate grid from {NOISE_PATH} …")
    n_icpt, n_slope, n_sig_icpt, n_sig_slope = ti.load_noise_rate_grid_v2(NOISE_PATH)
    print(f"  shape {n_icpt.shape}, finite fraction: {np.isfinite(n_icpt).mean():.4f}")

    print("Pooling noise intercept + slope to MMFE8 granularity …")
    n_icpt_mmfe8  = ti.pool_noise_intercept_to_mmfe8(n_icpt)
    n_slope_mmfe8 = ti.pool_noise_slope_to_mmfe8(n_slope)
    print(f"  shape {n_slope_mmfe8.shape}, finite fraction: {np.isfinite(n_slope_mmfe8).mean():.4f}")

    print(f"Fitting signal rate grid from {SIGNAL_PATH} …")
    s_lambda, s_sig_lambda = ti.load_signal_rate_grid_v2(SIGNAL_PATH, n_icpt_mmfe8, n_slope_mmfe8)
    print(f"  shape {s_lambda.shape}, finite fraction: {np.isfinite(s_lambda).mean():.4f}")

    print(f"Loading noise channel-position shape from {NOISE_PATH} …")
    n_ch_pmf, n_ch_fallback = ti.load_noise_channel_shape_v2(NOISE_PATH)
    print(f"  shape {n_ch_pmf.shape}, fraction using pooled fallback: {n_ch_fallback.mean():.4f}")

    print(f"Loading signal dist-from-track shape from {RESIDUAL_PATH} …")
    s_dist_pmf, s_dist_fallback = ti.load_signal_dist_shape_v2(RESIDUAL_PATH)
    levels, counts = np.unique(s_dist_fallback, return_counts=True)
    print(f"  shape {s_dist_pmf.shape}, fallback level counts: {dict(zip(levels.tolist(), counts.tolist()))}")

    np.savez(
        args.out,
        noise_intercept=n_icpt, noise_slope=n_slope,
        noise_sigma_intercept=n_sig_icpt, noise_sigma_slope=n_sig_slope,
        noise_slope_mmfe8=n_slope_mmfe8,
        signal_lambda=s_lambda, signal_sigma_lambda=s_sig_lambda,
        noise_ch_pmf=n_ch_pmf, noise_ch_fallback=n_ch_fallback,
        signal_dist_pmf=s_dist_pmf, signal_dist_fallback=s_dist_fallback,
        dist_values=ti.DIST_VALUES,
    )
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
