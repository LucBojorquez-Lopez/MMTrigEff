#!/usr/bin/env python3
"""
Synthetic-ground-truth validation of fit_relbcid_rates.py's two fits, before
trusting them on real data -- checks not just that the point estimate is
unbiased, but that the reported sigma_intercept/sigma_slope are correctly
CALIBRATED (empirical spread across many repeated synthetic datasets should
match the mean reported sigma) -- a stronger check than the point-estimate
validation done elsewhere in this project, since this is the first place a
fit's own UNCERTAINTY (not just its point estimate) needs to be trusted.

Usage: python3 validate_fit_relbcid_rates.py [--n-repeats 3000]
"""

import argparse

import numpy as np

import fit_relbcid_rates as fr

N_LUMI_BINS = 50
BIN_CENTRES = 14000.0 + 200.0 * (np.arange(N_LUMI_BINS) + 0.5)


def simulate_occupancy(lam_true, trials_per_bin, rng):
    """lam_true: (N_LUMI_BINS,) true Poisson rate per bin. Returns
    (occupancy, sigma_occupancy) as a real fit would compute them from
    simulated Binomial hit counts."""
    p_true = 1.0 - np.exp(-lam_true)
    hits = rng.binomial(trials_per_bin, p_true)
    occ  = hits / trials_per_bin
    sigma_occ = np.sqrt(np.clip(occ * (1.0 - occ), 0.0, None) / trials_per_bin)
    return occ, sigma_occ


def test_wls_fit_rate_grid(n_repeats, rng):
    print("=== wls_fit_rate_grid (noise-style: independent intercept+slope) ===")
    true_intercepts = np.array([0.01, 0.02, 0.05])
    true_slopes     = np.array([2e-7, 5e-7, 1e-6])
    trials_per_bin  = 20000   # realistic order of magnitude for a per-VMM-per-relBCID-per-lumi-bin trial count

    n_cells = len(true_intercepts)
    fitted_intercepts = np.empty((n_repeats, n_cells))
    fitted_slopes     = np.empty((n_repeats, n_cells))
    fitted_sig_icpt   = np.empty((n_repeats, n_cells))
    fitted_sig_slope  = np.empty((n_repeats, n_cells))

    for rep in range(n_repeats):
        occ  = np.empty((n_cells, N_LUMI_BINS))
        sig  = np.empty((n_cells, N_LUMI_BINS))
        for c in range(n_cells):
            lam_true = true_intercepts[c] + true_slopes[c] * BIN_CENTRES
            occ[c], sig[c] = simulate_occupancy(lam_true, trials_per_bin, rng)
        valid = np.ones_like(occ, dtype=bool)
        icpt, slope, sig_icpt, sig_slope = fr.wls_fit_rate_grid(occ, sig, valid, BIN_CENTRES)
        fitted_intercepts[rep] = icpt
        fitted_slopes[rep]     = slope
        fitted_sig_icpt[rep]   = sig_icpt
        fitted_sig_slope[rep]  = sig_slope

    print(f"{'cell':<6}{'true b0':>10}{'mean fit b0':>14}{'empirical sd':>14}{'mean reported sig':>20}{'ratio':>8}")
    for c in range(n_cells):
        emp_sd  = fitted_intercepts[:, c].std()
        mean_sig = fitted_sig_icpt[:, c].mean()
        bias = fitted_intercepts[:, c].mean() - true_intercepts[c]
        print(f"{c:<6}{true_intercepts[c]:10.4f}{fitted_intercepts[:, c].mean():14.5f}"
              f"{emp_sd:14.5f}{mean_sig:20.5f}{emp_sd / mean_sig:8.3f}   (bias={bias:+.2e})")

    print(f"{'cell':<6}{'true b1':>10}{'mean fit b1':>14}{'empirical sd':>14}{'mean reported sig':>20}{'ratio':>8}")
    for c in range(n_cells):
        emp_sd  = fitted_slopes[:, c].std()
        mean_sig = fitted_sig_slope[:, c].mean()
        bias = fitted_slopes[:, c].mean() - true_slopes[c]
        print(f"{c:<6}{true_slopes[c]:10.2e}{fitted_slopes[:, c].mean():14.3e}"
              f"{emp_sd:14.3e}{mean_sig:20.3e}{emp_sd / mean_sig:8.3f}   (bias={bias:+.2e})")
    print()


def test_fixed_slope_rate_grid(n_repeats, rng):
    print("=== fixed_slope_rate_grid (signal-style: intercept-only, slope fixed) ===")
    true_slope     = 5e-7          # noise's own slope, assumed exactly known here
    true_signal_lambda = np.array([0.015, 0.03, 0.05])
    trials_per_bin = 3000          # signal stats are scarcer than noise's

    n_cells = len(true_signal_lambda)
    fitted_intercepts = np.empty((n_repeats, n_cells))
    fitted_sig_icpt   = np.empty((n_repeats, n_cells))

    for rep in range(n_repeats):
        occ = np.empty((n_cells, N_LUMI_BINS))
        sig = np.empty((n_cells, N_LUMI_BINS))
        for c in range(n_cells):
            lam_true = true_signal_lambda[c] + true_slope * BIN_CENTRES
            occ[c], sig[c] = simulate_occupancy(lam_true, trials_per_bin, rng)
        valid = np.ones_like(occ, dtype=bool)
        slope_fixed = np.full(n_cells, true_slope)
        icpt, sig_icpt = fr.fixed_slope_rate_grid(occ, sig, slope_fixed, valid, BIN_CENTRES)
        fitted_intercepts[rep] = icpt
        fitted_sig_icpt[rep]   = sig_icpt

    print(f"{'cell':<6}{'true lam_sig':>12}{'mean fit':>14}{'empirical sd':>14}{'mean reported sig':>20}{'ratio':>8}")
    for c in range(n_cells):
        emp_sd  = fitted_intercepts[:, c].std()
        mean_sig = fitted_sig_icpt[:, c].mean()
        bias = fitted_intercepts[:, c].mean() - true_signal_lambda[c]
        print(f"{c:<6}{true_signal_lambda[c]:12.4f}{fitted_intercepts[:, c].mean():14.5f}"
              f"{emp_sd:14.5f}{mean_sig:20.5f}{emp_sd / mean_sig:8.3f}   (bias={bias:+.2e})")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-repeats", type=int, default=3000)
    args = ap.parse_args()
    rng = np.random.default_rng(42)

    test_wls_fit_rate_grid(args.n_repeats, rng)
    test_fixed_slope_rate_grid(args.n_repeats, rng)

    print("Ratio column should be close to 1.0 (reported sigma correctly calibrated)")
    print("Bias should be small relative to the true value (point estimate unbiased)")


if __name__ == "__main__":
    main()
