#!/usr/bin/env python3
"""
Per-relBCID-slot Poisson-rate fits (Q2/Q4 of the Poisson-rate redesign, see
project memory) -- replaces the old aggregate-occupancy-vs-lumi fits in
plot_signal_residual_mmfe8.py (wls_fit_grid_noise_mmfe8 /
fixed_slope_residual_grid_signal_mmfe8), which fit a single rate per VMM
(or MMFE8) summed over all 11 in-time relBCID slots and multiplied by an
assumed lumi-independent relBCID shape.

Both fits here work in RATE space, not occupancy space: each lumi bin's
measured occupancy p (a cell can hold at most one hit per event, so this is
an exact Binomial proportion) is transformed to lambda = -ln(1-p) BEFORE
fitting a line vs lumi -- lambda, not occupancy, is the quantity that's
physically linear in lumi (candidate arrival rate), and this transform is
what lets the model saturate correctly at high lumi instead of
extrapolating occupancy itself past 100%.

wls_fit_rate_grid       -- noise: independent intercept+slope fit per
                           (VMM, relBCID) cell.
fixed_slope_rate_grid   -- signal: intercept-only fit per (MMFE8, relBCID)
                           cell, slope FIXED to noise's own (aggregated to
                           MMFE8) slope for that relBCID slot -- the fitted
                           intercept IS lambda_signal directly (Poisson-
                           superposition background subtraction falls out
                           of the regression, same trick the old fixed-
                           slope fit used in occupancy-percent space).

Both return fit UNCERTAINTIES (sigma_intercept, sigma_slope) alongside the
point estimates -- the old functions returned point estimates only. These
are the standard weighted-least-squares parameter covariance formulas
(Var(slope) = S0/Delta, Var(intercept) = Sxx/Delta for the 2-parameter fit;
Var(intercept) = 1/S0 for the fixed-slope 1-parameter fit), needed for the
eventual delta-method/shared-draw uncertainty propagation into Stage 1's
p_hat (see project memory -- NOT yet implemented, blocked on having a real
fitted grid to propagate through; the correct design is a shared-per-
universe perturbation of this whole grid, analogous to
dropoff_rigorous_error.py, NOT an independent per-crossing delta-method sum,
which would undercount correlated variance across crossings sharing a
cell -- exactly the c_v vs c_v^2 mistake already found once in this
project for Stage 2's per-muon VMM resampling).

Validated against synthetic ground truth in validate_fit_relbcid_rates.py
before trusting on real data.
"""

import numpy as np


def wls_fit_rate_grid(occupancy, sigma_occupancy, valid, bin_centres, min_points=3):
    """Vectorised WLS fit of lambda = -ln(1-occupancy) vs lumi, LAST axis of
    every input is lumi. occupancy/sigma_occupancy/valid: identical shape
    (..., N_LUMI_BINS). bin_centres: (N_LUMI_BINS,).

    Drops the last valid lumi bin per cell before fitting (matches the
    existing convention in wls_fit_grid_noise_mmfe8 -- the highest-lumi bin
    is usually the thinnest-statistics one).

    Returns intercept, slope, sigma_intercept, sigma_slope, each shape
    occupancy.shape[:-1]; NaN wherever a cell doesn't have >= min_points
    usable lumi bins.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        lam       = -np.log(np.clip(1.0 - occupancy, 1e-12, None))
        sigma_lam = sigma_occupancy / np.clip(1.0 - occupancy, 1e-12, None)

    ok = valid & np.isfinite(lam) & np.isfinite(sigma_lam) & (sigma_lam > 0)
    rev_cumsum = np.cumsum(ok[..., ::-1], axis=-1)[..., ::-1]
    is_last  = ok & (rev_cumsum == 1)
    fit_mask = ok & ~is_last

    n_fit = fit_mask.sum(axis=-1)
    w = np.where(fit_mask, 1.0 / np.where(sigma_lam > 0, sigma_lam ** 2, np.inf), 0.0)
    x = bin_centres
    y = np.where(fit_mask, lam, 0.0)

    S0  = w.sum(axis=-1)
    Sx  = (w * x).sum(axis=-1)
    Sxx = (w * x * x).sum(axis=-1)
    Sy  = (w * y).sum(axis=-1)
    Sxy = (w * x * y).sum(axis=-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        delta = S0 * Sxx - Sx * Sx
        slope           = (S0 * Sxy - Sx * Sy) / delta
        intercept       = (Sxx * Sy - Sx * Sxy) / delta
        sigma_slope     = np.sqrt(np.clip(S0 / delta, 0.0, None))
        sigma_intercept = np.sqrt(np.clip(Sxx / delta, 0.0, None))

    good = (n_fit >= min_points) & (delta > 0) & np.isfinite(slope) & np.isfinite(intercept)
    nanlike = np.full_like(intercept, np.nan)
    return (np.where(good, intercept, nanlike), np.where(good, slope, nanlike),
            np.where(good, sigma_intercept, nanlike), np.where(good, sigma_slope, nanlike))


def fixed_slope_rate_grid(occupancy, sigma_occupancy, slope_fixed, valid, bin_centres, min_points=1):
    """Vectorised WLS fit of lambda = -ln(1-occupancy) vs lumi, SLOPE FIXED
    to slope_fixed (noise's own, per cell) -- the fitted intercept is
    exactly lambda_signal (Poisson-superposition background subtraction
    falls out of the regression). occupancy/sigma_occupancy/valid: shape
    (..., N_LUMI_BINS). slope_fixed: shape occupancy.shape[:-1].

    Returns intercept, sigma_intercept, each shape occupancy.shape[:-1].
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        lam       = -np.log(np.clip(1.0 - occupancy, 1e-12, None))
        sigma_lam = sigma_occupancy / np.clip(1.0 - occupancy, 1e-12, None)

    ok = valid & np.isfinite(lam) & np.isfinite(sigma_lam) & (sigma_lam > 0)
    rev_cumsum = np.cumsum(ok[..., ::-1], axis=-1)[..., ::-1]
    is_last  = ok & (rev_cumsum == 1)
    fit_mask = ok & ~is_last

    n_fit = fit_mask.sum(axis=-1)
    w = np.where(fit_mask, 1.0 / np.where(sigma_lam > 0, sigma_lam ** 2, np.inf), 0.0)
    x = bin_centres
    residual = lam - slope_fixed[..., None] * x
    residual = np.where(fit_mask, residual, 0.0)

    S0 = w.sum(axis=-1)
    Sr = (w * residual).sum(axis=-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        intercept       = Sr / S0
        sigma_intercept = np.sqrt(np.clip(1.0 / S0, 0.0, None))

    good = (n_fit >= min_points) & (S0 > 0) & np.isfinite(intercept) & np.isfinite(slope_fixed)
    nanlike = np.full_like(intercept, np.nan)
    return np.where(good, intercept, nanlike), np.where(good, sigma_intercept, nanlike)
