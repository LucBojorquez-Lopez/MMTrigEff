#!/usr/bin/env python3
"""
Brute-force MC validation of toy_efficiency_core.crossing_success_probability
(the analytic, Poisson-rate replacement for generate_crossing_success) --
before trusting it on real data, following this project's established
discipline (see signal_purity_lumi_sweep.py --validate, fake_trigger_rate.py's
scratch validation).

Builds a deliberately NON-uniform synthetic setup (VMM-dependent noise shape
and rate, MMFE8/relBCID-dependent signal shape and rate, all with visible
asymmetry/edge structure so an indexing bug would show up as a real
discrepancy, not get washed out by symmetry) and compares the closed-form
formula against literal per-cell Poisson sampling + uniform-winner-among-
arrivals collision resolution, at several track_channel positions chosen to
exercise every branch of touched_vmms():
  mid-VMM      -- window entirely inside one VMM
  vmm-boundary -- window spans two VMMs, same MMFE8
  mmfe8-boundary -- window spans two VMMs in DIFFERENT MMFE8s (only signal's
                  dist-from-track shape, indexed by mmfe8_home only, needs to
                  handle this correctly -- see module docstring in
                  toy_efficiency_core.py)

Usage: python3 validate_crossing_success_probability.py [--n-trials 500000]
"""

import argparse

import numpy as np

import toy_efficiency_core as core

N_VMM     = 128
N_MMFE8   = 16
N_BC_SLOT = 11
CH_PER_VMM = core.CH_PER_VMM
DIST_LO, DIST_HI = -200, 200
DIST_VALUES = np.arange(DIST_LO, DIST_HI + 1)
N_DIST = len(DIST_VALUES)


def build_synthetic_inputs(seed=12345):
    rng = np.random.default_rng(seed)

    # Noise channel-position shape: edge-spike base (channels 0/63 elevated,
    # matching the real detector's known edge effect) modulated per-VMM so
    # each VMM's shape is visibly different (catches a wrong-VMM-index bug).
    ch = np.arange(CH_PER_VMM)
    base = 1.0 + 3.0 * np.exp(-np.minimum(ch, CH_PER_VMM - 1 - ch) / 3.0)
    noise_ch_pmf = np.empty((N_VMM, CH_PER_VMM))
    for v in range(N_VMM):
        modulation = 1.0 + 0.4 * np.sin(v * 0.37 + ch * 0.05)
        shape = base * modulation
        noise_ch_pmf[v] = shape / shape.sum()

    # Noise rate: intercept/slope per (VMM, relBCID), chosen so
    # intercept + slope*target_lumi lands in a realistic few-percent range.
    vv, rr = np.meshgrid(np.arange(N_VMM), np.arange(N_BC_SLOT), indexing="ij")
    noise_intercept = 0.01 + 0.008 * (1.0 + np.sin(vv * 0.29 + rr * 0.51))
    noise_slope     = (2.0e-7) * (1.0 + 0.5 * np.cos(vv * 0.13 - rr * 0.71))

    # Signal: per-(MMFE8, relBCID) aggregate rate, non-uniform.
    mm, rr2 = np.meshgrid(np.arange(N_MMFE8), np.arange(N_BC_SLOT), indexing="ij")
    signal_lambda = 0.015 + 0.02 * (1.0 + np.sin(mm * 0.6 + rr2 * 0.4)) / 2.0

    # Signal dist-from-track shape: peaked at 0, asymmetric (mean slightly
    # negative, matching the real "signed dist asymmetry" finding), per
    # (MMFE8, relBCID) modulation.
    signal_dist_pmf = np.empty((N_MMFE8, N_BC_SLOT, N_DIST))
    for m in range(N_MMFE8):
        for r in range(N_BC_SLOT):
            centre = -3.0 - 0.2 * m
            width  = 12.0 + 0.3 * r
            shape  = np.exp(-np.abs(DIST_VALUES - centre) / width)
            shape *= (1.0 + 0.15 * np.sin(m * 0.8 + r * 0.3 + DIST_VALUES * 0.02))
            shape  = np.clip(shape, 0.0, None)
            signal_dist_pmf[m, r] = shape / shape.sum()

    return (noise_intercept, noise_slope, noise_ch_pmf,
            signal_lambda, signal_dist_pmf, DIST_VALUES)


def brute_force_mc(mmfe8_home, track_channel, target_lumi,
                    noise_intercept, noise_slope, noise_ch_pmf,
                    signal_lambda, signal_dist_pmf, dist_values,
                    n_trials, rng, window=core.CHANNEL_WINDOW):
    vmms = core.touched_vmms(track_channel, window)
    lo_win, hi_win = track_channel - window, track_channel + window

    # Precompute, per touched VMM/relBCID: lambda_noise, lambda_signal_vmm,
    # and the RENORMALIZED conditional dist shape for signal candidates that
    # land in this VMM (Poisson-thinning: draw the thinned count, then draw
    # positions from the properly-renormalized restricted shape -- exactly
    # equivalent to drawing from the full shape and discarding, just faster).
    cell_info = []
    for vmm in vmms:
        vmm_lo, vmm_hi = vmm * CH_PER_VMM, vmm * CH_PER_VMM + CH_PER_VMM - 1
        d_lo, d_hi = vmm_lo - track_channel, vmm_hi - track_channel
        mask_vmm = (dist_values >= d_lo) & (dist_values <= d_hi)
        for r in range(N_BC_SLOT):
            lam_noise = max(0.0, noise_intercept[vmm, r] + noise_slope[vmm, r] * target_lumi)
            pmf_r = signal_dist_pmf[mmfe8_home, r]
            f_vmm = pmf_r[mask_vmm].sum()
            lam_signal_vmm = signal_lambda[mmfe8_home, r] * f_vmm
            cond_pmf = pmf_r[mask_vmm] / f_vmm if f_vmm > 0 else None
            cond_dist_vals = dist_values[mask_vmm]
            cell_info.append((vmm, r, lam_noise, lam_signal_vmm, cond_pmf, cond_dist_vals))

    n_success = 0
    for _ in range(n_trials):
        success = False
        for (vmm, r, lam_noise, lam_signal_vmm, cond_pmf, cond_dist_vals) in cell_info:
            candidates = []
            k_noise = rng.poisson(lam_noise)
            if k_noise > 0:
                chs = core.sample_1d(noise_ch_pmf[vmm], np.arange(CH_PER_VMM), rng, k_noise)
                candidates.extend(int(vmm * CH_PER_VMM + c) for c in chs)
            k_signal = rng.poisson(lam_signal_vmm) if cond_pmf is not None else 0
            if k_signal > 0:
                dists = core.sample_1d(cond_pmf, cond_dist_vals, rng, k_signal)
                candidates.extend(int(track_channel + d) for d in dists)
            if not candidates:
                continue
            winner = candidates[0] if len(candidates) == 1 else candidates[rng.integers(0, len(candidates))]
            if lo_win <= winner <= hi_win:
                success = True
                break
        if success:
            n_success += 1

    p = n_success / n_trials
    sem = np.sqrt(p * (1 - p) / n_trials)
    return p, sem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=500_000)
    args = ap.parse_args()

    inputs = build_synthetic_inputs()
    (noise_intercept, noise_slope, noise_ch_pmf,
     signal_lambda, signal_dist_pmf, dist_values) = inputs
    target_lumi = 50000.0

    test_cases = [
        ("mid-VMM",           5,  5 * 512 + 3 * 64 + 32),   # dead center of a VMM
        ("vmm-boundary",      5,  5 * 512 + 3 * 64 + 1),    # 1 channel from a VMM edge, same MMFE8
        ("mmfe8-boundary-lo", 5,  5 * 512 + 1),              # near the FIRST VMM's low edge of MMFE8 5
        ("mmfe8-boundary-hi", 5,  5 * 512 + 511 - 1),        # near the LAST VMM's high edge of MMFE8 5
    ]

    print(f"{'case':<20} {'closed-form':>12} {'MC':>10} {'MC SEM':>9} {'diff/SEM':>9}  touched_vmms")
    rng = np.random.default_rng(999)
    all_ok = True
    for name, mmfe8_home, track_channel in test_cases:
        p_analytic = core.crossing_success_probability(
            mmfe8_home, track_channel, target_lumi,
            noise_intercept, noise_slope, noise_ch_pmf,
            signal_lambda, signal_dist_pmf, dist_values)
        p_mc, sem_mc = brute_force_mc(
            mmfe8_home, track_channel, target_lumi,
            noise_intercept, noise_slope, noise_ch_pmf,
            signal_lambda, signal_dist_pmf, dist_values,
            args.n_trials, rng)
        vmms = core.touched_vmms(track_channel)
        n_sigma = abs(p_analytic - p_mc) / sem_mc if sem_mc > 0 else float("nan")
        ok = n_sigma < 4.0
        all_ok &= ok
        flag = "" if ok else "  <-- MISMATCH"
        print(f"{name:<20} {p_analytic:12.6f} {p_mc:10.6f} {sem_mc:9.6f} {n_sigma:9.2f}  {vmms}{flag}")

    print()
    print("ALL CASES CONSISTENT (within 4 sigma)" if all_ok else "SOME CASES INCONSISTENT -- investigate before trusting the formula")


if __name__ == "__main__":
    main()
