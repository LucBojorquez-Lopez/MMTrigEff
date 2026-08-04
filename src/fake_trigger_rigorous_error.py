#!/usr/bin/env python3
"""
Rigorous error bars for fake_trigger_rate_vs_lumi.png: propagates the noise
WLS fit's OWN parameter uncertainty (sigma_intercept/sigma_slope, already
sitting in real_grids_v2.npz but never used downstream) into the aggregate
fake-trigger rate, via a shared-per-universe grid perturbation -- the same
design already used for the trigger-efficiency toy MC's
dropoff_rigorous_error.py, and for the same reason: crossings sharing the
same (VMM, relBCID) cell have CORRELATED fit-uncertainty errors, so an
independent per-crossing/per-muon propagation would undercount the true
aggregate uncertainty (see project memory, "Q7" and the c_v vs c_v^2
mistake already found once elsewhere in this project).

For each of N_UNIVERSES: draw ONE perturbed noise (intercept, slope) grid
(one Normal(0,1) draw per (sector,layer,VMM,relBCID) cell, shared by every
crossing that touches that cell this universe), recompute the mean
per-muon fake-trigger probability under that universe, using EVERY real
muon's crossing list from diag_fake_trigger_crossings.py's merged output.
The std across universes is the fit-parameter-uncertainty contribution;
combined in quadrature with the existing muon-sample SEM (already computed
in fake_trigger_rate.py's own output) for the total error bar.

Fully vectorised (no per-muon or per-crossing Python loop):
  - each crossing touches 1 or 2 VMMs (window=16 < 64-channel VMM width);
    the window-overlap fraction per touched VMM depends only on the
    (fixed) channel-position shape, so it's precomputed ONCE via a
    cumulative-sum lookup, reused across every universe.
  - per universe, the per-crossing "survives" probability is computed via
    array indexing into the perturbed grid (no explicit loop over
    crossings).
  - the up to 16 per-crossing probabilities combine into P(score>=4) via a
    Poisson-binomial DP vectorised across ALL muons simultaneously (the DP
    loop is only over crossing POSITION 0..15, each step a simple array op
    on all muons at once -- not a loop over muons).

Validated against the scalar core.crossing_success_probability /
fake_trigger_rate.crossing_fake_hit_prob on a random sample before trusting
this on the full dataset -- see --validate.

Usage:
  python3 fake_trigger_rigorous_error.py --crossings-path <merged diag_fake_trigger_crossings output> \\
      --grids-path real_grids_v2.npz --lumis 20000,50000,75000 --n-universes 150
  python3 fake_trigger_rigorous_error.py --validate
"""

import argparse
import os

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)

import toy_efficiency_core as core
import fake_trigger_rate as ftr

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

N_VMM     = 128
N_BC_SLOT = 11
CH_PER_VMM = core.CH_PER_VMM
CH_PER_LAYER = core.CH_PER_LAYER
CHANNEL_WINDOW = core.CHANNEL_WINDOW   # 16
SCORE_THRESHOLD = 4
MAX_CROSSINGS = 16

DEFAULT_LUMIS = [20000.0, 50000.0, 75000.0]
DEFAULT_N_UNIVERSES = 150


# ── Load real muon crossings (padded arrays) ────────────────────────────────

def load_crossings(path, max_crossings=MAX_CROSSINGS):
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie():
        raise RuntimeError(f"cannot open {path}")
    t = f.Get("crossings")
    n_muons = t.GetEntries()
    print(f"  loading {n_muons:,} muons from {path} …", flush=True)

    eta      = np.empty(n_muons, dtype=np.float32)
    n_cross  = np.empty(n_muons, dtype=np.int32)
    storage  = np.zeros((n_muons, max_crossings), dtype=np.int16)
    layer    = np.zeros((n_muons, max_crossings), dtype=np.int16)
    vmm      = np.zeros((n_muons, max_crossings), dtype=np.int16)
    channel  = np.zeros((n_muons, max_crossings), dtype=np.int32)

    for i, entry in enumerate(t):
        if i % 500000 == 0:
            print(f"    {i:,}/{n_muons:,}", end="\r", flush=True)
        eta[i] = entry.eta
        n = min(int(entry.n_crossings), max_crossings)
        n_cross[i] = n
        if n > 0:
            storage[i, :n] = list(entry.storage)[:n]
            layer[i, :n]   = list(entry.layer)[:n]
            vmm[i, :n]     = list(entry.vmm)[:n]
            channel[i, :n] = list(entry.channel)[:n]
    print()
    f.Close()
    return eta, n_cross, storage, layer, vmm, channel


# ── Precompute the (universe-independent) window-overlap geometry ──────────

def precompute_window_geometry(storage, layer, vmm, channel, n_cross, noise_ch_pmf):
    """For every real crossing (flattened across all muons), returns the 1
    or 2 (crossing_row, vmm_touched, f_win) contributions -- f_win depends
    only on the fixed channel-position shape, reused across every universe.
    Returns flat arrays: row_idx (index into the flattened muon-crossing
    array), storage_flat, layer_flat, vmm_touched, f_win.
    """
    n_muons, max_c = storage.shape
    valid = np.arange(max_c)[None, :] < n_cross[:, None]   # (n_muons, max_c)
    row_id = np.arange(n_muons * max_c, dtype=np.int32).reshape(n_muons, max_c)

    # int32 throughout -- values are all small (storage<32, layer<9, vmm<128,
    # row < n_muons*max_c which comfortably fits int32) and there are
    # ~30-50M of them, so halving from int64 meaningfully cuts peak memory.
    ch = channel[valid].astype(np.int32)
    st = storage[valid].astype(np.int32)
    ly = layer[valid].astype(np.int32)
    row = row_id[valid]

    lo_win = np.clip(ch - CHANNEL_WINDOW, 0, CH_PER_LAYER - 1)
    hi_win = np.clip(ch + CHANNEL_WINDOW, 0, CH_PER_LAYER - 1)
    vmm1 = (lo_win // CH_PER_VMM).astype(np.int32)
    vmm2 = (hi_win // CH_PER_VMM).astype(np.int32)

    # cumulative sum lookup for window-overlap mass within a VMM's own 64 channels
    cum = np.concatenate([np.zeros((N_VMM, 1)), np.cumsum(noise_ch_pmf, axis=1)], axis=1).astype(np.float32)  # (128,65)

    def f_win_for(vmm_arr):
        vmm_lo_abs = vmm_arr * CH_PER_VMM
        vmm_hi_abs = vmm_lo_abs + CH_PER_VMM - 1
        local_lo = np.clip(lo_win - vmm_lo_abs, 0, CH_PER_VMM - 1)
        local_hi = np.clip(hi_win - vmm_lo_abs, -1, CH_PER_VMM - 1)
        overlap = (local_hi >= local_lo) & (lo_win <= vmm_hi_abs) & (hi_win >= vmm_lo_abs)
        f = cum[vmm_arr, np.clip(local_hi + 1, 0, CH_PER_VMM)] - cum[vmm_arr, local_lo]
        return np.where(overlap, f, 0.0).astype(np.float32)

    f1 = f_win_for(vmm1)
    two_vmm = vmm2 != vmm1
    f2 = np.where(two_vmm, f_win_for(vmm2), 0.0).astype(np.float32)

    # stack the (up to) two contributions per crossing into one flat table
    row_out   = np.concatenate([row, row[two_vmm]])
    storage_out = np.concatenate([st, st[two_vmm]])
    layer_out   = np.concatenate([ly, ly[two_vmm]])
    vmm_out     = np.concatenate([vmm1, vmm2[two_vmm]])
    fwin_out    = np.concatenate([f1, f2[two_vmm]])

    return row_out, storage_out, layer_out, vmm_out, fwin_out, n_muons, max_c


def crossing_prob_from_grid(row_out, storage_out, layer_out, vmm_out, fwin_out,
                            n_rows_total, noise_intercept, noise_slope, target_lumi):
    """P(crossing succeeds), one value per flattened muon-crossing slot
    (n_rows_total = n_muons*max_c, most unused/padded slots stay at 0),
    given a (possibly perturbed) noise grid. Vectorised across every real
    crossing at once, using log-space accumulation for the per-crossing
    product over its 1-2 touched VMMs. Loops over the 11 relBCID slots
    (not vectorised into a 2nd array axis) deliberately -- with ~30-50M
    (crossing, touched-VMM) rows, a single (n_rows, 11) float64 array is
    several GB; looping keeps peak memory to O(n_rows) instead of
    O(n_rows * N_BC_SLOT)."""
    log_no_hit_contrib = np.zeros(len(row_out), dtype=np.float64)
    for r in range(noise_intercept.shape[-1]):
        # index with a SCALAR r (not a slice) so each gather is only
        # (n_rows,), not (n_rows, N_BC_SLOT) -- see docstring above.
        lam = np.clip(noise_intercept[storage_out, layer_out - 1, vmm_out, r]
                     + noise_slope[storage_out, layer_out - 1, vmm_out, r] * target_lumi, 0.0, None)
        p_cell = (1.0 - np.exp(-lam)) * fwin_out
        log_no_hit_contrib += np.log(np.clip(1.0 - p_cell, 1e-300, None))

    log_prob_no_hit = np.zeros(n_rows_total)
    np.add.at(log_prob_no_hit, row_out, log_no_hit_contrib)
    return 1.0 - np.exp(log_prob_no_hit)


def poisson_binomial_ge_k_vectorised(p_per_crossing, k=SCORE_THRESHOLD):
    """p_per_crossing: (n_muons, max_c), padded slots MUST be exactly 0
    (a p=0 "crossing" never fires, contributes nothing -- exact, not an
    approximation). Returns P(score>=k) per muon, shape (n_muons,)."""
    n_muons, max_c = p_per_crossing.shape
    dp = np.zeros((n_muons, k), dtype=np.float64)
    dp[:, 0] = 1.0
    for j in range(max_c):
        p = p_per_crossing[:, j]
        new_dp = dp * (1.0 - p[:, None])
        new_dp[:, 1:] += dp[:, :-1] * p[:, None]
        dp = new_dp
    return 1.0 - dp.sum(axis=1)


def run_universes(crossings_path, grids_path, lumis, n_universes, rng_seed=0):
    print("Loading real muon crossings …")
    eta, n_cross, storage, layer, vmm, channel = load_crossings(crossings_path)
    n_muons, max_c = storage.shape
    pos_mask = eta > 0

    print("Loading real grids …")
    d = np.load(grids_path)
    noise_intercept, noise_slope = d["noise_intercept"], d["noise_slope"]
    noise_sigma_intercept, noise_sigma_slope = d["noise_sigma_intercept"], d["noise_sigma_slope"]
    noise_ch_pmf = d["noise_ch_pmf"]

    print("Precomputing window-overlap geometry (universe-independent) …")
    row_out, storage_out, layer_out, vmm_out, fwin_out, n_muons_chk, max_c_chk = \
        precompute_window_geometry(storage, layer, vmm, channel, n_cross, noise_ch_pmf)
    n_rows_total = n_muons * max_c
    print(f"  {len(row_out):,} (crossing, touched-VMM) rows from {n_rows_total:,} muon-crossing slots")

    # sigma is NaN wherever the fit itself is NaN -- treat as 0 extra
    # perturbation there (already-uncalibrated cells stay excluded the same
    # way the point-estimate calculation excludes them: lambda floored at 0
    # is what a NaN intercept/slope would do downstream anyway once
    # sigma=0 removes the perturbation term).
    sig_icpt = np.nan_to_num(noise_sigma_intercept, nan=0.0)
    sig_slope = np.nan_to_num(noise_sigma_slope, nan=0.0)
    icpt0 = np.nan_to_num(noise_intercept, nan=0.0)
    slope0 = np.nan_to_num(noise_slope, nan=0.0)

    rng = np.random.default_rng(rng_seed)
    results = {lumi: {"a": [], "c": []} for lumi in lumis}

    for u in range(n_universes):
        eps_icpt = rng.standard_normal(icpt0.shape)
        eps_slope = rng.standard_normal(slope0.shape)
        icpt_pert = icpt0 + eps_icpt * sig_icpt
        slope_pert = slope0 + eps_slope * sig_slope

        for lumi in lumis:
            p_flat = crossing_prob_from_grid(row_out, storage_out, layer_out, vmm_out, fwin_out,
                                             n_rows_total, icpt_pert, slope_pert, lumi)
            p_per_crossing = p_flat.reshape(n_muons, max_c)
            p_fake = poisson_binomial_ge_k_vectorised(p_per_crossing, SCORE_THRESHOLD)
            results[lumi]["a"].append(p_fake[pos_mask].mean())
            results[lumi]["c"].append(p_fake[~pos_mask].mean())
        print(f"  universe {u+1}/{n_universes} done", end="\r", flush=True)
    print()

    out = {}
    for lumi in lumis:
        out[lumi] = {"a": np.array(results[lumi]["a"]), "c": np.array(results[lumi]["c"])}
        a, c = out[lumi]["a"], out[lumi]["c"]
        print(f"lumi {lumi:.0f}: A-side {100*a.mean():.4f}% +- {100*a.std(ddof=1):.4f}% (fit-param only, "
              f"this job's {n_universes} universes)   C-side {100*c.mean():.4f}% +- {100*c.std(ddof=1):.4f}%")
    return out


def validate():
    """Cross-check the vectorised formula against the scalar
    fake_trigger_rate.crossing_fake_hit_prob on a random sample of
    synthetic crossings before trusting it on real data."""
    rng = np.random.default_rng(123)
    N_MMFE8 = 16
    noise_intercept = 0.01 + 0.02 * rng.random((32, 8, N_VMM, N_BC_SLOT))
    noise_slope = 1e-7 * (1.0 + rng.random((32, 8, N_VMM, N_BC_SLOT)))
    ch = np.arange(CH_PER_VMM)
    noise_ch_pmf = np.empty((N_VMM, CH_PER_VMM))
    for v in range(N_VMM):
        shape = 1.0 + 3.0 * np.exp(-np.minimum(ch, CH_PER_VMM - 1 - ch) / 3.0) * (1 + 0.3 * np.sin(v))
        noise_ch_pmf[v] = shape / shape.sum()
    dist_values = np.arange(-200, 201)
    zero_sig = np.zeros((N_MMFE8, N_BC_SLOT))
    zero_dist = np.zeros((N_MMFE8, N_BC_SLOT, len(dist_values)))

    n_test = 500
    storage = rng.integers(0, 32, n_test)
    layer = rng.integers(1, 9, n_test)
    channel = rng.integers(0, CH_PER_LAYER, n_test)
    vmm_arr = channel // CH_PER_VMM
    lumi = 50000.0

    scalar_p = np.array([
        ftr.crossing_fake_hit_prob(int(channel[i]) // 512, int(channel[i]), lumi,
                                   noise_intercept[storage[i], layer[i] - 1],
                                   noise_slope[storage[i], layer[i] - 1], noise_ch_pmf,
                                   zero_sig, zero_dist, dist_values)
        for i in range(n_test)
    ])

    n_cross = np.ones(n_test, dtype=np.int32)
    storage2 = storage.reshape(-1, 1); layer2 = layer.reshape(-1, 1)
    vmm2 = vmm_arr.reshape(-1, 1); channel2 = channel.reshape(-1, 1)
    row_out, st_out, ly_out, vmm_out, fwin_out, n_muons, max_c = \
        precompute_window_geometry(storage2, layer2, vmm2, channel2, n_cross, noise_ch_pmf)
    vec_p = crossing_prob_from_grid(row_out, st_out, ly_out, vmm_out, fwin_out,
                                    n_test * 1, noise_intercept, noise_slope, lumi)

    diff = np.abs(scalar_p - vec_p)
    print(f"max |scalar - vectorised| over {n_test} random crossings: {diff.max():.3e}")
    print(f"mean |scalar - vectorised|: {diff.mean():.3e}")
    # threshold relaxed from 1e-9: fwin_out/cum are float32 (memory-motivated,
    # see precompute_window_geometry docstring), which caps precision at
    # ~1e-7 -- utterly negligible next to real statistical uncertainty, but
    # loosen the test accordingly rather than chasing float32 rounding.
    print("PASS" if diff.max() < 1e-6 else "FAIL -- investigate before trusting the vectorised code")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crossings-path", default=os.path.join(EOS_DATA_DIR, "diag_fake_trigger_crossings_516999.root"))
    ap.add_argument("--grids-path", default=os.path.join(COATTO_DIR, "real_grids_v2.npz"))
    ap.add_argument("--lumis", default=",".join(str(int(l)) for l in DEFAULT_LUMIS))
    ap.add_argument("--n-universes", type=int, default=DEFAULT_N_UNIVERSES,
                    help="universes drawn by THIS job/process (a full run splits "
                         "DEFAULT_N_UNIVERSES=150 across several jobs with disjoint "
                         "--seed-offset, then merge_fake_trigger_rigorous_error.py "
                         "concatenates their raw per-universe draws before taking mean/std)")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="RNG seed for this job's universes -- give each split job a "
                         "distinct offset so no two jobs draw the same universes")
    ap.add_argument("--out", default=os.path.join(COATTO_DIR, "fake_trigger_rigorous_error_516999.npz"))
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()

    if args.validate:
        validate()
        return

    lumis = [float(x) for x in args.lumis.split(",")]
    out = run_universes(args.crossings_path, args.grids_path, lumis, args.n_universes,
                        rng_seed=args.seed_offset)
    np.savez(args.out,
            lumis=lumis,
            a_raw=np.stack([out[l]["a"] for l in lumis], axis=0),
            c_raw=np.stack([out[l]["c"] for l in lumis], axis=0))
    print(f"Saved {args.out}  ({args.n_universes} raw universes, seed offset {args.seed_offset})")


if __name__ == "__main__":
    main()
