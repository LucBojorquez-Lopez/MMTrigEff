#!/usr/bin/env python3
"""
Rigorous error bars for Stage 1's sigma_p_hat: propagates the noise AND
signal WLS fits' OWN parameter uncertainty (sigma_intercept/sigma_slope/
sigma_lambda, already sitting in real_grids_v2.npz but never used
downstream) into the aggregate per-(sector,layer,VMM) and per-(sector,
layer,eta_block) success probability, via the same shared-per-universe
grid-perturbation design as dropoff_rigorous_error.py and
fake_trigger_rigorous_error.py (see project memory, "Q7"): crossings
sharing the same underlying fitted cell have CORRELATED fit-uncertainty
errors, so an independent per-crossing propagation would undercount the
true aggregate uncertainty.

For each of N_UNIVERSES: draw ONE perturbed noise (intercept, slope) grid
AND ONE perturbed signal (lambda) grid (Normal(0,1) draws scaled by each
cell's own fitted sigma, shared by every crossing touching that cell this
universe), recompute EVERY real crossing's success probability under that
universe (using diag_stage1_crossings.py's saved crossing geometry), and
aggregate the mean per (sector,layer,VMM) and (sector,layer,eta_block)
cell. The std across universes is the fit-parameter-uncertainty
contribution to sigma_p_hat; combine in quadrature with the crossing-
spread sigma already available from Stage 1's own h_num_sq_vmm/h_num_sq_eta
for the total (see stage1_add_rigorous_sigma.py).

Fully vectorised (no per-crossing Python loop), extending
fake_trigger_rigorous_error.py's window-geometry precompute (noise's
channel-position cumulative-sum lookup, universe-independent) with an
analogous SIGNAL-side lookup: signal's dist-from-track shape is indexed by
the crossing's own home MMFE8 (not by whichever VMM is touched -- dist is
already track-relative) and by relBCID, so a (N_MMFE8, N_DIST+1)
cumulative-sum table PER relBCID slot gives the signal mass in any dist
sub-range the same way the noise table does for channel sub-ranges.

Validated against the scalar core.crossing_success_probability before
trusting on real data -- see --validate.

Usage:
  python3 stage1_rigorous_error.py --crossings-path diag_stage1_crossings_516999.root \\
      --grids-path real_grids_v2.npz --lumi-mode target --target-lumi 20000 --n-universes 150 \\
      --out stage1_rigorous_error_516999_lumi20000.npz
  python3 stage1_rigorous_error.py --lumi-mode own ...   # uses each crossing's own saved lumi
  python3 stage1_rigorous_error.py --validate
"""

import argparse
import os

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)

import toy_efficiency_core as core

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

N_SECTORS = 32
N_LAYERS  = 8
N_VMM     = 128
N_MMFE8   = 16
N_BC_SLOT = 11
N_ETA_BLOCKS = 14
CH_PER_VMM   = core.CH_PER_VMM
CH_PER_LAYER = core.CH_PER_LAYER
CHANNEL_WINDOW = core.CHANNEL_WINDOW   # 16

DEFAULT_N_UNIVERSES = 150


# ── Load real crossings ─────────────────────────────────────────────────────

def load_crossings(path):
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie():
        raise RuntimeError(f"cannot open {path}")
    t = f.Get("crossings")
    n = t.GetEntries()
    print(f"  loading {n:,} crossings from {path} …", flush=True)

    storage = np.empty(n, dtype=np.int32)
    layer   = np.empty(n, dtype=np.int32)
    channel = np.empty(n, dtype=np.int32)
    eta_blk = np.empty(n, dtype=np.int32)
    lumi    = np.empty(n, dtype=np.float32)

    for i, entry in enumerate(t):
        if i % 2000000 == 0:
            print(f"    {i:,}/{n:,}", end="\r", flush=True)
        storage[i] = entry.storage
        layer[i]   = entry.layer
        channel[i] = entry.channel
        eta_blk[i] = entry.eta_block
        lumi[i]    = entry.lumi
    print()
    f.Close()
    return storage, layer, channel, eta_blk, lumi


# ── Precompute the (universe-independent) window-overlap geometry ──────────

def build_signal_shape_cache(signal_dist_pmf):
    """signal_dist_pmf: (N_MMFE8, N_BC_SLOT, N_DIST). Returns a list (one
    per relBCID slot) of (N_MMFE8, N_DIST+1) cumulative-sum arrays, used for
    the dist-range mass lookups below -- universe-independent (shape only),
    built once and reused for every universe/lumi."""
    return [np.concatenate([np.zeros((N_MMFE8, 1)), np.cumsum(signal_dist_pmf[:, r, :], axis=1)],
                           axis=1).astype(np.float32)
            for r in range(signal_dist_pmf.shape[1])]


def precompute_geometry(storage, layer, channel, noise_ch_pmf, dist_values):
    """Extends fake_trigger_rigorous_error.py's noise-only precompute with
    the signal side. Returns, per (crossing, touched-VMM) row: row index
    (back into the original crossing array), storage, layer, vmm (for noise
    lookup), mmfe8_home (for signal lookup), f_noise_win (noise's window-
    overlap mass, shape-only), and dist-range index bounds for the signal
    cumsum lookup (vmm-range and window-range) -- all universe- and
    relBCID-independent; only the per-r signal RATE varies later."""
    n = len(storage)
    ch = channel.astype(np.int32)
    st = storage.astype(np.int32)
    ly = layer.astype(np.int32)
    mmfe8_home = (ch // (8 * CH_PER_VMM)).astype(np.int32)
    row = np.arange(n, dtype=np.int32)

    lo_win = np.clip(ch - CHANNEL_WINDOW, 0, CH_PER_LAYER - 1)
    hi_win = np.clip(ch + CHANNEL_WINDOW, 0, CH_PER_LAYER - 1)
    vmm1 = (lo_win // CH_PER_VMM).astype(np.int32)
    vmm2 = (hi_win // CH_PER_VMM).astype(np.int32)

    cum_noise = np.concatenate([np.zeros((N_VMM, 1)), np.cumsum(noise_ch_pmf, axis=1)], axis=1).astype(np.float32)

    dist_lo_val = int(dist_values[0])
    n_dist = len(dist_values)

    def build(vmm_arr):
        vmm_lo_abs = vmm_arr * CH_PER_VMM
        vmm_hi_abs = vmm_lo_abs + CH_PER_VMM - 1
        # noise: local channel-within-VMM bounds
        local_lo = np.clip(lo_win - vmm_lo_abs, 0, CH_PER_VMM - 1)
        local_hi = np.clip(hi_win - vmm_lo_abs, -1, CH_PER_VMM - 1)
        overlap  = (local_hi >= local_lo) & (lo_win <= vmm_hi_abs) & (hi_win >= vmm_lo_abs)
        f_noise  = np.where(overlap, cum_noise[vmm_arr, np.clip(local_hi + 1, 0, CH_PER_VMM)]
                                    - cum_noise[vmm_arr, local_lo], 0.0).astype(np.float32)

        # signal: dist-from-track bounds for this VMM's own 64-channel span,
        # and for the window intersected with that span -- both relative to ch
        d_lo = vmm_lo_abs - ch
        d_hi = vmm_hi_abs - ch
        d_win_lo = np.maximum(d_lo, lo_win - ch)
        d_win_hi = np.minimum(d_hi, hi_win - ch)

        idx_lo        = np.clip(d_lo - dist_lo_val, 0, n_dist)
        idx_hi_p1     = np.clip(d_hi - dist_lo_val + 1, 0, n_dist)
        idx_win_lo    = np.clip(d_win_lo - dist_lo_val, 0, n_dist)
        idx_win_hi_p1 = np.clip(d_win_hi - dist_lo_val + 1, 0, n_dist)
        win_overlap   = d_win_hi >= d_win_lo

        return (f_noise, idx_lo.astype(np.int32), idx_hi_p1.astype(np.int32),
                np.where(win_overlap, idx_win_lo, 0).astype(np.int32),
                np.where(win_overlap, idx_win_hi_p1, 0).astype(np.int32), win_overlap)

    f_noise1, ilo1, ihi1, iwlo1, iwhi1, wov1 = build(vmm1)
    two_vmm = vmm2 != vmm1
    f_noise2, ilo2, ihi2, iwlo2, iwhi2, wov2 = build(vmm2)

    sel = two_vmm
    row_out         = np.concatenate([row, row[sel]])
    storage_out     = np.concatenate([st, st[sel]])
    layer_out       = np.concatenate([ly, ly[sel]])
    vmm_out         = np.concatenate([vmm1, vmm2[sel]])
    mmfe8_home_out  = np.concatenate([mmfe8_home, mmfe8_home[sel]])
    f_noise_out     = np.concatenate([f_noise1, f_noise2[sel]])
    idx_lo_out      = np.concatenate([ilo1, ilo2[sel]])
    idx_hi_out      = np.concatenate([ihi1, ihi2[sel]])
    idx_wlo_out     = np.concatenate([iwlo1, iwlo2[sel]])
    idx_whi_out     = np.concatenate([iwhi1, iwhi2[sel]])
    win_overlap_out = np.concatenate([wov1, wov2[sel]])

    return {"row": row_out, "storage": storage_out, "layer": layer_out, "vmm": vmm_out,
            "mmfe8_home": mmfe8_home_out, "f_noise_win": f_noise_out,
            "idx_lo": idx_lo_out, "idx_hi": idx_hi_out,
            "idx_wlo": idx_wlo_out, "idx_whi": idx_whi_out,
            "win_overlap": win_overlap_out, "n_crossings": n}


def crossing_prob_from_grids(geom, noise_intercept, noise_slope, signal_lambda,
                             signal_dist_cache, target_lumi):
    """target_lumi: scalar (fixed target-lumi mode) OR (n_crossings,) array
    (own-lumi mode, one value per ORIGINAL crossing -- gathered per row
    below). Returns P(success), one value per ORIGINAL crossing."""
    row = geom["row"]; storage = geom["storage"]; layer = geom["layer"]; vmm = geom["vmm"]
    mmfe8_home = geom["mmfe8_home"]; f_noise_win = geom["f_noise_win"]
    idx_lo = geom["idx_lo"]; idx_hi = geom["idx_hi"]
    idx_wlo = geom["idx_wlo"]; idx_whi = geom["idx_whi"]
    win_overlap = geom["win_overlap"]; n_crossings = geom["n_crossings"]

    L = target_lumi[row] if np.ndim(target_lumi) > 0 else target_lumi

    log_no_hit_contrib = np.zeros(len(row), dtype=np.float64)
    for r in range(N_BC_SLOT):
        lam_noise = np.clip(noise_intercept[storage, layer - 1, vmm, r]
                            + noise_slope[storage, layer - 1, vmm, r] * L, 0.0, None)

        cum_r = signal_dist_cache[r]   # (N_MMFE8, N_DIST+1)
        f_signal_vmm = cum_r[mmfe8_home, idx_hi] - cum_r[mmfe8_home, idx_lo]
        f_signal_win = np.where(win_overlap, cum_r[mmfe8_home, idx_whi] - cum_r[mmfe8_home, idx_wlo], 0.0)

        lam_signal_agg = signal_lambda[storage, layer - 1, mmfe8_home, r]
        lam_signal_vmm = lam_signal_agg * f_signal_vmm
        lam_total = lam_noise + lam_signal_vmm

        mu_win = lam_noise * f_noise_win + lam_signal_agg * f_signal_win
        with np.errstate(divide="ignore", invalid="ignore"):
            q_c = np.where(lam_total > 0, mu_win / lam_total, 0.0)
        p_cell = (1.0 - np.exp(-lam_total)) * q_c
        log_no_hit_contrib += np.log(np.clip(1.0 - p_cell, 1e-300, None))

    log_prob_no_hit = np.zeros(n_crossings)
    np.add.at(log_prob_no_hit, row, log_no_hit_contrib)
    return 1.0 - np.exp(log_prob_no_hit)


def aggregate_mean(values, storage, layer, group_idx, n_groups_per_sl):
    """mean of `values` per (storage, layer, group_idx) cell, group_idx
    being VMM (0-127) or eta_block (0-13). Returns a flat array shaped
    (N_SECTORS*N_LAYERS*n_groups_per_sl,), reshape by the caller."""
    key = (storage * N_LAYERS + (layer - 1)) * n_groups_per_sl + group_idx
    n_cells = N_SECTORS * N_LAYERS * n_groups_per_sl
    sums = np.zeros(n_cells)
    counts = np.zeros(n_cells)
    np.add.at(sums, key, values)
    np.add.at(counts, key, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(counts > 0, sums / counts, np.nan)
    return mean.reshape(N_SECTORS, N_LAYERS, n_groups_per_sl)


def load_everything(crossings_path, grids_path):
    """Loads crossings + grids + the universe-INDEPENDENT geometry
    precompute ONCE -- reused across as many lumi_mode/target_lumi runs as
    needed (loading ~30M crossings via a per-entry ROOT loop dominates the
    runtime, so this is worth sharing rather than repeating per lumi)."""
    print("Loading real crossings …")
    storage, layer, channel, eta_blk, lumi_saved = load_crossings(crossings_path)
    vmm_of = channel // CH_PER_VMM

    print("Loading real grids …")
    d = np.load(grids_path)
    noise_intercept, noise_slope = d["noise_intercept"], d["noise_slope"]
    noise_sigma_intercept, noise_sigma_slope = d["noise_sigma_intercept"], d["noise_sigma_slope"]
    noise_ch_pmf = d["noise_ch_pmf"]
    signal_lambda, signal_sigma_lambda = d["signal_lambda"], d["signal_sigma_lambda"]
    signal_dist_pmf, dist_values = d["signal_dist_pmf"], d["dist_values"]

    print("Precomputing window-overlap geometry (universe-independent) …")
    geom = precompute_geometry(storage, layer, channel, noise_ch_pmf, dist_values)
    signal_dist_cache = build_signal_shape_cache(signal_dist_pmf)
    print(f"  {len(geom['row']):,} (crossing, touched-VMM) rows from {geom['n_crossings']:,} crossings")

    return {
        "storage": storage, "layer": layer, "vmm_of": vmm_of, "eta_blk": eta_blk, "lumi_saved": lumi_saved,
        "geom": geom, "signal_dist_cache": signal_dist_cache,
        "icpt0": np.nan_to_num(noise_intercept, nan=0.0), "slope0": np.nan_to_num(noise_slope, nan=0.0),
        "sig_icpt": np.nan_to_num(noise_sigma_intercept, nan=0.0), "sig_slope": np.nan_to_num(noise_sigma_slope, nan=0.0),
        "s_lam0": np.nan_to_num(signal_lambda, nan=0.0), "s_sig": np.nan_to_num(signal_sigma_lambda, nan=0.0),
    }


def run_universes(loaded, lumi_mode, target_lumi, n_universes, rng_seed=0):
    geom, signal_dist_cache = loaded["geom"], loaded["signal_dist_cache"]
    storage, layer, vmm_of, eta_blk = loaded["storage"], loaded["layer"], loaded["vmm_of"], loaded["eta_blk"]
    icpt0, slope0 = loaded["icpt0"], loaded["slope0"]
    sig_icpt, sig_slope = loaded["sig_icpt"], loaded["sig_slope"]
    s_lam0, s_sig = loaded["s_lam0"], loaded["s_sig"]

    L = loaded["lumi_saved"] if lumi_mode == "own" else float(target_lumi)

    rng = np.random.default_rng(rng_seed)
    vmm_universe_means, eta_universe_means = [], []

    for u in range(n_universes):
        icpt_pert  = icpt0 + rng.standard_normal(icpt0.shape) * sig_icpt
        slope_pert = slope0 + rng.standard_normal(slope0.shape) * sig_slope
        s_lam_pert = np.clip(s_lam0 + rng.standard_normal(s_lam0.shape) * s_sig, 0.0, None)

        p = crossing_prob_from_grids(geom, icpt_pert, slope_pert, s_lam_pert, signal_dist_cache, L)

        vmm_universe_means.append(aggregate_mean(p, storage, layer, vmm_of, N_VMM))
        eta_universe_means.append(aggregate_mean(p, storage, layer, eta_blk, N_ETA_BLOCKS))
        print(f"  universe {u+1}/{n_universes} done", end="\r", flush=True)
    print()

    vmm_stack = np.stack(vmm_universe_means, axis=0)   # (n_universes, 32, 8, 128)
    eta_stack = np.stack(eta_universe_means, axis=0)   # (n_universes, 32, 8, 14)
    return {"vmm_stack": vmm_stack, "eta_stack": eta_stack}


def validate():
    """Cross-check the vectorised (noise+signal) formula against the
    scalar core.crossing_success_probability on a random sample of
    synthetic crossings before trusting it on real data."""
    rng = np.random.default_rng(321)
    noise_intercept = 0.01 + 0.02 * rng.random((N_SECTORS, N_LAYERS, N_VMM, N_BC_SLOT))
    noise_slope     = 1e-7 * (1.0 + rng.random((N_SECTORS, N_LAYERS, N_VMM, N_BC_SLOT)))
    signal_lambda   = 0.02 * rng.random((N_SECTORS, N_LAYERS, N_MMFE8, N_BC_SLOT))

    ch = np.arange(CH_PER_VMM)
    noise_ch_pmf = np.empty((N_VMM, CH_PER_VMM))
    for v in range(N_VMM):
        shape = 1.0 + 3.0 * np.exp(-np.minimum(ch, CH_PER_VMM - 1 - ch) / 3.0) * (1 + 0.3 * np.sin(v))
        noise_ch_pmf[v] = shape / shape.sum()

    dist_values = np.arange(-200, 201)
    signal_dist_pmf = np.empty((N_MMFE8, N_BC_SLOT, len(dist_values)))
    for m in range(N_MMFE8):
        for r in range(N_BC_SLOT):
            centre = -3.0 - 0.2 * m
            width  = 12.0 + 0.3 * r
            shape  = np.exp(-np.abs(dist_values - centre) / width)
            shape *= (1.0 + 0.15 * np.sin(m * 0.8 + r * 0.3 + dist_values * 0.02))
            signal_dist_pmf[m, r] = np.clip(shape, 0.0, None) / np.clip(shape, 0.0, None).sum()

    n_test = 500
    storage = rng.integers(0, N_SECTORS, n_test)
    layer   = rng.integers(1, N_LAYERS + 1, n_test)
    channel = rng.integers(0, CH_PER_LAYER, n_test)
    lumi    = 50000.0

    scalar_p = np.array([
        core.crossing_success_probability(
            int(channel[i]) // (8 * CH_PER_VMM), int(channel[i]), lumi,
            noise_intercept[storage[i], layer[i] - 1], noise_slope[storage[i], layer[i] - 1], noise_ch_pmf,
            signal_lambda[storage[i], layer[i] - 1], signal_dist_pmf, dist_values)
        for i in range(n_test)
    ])

    geom = precompute_geometry(storage, layer, channel, noise_ch_pmf, dist_values)
    signal_dist_cache = build_signal_shape_cache(signal_dist_pmf)
    vec_p = crossing_prob_from_grids(geom, noise_intercept, noise_slope, signal_lambda, signal_dist_cache, lumi)

    diff = np.abs(scalar_p - vec_p)
    print(f"max |scalar - vectorised| over {n_test} random crossings: {diff.max():.3e}")
    print(f"mean |scalar - vectorised|: {diff.mean():.3e}")
    print("PASS" if diff.max() < 1e-6 else "FAIL -- investigate before trusting the vectorised code")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crossings-path", default=os.path.join(EOS_DATA_DIR, "diag_stage1_crossings_516999.root"))
    ap.add_argument("--grids-path", default=os.path.join(COATTO_DIR, "real_grids_v2.npz"))
    ap.add_argument("--target-lumis", default="20000,50000,75000",
                    help="comma-separated target lumis to run in ONE pass, sharing the loaded "
                         "crossings/geometry (dominant cost is loading ~30M crossings once)")
    ap.add_argument("--also-own-lumi", action="store_true",
                    help="also run own-lumi mode (each crossing's own saved lumi) in the same pass")
    ap.add_argument("--n-universes", type=int, default=DEFAULT_N_UNIVERSES,
                    help="universes drawn by THIS job/process (a full run splits "
                         "DEFAULT_N_UNIVERSES=150 across several jobs with disjoint "
                         "--seed-offset, then merge_stage1_rigorous_error.py concatenates "
                         "their raw per-universe stacks before taking mean/std)")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="RNG seed for this job's universes -- give each split job a "
                         "distinct offset so no two jobs draw the same universes")
    ap.add_argument("--part-tag", default="",
                    help="suffix inserted before .npz (e.g. '_part3') to keep this job's "
                         "output distinct from other split jobs' outputs")
    ap.add_argument("--out-dir", default=COATTO_DIR)
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()

    if args.validate:
        validate()
        return

    loaded = load_everything(args.crossings_path, args.grids_path)

    target_lumis = [float(x) for x in args.target_lumis.split(",") if x.strip()]
    for L in target_lumis:
        print(f"=== target lumi {L:.0f} ===")
        out = run_universes(loaded, "target", L, args.n_universes, rng_seed=args.seed_offset)
        out_path = os.path.join(args.out_dir, f"stage1_rigorous_error_{int(L)}{args.part_tag}.npz")
        np.savez(out_path, **out)
        print(f"Saved {out_path}  ({args.n_universes} raw universes, seed offset {args.seed_offset})")

    if args.also_own_lumi:
        print("=== own-lumi ===")
        out = run_universes(loaded, "own", None, args.n_universes, rng_seed=args.seed_offset)
        out_path = os.path.join(args.out_dir, f"stage1_rigorous_error_own{args.part_tag}.npz")
        np.savez(out_path, **out)
        print(f"Saved {out_path}  ({args.n_universes} raw universes, seed offset {args.seed_offset})")


if __name__ == "__main__":
    main()
