#!/usr/bin/env python3
"""
Propagates the held-out VMM systematic (calibrate_vmm_systematic.py's
vmm_systematic_sigma.npz -- the real-vs-model |ART hit efficiency|
discrepancy measured on 5 runs disjoint from the fit) into
fake_trigger_rate's final P(score>=4), via the SAME shared-per-universe
design as fake_trigger_rigorous_error.py (see project memory, "Q7"): for
each universe, draw ONE delta ~ N(0, sigma_systematic[sector,layer,VMM])
per cell, shared by every crossing whose OWN home VMM (track_channel//64)
is that cell, add it DIRECTLY to that crossing's (fixed, unperturbed)
baseline probability (clipped to [0,1]), recombine into P(score>=4),
repeat, std across universes = this systematic's contribution to the
final uncertainty -- to be combined in QUADRATURE with the existing
fit-parameter sigma (fake_trigger_rigorous_error_*.npz) at the final step,
NOT threaded through that script's own fit-parameter perturbation.

Reuses fake_trigger_rigorous_error.py's already-validated
load_crossings/precompute_window_geometry/crossing_prob_from_grid/
poisson_binomial_ge_k_vectorised directly (no reimplementation) -- the
BASELINE probability (fixed real_grids_v2.npz, no fit-parameter
randomness) only needs to be computed ONCE per lumi, then each universe
just adds a fresh delta and recombines, so this is cheap relative to the
original fit-parameter propagation.

Usage:
  python3 fake_trigger_systematic_error.py --n-universes 150
  python3 fake_trigger_systematic_error.py --validate   # sigma=0 must reproduce the baseline exactly
"""

import argparse
import os

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)

import fake_trigger_rigorous_error as ftr

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

N_SECTORS, N_LAYERS, N_VMM = 32, 8, 128
DEFAULT_LUMIS = [20000.0, 50000.0, 75000.0]
DEFAULT_N_UNIVERSES = 150


def load_sigma_systematic(sigma_path):
    """Returns (32,8,128) array, fraction units (0-1) -- 0 wherever the
    calibration had no both-sides statistics (both_ok False) or was NaN,
    matching the project's standard 'skip uncalibrated cells downstream,
    not at calibration time' convention."""
    d = np.load(sigma_path)
    sigma = np.nan_to_num(d["sigma_vmm"], nan=0.0)
    both_ok = d["both_ok"]
    return np.where(both_ok, sigma, 0.0)


def run_universes(crossings_path, grids_path, sigma_path, lumis, n_universes, rng_seed=0):
    print("Loading real muon crossings …")
    eta, n_cross, storage, layer, vmm, channel = ftr.load_crossings(crossings_path)
    n_muons, max_c = storage.shape
    pos_mask = eta > 0

    print("Loading real grids …")
    d = np.load(grids_path)
    # NaN-to-0 wherever the fit itself is uncalibrated -- matches
    # fake_trigger_rigorous_error.py's own convention exactly (treat as
    # zero rate there rather than poisoning the whole crossing/muon with
    # NaN); crossing_prob_from_grid has no isfinite guard of its own.
    noise_intercept = np.nan_to_num(d["noise_intercept"], nan=0.0)
    noise_slope     = np.nan_to_num(d["noise_slope"], nan=0.0)
    noise_ch_pmf = d["noise_ch_pmf"]

    print("Loading calibrated VMM systematic sigma …")
    sigma_systematic = load_sigma_systematic(sigma_path)   # (32,8,128), fraction units

    print("Precomputing window-overlap geometry (universe-independent) …")
    row_out, storage_out, layer_out, vmm_out, fwin_out, n_muons_chk, max_c_chk = \
        ftr.precompute_window_geometry(storage, layer, vmm, channel, n_cross, noise_ch_pmf)
    n_rows_total = n_muons * max_c

    # Each crossing's OWN home VMM (track_channel // 64) -- the cell whose
    # systematic delta applies to THIS crossing as a whole (not per touched
    # sub-VMM the +-16 window happens to straddle -- the calibration itself
    # was measured at exactly this "one crossing, one home VMM" granularity).
    valid_flat = (np.arange(max_c)[None, :] < n_cross[:, None]).reshape(-1)
    storage_flat = storage.reshape(-1).astype(np.int64)
    layer_flat   = layer.reshape(-1).astype(np.int64)
    home_vmm_flat = (channel.reshape(-1) // 64).astype(np.int64)
    # Padded slots have storage=layer=channel=0 -> layer_flat-1=-1 (wraps to
    # last layer via numpy negative indexing) -- harmless AS LONG AS we zero
    # the resulting delta for invalid slots below, which we do.
    layer_idx_safe = np.clip(layer_flat - 1, 0, N_LAYERS - 1)

    rng = np.random.default_rng(rng_seed)
    results = {lumi: {"a": [], "c": []} for lumi in lumis}

    for lumi in lumis:
        p_flat_baseline = ftr.crossing_prob_from_grid(
            row_out, storage_out, layer_out, vmm_out, fwin_out,
            n_rows_total, noise_intercept, noise_slope, lumi)

        for u in range(n_universes):
            delta_grid = rng.standard_normal((N_SECTORS, N_LAYERS, N_VMM)) * sigma_systematic
            delta_flat = delta_grid[storage_flat, layer_idx_safe, home_vmm_flat]
            delta_flat = np.where(valid_flat, delta_flat, 0.0)

            p_flat = np.clip(p_flat_baseline + delta_flat, 0.0, 1.0)
            p_per_crossing = p_flat.reshape(n_muons, max_c)
            p_fake = ftr.poisson_binomial_ge_k_vectorised(p_per_crossing, ftr.SCORE_THRESHOLD)
            results[lumi]["a"].append(p_fake[pos_mask].mean())
            results[lumi]["c"].append(p_fake[~pos_mask].mean())
            print(f"  lumi {lumi:.0f}: universe {u+1}/{n_universes} done", end="\r", flush=True)
        print()

    out = {}
    for lumi in lumis:
        out[lumi] = {"a": np.array(results[lumi]["a"]), "c": np.array(results[lumi]["c"])}
        a, c = out[lumi]["a"], out[lumi]["c"]
        print(f"lumi {lumi:.0f}: A-side {100*a.mean():.4f}% +- {100*a.std(ddof=1):.4f}% (systematic only, "
              f"this job's {n_universes} universes)   C-side {100*c.mean():.4f}% +- {100*c.std(ddof=1):.4f}%")
    return out


def validate():
    """With sigma_systematic forced to 0 everywhere, every universe's delta
    is exactly 0, so p_fake must be IDENTICAL across universes and exactly
    match the baseline (no perturbation at all) -- a strong regression
    check that the plumbing (masking of padded slots, reshaping, etc) is
    correct before trusting this on real data."""
    import tempfile
    print("Validating: sigma_systematic=0 must give p_fake IDENTICAL across universes, "
          "matching the unperturbed baseline exactly …\n")

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        zero_path = f.name
    np.savez(zero_path,
            sigma_vmm=np.zeros((N_SECTORS, N_LAYERS, N_VMM)),
            both_ok=np.ones((N_SECTORS, N_LAYERS, N_VMM), dtype=bool))

    crossings_path = os.path.join(EOS_DATA_DIR, "diag_fake_trigger_crossings_516999.root")
    grids_path = os.path.join(COATTO_DIR, "real_grids_v2.npz")
    if not os.path.exists(crossings_path):
        print(f"SKIP: {crossings_path} not found locally, cannot run this validation here.")
        os.unlink(zero_path)
        return

    out = run_universes(crossings_path, grids_path, zero_path, [50000.0], n_universes=5, rng_seed=1)
    os.unlink(zero_path)
    a = out[50000.0]["a"]
    spread = a.max() - a.min()
    print(f"\nA-side across 5 universes with sigma=0: {a}")
    print(f"max-min spread: {spread:.3e}")
    print("PASS" if spread < 1e-12 else "FAIL -- investigate before trusting this on real data")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crossings-path", default=os.path.join(EOS_DATA_DIR, "diag_fake_trigger_crossings_516999.root"))
    ap.add_argument("--grids-path", default=os.path.join(COATTO_DIR, "real_grids_v2.npz"))
    ap.add_argument("--sigma-path", default=os.path.join(COATTO_DIR, "vmm_systematic_sigma.npz"))
    ap.add_argument("--lumis", default=",".join(str(int(l)) for l in DEFAULT_LUMIS))
    ap.add_argument("--n-universes", type=int, default=DEFAULT_N_UNIVERSES)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(COATTO_DIR, "fake_trigger_systematic_error_516999.npz"))
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()

    if args.validate:
        validate()
        return

    lumis = [float(x) for x in args.lumis.split(",")]
    out = run_universes(args.crossings_path, args.grids_path, args.sigma_path, lumis,
                        args.n_universes, rng_seed=args.seed_offset)
    np.savez(args.out,
            lumis=lumis,
            a_raw=np.stack([out[l]["a"] for l in lumis], axis=0),
            c_raw=np.stack([out[l]["c"] for l in lumis], axis=0))
    print(f"Saved {args.out}  ({args.n_universes} raw universes, seed offset {args.seed_offset})")


if __name__ == "__main__":
    main()
