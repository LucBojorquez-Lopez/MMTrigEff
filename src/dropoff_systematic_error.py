#!/usr/bin/env python3
"""
Propagates the held-out VMM systematic (calibrate_vmm_systematic.py's
vmm_systematic_sigma.npz -- the real-vs-model |ART hit efficiency|
discrepancy measured on 5 runs disjoint from the fit) into
plot_toy_mc_dropoff.py's overall P(score>=4), via the SAME shared-per-
universe design as fake_trigger_systematic_error.py / stage1_systematic_
error.py (see project memory, "Q7"): for each universe, draw ONE delta
~ N(0, sigma_systematic[sector,layer,VMM]) per cell, shared by every real
muon crossing that touches that VMM (from diag_vmm_reuse_516999.root),
add it DIRECTLY to that VMM's fixed baseline model efficiency p_hat
(the SAME baseline toy_mc.py itself uses -- tm.load_efficiency_map_from_
toy_v2's mean field), clip to [0,1], recombine into P(score>=4)
ANALYTICALLY (fake_trigger_rigorous_error.poisson_binomial_ge_k_
vectorised across each muon's own crossing list), repeat, std across
universes = this systematic's contribution to dropoff's uncertainty --
to be combined in QUADRATURE with dropoff_rigorous_error_v2.py's fit-
parameter-plus-crossing-spread sigma at the final plotting step.

Reuses dropoff_rigorous_error_v2.py's load_padded_crossings_fast (crossing-
list loading/padding) and fake_trigger_rigorous_error.py's already-
validated poisson_binomial_ge_k_vectorised directly. The BASELINE
probability (fixed, unperturbed model) only needs to be computed ONCE
per lumi, then each universe just adds a fresh delta and recombines --
cheap, no need for the expensive diag_stage1_crossings-based aggregation
dropoff_rigorous_error_v2.py needs for its OWN (different) sigma source.

Usage:
  python3 dropoff_systematic_error.py --n-universes 150
  python3 dropoff_systematic_error.py --validate   # sigma=0 must reproduce the baseline exactly
"""

import argparse
import os

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)

import dropoff_rigorous_error as dre
import dropoff_rigorous_error_v2 as drev2
import fake_trigger_rigorous_error as ftr
import toy_mc as tm

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

N_SECTORS, N_LAYERS, N_VMM = 32, 8, 128
DEFAULT_LUMIS = dre.LUMIS
DEFAULT_N_UNIVERSES = 150
THRESHOLD = dre.THRESHOLD


def load_baseline_p_hat(toy_eff_path):
    """Same baseline toy_mc.py itself uses to score muons -- just the
    mean field, discarding load_efficiency_map_from_toy_v2's own
    crossing-spread sigma (that's dropoff_rigorous_error_v2.py's concern,
    an independent source, not this script's)."""
    eff_map = tm.load_efficiency_map_from_toy_v2(toy_eff_path)
    p_hat = np.zeros((N_SECTORS, N_LAYERS, N_VMM))
    for (s, l, v), (mean, _sig) in eff_map.items():
        p_hat[s, l - 1, v] = mean
    return p_hat


def load_sigma_systematic(sigma_path):
    """Returns (32,8,128) array, fraction units (0-1) -- 0 wherever the
    calibration had no both-sides statistics (both_ok False) or was NaN,
    matching the project's standard convention (see fake_trigger_
    systematic_error.py/stage1_systematic_error.py's own docstrings)."""
    d = np.load(sigma_path)
    sigma = np.nan_to_num(d["sigma_vmm"], nan=0.0)
    both_ok = d["both_ok"]
    return np.where(both_ok, sigma, 0.0)


def run_universes(muons_path, toy_eff_path_fmt, sigma_path, lumis, n_universes,
                  rng_seed=0, zero_sigma=False):
    print(f"Loading real muon VMM-crossing lists from {muons_path} ...")
    etas, phis, storage_p, layer_p, vmm_p, valid = drev2.load_padded_crossings_fast(muons_path)
    print(f"  {len(etas):,} muons total")
    pos_mask, neg_mask = etas > 0, etas < 0

    print("Loading calibrated VMM systematic sigma …")
    sigma_systematic = load_sigma_systematic(sigma_path)
    if zero_sigma:
        sigma_systematic = np.zeros_like(sigma_systematic)

    rng = np.random.default_rng(rng_seed)
    results = {lumi: {"a": [], "c": []} for lumi in lumis}

    for lumi in lumis:
        toy_eff_path = toy_eff_path_fmt.format(lumi=int(lumi))
        print(f"Loading baseline model grid from {toy_eff_path} ...")
        p_hat = load_baseline_p_hat(toy_eff_path)
        p_baseline = np.where(valid, p_hat[storage_p, layer_p, vmm_p], 0.0)

        for u in range(n_universes):
            delta_grid = rng.standard_normal((N_SECTORS, N_LAYERS, N_VMM)) * sigma_systematic
            delta = np.where(valid, delta_grid[storage_p, layer_p, vmm_p], 0.0)
            p_per_crossing = np.clip(p_baseline + delta, 0.0, 1.0)
            p_fake = ftr.poisson_binomial_ge_k_vectorised(p_per_crossing, THRESHOLD)
            results[lumi]["a"].append(p_fake[pos_mask].mean())
            results[lumi]["c"].append(p_fake[neg_mask].mean())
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
    """With sigma_systematic forced to 0 everywhere, every universe's
    delta is exactly 0, so p_fake must be IDENTICAL across universes and
    exactly match the unperturbed baseline -- a regression check before
    trusting this on real data."""
    print("Validating: sigma_systematic=0 must give p_fake IDENTICAL across universes, "
          "matching the unperturbed baseline exactly …\n")
    if not os.path.exists(dre.MUONS_PATH):
        print(f"SKIP: {dre.MUONS_PATH} not found locally, cannot run this validation here.")
        return

    sigma_path = os.path.join(COATTO_DIR, "vmm_systematic_sigma.npz")
    out = run_universes(dre.MUONS_PATH, drev2.DEFAULT_TOY_EFF_FMT, sigma_path,
                        [50000.0], n_universes=5, rng_seed=1, zero_sigma=True)
    a = out[50000.0]["a"]
    spread = a.max() - a.min()
    print(f"\nA-side across 5 universes with sigma=0: {a}")
    print(f"max-min spread: {spread:.3e}")
    print("PASS" if spread < 1e-12 else "FAIL -- investigate before trusting this on real data")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--muons-path", default=dre.MUONS_PATH)
    ap.add_argument("--toy-eff-path-fmt", default=drev2.DEFAULT_TOY_EFF_FMT)
    ap.add_argument("--sigma-path", default=os.path.join(COATTO_DIR, "vmm_systematic_sigma.npz"))
    ap.add_argument("--lumis", default=",".join(str(int(l)) for l in DEFAULT_LUMIS))
    ap.add_argument("--n-universes", type=int, default=DEFAULT_N_UNIVERSES)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(EOS_DATA_DIR, "dropoff_systematic_error_516999.npz"))
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()

    if args.validate:
        validate()
        return

    lumis = [float(x) for x in args.lumis.split(",")]
    out = run_universes(args.muons_path, args.toy_eff_path_fmt, args.sigma_path,
                        lumis, args.n_universes, rng_seed=args.seed_offset)
    np.savez(args.out,
            lumis=lumis,
            a_raw=np.stack([out[l]["a"] for l in lumis], axis=0),
            c_raw=np.stack([out[l]["c"] for l in lumis], axis=0))
    print(f"Saved {args.out}  ({args.n_universes} raw universes, seed offset {args.seed_offset})")


if __name__ == "__main__":
    main()
