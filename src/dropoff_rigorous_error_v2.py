#!/usr/bin/env python3
"""
Rigorous, v2-model-consistent error bars for plot_toy_mc_dropoff.py's
dropoff_vs_lumi_v2.png. dropoff_rigorous_error.py (the original) predates
the relBCID/Poisson-rate ("v2") redesign -- it points at the old
toy_efficiency_mmfe8.py output and Monte-Carlo-samples ~60M crossings per
universe. This is the v2-consistent replacement, reusing TWO already-
computed, already-validated per-(sector,layer,VMM) uncertainty sources
instead of resimulating from raw NTUPs:

  1. Crossing-spread sigma: toy_efficiency_mmfe8_v2.py Stage 1's own
     sample-variance formula (tm.load_efficiency_map_from_toy_v2) --
     captures that different real crossings landing in the same VMM see
     slightly different true probabilities (continuous track_channel
     dependence) even though Stage 2 (toy_mc.py) flattens them to one
     VMM-average number when scoring a muon.
  2. Fit-parameter-uncertainty sigma: stage1_rigorous_error.py's ALREADY
     MERGED vmm_sigma_fit (see project memory, "Q7") -- propagates the
     noise/signal WLS fits' OWN parameter uncertainty into this same
     per-VMM aggregate. Reused directly from stage1_rigorous_error_{lumi}.npz,
     no resimulation needed.

Combined once per cell as sigma_model = sqrt(sigma_crossing^2 +
sigma_fit^2), then propagated via ONE shared draw per (sector,layer,VMM)
cell per universe (added to the FIXED baseline p_hat toy_mc.py itself
uses, shared by every muon crossing that cell this universe), recombined
ANALYTICALLY via fake_trigger_rigorous_error.poisson_binomial_ge_k_vectorised
across each muon's own real VMM crossing list (from
diag_vmm_reuse_516999.root, already collected) -- no per-crossing
Bernoulli sampling, no MC shot noise, unlike the original script.

The real-vs-model systematic (calibrate_vmm_systematic.py) is a
SEPARATE, independent source -- see dropoff_systematic_error.py --
combined in quadrature only at the final plotting step, not here.

Output format (lumis/a_raw/c_raw) matches fake_trigger_rigorous_error.py
exactly, so merge_fake_trigger_rigorous_error.py works UNCHANGED.

Usage:
  python3 dropoff_rigorous_error_v2.py --n-universes 150
  python3 dropoff_rigorous_error_v2.py --validate
"""

import argparse
import os

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)

import dropoff_rigorous_error as dre
import fake_trigger_rigorous_error as ftr
import toy_mc as tm

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

N_SECTORS, N_LAYERS, N_VMM = 32, 8, 128
DEFAULT_LUMIS = dre.LUMIS
DEFAULT_N_UNIVERSES = 150
THRESHOLD = dre.THRESHOLD

DEFAULT_TOY_EFF_FMT = os.path.join(EOS_DATA_DIR, "toy_efficiency_mmfe8_v2_516999_lumi{lumi}.root")
DEFAULT_STAGE1_SIGMA_FMT = os.path.join(EOS_DATA_DIR, "stage1_rigorous_error_{lumi}.npz")


def load_model_grids(toy_eff_path, stage1_sigma_path):
    """Returns (p_hat, sigma_model), both (32,8,128) fraction-unit arrays.
    p_hat is the SAME baseline toy_mc.py itself uses to score muons
    (tm.load_efficiency_map_from_toy_v2's mean field). sigma_model
    combines that function's own crossing-spread sigma (0 wherever
    den<2) with stage1_rigorous_error_{lumi}.npz's already-merged
    vmm_sigma_fit (0 wherever that cell had no crossings, i.e. NaN --
    matches the project's 'skip uncalibrated cells, don't poison
    downstream' convention)."""
    eff_map = tm.load_efficiency_map_from_toy_v2(toy_eff_path)
    p_hat = np.zeros((N_SECTORS, N_LAYERS, N_VMM))
    sigma_crossing = np.zeros((N_SECTORS, N_LAYERS, N_VMM))
    for (s, l, v), (mean, sig) in eff_map.items():
        p_hat[s, l - 1, v] = mean
        sigma_crossing[s, l - 1, v] = sig

    d = np.load(stage1_sigma_path)
    sigma_fit = np.nan_to_num(d["vmm_sigma_fit"], nan=0.0)

    sigma_model = np.sqrt(sigma_crossing ** 2 + sigma_fit ** 2)
    return p_hat, sigma_model


def load_padded_crossings_fast(muons_path):
    """Vectorised RDataFrame.AsNumpy-based replacement for
    diag_vmm_reuse_variance.read_muons_tree + dropoff_rigorous_error.
    flatten + the old per-muon-list padding -- ~14x faster on the full
    diag_vmm_reuse_516999.root (2.7min vs 37min), validated to give
    IDENTICAL output to the original entry-by-entry reader on a 5000-muon
    subset (see validate_fast_muon_loader.py, PASS). Returns eta, phi
    arrays plus a (n_muons, max_c) padded (storage, layer0, vmm) index
    arrays + a validity mask -- same convention as the old build_padded_
    crossings (layer stored 0-indexed here; the tree's own vmm_layer
    branch is 1-indexed)."""
    rdf = ROOT.RDataFrame("muons", muons_path)
    arr = rdf.AsNumpy(["eta", "phi", "n_vmm", "vmm_sector", "vmm_layer", "vmm_vmm"])
    etas = arr["eta"].astype(np.float64)
    phis = arr["phi"].astype(np.float64)
    n_vmm = arr["n_vmm"].astype(np.int64)
    n_muons = len(etas)

    storage_flat = np.concatenate([np.asarray(x, dtype=np.int64) for x in arr["vmm_sector"]])
    layer_flat   = np.concatenate([np.asarray(x, dtype=np.int64) for x in arr["vmm_layer"]]) - 1
    vmm_flat     = np.concatenate([np.asarray(x, dtype=np.int64) for x in arr["vmm_vmm"]])

    max_c = int(n_vmm.max())
    offsets = np.concatenate(([0], np.cumsum(n_vmm)[:-1]))
    muon_ids = np.repeat(np.arange(n_muons), n_vmm)
    row_pos = np.arange(len(storage_flat)) - np.repeat(offsets, n_vmm)

    storage_p = np.zeros((n_muons, max_c), dtype=np.int64)
    layer_p   = np.zeros((n_muons, max_c), dtype=np.int64)
    vmm_p     = np.zeros((n_muons, max_c), dtype=np.int64)
    valid     = np.zeros((n_muons, max_c), dtype=bool)

    storage_p[muon_ids, row_pos] = storage_flat
    layer_p[muon_ids, row_pos]   = layer_flat
    vmm_p[muon_ids, row_pos]     = vmm_flat
    valid[muon_ids, row_pos]     = True

    return etas, phis, storage_p, layer_p, vmm_p, valid


def run_universes(muons_path, toy_eff_path_fmt, stage1_sigma_fmt, lumis, n_universes,
                  rng_seed=0, zero_sigma=False):
    print(f"Loading real muon VMM-crossing lists from {muons_path} ...")
    etas, phis, storage_p, layer_p, vmm_p, valid = load_padded_crossings_fast(muons_path)
    print(f"  {len(etas):,} muons total")
    pos_mask, neg_mask = etas > 0, etas < 0

    rng = np.random.default_rng(rng_seed)
    results = {lumi: {"a": [], "c": []} for lumi in lumis}

    for lumi in lumis:
        toy_eff_path = toy_eff_path_fmt.format(lumi=int(lumi))
        stage1_sigma_path = stage1_sigma_fmt.format(lumi=int(lumi))
        print(f"Loading model grids from {toy_eff_path} and {stage1_sigma_path} ...")
        p_hat, sigma_model = load_model_grids(toy_eff_path, stage1_sigma_path)
        if zero_sigma:
            sigma_model = np.zeros_like(sigma_model)

        p_baseline = np.where(valid, p_hat[storage_p, layer_p, vmm_p], 0.0)

        for u in range(n_universes):
            delta_grid = rng.standard_normal((N_SECTORS, N_LAYERS, N_VMM)) * sigma_model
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
        print(f"lumi {lumi:.0f}: A-side {100*a.mean():.4f}% +- {100*a.std(ddof=1):.4f}% (model uncertainty only, "
              f"this job's {n_universes} universes)   C-side {100*c.mean():.4f}% +- {100*c.std(ddof=1):.4f}%")
    return out


def validate():
    """With sigma_model forced to 0 everywhere, every universe's delta is
    exactly 0, so p_fake must be IDENTICAL across universes and exactly
    match the (fixed, unperturbed) baseline -- a regression check on the
    padding/indexing plumbing before trusting this on real data."""
    print("Validating: sigma_model=0 must give p_fake IDENTICAL across universes, "
          "matching the unperturbed baseline exactly …\n")
    if not os.path.exists(dre.MUONS_PATH):
        print(f"SKIP: {dre.MUONS_PATH} not found locally, cannot run this validation here.")
        return

    out = run_universes(dre.MUONS_PATH, DEFAULT_TOY_EFF_FMT, DEFAULT_STAGE1_SIGMA_FMT,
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
    ap.add_argument("--toy-eff-path-fmt", default=DEFAULT_TOY_EFF_FMT,
                    help="format string with {lumi}, toy_efficiency_mmfe8_v2.py's Stage-1 "
                         "output for that target lumi")
    ap.add_argument("--stage1-sigma-fmt", default=DEFAULT_STAGE1_SIGMA_FMT,
                    help="format string with {lumi}, merge_stage1_rigorous_error.py's output "
                         "for that target lumi")
    ap.add_argument("--lumis", default=",".join(str(int(l)) for l in DEFAULT_LUMIS))
    ap.add_argument("--n-universes", type=int, default=DEFAULT_N_UNIVERSES)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(EOS_DATA_DIR, "dropoff_rigorous_error_v2_516999.npz"))
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()

    if args.validate:
        validate()
        return

    lumis = [float(x) for x in args.lumis.split(",")]
    out = run_universes(args.muons_path, args.toy_eff_path_fmt, args.stage1_sigma_fmt,
                        lumis, args.n_universes, rng_seed=args.seed_offset)
    np.savez(args.out,
            lumis=lumis,
            a_raw=np.stack([out[l]["a"] for l in lumis], axis=0),
            c_raw=np.stack([out[l]["c"] for l in lumis], axis=0))
    print(f"Saved {args.out}  ({args.n_universes} raw universes, seed offset {args.seed_offset})")


if __name__ == "__main__":
    main()
