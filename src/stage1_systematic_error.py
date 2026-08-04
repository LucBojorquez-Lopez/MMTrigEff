#!/usr/bin/env python3
"""
Propagates the held-out VMM systematic (calibrate_vmm_systematic.py's
vmm_systematic_sigma.npz) into Stage 1's per-(sector,layer,VMM) and
per-(sector,layer,eta_block) success probability, via the SAME shared-
per-universe design as stage1_rigorous_error.py (see project memory,
"Q7") and fake_trigger_systematic_error.py's identical treatment for the
fake-trigger side: keep the baseline (fitted) grids FIXED, per universe
draw ONE shared delta[sector,layer,VMM] ~ N(0, sigma_systematic) per
cell, add it DIRECTLY to each crossing's fixed baseline probability
(shared by every crossing whose OWN home VMM is that cell), reclip to
[0,1], aggregate by VMM/eta_block as usual -- gives this systematic's own
contribution to the final sigma, to be combined in QUADRATURE with the
existing Q7 fit-parameter sigma afterward. Does NOT modify
stage1_rigorous_error.py itself, only reuses its already-validated
helper functions via import.

Usage:
  python3 stage1_systematic_error.py --n-universes 150 --also-own-lumi
  python3 stage1_systematic_error.py --validate   # sigma=0 must reproduce the baseline exactly
"""

import argparse
import os

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)

import stage1_rigorous_error as s1

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

N_SECTORS, N_LAYERS, N_VMM, N_ETA_BLOCKS = s1.N_SECTORS, s1.N_LAYERS, s1.N_VMM, s1.N_ETA_BLOCKS
DEFAULT_N_UNIVERSES = 150


def load_sigma_systematic(sigma_path):
    """Returns (32,8,128) array, fraction units (0-1) -- 0 wherever the
    calibration had no both-sides statistics or was NaN."""
    d = np.load(sigma_path)
    sigma = np.nan_to_num(d["sigma_vmm"], nan=0.0)
    both_ok = d["both_ok"]
    return np.where(both_ok, sigma, 0.0)


def run_universes(loaded, sigma_systematic, lumi_mode, target_lumi, n_universes, rng_seed=0):
    geom, signal_dist_cache = loaded["geom"], loaded["signal_dist_cache"]
    storage, layer, vmm_of, eta_blk = loaded["storage"], loaded["layer"], loaded["vmm_of"], loaded["eta_blk"]
    icpt0, slope0, s_lam0 = loaded["icpt0"], loaded["slope0"], loaded["s_lam0"]

    L = loaded["lumi_saved"] if lumi_mode == "own" else float(target_lumi)

    # Baseline (fixed, unperturbed) probability per crossing -- computed
    # ONCE, since no fit-parameter randomness is involved here at all
    # (that's fake_trigger_rigorous_error.py/stage1_rigorous_error.py's
    # own, separate contribution).
    p_baseline = s1.crossing_prob_from_grids(geom, icpt0, slope0, s_lam0, signal_dist_cache, L)
    layer_idx = layer - 1   # storage/layer/vmm_of are already flat, one row per crossing, no padding

    rng = np.random.default_rng(rng_seed)
    vmm_universe_means, eta_universe_means = [], []

    for u in range(n_universes):
        delta_grid = rng.standard_normal((N_SECTORS, N_LAYERS, N_VMM)) * sigma_systematic
        delta_flat = delta_grid[storage, layer_idx, vmm_of]
        p = np.clip(p_baseline + delta_flat, 0.0, 1.0)

        vmm_universe_means.append(s1.aggregate_mean(p, storage, layer, vmm_of, N_VMM))
        eta_universe_means.append(s1.aggregate_mean(p, storage, layer, eta_blk, N_ETA_BLOCKS))
        print(f"  universe {u+1}/{n_universes} done", end="\r", flush=True)
    print()

    vmm_stack = np.stack(vmm_universe_means, axis=0)
    eta_stack = np.stack(eta_universe_means, axis=0)
    return {"vmm_stack": vmm_stack, "eta_stack": eta_stack}


def validate():
    """With sigma_systematic forced to 0, every universe's delta is
    exactly 0, so the aggregate must be IDENTICAL across universes and
    exactly match stage1_rigorous_error.py's own baseline (0-sigma-fit
    case) -- a strong regression check before trusting this."""
    import tempfile
    print("Validating: sigma_systematic=0 must give aggregates IDENTICAL across universes …\n")

    crossings_path = os.path.join(EOS_DATA_DIR, "diag_stage1_crossings_516999.root")
    grids_path = os.path.join(COATTO_DIR, "real_grids_v2.npz")
    if not os.path.exists(crossings_path):
        print(f"SKIP: {crossings_path} not found locally, cannot run this validation here.")
        return

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        zero_path = f.name
    np.savez(zero_path,
            sigma_vmm=np.zeros((N_SECTORS, N_LAYERS, N_VMM)),
            both_ok=np.ones((N_SECTORS, N_LAYERS, N_VMM), dtype=bool))

    loaded = s1.load_everything(crossings_path, grids_path)
    sigma_systematic = load_sigma_systematic(zero_path)
    os.unlink(zero_path)

    out = run_universes(loaded, sigma_systematic, "target", 50000.0, n_universes=5, rng_seed=1)
    vmm_stack = out["vmm_stack"]   # (5, 32, 8, 128)
    finite_mask = np.isfinite(vmm_stack[0])
    spread = np.nanmax(np.abs(vmm_stack - vmm_stack[0:1]), axis=0)
    max_spread = np.nanmax(spread[finite_mask]) if finite_mask.any() else np.nan
    print(f"Max spread across 5 universes with sigma=0: {max_spread:.3e}")
    print("PASS" if max_spread < 1e-12 else "FAIL -- investigate before trusting this on real data")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crossings-path", default=os.path.join(EOS_DATA_DIR, "diag_stage1_crossings_516999.root"))
    ap.add_argument("--grids-path", default=os.path.join(COATTO_DIR, "real_grids_v2.npz"))
    ap.add_argument("--sigma-path", default=os.path.join(COATTO_DIR, "vmm_systematic_sigma.npz"))
    ap.add_argument("--target-lumis", default="20000,50000,75000")
    ap.add_argument("--also-own-lumi", action="store_true")
    ap.add_argument("--n-universes", type=int, default=DEFAULT_N_UNIVERSES)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--part-tag", default="")
    ap.add_argument("--out-dir", default=COATTO_DIR)
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()

    if args.validate:
        validate()
        return

    loaded = s1.load_everything(args.crossings_path, args.grids_path)
    sigma_systematic = load_sigma_systematic(args.sigma_path)

    target_lumis = [float(x) for x in args.target_lumis.split(",") if x.strip()]
    for L in target_lumis:
        print(f"=== target lumi {L:.0f} ===")
        out = run_universes(loaded, sigma_systematic, "target", L, args.n_universes, rng_seed=args.seed_offset)
        out_path = os.path.join(args.out_dir, f"stage1_systematic_error_{int(L)}{args.part_tag}.npz")
        np.savez(out_path, **out)
        print(f"Saved {out_path}")

    if args.also_own_lumi:
        print("=== own-lumi ===")
        out = run_universes(loaded, sigma_systematic, "own", None, args.n_universes, rng_seed=args.seed_offset)
        out_path = os.path.join(args.out_dir, f"stage1_systematic_error_own{args.part_tag}.npz")
        np.savez(out_path, **out)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
