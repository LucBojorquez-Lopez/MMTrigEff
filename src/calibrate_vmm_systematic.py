#!/usr/bin/env python3
"""
Calibrates a real-vs-model systematic uncertainty per (sector,layer,VMM)
cell from 5 held-out runs (509818, 509399, 516909, 516804, 516714 --
disjoint from the 3 runs used to fit real_grids_v2.npz), by directly
comparing:
  - REAL per-VMM efficiency: accumulate_efficiency.C's h_num_vmm/h_den_vmm
    (added this session), from a rebuild with --min-relbcid -5 --max-relbcid 5
    --timeout --engines --eta-lo 1.5 --eta-hi 2.5, restricted further here
    to LB bins whose OWN measured luminosity falls in [20000,22000] (pooled
    across all 5 runs as ONE combined bin, per explicit request).
  - TOY per-VMM efficiency: toy_efficiency_mmfe8_v2.py Stage 1's
    h_num_vmm/h_den_vmm at a FIXED target-lumi=21000 (the center of that
    real-lumi window), run on the SAME 5 held-out runs' own muon crossings
    (full eta range -- a VMM's efficiency doesn't depend on which broader
    eta selection the real side used to sample it), pooled the same way.

sigma_systematic(sector,layer,VMM) = |real_eff - toy_eff| -- the observed
data-vs-model discrepancy itself, used directly as a systematic
uncertainty term (no attempt to further model ITS OWN uncertainty here;
per explicit instruction, uncalibrated/thin cells are not filtered out at
THIS stage -- that happens downstream wherever this sigma actually gets
combined into a final total).

Usage:
  python3 calibrate_vmm_systematic.py
  python3 calibrate_vmm_systematic.py --lumi-lo 20000 --lumi-hi 22000
"""

import argparse
import os

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

import toy_mc as tm

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

HELD_OUT_RUNS = [509818, 509399, 516909, 516804, 516714]
N_SECTORS, N_LAYERS, N_VMM = 32, 8, 128
EXCLUDE_STORAGE = tm.human_to_storage(-6)   # known-bad sector, excluded everywhere else in this project

REAL_EFF_PATH = os.path.join(
    EOS_DATA_DIR, "changed_channels", "ch16", "bcid_-5_5", "engine_timeout",
    "eta_1.5_2.5", "efficiency_{run}.root")
TOY_EFF_PATH = os.path.join(EOS_DATA_DIR, "toy_efficiency_mmfe8_v2_{run}_heldout21000.root")


def load_lumi_lbs(run, lumi_lo, lumi_hi):
    """Returns the sorted list of LB numbers whose own inst_lumi falls in
    [lumi_lo, lumi_hi], from lumi_{run}.csv."""
    path = os.path.join(COATTO_DIR, f"lumi_{run}.csv")
    lbs = []
    with open(path) as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 2:
                continue
            lb, lumi = int(parts[0]), float(parts[1])
            if lumi_lo <= lumi <= lumi_hi:
                lbs.append(lb)
    return sorted(lbs)


def sum_vmm_hist_over_lbs(h_vmm, lbs):
    """Sums a (sector,layer,VMM,LB) THn over the given LB bin numbers (LB
    value b maps directly to 1-indexed bin b -- bin width 1, axis starts
    at 1.0, verified against accumulate_efficiency.C's Fill coordinate
    convention). Uses one Projection(0,1,2) per LB (fast, C++-side) rather
    than a per-cell Python loop over the full 4D histogram."""
    total = np.zeros((N_SECTORS, N_LAYERS, N_VMM))
    ax_lb = h_vmm.GetAxis(3)
    for lb in lbs:
        if lb < 1 or lb > ax_lb.GetNbins():
            continue
        ax_lb.SetRange(lb, lb)
        proj = h_vmm.Projection(0, 1, 2)
        for s in range(N_SECTORS):
            for l in range(N_LAYERS):
                for v in range(N_VMM):
                    c = proj.GetBinContent(s + 1, l + 1, v + 1)
                    if c:
                        total[s, l, v] += c
    ax_lb.SetRange(0, 0)   # reset to full range for any later use of h_vmm
    return total


def thn3_to_array(h):
    arr = np.empty((N_SECTORS, N_LAYERS, N_VMM), dtype=np.float64)
    idx = np.zeros(3, dtype=np.int32)
    for s in range(N_SECTORS):
        idx[0] = s + 1
        for l in range(N_LAYERS):
            idx[1] = l + 1
            for v in range(N_VMM):
                idx[2] = v + 1
                arr[s, l, v] = h.GetBinContent(idx)
    return arr


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lumi-lo", type=float, default=20000.0)
    ap.add_argument("--lumi-hi", type=float, default=22000.0)
    ap.add_argument("--runs", type=int, nargs="+", default=HELD_OUT_RUNS,
                    help=f"run numbers to pool (default: the 5 held-out runs, {HELD_OUT_RUNS})")
    ap.add_argument("--toy-tag", default="heldout21000",
                    help="Stage 1 --tag used for the target-lumi=21000 toy run "
                         "(default: heldout21000; use train21000 for the 3 fitting runs)")
    ap.add_argument("--out", default=os.path.join(COATTO_DIR, "vmm_systematic_sigma.npz"))
    args = ap.parse_args()

    toy_eff_path = os.path.join(EOS_DATA_DIR, "toy_efficiency_mmfe8_v2_{run}_" + args.toy_tag + ".root")

    real_num_total = np.zeros((N_SECTORS, N_LAYERS, N_VMM))
    real_den_total = np.zeros((N_SECTORS, N_LAYERS, N_VMM))
    toy_num_total  = np.zeros((N_SECTORS, N_LAYERS, N_VMM))
    toy_den_total  = np.zeros((N_SECTORS, N_LAYERS, N_VMM))

    for run in args.runs:
        print(f"=== run {run} ===")
        lbs = load_lumi_lbs(run, args.lumi_lo, args.lumi_hi)
        print(f"  {len(lbs)} LB bins with lumi in [{args.lumi_lo}, {args.lumi_hi}] "
              f"(LB range: {lbs[0] if lbs else None}-{lbs[-1] if lbs else None})")
        if not lbs:
            print("  WARNING: no LB bins in range for this run, skipping")
            continue

        real_path = REAL_EFF_PATH.format(run=run)
        rf = ROOT.TFile.Open(real_path)
        if not rf or rf.IsZombie():
            print(f"  WARNING: cannot open {real_path}, skipping")
            continue
        h_num_vmm = rf.Get("h_num_vmm")
        h_den_vmm = rf.Get("h_den_vmm")
        real_num = sum_vmm_hist_over_lbs(h_num_vmm, lbs)
        real_den = sum_vmm_hist_over_lbs(h_den_vmm, lbs)
        rf.Close()
        print(f"  real: {real_den.sum():.0f} trials, {real_num.sum():.0f} matched "
              f"({100*real_num.sum()/max(real_den.sum(),1):.2f}%)")

        toy_path = toy_eff_path.format(run=run)
        tf = ROOT.TFile.Open(toy_path)
        if not tf or tf.IsZombie():
            print(f"  WARNING: cannot open {toy_path}, skipping")
            continue
        toy_num = thn3_to_array(tf.Get("h_num_vmm"))
        toy_den = thn3_to_array(tf.Get("h_den_vmm"))
        tf.Close()
        print(f"  toy:  {toy_den.sum():.0f} trials, {toy_num.sum():.1f} summed-prob "
              f"({100*toy_num.sum()/max(toy_den.sum(),1):.2f}%)")

        real_num_total += real_num; real_den_total += real_den
        toy_num_total  += toy_num;  toy_den_total  += toy_den

    with np.errstate(divide="ignore", invalid="ignore"):
        real_eff = np.where(real_den_total > 0, real_num_total / real_den_total, np.nan)
        toy_eff  = np.where(toy_den_total > 0, toy_num_total / toy_den_total, np.nan)
    sigma_vmm = np.abs(real_eff - toy_eff)

    both_ok = (real_den_total > 0) & (toy_den_total > 0)
    both_ok[EXCLUDE_STORAGE, :, :] = False
    finite_sigma = sigma_vmm[both_ok & np.isfinite(sigma_vmm)]
    print(f"\nPooled across all {len(args.runs)} runs, lumi "
          f"[{args.lumi_lo},{args.lumi_hi}]:")
    print(f"  {int(both_ok.sum())} / {both_ok.size} (sector,layer,VMM) cells have "
          f"both real and toy statistics")
    print(f"  Mean real eff: {100*np.nanmean(np.where(both_ok, real_eff, np.nan)):.2f}%   "
          f"Mean toy eff: {100*np.nanmean(np.where(both_ok, toy_eff, np.nan)):.2f}%")
    print(f"  sigma_systematic (|real-toy|): mean={100*finite_sigma.mean():.3f}pp  "
          f"median={100*np.median(finite_sigma):.3f}pp  max={100*finite_sigma.max():.3f}pp")

    np.savez(args.out,
            real_eff_vmm=real_eff, toy_eff_vmm=toy_eff, sigma_vmm=sigma_vmm,
            real_den_vmm=real_den_total, toy_den_vmm=toy_den_total, both_ok=both_ok,
            lumi_lo=args.lumi_lo, lumi_hi=args.lumi_hi,
            held_out_runs=args.runs, exclude_storage=EXCLUDE_STORAGE)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
