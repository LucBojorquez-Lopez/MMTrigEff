#!/usr/bin/env python3
"""
Merges the per-job partial outputs of stage1_rigorous_error.py (each job
draws a disjoint slice of the N_UNIVERSES universes, via --seed-offset)
into one final npz with the aggregated fit-parameter-uncertainty sigma --
concatenates each job's raw per-universe (vmm_stack, eta_stack) arrays
before taking nanmean/nanstd over the FULL combined set. Run once PER
lumi_mode output (target lumi 20000/50000/75000, and own).

Usage:
  python3 merge_stage1_rigorous_error.py \\
      --parts "stage1_rigorous_error_20000_part*.npz" \\
      --out stage1_rigorous_error_20000.npz
"""

import argparse
import glob
import os

import numpy as np

COATTO_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", required=True, help="glob pattern for partial npz files")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    paths = sorted(glob.glob(args.parts))
    if not paths:
        raise SystemExit(f"ERROR: no files match {args.parts}")
    print(f"Merging {len(paths)} partial files:")
    for p in paths:
        print(f"  {p}")

    vmm_all, eta_all = [], []
    for p in paths:
        d = np.load(p)
        vmm_all.append(d["vmm_stack"])   # (n_universes_this_job, 32, 8, 128)
        eta_all.append(d["eta_stack"])   # (n_universes_this_job, 32, 8, 14)

    vmm_full = np.concatenate(vmm_all, axis=0)   # (n_universes_total, 32, 8, 128)
    eta_full = np.concatenate(eta_all, axis=0)
    n_total = vmm_full.shape[0]
    print(f"Combined universes: {n_total}")

    out = {
        "vmm_mean_fit": np.nanmean(vmm_full, axis=0), "vmm_sigma_fit": np.nanstd(vmm_full, axis=0, ddof=1),
        "eta_mean_fit": np.nanmean(eta_full, axis=0), "eta_sigma_fit": np.nanstd(eta_full, axis=0, ddof=1),
        "n_universes_total": n_total,
    }
    np.savez(args.out, **out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
