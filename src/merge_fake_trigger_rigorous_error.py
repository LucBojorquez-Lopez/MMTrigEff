#!/usr/bin/env python3
"""
Merges the per-job partial outputs of fake_trigger_rigorous_error.py (each
job draws a disjoint slice of the N_UNIVERSES universes, via --seed-offset)
into one final npz with the aggregated fit-parameter-uncertainty sigma --
concatenates each job's raw per-universe draws (NOT averaging job means,
which would be equivalent but loses no precision either way since every
job draws the same number of universes here) before taking mean/std over
the FULL combined set.

Usage:
  python3 merge_fake_trigger_rigorous_error.py \\
      --parts "fake_trigger_rigorous_error_516999_part*.npz" \\
      --out fake_trigger_rigorous_error_516999.npz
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

    lumis = None
    a_all, c_all = [], []
    for p in paths:
        d = np.load(p)
        if lumis is None:
            lumis = d["lumis"]
        elif not np.array_equal(lumis, d["lumis"]):
            raise SystemExit(f"ERROR: {p} has different lumis {d['lumis']} != {lumis}")
        a_all.append(d["a_raw"])   # (n_lumis, n_universes_this_job)
        c_all.append(d["c_raw"])

    a_full = np.concatenate(a_all, axis=1)   # (n_lumis, n_universes_total)
    c_full = np.concatenate(c_all, axis=1)
    n_total = a_full.shape[1]
    print(f"Combined universes: {n_total}")

    mean_a = a_full.mean(axis=1); sigma_fit_a = a_full.std(axis=1, ddof=1)
    mean_c = c_full.mean(axis=1); sigma_fit_c = c_full.std(axis=1, ddof=1)
    for i, lumi in enumerate(lumis):
        print(f"lumi {lumi:.0f}: A-side {100*mean_a[i]:.4f}% +- {100*sigma_fit_a[i]:.4f}% (fit-param only)   "
              f"C-side {100*mean_c[i]:.4f}% +- {100*sigma_fit_c[i]:.4f}%")

    np.savez(args.out, lumis=lumis, mean_a=mean_a, sigma_fit_a=sigma_fit_a,
             mean_c=mean_c, sigma_fit_c=sigma_fit_c, n_universes_total=n_total)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
