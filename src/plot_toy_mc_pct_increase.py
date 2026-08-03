#!/usr/bin/env python3
"""
Per-(eta, phi) percentage-point DIFFERENCE in trigger efficiency
P(score >= threshold) between two toy_mc lumi points (default:
20000 -> 75000), one map per side.

diff = 100 * (eff_hi - eff_lo)   -- eff_lo/eff_hi are already fractions of 1,
so this difference is directly in percentage POINTS (e.g. 80% -> 84% reads
as +4, not +5% relative) -- NOT a relative percent change.

A bin is masked (shown grey) if either lumi's own MIN_ENTRIES gate fails
there (same convention as plot_toy_mc.py's compute_trigger_efficiency).

Bins with |eta| > --eta-hi-cut (default 2.5) are dropped entirely: that
sparse edge region has very few muons, so the color scale there tends to
get set by percentile-based binning; kept only via CLI override if needed.

Usage:
  python3 plot_toy_mc_pct_increase.py \\
      --lo /eos/.../toy_mc_toylumi20000.root --lo-label 20000 \\
      --hi /eos/.../toy_mc_toylumi75000.root --hi-label 75000 \\
      --threshold 4 --out-dir plots_toy_mc
"""

import argparse
import os

import numpy as np

import plot_toy_mc as base   # reuses read_tree, compute_trigger_efficiency, make_plot, edges

COATTO_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_LO = os.path.join(base.EOS_DATA_DIR, "toy_mc_toylumi20000.root")
DEFAULT_HI = os.path.join(base.EOS_DATA_DIR, "toy_mc_toylumi75000.root")


restrict_eta = base.restrict_eta   # moved to plot_toy_mc.py to avoid a circular import


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lo", default=DEFAULT_LO, help=f"lower-lumi toy_mc file (default: {DEFAULT_LO})")
    ap.add_argument("--hi", default=DEFAULT_HI, help=f"higher-lumi toy_mc file (default: {DEFAULT_HI})")
    ap.add_argument("--lo-label", default="20000")
    ap.add_argument("--hi-label", default="75000")
    ap.add_argument("--threshold", type=int, default=4,
                    help="minimum score counted as a successful trigger (default: 4)")
    ap.add_argument("--eta-hi-cut", type=float, default=2.5,
                    help="drop bins with |eta| above this (default: 2.5) -- the sparse "
                         "|eta| in [this, 2.7) edge bins have very few muons, so a tiny "
                         "absolute efficiency change there dominates the color scale and "
                         "washes out real structure elsewhere")
    ap.add_argument("--eta-lo-cut", type=float, default=1.5,
                    help="drop bins with |eta| below this (default: 1.5) -- same "
                         "sparse-edge-bin rationale as --eta-hi-cut, at the other end")
    ap.add_argument("--out-dir", default=os.path.join(COATTO_DIR, "plots_toy_mc"))
    args = ap.parse_args()

    scores_lo, etas_lo, phis_lo = base.read_tree(args.lo)
    scores_hi, etas_hi, phis_hi = base.read_tree(args.hi)

    phi_edges     = np.linspace(-np.pi,  np.pi,  base.N_PHI_BINS + 1)
    eta_edges_pos = np.linspace( base.ETA_LO,  base.ETA_HI, base.N_ETA_BINS + 1)
    eta_edges_neg = np.linspace(-base.ETA_HI, -base.ETA_LO, base.N_ETA_BINS + 1)

    os.makedirs(args.out_dir, exist_ok=True)

    sides = []
    for label, eta_edges, fname in [
        ("A-side", eta_edges_pos, "pct_increase_Aside.png"),
        ("C-side", eta_edges_neg, "pct_increase_Cside.png"),
    ]:
        pos_lo = (etas_lo > 0) if eta_edges[0] > 0 else (etas_lo < 0)
        pos_hi = (etas_hi > 0) if eta_edges[0] > 0 else (etas_hi < 0)

        eff_lo, _ = base.compute_trigger_efficiency(
            scores_lo[pos_lo], etas_lo[pos_lo], phis_lo[pos_lo], eta_edges, phi_edges, args.threshold)
        eff_hi, _ = base.compute_trigger_efficiency(
            scores_hi[pos_hi], etas_hi[pos_hi], phis_hi[pos_hi], eta_edges, phi_edges, args.threshold)

        diff = np.where(np.isfinite(eff_lo) & np.isfinite(eff_hi),
                        100.0 * (eff_hi - eff_lo), np.nan)

        eta_edges, diff = restrict_eta(eta_edges, diff, args.eta_hi_cut, args.eta_lo_cut)
        sides.append((label, eta_edges, fname, diff))

    # Shared color scale across both sides, so they're directly comparable.
    all_finite = np.concatenate([diff[np.isfinite(diff)] for _, _, _, diff in sides])
    vmax = float(np.percentile(np.abs(all_finite), 98)) if all_finite.size else 1.0
    vmax = max(vmax, 0.5)

    for label, eta_edges, fname, diff in sides:
        finite = diff[np.isfinite(diff)]
        if finite.size:
            print(f"{label}: {finite.size} populated bins, "
                  f"mean={np.mean(finite):+.2f}pp  median={np.median(finite):+.2f}pp  "
                  f"min={np.min(finite):+.2f}pp  max={np.max(finite):+.2f}pp")
        else:
            print(f"{label}: no populated bins")

        base.make_plot(
            phi_edges, eta_edges, diff, "RdBu_r", -vmax, vmax,
            f"P(score≥{args.threshold}) percentage-point difference, {args.lo_label}→{args.hi_label} lumi — {label}",
            "efficiency difference [percentage points]",
            os.path.join(args.out_dir, fname))


if __name__ == "__main__":
    main()
