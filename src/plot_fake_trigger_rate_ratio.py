#!/usr/bin/env python3
"""
Per-(eta, phi) FACTOR increase (ratio, not percentage) in the fake-trigger
rate between two target lumis (default: 20000 -> 75000), analogous to
plot_toy_mc_pct_increase.py but for fake_trigger_rate.py's output.

The data here is per-MUON (eta, phi) -- i.e. per candidate road -- NOT
per-VMM: the merged fake_trigger tree only stores each muon's own combined
P(score>=4) across all its crossings, no per-crossing/per-VMM breakdown is
saved. ratio = mean(p_fake_hi) / mean(p_fake_lo) per bin (mean over muons
in that bin -- p_fake is already a probability per muon, no threshold
needed, unlike plot_toy_mc.py's score-based trigger efficiency).

Usage:
  python3 plot_fake_trigger_rate_ratio.py --file /eos/.../fake_trigger_rate_516999.root \\
      --lo 20000 --hi 75000
"""

import argparse
import os

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.EnableImplicitMT()

import plot_toy_mc as base                # reuses make_plot, edges, MIN_ENTRIES
import plot_toy_mc_pct_increase as pctmod  # reuses restrict_eta

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")
DEFAULT_FILE = os.path.join(EOS_DATA_DIR, "fake_trigger_rate_516999.root")


def read_muon_tree(path, lo, hi):
    rdf = ROOT.RDataFrame("fake_trigger", path)
    arr = rdf.AsNumpy(["eta", "phi", f"p_fake_{lo}", f"p_fake_{hi}"])
    etas = arr["eta"].astype(np.float64)
    phis = arr["phi"].astype(np.float64)
    p_lo = arr[f"p_fake_{lo}"].astype(np.float64)
    p_hi = arr[f"p_fake_{hi}"].astype(np.float64)
    return etas, phis, p_lo, p_hi


def compute_mean_grid(values, etas, phis, eta_edges, phi_edges):
    n_eta = len(eta_edges) - 1
    n_phi = len(phi_edges) - 1
    ei = np.digitize(etas, eta_edges) - 1
    pi = np.digitize(phis, phi_edges) - 1
    in_range = (ei >= 0) & (ei < n_eta) & (pi >= 0) & (pi < n_phi)
    ei, pi, v = ei[in_range], pi[in_range], values[in_range]

    count = np.zeros((n_eta, n_phi), dtype=np.int64)
    total = np.zeros((n_eta, n_phi))
    np.add.at(count, (ei, pi), 1)
    np.add.at(total, (ei, pi), v)

    ok = count >= base.MIN_ENTRIES
    return np.where(ok, total / np.where(ok, count, 1), np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--lo", type=int, default=20000)
    ap.add_argument("--hi", type=int, default=75000)
    ap.add_argument("--eta-hi-cut", type=float, default=2.5)
    ap.add_argument("--eta-lo-cut", type=float, default=1.5)
    ap.add_argument("--out-dir", default=os.path.join(COATTO_DIR, "plots_fake_trigger_rate"))
    args = ap.parse_args()

    print(f"Opening {args.file} …", flush=True)
    etas, phis, p_lo, p_hi = read_muon_tree(args.file, args.lo, args.hi)
    print(f"  {len(etas):,} qualifying muons")

    phi_edges     = np.linspace(-np.pi, np.pi, base.N_PHI_BINS + 1)
    eta_edges_pos = np.linspace(base.ETA_LO, base.ETA_HI, base.N_ETA_BINS + 1)
    eta_edges_neg = np.linspace(-base.ETA_HI, -base.ETA_LO, base.N_ETA_BINS + 1)

    os.makedirs(args.out_dir, exist_ok=True)

    sides = []
    baselines = []
    for label, eta_edges, fname in [
        ("A-side", eta_edges_pos, "fake_rate_factor_Aside.png"),
        ("C-side", eta_edges_neg, "fake_rate_factor_Cside.png"),
    ]:
        mask = (etas > 0) if eta_edges[0] > 0 else (etas < 0)
        mean_lo = compute_mean_grid(p_lo[mask], etas[mask], phis[mask], eta_edges, phi_edges)
        mean_hi = compute_mean_grid(p_hi[mask], etas[mask], phis[mask], eta_edges, phi_edges)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(np.isfinite(mean_lo) & np.isfinite(mean_hi) & (mean_lo > 0),
                             mean_hi / mean_lo, np.nan)

        cut_eta_edges, mean_lo_cut = pctmod.restrict_eta(eta_edges, mean_lo, args.eta_hi_cut, args.eta_lo_cut)
        _, mean_hi_cut             = pctmod.restrict_eta(eta_edges, mean_hi, args.eta_hi_cut, args.eta_lo_cut)
        _, ratio                   = pctmod.restrict_eta(eta_edges, ratio, args.eta_hi_cut, args.eta_lo_cut)
        sides.append((label, cut_eta_edges, fname, ratio))
        baselines.append((label, cut_eta_edges, mean_lo_cut, mean_hi_cut))

    all_finite = np.concatenate([r[np.isfinite(r)] for _, _, _, r in sides])
    vmax = float(np.percentile(all_finite, 98)) if all_finite.size else 2.0
    vmax = max(vmax, 1.01)

    for label, eta_edges, fname, ratio in sides:
        finite = ratio[np.isfinite(ratio)]
        if finite.size:
            print(f"{label}: {finite.size} populated bins, mean x{np.mean(finite):.2f}  "
                  f"median x{np.median(finite):.2f}  min x{np.min(finite):.2f}  max x{np.max(finite):.2f}")
        else:
            print(f"{label}: no populated bins")

        base.make_plot(
            phi_edges, eta_edges, ratio, "YlOrRd", 1.0, vmax,
            f"Fake-trigger rate factor increase, {args.lo}→{args.hi} lumi — {label}",
            "rate factor (hi / lo)",
            os.path.join(args.out_dir, fname))

    # Baseline rate maps at each of the two lumi points, in % -- one shared
    # color scale across both sides AND both lumis, so growth from lo->hi
    # is directly visible (not just implied by the ratio plot above).
    all_baseline_finite = np.concatenate(
        [g[np.isfinite(g)] for _, _, glo, ghi in baselines for g in (glo, ghi)])
    base_vmax = float(np.percentile(100.0 * all_baseline_finite, 98)) if all_baseline_finite.size else 1.0

    for label, eta_edges, mean_lo_cut, mean_hi_cut in baselines:
        side_tag = "Aside" if eta_edges[0] > 0 else "Cside"
        for lumi_val, grid in [(args.lo, mean_lo_cut), (args.hi, mean_hi_cut)]:
            finite = grid[np.isfinite(grid)]
            if finite.size:
                print(f"{label} @ {lumi_val}: mean={100*np.mean(finite):.3f}%  "
                      f"median={100*np.median(finite):.3f}%  max={100*np.max(finite):.3f}%")
            base.make_plot(
                phi_edges, eta_edges, 100.0 * grid, "viridis", 0.0, base_vmax,
                f"Fake-trigger rate P(score≥4) at lumi={lumi_val} — {label}",
                "fake-trigger rate [%]",
                os.path.join(args.out_dir, f"fake_rate_{lumi_val}_{side_tag}.png"))


if __name__ == "__main__":
    main()
