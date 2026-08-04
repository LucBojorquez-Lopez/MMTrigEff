#!/usr/bin/env python3
"""
Fake-trigger rate vs luminosity, from fake_trigger_rate.py's merged output.

Per-MUON headline number (mean of p_fake_{lumi} over all qualifying muons,
with its standard error across muons) at each target lumi, A/C-side
separately, plus the increase factor between lumi points (rate ratio). This
is the simpler "per road" quantity -- NOT the per-event aggregation (still
under discussion re: real MMT road geometry) -- see the fake_trigger_event
tree in the same file for that once it's settled.

Usage:
  python3 plot_fake_trigger_rate.py --file /eos/.../fake_trigger_rate_516999.root
"""

import argparse
import os
import re

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.EnableImplicitMT()

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

DEFAULT_FILE = os.path.join(EOS_DATA_DIR, "fake_trigger_rate_516999.root")


def setup_style():
    mpl.rcParams.update({
        "font.family":        "serif",
        "font.serif":         ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset":   "stix",
        "font.size":          11,
        "axes.titlesize":     11,
        "axes.labelsize":     10,
        "axes.grid":          True,
        "grid.alpha":         0.35,
        "grid.linestyle":     "--",
        "grid.linewidth":     0.6,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "figure.facecolor":   "white",
    })


def read_muon_tree(path):
    rdf = ROOT.RDataFrame("fake_trigger", path)
    cols = [str(c) for c in rdf.GetColumnNames()]
    p_fake_cols = sorted(
        [c for c in cols if c.startswith("p_fake_")],
        key=lambda c: int(c.split("_")[-1]))
    arr = rdf.AsNumpy(["eta"] + p_fake_cols)
    etas = arr["eta"].astype(np.float64)
    lumis = [int(re.match(r"p_fake_(\d+)", c).group(1)) for c in p_fake_cols]
    p_fake = {lumi: arr[c].astype(np.float64) for lumi, c in zip(lumis, p_fake_cols)}
    return etas, lumis, p_fake


def mean_sem(x):
    n = len(x)
    if n == 0:
        return np.nan, np.nan
    return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(n)) if n > 1 else (float(np.mean(x)), 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=DEFAULT_FILE, help=f"merged fake_trigger_rate.py output (default: {DEFAULT_FILE})")
    ap.add_argument("--rigorous-errors", default=None, metavar="PATH",
                    help="merge_fake_trigger_rigorous_error.py output (mean_a/sigma_fit_a/"
                         "mean_c/sigma_fit_c per lumi) -- fit-parameter-uncertainty sigma, "
                         "combined in QUADRATURE with the muon-sample SEM below for the "
                         "total error bar (independent contributions: one is uncertainty "
                         "in the WLS fit's own parameters, the other is sampling spread "
                         "across muons for a FIXED model)")
    ap.add_argument("--systematic-errors", default=None, metavar="PATH",
                    help="merged fake_trigger_systematic_error.py output (same lumis/"
                         "sigma_fit_a/sigma_fit_c format) -- real-vs-model VMM efficiency "
                         "discrepancy propagated through, combined in QUADRATURE with the "
                         "other two error sources above")
    ap.add_argument("--eta-lo-cut", type=float, default=1.5,
                    help="only muons with |eta| in [this, --eta-hi-cut] count towards the "
                         "final rate (default: 1.5) -- fake_trigger_rate.py itself still "
                         "used the full eta range, this only restricts the final plot")
    ap.add_argument("--eta-hi-cut", type=float, default=2.5)
    ap.add_argument("--out", default=os.path.join(COATTO_DIR, "plots_fake_trigger_rate", "fake_trigger_rate_vs_lumi.png"))
    args = ap.parse_args()

    print(f"Opening {args.file} …", flush=True)
    etas, lumis, p_fake = read_muon_tree(args.file)
    n_total = len(etas)
    abs_etas = np.abs(etas)
    in_range = (abs_etas >= args.eta_lo_cut) & (abs_etas <= args.eta_hi_cut)
    print(f"  {n_total:,} qualifying muons, lumis found: {lumis}")
    print(f"  {int(in_range.sum()):,} / {n_total:,} within |eta| in "
          f"[{args.eta_lo_cut}, {args.eta_hi_cut}]")

    pos, neg = (etas > 0) & in_range, (etas < 0) & in_range

    rigorous = None
    if args.rigorous_errors:
        d = np.load(args.rigorous_errors)
        rig_lumis = [int(round(l)) for l in d["lumis"]]
        rigorous = {lumi: (float(sa), float(sc)) for lumi, sa, sc in
                   zip(rig_lumis, d["sigma_fit_a"], d["sigma_fit_c"])}
        print(f"  loaded fit-parameter-uncertainty sigma from {args.rigorous_errors} "
              f"for lumis {rig_lumis}")

    systematic = None
    if args.systematic_errors:
        d = np.load(args.systematic_errors)
        sys_lumis = [int(round(l)) for l in d["lumis"]]
        systematic = {lumi: (float(sa), float(sc)) for lumi, sa, sc in
                     zip(sys_lumis, d["sigma_fit_a"], d["sigma_fit_c"])}
        print(f"  loaded real-vs-model systematic sigma from {args.systematic_errors} "
              f"for lumis {sys_lumis}")

    setup_style()
    means_a, sems_a, means_c, sems_c = [], [], [], []
    for lumi in lumis:
        ma, sa = mean_sem(p_fake[lumi][pos])
        mc, sc = mean_sem(p_fake[lumi][neg])
        if rigorous is not None and lumi in rigorous:
            sig_a, sig_c = rigorous[lumi]
            sa = float(np.sqrt(sa**2 + sig_a**2))
            sc = float(np.sqrt(sc**2 + sig_c**2))
        elif rigorous is not None:
            print(f"  WARNING: lumi {lumi} not found in --rigorous-errors file, "
                  f"using muon-sample SEM only for this point")
        if systematic is not None and lumi in systematic:
            sys_a, sys_c = systematic[lumi]
            sa = float(np.sqrt(sa**2 + sys_a**2))
            sc = float(np.sqrt(sc**2 + sys_c**2))
        elif systematic is not None:
            print(f"  WARNING: lumi {lumi} not found in --systematic-errors file, "
                  f"not added for this point")
        means_a.append(ma); sems_a.append(sa)
        means_c.append(mc); sems_c.append(sc)
        print(f"  lumi {lumi}: A-side {100*ma:.3f}% ± {100*sa:.3f}%   "
              f"C-side {100*mc:.3f}% ± {100*sc:.3f}%")

    print("\nIncrease factor relative to the lowest lumi point:")
    for i, lumi in enumerate(lumis):
        fa = means_a[i] / means_a[0] if means_a[0] else np.nan
        fc = means_c[i] / means_c[0] if means_c[0] else np.nan
        print(f"  {lumi} / {lumis[0]}: A-side x{fa:.2f}   C-side x{fc:.2f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(lumis, [100 * v for v in means_a], yerr=[100 * v for v in sems_a],
               fmt="o-", color="steelblue", label=r"A-side ($\eta>0$)", capsize=3)
    ax.errorbar(lumis, [100 * v for v in means_c], yerr=[100 * v for v in sems_c],
               fmt="o-", color="firebrick", label=r"C-side ($\eta<0$)", capsize=3)
    ax.set_xlabel(r"Instantaneous luminosity ($\mu\mathrm{b}^{-1}\mathrm{s}^{-1}$)", labelpad=4)
    ax.set_ylabel(r"Fake-trigger rate per muon path, P(score $\geq$ 4) [%]", labelpad=4)
    err_parts = ["muon-sample SEM"]
    if rigorous is not None:
        err_parts.append("fit-parameter uncertainty")
    if systematic is not None:
        err_parts.append("real-vs-model systematic")
    err_note = " (" + " ⊕ ".join(err_parts) + ")"
    ax.set_title("Noise-only fake-trigger rate vs luminosity (per road)" + err_note, pad=10, fontsize=10.5)
    ax.legend(framealpha=0.7, fontsize=9.5, loc="best")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
