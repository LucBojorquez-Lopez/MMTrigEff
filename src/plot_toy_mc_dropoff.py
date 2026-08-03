#!/usr/bin/env python3
"""
Trigger-efficiency drop-off vs luminosity: reads several toy_mc TTrees (one
per luminosity -- the output of toy_mc.py fed with toy_efficiency_mmfe8.py's
per-lumi efficiency maps via --toy-eff-path), computes the OVERALL
P(score >= threshold) at each luminosity (A-side and C-side separately),
and plots the trend.

Usage:
  python3 plot_toy_mc_dropoff.py \\
      --input 20000=/eos/.../toy_mc_..._lumi20000.root \\
      --input 50000=/eos/.../toy_mc_..._lumi50000.root \\
      --input 75000=/eos/.../toy_mc_..._lumi75000.root \\
      --threshold 4 --out plots_toy_mc/dropoff_vs_lumi.png

Each --input is LABEL=PATH; LABEL is parsed as a float lumi value for the
x-axis when possible (recommended), otherwise plotted as an ordered
category. Repeatable, at least 2 needed for a meaningful trend.

Error bars: overall_trigger_eff()'s naive binomial SEM treats every
muon-replica row as an independent Bernoulli trial. It isn't -- many rows
come from the SAME muon (replicas) or muons that cross the SAME real VMM,
and diag_vmm_reuse_variance.py found the resulting parameter-uncertainty
variance is undercounted by ~70-260x on real bins (see
dropoff_rigorous_error.py, which computes the correctly-scaled version via
a shared-per-VMM-per-universe draw over the full real muon sample). The
naive SEM is technically plotted (the errorbar() call has always been
there) but is so undersized against ~60M "independent" rows that it's
invisible -- pass --rigorous-errors to override it with the correct one.

  python3 plot_toy_mc_dropoff.py ... \\
      --rigorous-errors /eos/.../dropoff_rigorous_error_516999.npz
"""

import argparse
import os
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

import plot_toy_mc as base   # reuses read_tree, ETA_LO/ETA_HI

COATTO_DIR = os.path.dirname(os.path.abspath(__file__))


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


def parse_input(s):
    if "=" not in s:
        raise argparse.ArgumentTypeError(f"--input '{s}' must be LABEL=PATH")
    label, path = s.split("=", 1)
    return label, path


def overall_trigger_eff(scores, threshold):
    """Scalar P(score >= threshold) + binomial standard error, over the
    whole (unbinned) sample -- the drop-off plot's per-lumi point."""
    n = len(scores)
    if n == 0:
        return np.nan, np.nan
    p = float((scores >= threshold).sum()) / n
    err = np.sqrt(p * (1.0 - p) / n)
    return p, err


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", action="append", required=True, type=parse_input,
                    metavar="LABEL=PATH", help="repeatable; LABEL parsed as a lumi "
                    "value for the x-axis when possible")
    ap.add_argument("--threshold", type=int, default=4,
                    help="minimum score counted as a successful trigger (default: 4)")
    ap.add_argument("--rigorous-errors", default=None, metavar="PATH",
                    help="dropoff_rigorous_error.py's (err_a/err_c keys) or the v2-model-"
                         "consistent dropoff_rigorous_error_v2.py's (merged: sigma_fit_a/"
                         "sigma_fit_c keys) .npz output -- overrides the naive (too-tight) "
                         "binomial SEM with the correctly-scaled one, matched to each "
                         "--input by its numeric lumi label")
    ap.add_argument("--systematic-errors", default=None, metavar="PATH",
                    help="merged dropoff_systematic_error.py output (same lumis/sigma_fit_a/"
                         "sigma_fit_c format) -- real-vs-model VMM efficiency discrepancy "
                         "propagated through, combined in QUADRATURE with --rigorous-errors "
                         "above")
    ap.add_argument("--eta-lo-cut", type=float, default=1.5,
                    help="only muons with |eta| in [this, --eta-hi-cut] count towards the "
                         "final dropoff curve (default: 1.5) -- the fit/computation itself "
                         "still used the full eta range upstream, this only restricts what "
                         "gets shown in the final plot")
    ap.add_argument("--eta-hi-cut", type=float, default=2.5)
    ap.add_argument("--out", default=os.path.join(COATTO_DIR, "plots_toy_mc", "dropoff_vs_lumi.png"))
    args = ap.parse_args()

    if len(args.input) < 2:
        sys.exit("ERROR: need at least 2 --input entries for a trend")

    points = []   # (x_value_or_None, label, path)
    for label, path in args.input:
        try:
            x = float(label)
        except ValueError:
            x = None
        points.append((x, label, path))

    numeric = all(x is not None for x, _, _ in points)
    if numeric:
        points.sort(key=lambda t: t[0])
        xvals = [x for x, _, _ in points]
    else:
        xvals = list(range(len(points)))
    labels = [lbl for _, lbl, _ in points]

    setup_style()
    eff_a, err_a, eff_c, err_c = [], [], [], []
    for x, label, path in points:
        print(f"Reading {label} -> {path} …")
        scores, etas, phis = base.read_tree(path)
        abs_etas = np.abs(etas)
        in_range = (abs_etas >= args.eta_lo_cut) & (abs_etas <= args.eta_hi_cut)
        pos, neg = (etas > 0) & in_range, (etas < 0) & in_range
        pa, ea = overall_trigger_eff(scores[pos], args.threshold)
        pc, ec = overall_trigger_eff(scores[neg], args.threshold)
        eff_a.append(pa); err_a.append(ea)
        eff_c.append(pc); err_c.append(ec)
        print(f"  A-side: {100*pa:.2f}% +/- {100*ea:.2f}% (naive)   "
              f"C-side: {100*pc:.2f}% +/- {100*ec:.2f}% (naive)")

    if args.rigorous_errors:
        print(f"\nOverriding naive SEM with rigorous shared-draw errors from "
              f"{args.rigorous_errors} …")
        rig = np.load(args.rigorous_errors)
        rig_lumis = rig["lumis"]
        a_key, c_key = ("sigma_fit_a", "sigma_fit_c") if "sigma_fit_a" in rig.files else ("err_a", "err_c")
        for i, x in enumerate(xvals):
            match = np.where(np.isclose(rig_lumis, x))[0]
            if len(match) == 0:
                print(f"  WARNING: no rigorous-error entry for lumi={x}, keeping naive SEM")
                continue
            j = match[0]
            err_a[i] = float(rig[a_key][j])
            err_c[i] = float(rig[c_key][j])
            print(f"  lumi={x}: A-side +/- {100*err_a[i]:.4f}% (rigorous)   "
                  f"C-side +/- {100*err_c[i]:.4f}% (rigorous)")

    if args.systematic_errors:
        print(f"\nAdding real-vs-model systematic errors from "
              f"{args.systematic_errors} in quadrature …")
        sysd = np.load(args.systematic_errors)
        sys_lumis = sysd["lumis"]
        for i, x in enumerate(xvals):
            match = np.where(np.isclose(sys_lumis, x))[0]
            if len(match) == 0:
                print(f"  WARNING: no systematic-error entry for lumi={x}, not added")
                continue
            j = match[0]
            sys_a = float(sysd["sigma_fit_a"][j])
            sys_c = float(sysd["sigma_fit_c"][j])
            err_a[i] = float(np.sqrt(err_a[i]**2 + sys_a**2))
            err_c[i] = float(np.sqrt(err_c[i]**2 + sys_c**2))
            print(f"  lumi={x}: A-side +/- {100*err_a[i]:.4f}% (+ systematic)   "
                  f"C-side +/- {100*err_c[i]:.4f}%")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(xvals, [100*v for v in eff_a], yerr=[100*v for v in err_a],
               fmt="o-", color="steelblue", label=r"A-side ($\eta>0$)", capsize=3)
    ax.errorbar(xvals, [100*v for v in eff_c], yerr=[100*v for v in err_c],
               fmt="o-", color="firebrick", label=r"C-side ($\eta<0$)", capsize=3)

    if numeric:
        ax.set_xlabel(r"Instantaneous luminosity ($\mu\mathrm{b}^{-1}\mathrm{s}^{-1}$)", labelpad=4)
    else:
        ax.set_xticks(xvals)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Sample", labelpad=4)

    ax.set_ylabel(f"Trigger efficiency, P(score $\\geq$ {args.threshold}) [%]", labelpad=4)
    ax.set_title("Trigger efficiency drop-off vs luminosity", pad=10)
    ax.legend(framealpha=0.7, fontsize=9.5, loc="best")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
