#!/usr/bin/env python3
"""
Plots the p-value distribution from cluster_poisson_check.py's merged
output -- the independent sanity check of the noise+signal Poisson rate
model against on-track clusters (raw VMM hits, not ART hits) on run
509818 (not used to fit the model).

For each row (lambda_expected, n_observed), computes a RANDOMISED Poisson
goodness-of-fit p-value:
    p = CDF(n_observed - 1; lambda) + U * PMF(n_observed; lambda)
    (U ~ Uniform(0,1), one fresh draw per row)
This is the standard construction that gives EXACTLY Uniform(0,1) p-values
under a correctly-specified Poisson model, unlike a plain one-sided tail
p-value (which is only conservative, not exact, for discrete
distributions) -- so "the p-value distribution ought to be uniform-ish" is
a precise, checkable claim, not just a rule of thumb.

Produces:
  cluster_poisson_pvalue_hist_layer{1-8}.png  -- per layer
  cluster_poisson_pvalue_hist_all.png          -- combined, all layers
  (each panel also reports a KS-test statistic against Uniform(0,1))

Usage:
  python3 plot_cluster_poisson_check.py --file cluster_poisson_check_509818.root
"""

import argparse
import os

import numpy as np
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt
import ROOT
ROOT.gROOT.SetBatch(True)

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")
DEFAULT_FILE = os.path.join(EOS_DATA_DIR, "cluster_poisson_check_509818.root")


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


def read_tree(path):
    rdf = ROOT.RDataFrame("cluster_poisson", path)
    arr = rdf.AsNumpy(["layer", "n_observed", "lambda_expected", "window_x"])
    return (arr["layer"].astype(np.int32), arr["n_observed"].astype(np.int64),
            arr["lambda_expected"].astype(np.float64), arr["window_x"].astype(np.int32))


def randomized_pvalue(n_observed, lam, rng):
    """Exact-under-H0 randomised Poisson GOF p-value, vectorised."""
    u = rng.random(len(n_observed))
    cdf_below = stats.poisson.cdf(n_observed - 1, lam)
    pmf_at    = stats.poisson.pmf(n_observed, lam)
    return cdf_below + u * pmf_at


def plot_hist(p, title, out_path):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    n = len(p)
    if n == 0:
        ax.text(0.5, 0.5, "no rows", ha="center", va="center", transform=ax.transAxes)
    else:
        counts, edges = np.histogram(p, bins=25, range=(0, 1))
        centers = 0.5 * (edges[:-1] + edges[1:])
        expected = n / 25.0
        err = np.sqrt(expected)
        ax.bar(centers, counts, width=np.diff(edges), color="#31688e", alpha=0.85,
              edgecolor="white", linewidth=0.4, label=f"observed (N={n:,})")
        ax.axhline(expected, color="black", linestyle="--", linewidth=1.2,
                  label=f"uniform expectation ({expected:.0f}/bin)")
        ax.fill_between([0, 1], expected - err, expected + err, color="black", alpha=0.12)

        ks_stat, ks_p = stats.kstest(p, "uniform")
        title = f"{title}\nKS test vs Uniform(0,1): D={ks_stat:.4f}, p={ks_p:.3g}"

    ax.set_xlim(0, 1)
    ax.set_xlabel("Randomised Poisson GOF p-value", labelpad=4)
    ax.set_ylabel("Track states", labelpad=4)
    ax.set_title(title, pad=10, fontsize=9.5)
    ax.legend(framealpha=0.7, fontsize=8.5, loc="best")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--out-dir", default=os.path.join(COATTO_DIR, "plots_cluster_poisson_check"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"Opening {args.file} …")
    layer, n_observed, lam, window_x = read_tree(args.file)
    print(f"  {len(layer):,} rows, window_x: mean {window_x.mean():.2f}  median {np.median(window_x):.0f}")

    rng = np.random.default_rng(args.seed)
    p = randomized_pvalue(n_observed, lam, rng)

    setup_style()
    os.makedirs(args.out_dir, exist_ok=True)

    for l in range(1, 9):
        mask = layer == l
        plot_hist(p[mask], f"Cluster-vs-Poisson-model p-value, layer {l} (run 509818)",
                  os.path.join(args.out_dir, f"cluster_poisson_pvalue_hist_layer{l}.png"))

    plot_hist(p, "Cluster-vs-Poisson-model p-value, all layers combined (run 509818)",
              os.path.join(args.out_dir, "cluster_poisson_pvalue_hist_all.png"))

    print(f"\nOverall mean p-value: {p.mean():.4f} (expect ~0.5 if uniform)")
    print(f"Overall mean n_observed: {n_observed.mean():.4f}   mean lambda_expected: {lam.mean():.4f}")


if __name__ == "__main__":
    main()
