#!/usr/bin/env python3
"""
Signed pull plot: for each (sector, layer, eta_block) cell, how many
sigma away is the REAL measured efficiency from the TOY (Poisson-rate
model) efficiency?
    z = (real_eff - toy_eff) / sqrt(sigma_toy^2 + sigma_real^2)
If the model AND its error propagation are both correct, z should be
~N(0,1) across cells -- this script's combined histogram overlays that
reference directly.

sigma_real: standard binomial SEM, sqrt(p(1-p)/n) with p=real_eff,
n=real_den -- real h_num/h_den are counts of genuine independent
per-crossing match/no-match trials.

sigma_toy: TWO independent contributions combined in quadrature --
  1. Crossing-spread sigma, from the SAME sample-variance formula as
     toy_mc.load_efficiency_map_from_toy_v2 (h_num_eta is a sum of exact
     per-crossing probabilities, not MC successes, so a binomial formula
     is wrong here -- see that function's own docstring), but for the
     eta_block axis: mean=h_num_eta/h_den_eta, var=(h_num_sq_eta -
     h_den_eta*mean^2)/(h_den_eta-1), sigma_crossing=sqrt(var/h_den_eta).
     Captures crossing-to-crossing spread for a FIXED model.
  2. Fit-parameter-uncertainty sigma, from
     stage1_rigorous_error.py's --also-own-lumi output (eta_sigma_fit,
     merged across all split-job universes -- see project memory, "Q7").
     Captures uncertainty in the noise/signal WLS fit's OWN parameters,
     propagated via a SHARED-per-universe grid perturbation (correlated
     across every crossing touching the same cell -- an independent
     per-crossing propagation would undercount this).
These are independent sources (one is "how much do crossings at this
cell vary for a fixed model", the other is "how uncertain is the model
itself"), so they combine in quadrature: sigma_toy = sqrt(sigma_crossing^2
+ sigma_fit^2).

Run once per cross-validation (in-sample agg3runs, out-of-sample 509818)
-- both use the SAME toy-side ownlumi file/rigorous-error output (the toy
side doesn't depend on which real run it's compared against).

Usage:
  python3 plot_toy_efficiency_pull.py agg3runs \\
      --toy-path toy_efficiency_mmfe8_v2_agg3runs_ownlumi.root \\
      --real-path efficiency_agg3runs.root \\
      --rigorous-path stage1_rigorous_error_own.npz
"""

import argparse
import os
import sys

import numpy as np
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

import plot_toy_efficiency_crossval as xv

COATTO_DIR = os.path.dirname(os.path.abspath(__file__))

N_SECTORS    = xv.N_SECTORS
N_LAYERS     = xv.N_LAYERS
N_ETA_BLOCKS = xv.N_ETA_BLOCKS
EXCLUDE_STORAGE     = xv.EXCLUDE_STORAGE
EXCLUDE_ETA_BLOCKS  = xv.EXCLUDE_ETA_BLOCKS
PCTLO, PCTHI = xv.PCTLO, xv.PCTHI
MIN_TRIALS_DEFAULT = xv.MIN_TRIALS_DEFAULT


def storage_to_human(s):
    return xv.storage_to_human(s)


def toy_crossing_sigma(toy_num, toy_num_sq, toy_den):
    """Same sample-variance formula as toy_mc.load_efficiency_map_from_toy_v2,
    vectorised over the full (sector,layer,eta_block) grid instead of a
    per-VMM Python loop. Returns (mean, sigma), den<2 -> sigma=0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(toy_den > 0, toy_num / toy_den, 0.0)
        var  = np.where(toy_den >= 2,
                        np.clip((toy_num_sq - toy_den * mean**2) / np.maximum(toy_den - 1.0, 1.0), 0.0, None),
                        0.0)
        sigma = np.where(toy_den >= 2, np.sqrt(var / np.maximum(toy_den, 1.0)), 0.0)
    return mean, sigma


def plot_pull_heatmap(z, title, out_path, zmax=5.0):
    fig, ax = plt.subplots(figsize=(8, 6))
    finite = z[np.isfinite(z)]
    if finite.size == 0:
        ax.text(0.5, 0.5, "no valid cells", ha="center", va="center", transform=ax.transAxes)
    else:
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("white")
        im = ax.imshow(z.T, origin="lower", aspect="auto", cmap=cmap,
                       vmin=-zmax, vmax=zmax,
                       extent=[-0.5, N_SECTORS - 0.5, -0.5, N_ETA_BLOCKS - 0.5])
        fig.colorbar(im, ax=ax, label=r"Pull $z = (\mathrm{real}-\mathrm{toy})/\sigma$",
                     fraction=0.05, pad=0.03)
    ax.set_xticks(range(N_SECTORS))
    ax.set_xticklabels([f"{storage_to_human(s):+d}" for s in range(N_SECTORS)],
                       rotation=90, fontsize=6)
    ax.set_yticks(range(N_ETA_BLOCKS))
    ax.set_xlabel("Sector", labelpad=6)
    ax.set_ylabel("Eta block", labelpad=4)
    ax.set_title(title, pad=10)
    ax.grid(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pull_hist(z, title, out_path):
    finite = z[np.isfinite(z)]
    fig, ax = plt.subplots(figsize=(8, 6))
    if finite.size == 0:
        ax.text(0.5, 0.5, "no valid cells", ha="center", va="center", transform=ax.transAxes)
    else:
        n = finite.size
        lo, hi = -6.0, 6.0
        counts, edges = np.histogram(finite, bins=48, range=(lo, hi))
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges)
        density = counts / (n * widths)
        err = np.sqrt(np.clip(counts, 0.0, None)) / (n * widths)
        ax.bar(centers, density, width=widths, color="#31688e", alpha=0.85,
              edgecolor="white", linewidth=0.4, label=f"observed (N={n:,})")
        ax.errorbar(centers, density, yerr=err, fmt="none", color="black",
                    elinewidth=0.8, capsize=1.5, alpha=0.7)

        xx = np.linspace(lo, hi, 400)
        ax.plot(xx, stats.norm.pdf(xx), color="black", linestyle="--", linewidth=1.3,
               label="unit Gaussian N(0,1)")

        ks_stat, ks_p = stats.kstest(finite, "norm")
        mean, std = finite.mean(), finite.std(ddof=1)
        n_out5 = int((np.abs(finite) > 5.0).sum())
        title = (f"{title}\nmean={mean:+.3f}  std={std:.3f}  "
                f"KS vs N(0,1): D={ks_stat:.4f}  |z|>5: {n_out5}/{n}")

    ax.set_xlim(-6, 6)
    ax.set_xlabel(r"Pull $z = (\mathrm{real}-\mathrm{toy})/\sqrt{\sigma_\mathrm{real}^2+\sigma_\mathrm{toy}^2}$",
                 labelpad=4)
    ax.set_ylabel("Density", labelpad=4)
    ax.set_title(title, pad=10, fontsize=9.5)
    ax.legend(framealpha=0.7, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label", help="label for output dir/titles (e.g. agg3runs, run509818_independent)")
    ap.add_argument("--toy-path", required=True, metavar="PATH")
    ap.add_argument("--real-path", required=True, metavar="PATH")
    ap.add_argument("--rigorous-path", required=True, metavar="PATH",
                    help="stage1_rigorous_error.py --also-own-lumi merged output (eta_sigma_fit)")
    ap.add_argument("--min-trials", type=int, default=MIN_TRIALS_DEFAULT)
    ap.add_argument("--out-dir", default=os.path.join(COATTO_DIR, "plots_toy_efficiency_pull"))
    args = ap.parse_args()

    rt = ROOT.TFile.Open(args.toy_path)
    if not rt or rt.IsZombie():
        sys.exit(f"ERROR: cannot open {args.toy_path}")
    h_toy_num, h_toy_den, h_toy_num_sq = rt.Get("h_num_eta"), rt.Get("h_den_eta"), rt.Get("h_num_sq_eta")
    if not h_toy_num or not h_toy_den or not h_toy_num_sq:
        sys.exit("ERROR: h_num_eta / h_den_eta / h_num_sq_eta not found in --toy-path (v2 output required)")
    toy_num    = xv.thn_to_array_3d(h_toy_num)
    toy_den    = xv.thn_to_array_3d(h_toy_den)
    toy_num_sq = xv.thn_to_array_3d(h_toy_num_sq)
    rt.Close()

    rr = ROOT.TFile.Open(args.real_path)
    if not rr or rr.IsZombie():
        sys.exit(f"ERROR: cannot open {args.real_path}")
    h_real_num, h_real_den = rr.Get("h_num"), rr.Get("h_den")
    if not h_real_num or not h_real_den:
        sys.exit("ERROR: h_num / h_den not found in --real-path")
    real_num = xv.thn_to_array_4d_sum_lb(h_real_num)
    real_den = xv.thn_to_array_4d_sum_lb(h_real_den)
    rr.Close()

    print(f"Loading fit-parameter-uncertainty sigma from {args.rigorous_path} …")
    d = np.load(args.rigorous_path)
    eta_sigma_fit = d["eta_sigma_fit"]   # (32, 8, 14)
    if eta_sigma_fit.shape != (N_SECTORS, N_LAYERS, N_ETA_BLOCKS):
        sys.exit(f"ERROR: eta_sigma_fit shape {eta_sigma_fit.shape} != "
                f"({N_SECTORS},{N_LAYERS},{N_ETA_BLOCKS})")

    both_ok = (toy_den >= args.min_trials) & (real_den >= args.min_trials)
    both_ok[EXCLUDE_STORAGE, :, :] = False
    for _e in EXCLUDE_ETA_BLOCKS:
        both_ok[:, :, _e] = False
    n_compared = int(both_ok.sum())
    print(f"Cells compared (both sides >= {args.min_trials} trials): {n_compared:,} / {both_ok.size:,}")
    if n_compared == 0:
        sys.exit("ERROR: no comparable cells -- check --toy-path/--real-path are the same run")

    toy_mean, toy_sigma_crossing = toy_crossing_sigma(toy_num, toy_num_sq, toy_den)
    sigma_fit_clean = np.nan_to_num(eta_sigma_fit, nan=0.0)
    sigma_toy = np.sqrt(toy_sigma_crossing**2 + sigma_fit_clean**2)

    with np.errstate(divide="ignore", invalid="ignore"):
        real_eff = np.where(real_den > 0, real_num / real_den, np.nan)
        sigma_real = np.sqrt(np.clip(real_eff * (1.0 - real_eff), 0.0, None) / np.maximum(real_den, 1.0))

    denom = np.sqrt(sigma_toy**2 + sigma_real**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(both_ok & (denom > 0), (real_eff - toy_mean) / denom, np.nan)

    n_nan_denom = int((both_ok & (denom <= 0)).sum())
    if n_nan_denom:
        print(f"  WARNING: {n_nan_denom} otherwise-comparable cells have sigma_total=0 "
              f"(both sigma_toy and sigma_real are 0) -- excluded from z (shown as NaN)")

    finite_z = z[np.isfinite(z)]
    print(f"Mean toy eff: {100*np.nanmean(np.where(both_ok, toy_mean, np.nan)):.2f}%   "
          f"Mean real eff: {100*np.nanmean(np.where(both_ok, real_eff, np.nan)):.2f}%")
    print(f"Pull z: mean={finite_z.mean():+.3f}  std={finite_z.std(ddof=1):.3f}  "
          f"(N={finite_z.size:,}) -- expect ~N(0,1) if the model and its errors are both correct")

    xv.setup_style()
    out_dir = os.path.join(args.out_dir, str(args.label))

    for layer in range(N_LAYERS):
        plot_pull_heatmap(z[:, layer, :], f"Pull z=(real-toy)/sigma, layer {layer+1} — {args.label}",
                         os.path.join(out_dir, "pull_heatmap", f"layer{layer+1}.png"))
    plot_pull_hist(z, f"Pull z=(real-toy)/sigma, all layers — {args.label}",
                   os.path.join(out_dir, "pull_hist_all_layers.png"))

    print(f"Done. Plots under {out_dir}")


if __name__ == "__main__":
    main()
