#!/usr/bin/env python3
"""
Noise occupancy vs luminosity, per MMFE8 (16 lines, sector -6 excluded,
curves averaged over all other sectors/layers/VMMs-within-the-MMFE8/
relBCID slots), swept across a wide luminosity range.

Model: real_grids_v2.npz's noise_intercept/noise_slope already give the
per-(sector,layer,VMM,relBCID) cell's Poisson RATE lambda(L) = intercept +
slope*L directly (not occupancy -- this is the whole point of the Q1-Q9
redesign: fitting in log-rate space, lambda = -ln(1-occupancy), makes the
occupancy-space extrapolation occ(L) = 1 - exp(-lambda(L)) automatically
bounded in [0,1] for ANY lambda, no matter how large L grows. There is no
"naive linear-in-occupancy" model left anywhere in this pipeline to
contrast against (that WAS the old version of this script's whole point,
back when the fit itself was linear in occupancy) -- so this is now a
pure calibration/sanity-check sweep of the model's own behaviour, not a
before/after comparison.

Usage:
  python3 noise_occupancy_saturation.py \\
      --lumi-lo 10000 --lumi-hi 1000000 --lumi-step 10000
"""

import argparse
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

import toy_mc as tm

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

EXCLUDE_STORAGE = tm.human_to_storage(-6)   # sector -6, disregarded everywhere

N_MMFE8      = 16
N_VMM_PER_MMFE8 = 8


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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grids-path", default=os.path.join(COATTO_DIR, "real_grids_v2.npz"))
    ap.add_argument("--lumi-lo", type=float, default=10000.0)
    ap.add_argument("--lumi-hi", type=float, default=1000000.0)
    ap.add_argument("--lumi-step", type=float, default=10000.0)
    ap.add_argument("--out", default=os.path.join(
        COATTO_DIR, "plots_noise_saturation", "occupancy_saturation_vs_lumi.png"))
    ap.add_argument("--ymax", type=float, default=None,
                    help="y-axis upper bound, percent (default: auto, which includes the "
                         "100%% reference line -- pass e.g. 10 to zoom in when the data "
                         "never gets close to saturating within the plotted lumi range")
    ap.add_argument("--color-by-eta", action="store_true",
                    help="label the colorbar by |eta| instead of MMFE8 index -- MMFE8 0 "
                         "-> |eta|=2.7, MMFE8 15 -> |eta|=1.3, linear in between. This is "
                         "an APPROXIMATION (real MMFE8-to-eta mapping isn't exactly linear) "
                         "requested explicitly to relabel the existing per-MMFE8 curves "
                         "without recomputing anything -- the colors/curves are identical "
                         "to the MMFE8-indexed version, only the colorbar tick labels change")
    ap.add_argument("--vline", action="append", default=[], metavar="LUMI:LABEL",
                    help="repeatable; draws a vertical reference line at LUMI with LABEL "
                         "(e.g. --vline 21000:'Run 2 & 3')")
    args = ap.parse_args()

    print(f"Loading noise grids from {args.grids_path} …")
    d = np.load(args.grids_path)
    noise_intercept, noise_slope = d["noise_intercept"], d["noise_slope"]   # (32,8,128,11)

    lumis = np.arange(args.lumi_lo, args.lumi_hi + args.lumi_step / 2.0, args.lumi_step)
    print(f"Sweeping {len(lumis)} lumi points: {lumis[0]:.0f} .. {lumis[-1]:.0f} step {args.lumi_step:.0f}")

    valid = np.isfinite(noise_intercept) & np.isfinite(noise_slope)
    valid[EXCLUDE_STORAGE, :, :, :] = False

    occ_lines = np.full((N_MMFE8, len(lumis)), np.nan)

    for m in range(N_MMFE8):
        vmm_lo, vmm_hi = m * N_VMM_PER_MMFE8, (m + 1) * N_VMM_PER_MMFE8
        cell_mask = valid[:, :, vmm_lo:vmm_hi, :]
        n_cells = int(cell_mask.sum())
        if n_cells == 0:
            print(f"  MMFE8 {m}: no valid cells, skipping")
            continue

        icpt = noise_intercept[:, :, vmm_lo:vmm_hi, :][cell_mask]
        slp  = noise_slope[:, :, vmm_lo:vmm_hi, :][cell_mask]

        lam = np.clip(icpt[:, None] + slp[:, None] * lumis[None, :], 0.0, None)   # (n_cells, n_lumi)
        occ = 1.0 - np.exp(-lam)
        occ_lines[m] = 100.0 * occ.mean(axis=0)

        print(f"  MMFE8 {m}: {n_cells} valid cells, "
              f"occ@{lumis[0]:.0f}={occ_lines[m,0]:.2f}%  occ@{lumis[-1]:.0f}={occ_lines[m,-1]:.1f}%")

    setup_style()
    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / (N_MMFE8 - 1)) for i in range(N_MMFE8)]

    for m in range(N_MMFE8):
        if np.all(np.isnan(occ_lines[m])):
            continue
        ax.plot(lumis, occ_lines[m], "-", color=colors[m], linewidth=1.6, alpha=0.95)

    if args.ymax is None:
        # auto-scale to the DATA's own range first (fixes --lumi-hi zoom
        # variants: forcing a fixed 0-105 range wastes most of the visible
        # axis when the swept lumi range never gets close to saturating),
        # then draw the 100% reference line and re-apply the same limits
        # so the line itself (an axhline participates in autoscale too)
        # doesn't silently pull the range back out to 100+.
        ax.relim()
        ax.autoscale_view()
        ymax_auto = ax.get_ylim()[1]
        ax.set_ylim(0.0, ymax_auto * 1.05)
        ax.axhline(100.0, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
        ax.set_ylim(0.0, ymax_auto * 1.05)
    else:
        ax.set_ylim(0.0, args.ymax)

    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin=0, vmax=N_MMFE8 - 1))
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.046, ticks=range(N_MMFE8))
    if args.color_by_eta:
        eta_at = lambda m: 2.7 - m * (2.7 - 1.3) / (N_MMFE8 - 1)
        cbar.set_ticklabels([f"{eta_at(m):.2f}" for m in range(N_MMFE8)])
        cbar.set_label("|η| approximate", fontsize=11)
    else:
        cbar.set_label("MMFE8 index", fontsize=11)

    for spec in args.vline:
        lumi_str, _, label = spec.partition(":")
        lumi_v = float(lumi_str)
        ax.axvline(lumi_v, color="grey", linewidth=1.0, linestyle="--", alpha=0.8)
        if label:
            ax.text(lumi_v, ax.get_ylim()[1] * 0.98, label, rotation=90,
                    ha="right", va="top", fontsize=8, color="dimgrey")

    ax.set_xlabel(r"Instantaneous luminosity ($\mu\mathrm{b}^{-1}\mathrm{s}^{-1}$)", labelpad=4)
    ax.set_ylabel("Noise occupancy [%]", labelpad=4)
    ax.set_title("Noise occupancy vs luminosity", pad=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
