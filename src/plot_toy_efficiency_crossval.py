#!/usr/bin/env python3
"""
Cross-validates toy_efficiency_mmfe8.py's Stage-1 eta-block efficiency
(--use-own-lumi mode) against accumulate_efficiency.C's real measured
efficiency, at the same (sector, layer, eta_block) granularity.

IMPORTANT: for a valid comparison, both inputs must be for the SAME run
(toy_efficiency_mmfe8.py's --use-own-lumi mode uses whichever muon_run you
pass it; accumulate_efficiency.C's real baseline is per-run too) --
mismatched runs will just measure two different periods of data, not model
accuracy. Pass --toy-path / --real-path explicitly; there is no default
run-matching performed here.

Also be aware of the relBCID-window mismatch flagged during design: the
default efficiency_{run}.root (make_efficiency_submit.py with no extra
flags) counts a match at ANY relBCID, while the toy MC can only ever
place hits in the 11 in-time slots. Recommended --real-path:
  changed_channels/ch16/bcid_-6_6/no_engine_no_timeout/efficiency_{run}.root
(from `python3 make_efficiency_submit.py <run> --min-relbcid -6 --max-relbcid 6`,
no --timeout/--engines) -- a wider +-6 window rather than an exact +-5
match, but real ART hits essentially never populate relBCID +-6 anyway, so
this is practically equivalent to +-5 while reusing the submit scaffolding
that already exists under that path (as of this writing, generated but not
yet actually run/merged -- submit it if the merged ROOT file isn't there).

Reads:
  --toy-path  toy_efficiency_mmfe8_{muon_run}_ownlumi.root -- h_num_eta/h_den_eta,
              3-axis (sector[32], layer[8], eta_block[14])
  --real-path efficiency_{run}.root -- h_num/h_den, 4-axis (sector[32], layer[8],
              eta_block[14], LB[2000]) -- summed over ALL LB here (the toy
              side already pools over every event in its own file, so a
              fair comparison sums the real side over its full LB range too)

Produces the same style of comparison as plot_noise_signal_slope_compare.py
(pct_diff heatmaps per layer + combined histogram, ratio heatmaps + combined
histogram, 2D ratio-vs-pct_diff density, printed within-N% proportion):
  eff_pct_diff/layer{L}.png, all_layers_hist.png
  eff_ratio/layer{L}.png, all_layers_hist.png
  ratio_vs_pct_diff.png

Usage:
  python3 plot_toy_efficiency_crossval.py <label> \\
      --toy-path /path/to/toy_efficiency_mmfe8_..._ownlumi.root \\
      --real-path /path/to/efficiency_....root
"""

import argparse
import os
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

import toy_mc as tm

COATTO_DIR = os.path.dirname(os.path.abspath(__file__))

N_SECTORS    = 32
N_LAYERS     = 8
N_ETA_BLOCKS = 14
LB_MAX       = 2000

EXCLUDE_STORAGE = tm.human_to_storage(-6)   # sector -6 behaves badly, excluded
                                             # everywhere else in this project

# eta_block = int((|eta| - 1.3) / 0.1) (see toy_efficiency_mmfe8_v2.py) --
# [1.3,1.5) = blocks 0,1 and [2.5,2.7) = blocks 12,13. Excluded per explicit
# request: these near-edge eta regions have known thinner/less reliable
# statistics on both sides (see project memory -- eta_block 13 in particular
# accounts for the bulk of Stage-1-v2's coverage shortfall, and eta_blocks
# 12/9 show the largest toy-vs-real offsets of any region).
ETA_LO_BLOCK, BIN_W_BLOCK = 1.3, 0.1
EXCLUDE_ETA_RANGES = [(1.3, 1.5), (2.5, 2.7)]
EXCLUDE_ETA_BLOCKS = set()
for _lo, _hi in EXCLUDE_ETA_RANGES:
    EXCLUDE_ETA_BLOCKS.update(range(round((_lo - ETA_LO_BLOCK) / BIN_W_BLOCK),
                                    round((_hi - ETA_LO_BLOCK) / BIN_W_BLOCK)))

PCTLO, PCTHI = 2.5, 97.5
MIN_TRIALS_DEFAULT = 10


def setup_style():
    mpl.rcParams.update({
        "font.family":        "serif",
        "font.serif":         ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset":   "stix",
        "font.size":          11,
        "axes.titlesize":     11,
        "axes.labelsize":     10,
        "xtick.labelsize":    9,
        "ytick.labelsize":    9,
        "axes.grid":          True,
        "grid.alpha":         0.35,
        "grid.linestyle":     "--",
        "grid.linewidth":     0.6,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "figure.facecolor":   "white",
    })


def storage_to_human(s):
    return s + 1 if s < 16 else 15 - s


def thn_to_array_3d(h):
    arr = np.empty((N_SECTORS, N_LAYERS, N_ETA_BLOCKS), dtype=np.float64)
    idx = np.zeros(3, dtype=np.int32)
    for s in range(N_SECTORS):
        idx[0] = s + 1
        for l in range(N_LAYERS):
            idx[1] = l + 1
            for e in range(N_ETA_BLOCKS):
                idx[2] = e + 1
                arr[s, l, e] = h.GetBinContent(idx)
    return arr


def thn_to_array_4d_sum_lb(h):
    """Sums the 4th (LB) axis via THn projection (fast, avoids a
    (32*8*14*2000)-cell Python loop) -- returns (32, 8, 14).

    Unlike the 2D THnBase::Projection(yDim, xDim) case validated elsewhere
    in this project (argument order reversed from the parameter names),
    the 3-argument TH3 overload Projection(xDim, yDim, zDim) maps args
    DIRECTLY to (X, Y, Z) -- verified empirically against a synthetic THnI
    (a distinctive filled bin came out at the expected (X,Y,Z) position
    only for Projection(0, 1, 2), not Projection(2, 1, 0))."""
    proj = h.Projection(0, 1, 2)   # -> TH3, axes (sector, layer, eta_block)
    arr = np.empty((N_SECTORS, N_LAYERS, N_ETA_BLOCKS), dtype=np.float64)
    for s in range(N_SECTORS):
        for l in range(N_LAYERS):
            for e in range(N_ETA_BLOCKS):
                arr[s, l, e] = proj.GetBinContent(s + 1, l + 1, e + 1)
    return arr


def plot_heatmap(grid, title, cbar_label, cmap_name, out_path):
    finite = grid[np.isfinite(grid)]
    fig, ax = plt.subplots(figsize=(8, 6))
    if finite.size == 0:
        ax.text(0.5, 0.5, "no valid cells", ha="center", va="center", transform=ax.transAxes)
    else:
        q_lo, q_hi = np.percentile(finite, [PCTLO, PCTHI])
        masked = np.where((grid >= q_lo) & (grid <= q_hi), grid, np.nan)
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad("white")
        im = ax.imshow(masked.T, origin="lower", aspect="auto", cmap=cmap,
                       vmin=q_lo, vmax=q_hi,
                       extent=[-0.5, N_SECTORS - 0.5, -0.5, N_ETA_BLOCKS - 0.5])
        fig.colorbar(im, ax=ax, label=cbar_label, fraction=0.05, pad=0.03)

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


def plot_value_hist(grid, title, xlabel, color, out_path):
    n_total = grid.size
    finite  = grid[np.isfinite(grid)]
    n_nofit = n_total - finite.size
    fig, ax = plt.subplots(figsize=(8, 6))
    if finite.size == 0:
        ax.text(0.5, 0.5, "no valid cells", ha="center", va="center", transform=ax.transAxes)
    else:
        n = finite.size
        q_lo, q_hi = np.percentile(finite, [PCTLO, PCTHI])
        n_outlier = int(((finite < q_lo) | (finite > q_hi)).sum())
        counts, edges = np.histogram(finite, bins=40, range=(q_lo, q_hi))
        centers = 0.5 * (edges[:-1] + edges[1:])
        p   = counts / n
        err = np.sqrt(np.clip(counts * (1.0 - p), 0.0, None))
        ax.bar(centers, counts, width=np.diff(edges), color=color, alpha=0.85,
              edgecolor="white", linewidth=0.4)
        ax.errorbar(centers, counts, yerr=err, fmt="none", color="black",
                    elinewidth=0.9, capsize=2.0, alpha=0.8)
        ax.axvline(q_lo, color="black", linestyle="--", linewidth=1.0)
        ax.axvline(q_hi, color="black", linestyle="--", linewidth=1.0,
                   label=f"[{PCTLO:.1f}, {PCTHI:.1f}] percentile clip")
        ax.set_xlim(q_lo, q_hi)
        ax.legend(framealpha=0.7, fontsize=8.5, loc="best")
        title = f"{title}\n{n}/{n_total} cells compared, {n_nofit} missing, {n_outlier} outside clip"
    ax.set_xlabel(xlabel, labelpad=4)
    ax.set_ylabel("Cells", labelpad=4)
    ax.set_title(title, pad=10, fontsize=9.5)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _padded_percentile_range(v):
    q_lo, q_hi = np.percentile(v, [PCTLO, PCTHI])
    span   = q_hi - q_lo
    margin = 0.5 * span if span > 0 else 0.1 * max(abs(q_hi), 1.0)
    return q_lo - margin, q_hi + margin


def plot_2d_hist(x, y, xlabel, ylabel, title, out_path):
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    n = x.size
    fig, ax = plt.subplots(figsize=(8, 7))
    if n == 0:
        ax.text(0.5, 0.5, "no valid cells", ha="center", va="center", transform=ax.transAxes)
    else:
        x_lo, x_hi = _padded_percentile_range(x)
        y_lo, y_hi = _padded_percentile_range(y)
        counts, _, _ = np.histogram2d(x, y, bins=60, range=[[x_lo, x_hi], [y_lo, y_hi]])
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_under("white")
        im = ax.imshow(counts.T, origin="lower", aspect="auto",
                       extent=[x_lo, x_hi, y_lo, y_hi], cmap=cmap,
                       norm=mpl.colors.LogNorm(vmin=1, vmax=max(counts.max(), 1)))
        fig.colorbar(im, ax=ax, label="Cells (log scale)", fraction=0.05, pad=0.03)
        # No fixed reference curve here: unlike plot_noise_signal_slope_compare.py's
        # RELATIVE pct_diff (scale-invariant, ratio = 1 + pct_diff/100 exactly),
        # this script's pct_diff is an ABSOLUTE percentage-point difference
        # (toy_eff - real_eff), so ratio = toy_eff / (toy_eff - pct_diff) depends
        # on the cell's own real_eff scale, not just pct_diff -- no single curve
        # to plot.
        ax.axhline(1.0, color="grey", linestyle=":", linewidth=0.8, alpha=0.7)
        ax.axvline(0.0, color="grey", linestyle=":", linewidth=0.8, alpha=0.7)
        ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi)
        title = f"{title} (N={n:,})"
    ax.set_xlabel(xlabel, labelpad=4)
    ax.set_ylabel(ylabel, labelpad=4)
    ax.set_title(title, pad=10)
    ax.grid(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label", help="label for output dir/titles")
    ap.add_argument("--toy-path", required=True, metavar="PATH")
    ap.add_argument("--real-path", required=True, metavar="PATH")
    ap.add_argument("--min-trials", type=int, default=MIN_TRIALS_DEFAULT,
                    help=f"minimum denominator before a cell is compared (default: {MIN_TRIALS_DEFAULT})")
    ap.add_argument("--within-pct", type=float, default=5.0,
                    help="threshold for the printed 'fraction within N%%' summary (default: 5.0)")
    ap.add_argument("--out-dir", default=os.path.join(COATTO_DIR, "plots_toy_efficiency_crossval"))
    args = ap.parse_args()

    rt = ROOT.TFile.Open(args.toy_path)
    if not rt or rt.IsZombie():
        sys.exit(f"ERROR: cannot open {args.toy_path}")
    h_toy_num, h_toy_den = rt.Get("h_num_eta"), rt.Get("h_den_eta")
    if not h_toy_num or not h_toy_den:
        sys.exit("ERROR: h_num_eta / h_den_eta not found in --toy-path")
    toy_num = thn_to_array_3d(h_toy_num)
    toy_den = thn_to_array_3d(h_toy_den)
    rt.Close()

    rr = ROOT.TFile.Open(args.real_path)
    if not rr or rr.IsZombie():
        sys.exit(f"ERROR: cannot open {args.real_path}")
    h_real_num, h_real_den = rr.Get("h_num"), rr.Get("h_den")
    if not h_real_num or not h_real_den:
        sys.exit("ERROR: h_num / h_den not found in --real-path")
    real_num = thn_to_array_4d_sum_lb(h_real_num)
    real_den = thn_to_array_4d_sum_lb(h_real_den)
    rr.Close()

    setup_style()
    out_dir = os.path.join(args.out_dir, str(args.label))

    both_ok = (toy_den >= args.min_trials) & (real_den >= args.min_trials)
    both_ok[EXCLUDE_STORAGE, :, :] = False
    for _e in EXCLUDE_ETA_BLOCKS:
        both_ok[:, :, _e] = False
    with np.errstate(divide="ignore", invalid="ignore"):
        toy_eff  = np.where(both_ok, 100.0 * toy_num / toy_den, np.nan)
        real_eff = np.where(both_ok, 100.0 * real_num / real_den, np.nan)

    n_compared = int(both_ok.sum())
    print(f"Cells compared (both sides >= {args.min_trials} trials): "
          f"{n_compared:,} / {both_ok.size:,}")
    if n_compared == 0:
        sys.exit("ERROR: no comparable cells -- check --toy-path/--real-path are the same run")

    pct_diff = np.where(both_ok, toy_eff - real_eff, np.nan)   # ABSOLUTE pp difference
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(both_ok & (real_eff != 0), toy_eff / real_eff, np.nan)

    n_within = int((np.abs(pct_diff[both_ok]) < args.within_pct).sum())
    print(f"Within {args.within_pct}pp absolute efficiency difference: "
          f"{n_within:,} / {n_compared:,} ({100.0*n_within/n_compared:.1f}%)")
    print(f"Mean toy eff: {np.nanmean(toy_eff):.2f}%   Mean real eff: {np.nanmean(real_eff):.2f}%")
    print(f"Mean (toy - real): {np.nanmean(pct_diff):+.2f}pp   "
          f"Mean |toy - real|: {np.nanmean(np.abs(pct_diff)):.2f}pp")

    metrics = [
        ("eff_pct_diff", pct_diff, "RdBu_r", "#d73027",
         "Toy MC - real efficiency (pp)", "Difference (percentage points)"),
        ("eff_ratio",    ratio,    "RdBu_r", "#31688e",
         "Toy MC / real efficiency ratio", "Ratio"),
    ]
    for i, (subdir, grid, cmap_name, hist_color, cbar_label, xlabel) in enumerate(metrics):
        print(f"Plot {i+1}/3: {subdir} — 8 layers + combined distribution …")
        for layer in range(N_LAYERS):
            plot_heatmap(grid[:, layer, :], f"{cbar_label}, layer {layer+1} — {args.label}",
                        cbar_label, cmap_name,
                        os.path.join(out_dir, subdir, f"layer{layer+1}.png"))
        plot_value_hist(grid, f"{cbar_label}, all layers — {args.label}", xlabel, hist_color,
                        os.path.join(out_dir, subdir, "all_layers_hist.png"))

    print("Plot 3/3: ratio vs pct_diff 2D density …")
    plot_2d_hist(pct_diff, ratio, "Difference (pp)", "Ratio",
                f"Toy/real ratio vs difference, all cells — {args.label}",
                os.path.join(out_dir, "ratio_vs_pct_diff.png"))

    print(f"Done. Plots under {out_dir}")


if __name__ == "__main__":
    main()
