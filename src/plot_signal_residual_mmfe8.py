#!/usr/bin/env python3
"""
Per-MMFE8 estimate of the muon-only ART hit contribution ("muon excess") --
MMFE8-pooled counterpart to plot_signal_residual.py, using the MMFE8-native
signal data from art_signal_vmm_mmfe8_multirun.py (which widens the
hit-matching criterion from same-VMM to same-MMFE8, recovering hits that
leak across VMM boundaries) instead of art_signal_vmm.py's per-VMM data.

Same fixed-slope-residual method as plot_signal_residual.py: fix the
cavern-background slope to noise's well-measured value for that (sector,
layer, MMFE8) cell, fit only the residual intercept from signal (weighted
mean, no lever-arm needed). Reported quantity is the same:
  muon_excess = residual_intercept_signal - intercept_noise

Noise has NO MMFE8-native rerun (none needed -- it already captures every
hit in its sector regardless of within-VMM position). Instead, noise's
existing per-VMM (128) histograms are POOLED to MMFE8 (16) at analysis time
by summing each contiguous group of VMM_PER_MMFE8=8 VMMs -- exactly the
pool_to_mmfe8() done in plot_noise_signal_slope_compare_mmfe8.py -- so that
the muon_excess subtraction compares noise and signal apples-to-apples at
the same (sector, layer, MMFE8) granularity.

Normalisation (the one subtlety that differs from plot_signal_residual.py):
noise's trials histogram is sector-wide (doesn't vary by layer/VMM/MMFE8),
so summing k VMMs' worth of hits into an MMFE8 cell REQUIRES an explicit
factor of k in the denominator to keep occupancy a valid rate -- this was
already true per-VMM (k=1, no-op) and stays true per-MMFE8 (k=8, or k=8*n
when n MMFE8 cells are further aggregated for the lumi-resolved group view;
"how many actual VMMs does this aggregation span" is what the noise
denominator structurally needs). Signal's trials, by contrast, is a genuine
per-(sector,layer,MMFE8)-crossing count that already sums correctly and
proportionally via plain array summation when multiple cells are
aggregated -- so signal only ever needs ONE constant factor of
VMM_PER_MMFE8=8 (per-MMFE8-total -> average-per-VMM conversion), never
multiplied further by how many MMFE8 cells a curve spans (verified in
plot_art_signal_vmm_mmfe8.py: aggregating 16 identical-rate MMFE8 cells
must reproduce the same single-cell rate, not divide it by 16 again). Both
sides land in the same "average per-VMM occupancy" units, valid for the
muon_excess subtraction.

Reads:
  <noise-input>  -- h_noise_hits, h_noise_hits_sq, h_noise_trials (VMM-level,
                     128 -- pooled to MMFE8 here at analysis time)
  <signal-input> -- h_signal_hits, h_signal_trials (MMFE8-native, 16 --
                     from art_signal_vmm_mmfe8_multirun.py)

Produces 8 per-layer heatmaps (MMFE8 vs signed sector) plus one all-layers-
combined distribution histogram of muon_excess, same conventions as
plot_signal_residual.py:
  muon_excess/layer{L}.png
  muon_excess/all_layers_hist.png

Also produces the lumi-resolved view, same 4-tier layout as
plot_art_signal_vmm_mmfe8.py (overall / per-MMFE8 / per-sector per-MMFE8 /
per-sector-per-layer), plotting the un-averaged per-lumi-bin points:
  muon_excess_vs_lumi/overall_vs_lumi.png
  muon_excess_vs_lumi/mmfe8_vs_lumi.png
  muon_excess_vs_lumi/per_sector/s{+-}{NN}_mmfe8_vs_lumi.png    (32 files)
  muon_excess_vs_lumi/per_sector_layer/s{+-}{NN}_layers_vs_lumi.png (32 files)

Usage:
  python3 plot_signal_residual_mmfe8.py <run_label> \\
      --noise-input /path/to/art_noise_multirun_....root \\
      --signal-input /path/to/art_signal_mmfe8_multirun_....root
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

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

# ── Must match art_noise_vmm.py / art_signal_vmm_mmfe8_multirun.py ──────────────
LUMI_LO     = 14000.0
LUMI_HI     = 24000.0
BIN_W       = 200.0
N_LUMI_BINS = int((LUMI_HI - LUMI_LO) / BIN_W)   # 50
N_SECTORS   = 32
N_LAYERS    = 8
N_VMM       = 128
N_BC_SLOT   = 11

VMM_PER_MMFE8 = 8
N_MMFE8       = N_VMM // VMM_PER_MMFE8   # 16

PCTLO, PCTHI = 2.5, 97.5   # color-scale / distribution clip percentiles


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


def sector_label(human):
    return f"s{'+' if human > 0 else '-'}{abs(human):02d}"


# ── Dense-array loading ──────────────────────────────────────────────────────────

def thn_to_array(h, shape):
    arr = np.empty(shape, dtype=np.float64)
    idx = np.zeros(len(shape), dtype=np.int32)
    if len(shape) == 4:
        for i0 in range(shape[0]):
            idx[0] = i0 + 1
            for i1 in range(shape[1]):
                idx[1] = i1 + 1
                for i2 in range(shape[2]):
                    idx[2] = i2 + 1
                    for i3 in range(shape[3]):
                        idx[3] = i3 + 1
                        arr[i0, i1, i2, i3] = h.GetBinContent(idx)
    elif len(shape) == 2:
        for i0 in range(shape[0]):
            idx[0] = i0 + 1
            for i1 in range(shape[1]):
                idx[1] = i1 + 1
                arr[i0, i1] = h.GetBinContent(idx)
    elif len(shape) == 5:
        for i0 in range(shape[0]):
            idx[0] = i0 + 1
            for i1 in range(shape[1]):
                idx[1] = i1 + 1
                for i2 in range(shape[2]):
                    idx[2] = i2 + 1
                    for i3 in range(shape[3]):
                        idx[3] = i3 + 1
                        for i4 in range(shape[4]):
                            idx[4] = i4 + 1
                            arr[i0, i1, i2, i3, i4] = h.GetBinContent(idx)
    else:
        raise ValueError("thn_to_array only supports 2D, 4D or 5D histograms")
    return arr


def pool_to_mmfe8(arr4d):
    """(N_SECTORS, N_LAYERS, N_VMM, N_LUMI_BINS) -> (N_SECTORS, N_LAYERS,
    N_MMFE8, N_LUMI_BINS), summing each contiguous group of VMM_PER_MMFE8
    VMMs -- identical to plot_noise_signal_slope_compare_mmfe8.py's
    pool_to_mmfe8()."""
    s = arr4d.shape
    return arr4d.reshape(s[0], s[1], N_MMFE8, VMM_PER_MMFE8, s[3]).sum(axis=3)


# ── Per-cell fits ────────────────────────────────────────────────────────────────

def wls_fit_grid_noise_mmfe8(hits_mmfe8, hits_sq_mmfe8, trials, bin_centres, min_trials):
    """Gaussian sum-of-squares WLS fit, one per (sector, layer, MMFE8) cell.
    hits/hits_sq already pooled to (N_SECTORS, N_LAYERS, N_MMFE8, N_LUMI_BINS).
    trials still (N_SECTORS, N_LUMI_BINS) (sector-wide) -- scaled by
    VMM_PER_MMFE8=8, since each cell here IS exactly one MMFE8 (8 VMMs)."""
    N = trials[:, None, None, :] * VMM_PER_MMFE8 * np.ones((1, N_LAYERS, N_MMFE8, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = hits_mmfe8 / N
        var  = (hits_sq_mmfe8 - N * mean ** 2) / (N - 1.0)
    var = np.where(np.isfinite(var), np.clip(var, 0.0, None), np.nan)

    valid = (trials[:, None, None, :] >= min_trials) & (N >= 2) & np.isfinite(var)
    y    = np.where(valid, 100.0 * mean / N_BC_SLOT, np.nan)
    yerr = np.where(valid, 100.0 * np.sqrt(var / N) / N_BC_SLOT, np.nan)

    ok = valid & (yerr > 0)
    rev_cumsum = np.cumsum(ok[..., ::-1], axis=-1)[..., ::-1]
    is_last = ok & (rev_cumsum == 1)
    fit_mask = ok & ~is_last

    n_fit = fit_mask.sum(axis=-1)
    w = np.where(fit_mask, 1.0 / np.where(yerr > 0, yerr ** 2, np.inf), 0.0)
    x = bin_centres
    y_masked = np.where(fit_mask, y, 0.0)

    S0  = w.sum(axis=-1)
    Sx  = (w * x).sum(axis=-1)
    Sy  = (w * y_masked).sum(axis=-1)
    Sxx = (w * x * x).sum(axis=-1)
    Sxy = (w * x * y_masked).sum(axis=-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        xbar = Sx / S0
        ybar = Sy / S0
        ssxx = Sxx - S0 * xbar * xbar
        ssxy = Sxy - S0 * xbar * ybar
        slope     = ssxy / ssxx
        intercept = ybar - slope * xbar

    good = (n_fit >= 3) & (S0 > 0) & (ssxx > 0) & np.isfinite(slope) & np.isfinite(intercept)
    return np.where(good, intercept, np.nan), np.where(good, slope, np.nan)


def fixed_slope_residual_grid_signal_mmfe8(hits, trials, slope_fixed, bin_centres,
                                            min_trials, min_points=1):
    """Per (sector, layer, MMFE8) cell: weighted-mean single-parameter WLS
    fit of the intercept with the slope FIXED to slope_fixed (from noise).
    hits/trials are MMFE8-native (already a per-crossing-event total across
    up to 8 VMMs), so N uses the same CONSTANT factor of VMM_PER_MMFE8=8 as
    plot_art_signal_vmm_mmfe8.py's occupancy() -- converting the per-MMFE8
    total into an average-per-VMM rate, comparable to noise's per-cell N
    above (which is also exactly 8 VMMs per cell here)."""
    N = trials * N_BC_SLOT * VMM_PER_MMFE8
    with np.errstate(divide="ignore", invalid="ignore"):
        p = hits / N
    valid = (trials >= min_trials) & (N >= 1) & np.isfinite(p)
    y = np.where(valid, 100.0 * p, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        err_p = np.sqrt(np.clip(p * (1.0 - p), 0.0, None) / N)
    yerr = np.where(valid, 100.0 * err_p, np.nan)

    ok = valid & (yerr > 0)
    rev_cumsum = np.cumsum(ok[..., ::-1], axis=-1)[..., ::-1]
    is_last = ok & (rev_cumsum == 1)
    fit_mask = ok & ~is_last

    n_fit = fit_mask.sum(axis=-1)
    w = np.where(fit_mask, 1.0 / np.where(yerr > 0, yerr ** 2, np.inf), 0.0)
    x = bin_centres
    residual = y - slope_fixed[..., None] * x
    residual_masked = np.where(fit_mask, residual, 0.0)

    S0 = w.sum(axis=-1)
    Sr = (w * residual_masked).sum(axis=-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        intercept = Sr / S0

    good = (n_fit >= min_points) & (S0 > 0) & np.isfinite(intercept) & np.isfinite(slope_fixed)
    return np.where(good, intercept, np.nan), n_fit


# ── Group-level (lumi-resolved) view ─────────────────────────────────────────────

def aggregate_noise_mmfe8(hits_mmfe8, hits_sq_mmfe8, trials, sec_idx, lyr_idx, mmfe8_idx):
    """Sum ALREADY-MMFE8-POOLED noise arrays over the given index lists.
    trials stays sector-wide (doesn't vary by layer/MMFE8)."""
    sel = np.ix_(sec_idx, lyr_idx, mmfe8_idx, range(N_LUMI_BINS))
    sum_hits    = hits_mmfe8[sel].sum(axis=(0, 1, 2))
    sum_hits_sq = hits_sq_mmfe8[sel].sum(axis=(0, 1, 2))
    sum_trials  = trials[np.ix_(sec_idx, range(N_LUMI_BINS))].sum(axis=0)
    return sum_hits, sum_hits_sq, sum_trials


def occupancy_noise_mmfe8(hits, hits_sq, trials, n_layers, n_mmfe8, min_trials):
    """Gaussian mean/SEM occupancy fraction (0-1), average per-VMM. Unlike
    signal, noise's trials is sector-wide, so the aggregation genuinely
    needs an explicit factor for however many VMMs this group spans --
    VMM_PER_MMFE8 * n_mmfe8 (n_mmfe8 = number of MMFE8 GROUPS aggregated,
    not a fixed constant -- this is the same n_vmms concept
    plot_signal_residual.py's occupancy_noise() used, just counted in units
    of whole MMFE8 boards instead of individual VMMs)."""
    N = trials * n_layers * VMM_PER_MMFE8 * n_mmfe8
    p    = np.full(N_LUMI_BINS, np.nan)
    err  = np.full(N_LUMI_BINS, np.nan)
    ok   = (trials >= min_trials) & (N >= 2)
    mean = hits[ok] / N[ok]
    var  = (hits_sq[ok] - N[ok] * mean ** 2) / (N[ok] - 1.0)
    var  = np.clip(var, 0.0, None)
    p[ok]   = mean / N_BC_SLOT
    err[ok] = np.sqrt(var / N[ok]) / N_BC_SLOT
    return p, err


def aggregate_signal_simple_mmfe8(hits, trials, sec_idx, lyr_idx, mmfe8_idx):
    """Sum signal's MMFE8-native hits AND trials over the given index lists
    (both genuinely per-cell, sum proportionally -- no extra factor needed
    for however many cells are aggregated, unlike noise above)."""
    sel = np.ix_(sec_idx, lyr_idx, mmfe8_idx, range(N_LUMI_BINS))
    return hits[sel].sum(axis=(0, 1, 2)), trials[sel].sum(axis=(0, 1, 2))


def occupancy_signal_mmfe8(hits, trials, min_trials):
    """Binomial-error occupancy fraction (0-1), average per-VMM. CONSTANT
    factor of VMM_PER_MMFE8=8, never multiplied by how many MMFE8 cells are
    aggregated -- identical convention to plot_art_signal_vmm_mmfe8.py's
    occupancy(), validated there against a synthetic weighted-average test."""
    n = trials * N_BC_SLOT * VMM_PER_MMFE8
    p   = np.full(N_LUMI_BINS, np.nan)
    err = np.full(N_LUMI_BINS, np.nan)
    ok  = trials >= min_trials
    p[ok]   = hits[ok] / n[ok]
    err[ok] = np.sqrt(p[ok] * (1.0 - p[ok]) / n[ok])
    return p, err


def wls_fit(x, y, yerr, min_points=3):
    """Scalar WLS straight-line fit, excluding the last populated point --
    identical to plot_signal_residual.py's wls_fit()."""
    m = np.isfinite(y) & np.isfinite(yerr) & (yerr > 0)
    idx = np.where(m)[0]
    if idx.size == 0:
        return None
    idx = idx[:-1]
    if idx.size < min_points:
        return None
    xx, yy, ww = x[idx], y[idx], 1.0 / (yerr[idx] ** 2)
    S0, Sx, Sy = ww.sum(), (ww * xx).sum(), (ww * yy).sum()
    Sxx = (ww * xx * xx).sum()
    xbar, ybar = Sx / S0, Sy / S0
    ssxx = Sxx - S0 * xbar * xbar
    ssxy = (ww * xx * yy).sum() - S0 * xbar * ybar
    if ssxx <= 0:
        return None
    slope = ssxy / ssxx
    intercept = ybar - slope * xbar
    return intercept, slope


def muon_excess_vs_lumi_mmfe8(n_hits_mmfe8, n_hits_sq_mmfe8, n_trials, s_hits, s_trials,
                              sec_idx, lyr_idx, mmfe8_idx, bin_centres, min_trials):
    """For the given group of MMFE8 cells: fit the group's OWN noise
    slope/intercept, then return the un-averaged per-lumi-bin points
      muon_excess(L_i) = 100*p_signal(L_i) - slope_noise*L_i - intercept_noise
    Returns (points, err, fit_or_None)."""
    nh, nhsq, nt = aggregate_noise_mmfe8(n_hits_mmfe8, n_hits_sq_mmfe8, n_trials,
                                         sec_idx, lyr_idx, mmfe8_idx)
    p_noise, err_noise = occupancy_noise_mmfe8(nh, nhsq, nt, len(lyr_idx), len(mmfe8_idx), min_trials)
    fit = wls_fit(bin_centres, 100.0 * p_noise, 100.0 * err_noise)
    if fit is None:
        return np.full(N_LUMI_BINS, np.nan), np.full(N_LUMI_BINS, np.nan), None
    intercept_noise, slope_noise = fit

    sh, st = aggregate_signal_simple_mmfe8(s_hits, s_trials, sec_idx, lyr_idx, mmfe8_idx)
    p_signal, err_signal = occupancy_signal_mmfe8(sh, st, min_trials)

    points = 100.0 * p_signal - slope_noise * bin_centres - intercept_noise
    err    = 100.0 * err_signal
    return points, err, (intercept_noise, slope_noise)


def draw_residual_curve(ax, bin_centres, points, err, color, label):
    m = np.isfinite(points) & np.isfinite(err) & (err > 0)
    if not m.any():
        return False
    idx = np.where(m)[0]
    fit_label = label
    if idx.size >= 2:
        idx_fit = idx[:-1]
        w = 1.0 / err[idx_fit] ** 2
        mean_val = (w * points[idx_fit]).sum() / w.sum()
        ax.axhline(mean_val, color=color, linestyle="--", linewidth=1.0, alpha=0.6)
        fit_label = f"{label}  (mean {mean_val:+.2f}%)"
    ax.errorbar(bin_centres[m], points[m], yerr=err[m],
                fmt="o", markersize=4, linewidth=1.0, elinewidth=0.9,
                capsize=2.5, alpha=0.9, color=color, label=fit_label)
    return True


def finish_and_save_residual(fig, ax, title, out_path, legend_kw=None):
    ax.set_xlabel(r"Instantaneous luminosity ($\mu\mathrm{b}^{-1}\mathrm{s}^{-1}$)", labelpad=4)
    ax.set_ylabel("Muon excess (%)", labelpad=4)
    ax.set_title(title, pad=10)
    ax.legend(**(legend_kw or dict(framealpha=0.7, fontsize=8.5, loc="best")))
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Plotting ─────────────────────────────────────────────────────────────────────

def plot_heatmap(grid_sector_mmfe8, title, cbar_label, cmap_name, out_path):
    finite = grid_sector_mmfe8[np.isfinite(grid_sector_mmfe8)]
    fig, ax = plt.subplots(figsize=(8, 6))

    if finite.size == 0:
        ax.text(0.5, 0.5, "no valid cells", ha="center", va="center",
                transform=ax.transAxes)
    else:
        q_lo, q_hi = np.percentile(finite, [PCTLO, PCTHI])
        masked = np.where((grid_sector_mmfe8 >= q_lo) & (grid_sector_mmfe8 <= q_hi),
                          grid_sector_mmfe8, np.nan)
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad("white")
        im = ax.imshow(masked.T, origin="lower", aspect="auto", cmap=cmap,
                       vmin=q_lo, vmax=q_hi,
                       extent=[-0.5, N_SECTORS - 0.5, -0.5, N_MMFE8 - 0.5])
        fig.colorbar(im, ax=ax, label=cbar_label, fraction=0.05, pad=0.03)

    ax.set_xticks(range(N_SECTORS))
    ax.set_xticklabels([f"{storage_to_human(s):+d}" for s in range(N_SECTORS)],
                       rotation=90, fontsize=6)
    ax.set_yticks(range(N_MMFE8))
    ax.set_xlabel("Sector", labelpad=6)
    ax.set_ylabel("MMFE8 index", labelpad=4)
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
        ax.text(0.5, 0.5, "no valid cells", ha="center", va="center",
                transform=ax.transAxes)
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
        title = (f"{title}\n{n}/{n_total} cells fit, "
                 f"{n_nofit} no-fit, {n_outlier} outside clip")

    ax.set_xlabel(xlabel, labelpad=4)
    ax.set_ylabel("Cells", labelpad=4)
    ax.set_title(title, pad=10, fontsize=9.5)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_number",
                    help="run number/label (used to build default input paths "
                         "and to label the output dir; accepts a non-numeric "
                         "label when used with --noise-input/--signal-input)")
    ap.add_argument("--noise-input", default=None, metavar="PATH",
                    help="VMM-level art_noise_{run}.root (pooled to MMFE8 here)")
    ap.add_argument("--signal-input", default=None, metavar="PATH",
                    help="MMFE8-native art_signal_mmfe8_{run}.root")
    ap.add_argument("--out-dir", default=os.path.join(COATTO_DIR, "plots_signal_residual_mmfe8"))
    ap.add_argument("--min-trials", type=int, default=10,
                    help="minimum qualifying event count per lumi bin before "
                         "it's usable in either fit (default 10)")
    ap.add_argument("--min-points", type=int, default=1,
                    help="minimum usable lumi bins (after excluding the last "
                         "populated one) for the fixed-slope residual fit "
                         "(default 1 -- a weighted mean needs no lever-arm)")
    args = ap.parse_args()

    run = args.run_number
    noise_path  = args.noise_input  or os.path.join(EOS_DATA_DIR, f"art_noise_{run}.root")
    signal_path = args.signal_input or os.path.join(EOS_DATA_DIR, f"art_signal_mmfe8_{run}.root")

    rn = ROOT.TFile.Open(noise_path)
    if not rn or rn.IsZombie():
        sys.exit(f"ERROR: cannot open {noise_path}")
    h_n_hits    = rn.Get("h_noise_hits")
    h_n_hits_sq = rn.Get("h_noise_hits_sq")
    h_n_trials  = rn.Get("h_noise_trials")
    if not h_n_hits or not h_n_hits_sq or not h_n_trials:
        sys.exit("ERROR: h_noise_hits / h_noise_hits_sq / h_noise_trials not found")

    print("Loading noise histograms …")
    n_hits    = thn_to_array(h_n_hits,    (N_SECTORS, N_LAYERS, N_VMM, N_LUMI_BINS))
    n_hits_sq = thn_to_array(h_n_hits_sq, (N_SECTORS, N_LAYERS, N_VMM, N_LUMI_BINS))
    n_trials  = thn_to_array(h_n_trials,  (N_SECTORS, N_LUMI_BINS))
    rn.Close()

    rs = ROOT.TFile.Open(signal_path)
    if not rs or rs.IsZombie():
        sys.exit(f"ERROR: cannot open {signal_path}")
    h_s_hits   = rs.Get("h_signal_hits")
    h_s_trials = rs.Get("h_signal_trials")
    if not h_s_hits or not h_s_trials:
        sys.exit("ERROR: h_signal_hits / h_signal_trials not found")

    print("Loading signal histograms (MMFE8-native) …")
    s_hits   = thn_to_array(h_s_hits,   (N_SECTORS, N_LAYERS, N_MMFE8, N_LUMI_BINS))
    s_trials = thn_to_array(h_s_trials, (N_SECTORS, N_LAYERS, N_MMFE8, N_LUMI_BINS))
    rs.Close()

    print("Pooling noise VMMs into MMFE8 groups (8 adjacent VMMs each) …")
    n_hits_mmfe8    = pool_to_mmfe8(n_hits)
    n_hits_sq_mmfe8 = pool_to_mmfe8(n_hits_sq)

    setup_style()
    bin_centres = LUMI_LO + (np.arange(N_LUMI_BINS) + 0.5) * BIN_W
    out_dir = os.path.join(args.out_dir, str(run))

    print("Fitting noise MMFE8 cells (Gaussian sum-of-squares) …")
    intercept_noise, slope_noise = wls_fit_grid_noise_mmfe8(
        n_hits_mmfe8, n_hits_sq_mmfe8, n_trials, bin_centres, args.min_trials)

    print("Fitting signal residual (slope fixed to noise) …")
    residual_intercept, n_fit = fixed_slope_residual_grid_signal_mmfe8(
        s_hits, s_trials, slope_noise, bin_centres, args.min_trials, args.min_points)

    muon_excess = residual_intercept - intercept_noise

    n_have_slope   = int(np.isfinite(slope_noise).sum())
    n_have_signal  = int((n_fit >= args.min_points).sum())
    n_compared     = int(np.isfinite(muon_excess).sum())
    print(f"Cells with a noise slope to anchor to : {n_have_slope:,} / {slope_noise.size:,}")
    print(f"Cells with >= {args.min_points} usable signal bin(s) : {n_have_signal:,}")
    print(f"Cells with a final muon_excess estimate: {n_compared:,}")

    print("Plot 1/6: muon_excess — 8 layers …")
    for layer in range(N_LAYERS):
        plot_heatmap(
            muon_excess[:, layer, :],
            f"Muon-only occupancy excess %, MMFE8-pooled, layer {layer + 1} — run {run}",
            "Muon excess (%)", "RdBu_r",
            os.path.join(out_dir, "muon_excess", f"layer{layer + 1}.png"))

    print("Plot 2/6: muon_excess — combined distribution …")
    plot_value_hist(
        muon_excess, f"Muon-only occupancy excess %, MMFE8-pooled, all layers — run {run}",
        "Muon excess (%)", "#984ea3",
        os.path.join(out_dir, "muon_excess", "all_layers_hist.png"))

    # ── Lumi-resolved view: the un-averaged points behind the muon_excess mean ──
    ALL_SEC   = list(range(N_SECTORS))
    ALL_LYR   = list(range(N_LAYERS))
    ALL_MMFE8 = list(range(N_MMFE8))
    mmfe8_colors = [plt.get_cmap("turbo")(i / max(N_MMFE8 - 1, 1)) for i in range(N_MMFE8)]
    mmfe8_labels = [f"MMFE8 {c}" for c in range(N_MMFE8)]
    layer_colors = [plt.get_cmap("tab10")(i / 9.0) for i in range(N_LAYERS)]

    print("Plot 3/6: muon_excess vs lumi — overall …")
    points, err, _ = muon_excess_vs_lumi_mmfe8(n_hits_mmfe8, n_hits_sq_mmfe8, n_trials, s_hits, s_trials,
                                               ALL_SEC, ALL_LYR, ALL_MMFE8, bin_centres, args.min_trials)
    fig, ax = plt.subplots(figsize=(8, 6))
    draw_residual_curve(ax, bin_centres, points, err, "#984ea3", "All sectors/layers/MMFE8s")
    finish_and_save_residual(
        fig, ax, f"Muon excess vs luminosity, MMFE8-pooled — run {run}",
        os.path.join(out_dir, "muon_excess_vs_lumi", "overall_vs_lumi.png"))

    print("Plot 4/6: muon_excess vs lumi — per MMFE8 …")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for c in range(N_MMFE8):
        points, err, _ = muon_excess_vs_lumi_mmfe8(n_hits_mmfe8, n_hits_sq_mmfe8, n_trials, s_hits, s_trials,
                                                   ALL_SEC, ALL_LYR, [c], bin_centres, args.min_trials)
        draw_residual_curve(ax, bin_centres, points, err, mmfe8_colors[c], mmfe8_labels[c])
    finish_and_save_residual(
        fig, ax, f"Muon excess vs luminosity, by MMFE8 — run {run}",
        os.path.join(out_dir, "muon_excess_vs_lumi", "mmfe8_vs_lumi.png"),
        legend_kw=dict(framealpha=0.7, fontsize=7.5, ncol=2,
                       loc="center left", bbox_to_anchor=(1.01, 0.5)))

    print("Plot 5/6: muon_excess vs lumi — per-sector MMFE8s (32 sectors) …")
    for storage in range(N_SECTORS):
        human = storage_to_human(storage)
        fig, ax = plt.subplots(figsize=(9, 6.5))
        for c in range(N_MMFE8):
            points, err, _ = muon_excess_vs_lumi_mmfe8(n_hits_mmfe8, n_hits_sq_mmfe8, n_trials, s_hits, s_trials,
                                                       [storage], ALL_LYR, [c], bin_centres, args.min_trials)
            draw_residual_curve(ax, bin_centres, points, err, mmfe8_colors[c], mmfe8_labels[c])
        finish_and_save_residual(
            fig, ax,
            f"Muon excess vs luminosity, sector {human:+d}, by MMFE8 — run {run}",
            os.path.join(out_dir, "muon_excess_vs_lumi", "per_sector",
                        f"{sector_label(human)}_mmfe8_vs_lumi.png"),
            legend_kw=dict(framealpha=0.7, fontsize=7.5, ncol=2,
                           loc="center left", bbox_to_anchor=(1.01, 0.5)))

    print("Plot 6/6: muon_excess vs lumi — per-sector, per-layer (32 sectors) …")
    for storage in range(N_SECTORS):
        human = storage_to_human(storage)
        fig, ax = plt.subplots(figsize=(8, 6))
        for layer in range(N_LAYERS):
            points, err, _ = muon_excess_vs_lumi_mmfe8(n_hits_mmfe8, n_hits_sq_mmfe8, n_trials, s_hits, s_trials,
                                                       [storage], [layer], ALL_MMFE8, bin_centres, args.min_trials)
            draw_residual_curve(ax, bin_centres, points, err, layer_colors[layer], f"Layer {layer + 1}")
        finish_and_save_residual(
            fig, ax,
            f"Muon excess vs luminosity, sector {human:+d}, by layer — run {run}",
            os.path.join(out_dir, "muon_excess_vs_lumi", "per_sector_layer",
                        f"{sector_label(human)}_layers_vs_lumi.png"))

    print(f"Done. Plots under {out_dir}")


if __name__ == "__main__":
    main()
