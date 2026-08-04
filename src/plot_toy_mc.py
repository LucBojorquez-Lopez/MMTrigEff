#!/usr/bin/env python3
"""
Six 2D (η, φ) colormaps + one 1D score-distribution figure from the toy_mc TTree.

2D plots saved under OUT_DIR (default: coatto/plots_toy_mc/<run>/):
  mean_Aside.png    – mean ART-hit score, A-side (η > 0)
  mean_Cside.png    – mean ART-hit score, C-side (η < 0)
  cv_Aside.png      – score σ/μ (coefficient of variation), A-side
  cv_Cside.png      – score σ/μ, C-side
  density_Aside.png – muon density [η·rad]⁻¹, A-side
  density_Cside.png – muon density [η·rad]⁻¹, C-side

1D plot:
  score_distribution.png – density histogram of scores, A-side vs C-side

Bins: 28 × η, 80 × φ  (bin sizes ~0.05 in η, ~4.5° in φ).
Empty bins (< 2 entries) shown in light grey.

Usage:
  python3 plot_toy_mc.py                   # run 516999, default output dir
  python3 plot_toy_mc.py --run 516999
  python3 plot_toy_mc.py --file /eos/.../toy_mc_XYZ.root
  python3 plot_toy_mc.py --out-dir /my/dir
"""

import argparse
import os
import sys
from fractions import Fraction

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.EnableImplicitMT()   # multi-threaded RDataFrame reads

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

DEFAULT_RUN = 516999
N_ETA_BINS  = 28
N_PHI_BINS  = 80
ETA_LO      = 1.3
ETA_HI      = 2.7
MIN_ENTRIES = 2   # bins with fewer entries are masked


def restrict_eta(eta_edges, grid_2d, eta_hi_cut, eta_lo_cut=None):
    """Drops bins with |eta| outside [eta_lo_cut, eta_hi_cut] from both
    eta_edges and grid_2d (grid rows correspond to eta bins). eta_lo_cut
    defaults to None, meaning no lower restriction. Handles both the
    A-side (edges increasing from ETA_LO to ETA_HI) and C-side (edges
    increasing from -ETA_HI to -ETA_LO) conventions. Shared by
    plot_toy_mc_pct_increase.py and plot_fake_trigger_rate_ratio.py (kept
    here, not there, since both of those import this module as `base` --
    defining it in either would be a circular import)."""
    bin_w = eta_edges[1] - eta_edges[0]
    if eta_edges[0] > 0:
        n_keep_hi = int(round((eta_hi_cut - eta_edges[0]) / bin_w))
        n_drop_lo = 0 if eta_lo_cut is None else int(round((eta_lo_cut - eta_edges[0]) / bin_w))
        return eta_edges[n_drop_lo:n_keep_hi + 1], grid_2d[n_drop_lo:n_keep_hi, :]
    else:
        n_drop_hi = int(round((-eta_hi_cut - eta_edges[0]) / bin_w))
        n_keep_lo = len(eta_edges) if eta_lo_cut is None else int(round((-eta_lo_cut - eta_edges[0]) / bin_w)) + 1
        return eta_edges[n_drop_hi:n_keep_lo], grid_2d[n_drop_hi:n_keep_lo - 1, :]


# ── Data loading ───────────────────────────────────────────────────────────────

def read_tree(path):
    """Return (scores, etas, phis) as float64 numpy arrays from toy_mc TTree."""
    print(f"Opening {path} …", flush=True)

    # Fast path: RDataFrame (ROOT 6.18+, handles MT I/O)
    try:
        rdf = ROOT.RDataFrame("toy_mc", path)
        arr = rdf.AsNumpy(["score", "eta", "phi"])
        scores = arr["score"].astype(np.float64)
        etas   = arr["eta"].astype(np.float64)
        phis   = arr["phi"].astype(np.float64)
        print(f"  {len(scores):,} rows loaded.", flush=True)
        return scores, etas, phis
    except Exception as exc:
        print(f"  RDataFrame failed ({exc}), falling back to TTree::Draw …",
              flush=True)

    # Fallback: TTree::Draw → GetV1/V2/V3
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open {path}")
    tree = f.Get("toy_mc")
    if not tree:
        sys.exit("ERROR: TTree 'toy_mc' not found")
    n = tree.GetEntries()
    if n == 0:
        sys.exit("ERROR: TTree is empty")
    tree.SetEstimate(n + 1)
    n_drawn = tree.Draw("score:eta:phi", "", "goff")
    v1, v2, v3 = tree.GetV1(), tree.GetV2(), tree.GetV3()
    scores = np.array([v1[i] for i in range(n_drawn)])
    etas   = np.array([v2[i] for i in range(n_drawn)])
    phis   = np.array([v3[i] for i in range(n_drawn)])
    f.Close()
    print(f"  {n_drawn:,} rows loaded.", flush=True)
    return scores, etas, phis


# ── Per-bin statistics ─────────────────────────────────────────────────────────

def compute_stats(scores, etas, phis, eta_edges, phi_edges):
    """
    Vectorised per-(η, φ) bin statistics.

    Returns (mean_grid, cv_grid, count_grid), shape (N_eta, N_phi).
    mean and cv are NaN for bins with < MIN_ENTRIES entries.
    count_grid contains raw entry counts for all bins (including sparse ones).
    """
    n_eta = len(eta_edges) - 1
    n_phi = len(phi_edges) - 1

    ei = np.digitize(etas, eta_edges) - 1   # 0-indexed bin
    pi = np.digitize(phis, phi_edges) - 1

    in_range = (ei >= 0) & (ei < n_eta) & (pi >= 0) & (pi < n_phi)
    ei = ei[in_range];  pi = pi[in_range];  sc = scores[in_range]

    count = np.zeros((n_eta, n_phi), dtype=np.int64)
    sum1  = np.zeros((n_eta, n_phi))
    sum2  = np.zeros((n_eta, n_phi))

    np.add.at(count, (ei, pi), 1)
    np.add.at(sum1,  (ei, pi), sc)
    np.add.at(sum2,  (ei, pi), sc * sc)

    ok   = count >= MIN_ENTRIES
    mean = np.where(ok, sum1 / np.where(ok, count, 1), np.nan)
    var  = np.where(ok, sum2 / np.where(ok, count, 1) - mean**2, np.nan)
    std  = np.where(ok, np.sqrt(np.maximum(var, 0.0)), np.nan)
    cv   = np.where(ok & (mean > 0), std / mean, np.nan)

    return mean, cv, count


def compute_trigger_efficiency(scores, etas, phis, eta_edges, phi_edges, threshold):
    """Fraction of replicas with score >= threshold, per (η, φ) bin -- the
    'does this muon leave enough ART hits along its path to fire the L1
    trigger' probability. Same MIN_ENTRIES gate/shape convention as
    compute_stats. Returns (eff_grid, err_grid), shape (N_eta, N_phi);
    err is the binomial standard error sqrt(p(1-p)/n)."""
    n_eta = len(eta_edges) - 1
    n_phi = len(phi_edges) - 1

    ei = np.digitize(etas, eta_edges) - 1
    pi = np.digitize(phis, phi_edges) - 1

    in_range = (ei >= 0) & (ei < n_eta) & (pi >= 0) & (pi < n_phi)
    ei = ei[in_range]; pi = pi[in_range]; passed = (scores[in_range] >= threshold).astype(np.float64)

    count = np.zeros((n_eta, n_phi), dtype=np.int64)
    sum1  = np.zeros((n_eta, n_phi))
    np.add.at(count, (ei, pi), 1)
    np.add.at(sum1,  (ei, pi), passed)

    ok  = count >= MIN_ENTRIES
    eff = np.where(ok, sum1 / np.where(ok, count, 1), np.nan)
    err = np.where(ok, np.sqrt(np.clip(eff * (1.0 - eff), 0.0, None) / np.where(ok, count, 1)), np.nan)
    return eff, err


# ── Plotting helpers ───────────────────────────────────────────────────────────

def _phi_label(x, _pos):
    """Tick formatter: express multiples of π as fractions, e.g. -3π/4."""
    frac = x / np.pi
    if abs(frac) < 1e-9:
        return "0"
    f = Fraction(frac).limit_denominator(8)
    n_num, denom = f.numerator, f.denominator
    if denom == 1:
        return ("" if n_num == 1 else ("-" if n_num == -1 else str(n_num))) + "π"
    prefix = "-" if n_num < 0 else ""
    an = abs(n_num)
    body = "" if an == 1 else str(an)
    return f"{prefix}{body}π/{denom}"


def make_plot(phi_edges, eta_edges, grid, cmap_name, vmin, vmax,
              title, cbar_label, out_path):
    """
    Save one pcolormesh panel.

    grid  – shape (N_eta, N_phi); NaN entries shown as light grey.
    pcolormesh axes: x = φ, y = η.
    """
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("lightgrey")

    fig, ax = plt.subplots(figsize=(14, 5))

    mesh = ax.pcolormesh(phi_edges, eta_edges, np.ma.masked_invalid(grid),
                         cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")

    # Approximate NSW sector boundaries: 16 sectors evenly spaced in φ
    for phi_b in np.linspace(-np.pi, np.pi, 17):
        ax.axvline(phi_b, color="white", linewidth=0.7, linestyle="--", alpha=0.55)

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label(cbar_label, fontsize=12)

    ax.set_xlabel(r"$\varphi$", fontsize=13)
    ax.set_ylabel(r"$\eta$",    fontsize=13)
    ax.set_xlim(phi_edges[0], phi_edges[-1])
    ax.set_ylim(eta_edges[0], eta_edges[-1])

    ax.xaxis.set_major_locator(mticker.MultipleLocator(np.pi / 4))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_phi_label))

    ax.set_title(title, fontsize=13, pad=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--run", type=int, default=DEFAULT_RUN,
        help=f"muon run number (reads toy_mc_{{run}}.root from EOS; "
             f"default {DEFAULT_RUN})")
    ap.add_argument(
        "--file", default=None, metavar="PATH",
        help="explicit input ROOT file path (overrides --run)")
    ap.add_argument(
        "--out-dir", default=None, metavar="DIR",
        help="output directory for PNG files "
             "(default: coatto/plots_toy_mc/<run>/)")
    ap.add_argument(
        "--threshold", type=int, default=4,
        help="minimum score (ART hits along the muon's path) counted as a "
             "successful L1 trigger, for the trigger-efficiency panels (default: 4)")
    ap.add_argument("--eta-lo-cut", type=float, default=1.5,
                    help="drop bins with |eta| below this (default: 1.5) -- final "
                         "deliverable plots only, restricts to the well-covered core "
                         "eta acceptance; pass None-equivalent via a value outside "
                         "[ETA_LO,ETA_HI] to disable")
    ap.add_argument("--eta-hi-cut", type=float, default=2.5,
                    help="drop bins with |eta| above this (default: 2.5)")
    args = ap.parse_args()

    run     = args.run
    in_path = args.file or os.path.join(EOS_DATA_DIR, f"toy_mc_{run}.root")
    out_dir = args.out_dir or os.path.join(COATTO_DIR, "plots_toy_mc", str(run))
    os.makedirs(out_dir, exist_ok=True)

    scores, etas, phis = read_tree(in_path)

    phi_edges     = np.linspace(-np.pi,  np.pi,  N_PHI_BINS + 1)
    eta_edges_pos = np.linspace( ETA_LO,  ETA_HI, N_ETA_BINS + 1)
    eta_edges_neg = np.linspace(-ETA_HI, -ETA_LO, N_ETA_BINS + 1)

    pos = etas > 0
    neg = etas < 0

    for label, mask in [("A-side", pos), ("C-side", neg)]:
        n     = int(mask.sum())
        n_lt6 = int((scores[mask] < 6).sum())
        p     = n_lt6 / n
        err   = np.sqrt(p * (1.0 - p) / n)
        print(f"  {label}: {n_lt6:,} / {n:,} replicas with score < 6 "
              f"({100.0 * p:.2f}% ± {100.0 * err:.2f}%)")

    print("Computing per-bin statistics …", flush=True)
    mean_pos, cv_pos, count_pos = compute_stats(
        scores[pos], etas[pos], phis[pos], eta_edges_pos, phi_edges)
    mean_neg, cv_neg, count_neg = compute_stats(
        scores[neg], etas[neg], phis[neg], eta_edges_neg, phi_edges)

    # ── Colour scales ─────────────────────────────────────────────────────────
    # Mean: fixed [0, 16] (up to ~16 layers at sector overlaps)
    mean_vmin, mean_vmax = 0.0, 16.0

    # CV: [0, 98th percentile] so outlier dead-channel bins don't crush the scale
    all_cv  = np.concatenate([cv_pos[~np.isnan(cv_pos)],
                               cv_neg[~np.isnan(cv_neg)]])
    cv_vmax = float(np.percentile(all_cv, 98)) if all_cv.size else 0.5

    # Density: entries per unit (η · φ) area, normalised to each side separately
    bin_area    = ((ETA_HI - ETA_LO) / N_ETA_BINS) * (2 * np.pi / N_PHI_BINS)
    total_pos   = count_pos.sum() or 1
    total_neg   = count_neg.sum() or 1
    density_pos = np.where(count_pos > 0,
                           count_pos / (total_pos * bin_area), np.nan)
    density_neg = np.where(count_neg > 0,
                           count_neg / (total_neg * bin_area), np.nan)
    all_dens    = np.concatenate([density_pos[~np.isnan(density_pos)],
                                   density_neg[~np.isnan(density_neg)]])
    dens_vmax   = float(np.percentile(all_dens, 98)) if all_dens.size else 1.0

    print(f"Computing trigger efficiency (score >= {args.threshold}) …", flush=True)
    trigeff_pos, trigerr_pos = compute_trigger_efficiency(
        scores[pos], etas[pos], phis[pos], eta_edges_pos, phi_edges, args.threshold)
    trigeff_neg, trigerr_neg = compute_trigger_efficiency(
        scores[neg], etas[neg], phis[neg], eta_edges_neg, phi_edges, args.threshold)
    for label, grid in [("A-side", trigeff_pos), ("C-side", trigeff_neg)]:
        finite = grid[~np.isnan(grid)]
        if finite.size:
            print(f"  {label}: mean trigger efficiency across bins = {100*finite.mean():.2f}%")

    # ── 2D colourmap plots ────────────────────────────────────────────────────
    plots = [
        # (grid, eta_edges, cmap, vmin, vmax, cbar_label, title, filename)
        (trigeff_pos, eta_edges_pos,
         "viridis", 0.0, 1.0, f"P(score $\\geq$ {args.threshold})",
         f"Trigger efficiency (score $\\geq$ {args.threshold}) per (η, φ) bin — A-side (η > 0), run {run}",
         "trigger_efficiency_Aside.png"),

        (trigeff_neg, eta_edges_neg,
         "viridis", 0.0, 1.0, f"P(score $\\geq$ {args.threshold})",
         f"Trigger efficiency (score $\\geq$ {args.threshold}) per (η, φ) bin — C-side (η < 0), run {run}",
         "trigger_efficiency_Cside.png"),

        (mean_pos, eta_edges_pos,
         "plasma", mean_vmin, mean_vmax, "Mean score",
         f"Mean ART-hit score per (η, φ) bin — A-side (η > 0), run {run}",
         "mean_Aside.png"),

        (mean_neg, eta_edges_neg,
         "plasma", mean_vmin, mean_vmax, "Mean score",
         f"Mean ART-hit score per (η, φ) bin — C-side (η < 0), run {run}",
         "mean_Cside.png"),

        (cv_pos, eta_edges_pos,
         "viridis_r", 0.0, cv_vmax, r"$\sigma / \mu$",
         f"Score σ/μ per (η, φ) bin — A-side (η > 0), run {run}",
         "cv_Aside.png"),

        (cv_neg, eta_edges_neg,
         "viridis_r", 0.0, cv_vmax, r"$\sigma / \mu$",
         f"Score σ/μ per (η, φ) bin — C-side (η < 0), run {run}",
         "cv_Cside.png"),

        (density_pos, eta_edges_pos,
         "YlOrRd", 0.0, dens_vmax, r"Muon density $[\eta \cdot \mathrm{rad}]^{-1}$",
         f"Muon density per (η, φ) bin — A-side (η > 0), run {run}",
         "density_Aside.png"),

        (density_neg, eta_edges_neg,
         "YlOrRd", 0.0, dens_vmax, r"Muon density $[\eta \cdot \mathrm{rad}]^{-1}$",
         f"Muon density per (η, φ) bin — C-side (η < 0), run {run}",
         "density_Cside.png"),
    ]

    for (grid, eta_edges, cmap, vmin, vmax, cbar_label, title, fname) in plots:
        cut_eta_edges, cut_grid = restrict_eta(eta_edges, grid, args.eta_hi_cut, args.eta_lo_cut)
        make_plot(phi_edges, cut_eta_edges, cut_grid, cmap, vmin, vmax,
                  cbar_label=cbar_label, title=title,
                  out_path=os.path.join(out_dir, fname))

    # ── 1D score-distribution histogram with multinomial error bars ───────────
    # Scores are integers, so bin width = 1 throughout.
    # density_i  = p_i / bin_w  = p_i          (bin_w = 1)
    # SE(p_i)    = sqrt(p_i*(1-p_i)/n)         multinomial standard error
    # SE(density) = SE(p_i) / bin_w  = SE(p_i)
    max_score = int(scores.max()) if scores.size else 16
    bins_1d   = np.arange(max_score + 2) - 0.5   # edges centred on integers
    centers   = np.arange(max_score + 1, dtype=float)
    bin_w     = 1.0

    fig_s, ax_s = plt.subplots(figsize=(9, 5))

    for sc_side, color, label, x_off in [
        (scores[pos], "steelblue", r"A-side ($\eta > 0$)", -0.18),
        (scores[neg], "firebrick", r"C-side ($\eta < 0$)",  +0.18),
    ]:
        n           = len(sc_side)
        counts, _   = np.histogram(sc_side, bins=bins_1d)
        p           = counts / n
        density     = p / bin_w
        err         = np.sqrt(p * (1.0 - p) / n) / bin_w
        ax_s.bar(centers + x_off, density, width=0.34, yerr=err,
                 alpha=0.6, color=color, label=label,
                 error_kw=dict(ecolor="black", capsize=3, linewidth=1.0))

    ax_s.set_xlabel("Score  (layers with ART hit per replica)", fontsize=12)
    ax_s.set_ylabel("Density", fontsize=12)
    ax_s.set_title(f"Score distribution — run {run}", fontsize=13)
    ax_s.set_xticks(range(max_score + 1))
    ax_s.legend(fontsize=11)
    fig_s.tight_layout()
    out_1d = os.path.join(out_dir, "score_distribution.png")
    fig_s.savefig(out_1d, dpi=150, bbox_inches="tight")
    plt.close(fig_s)
    print(f"Saved {out_1d}")


if __name__ == "__main__":
    main()
