#!/usr/bin/env python3
"""
Signal PURITY vs luminosity, per MMFE8 (16 lines, sector -6 excluded,
curves averaged over all other sectors/layers): of the ART hits actually
observed (post-collision) within +-16 channels of a muon's own track
position (the standard ART search window used throughout this project --
touched_vmms/crossing_success_probability/fake_trigger_rate.py all use
+-16, NOT the old version of this script's +-32), what fraction are
genuinely from the muon's own signal vs from noise? Starts near 100% at
low lumi (noise negligible) and falls as noise grows and increasingly
wins the (VMM,BCID)-cell collision against the muon's own
(lumi-independent) signal candidates.

Purity is defined per-crossing as E[X / (X+Y) | X+Y >= 1], where X/Y are
the (random) counts of surviving signal/noise candidates landing in the
window for that one crossing -- NOT the ratio-of-EXPECTATIONS E[X]/E[X+Y]
(a different quantity: the ratio-of-sums implicitly weights crossings by
their own total hit count, while E[X/(X+Y)] treats every crossing's own
purity fraction equally). Computed EXACTLY, no MC: each of the up to ~22
independent (VMM,relBCID) "cells" a window touches (<=2 touched VMMs x 11
relBCID slots) contributes to (X,Y) as one of 3 mutually exclusive
outcomes -- (+1,0) signal-in-window, (0,+1) noise-in-window, or (0,0)
neither -- with probabilities derived from the SAME Poisson-superposition
+ exchangeability identity used throughout this project (Q6's
crossing_success_probability, Q7, etc: given >=1 arrival at a cell, the
survivor's type is exactly Categorical(lambda_k/sum(lambda))). Since the
~22 cells are independent, the joint distribution of (X,Y) is their exact
convolution -- computed via a small 2D dynamic-programming table (X,Y
truncated at MAX_COUNT; the truncated tail's probability mass is
astronomically small given how tiny each cell's own p_sig/p_noise are).
An MC estimate of the same quantity was considered and rejected on cost
grounds: this sweep evaluates ~512 track positions x ~100 lumi points x
~1000+ (sector,layer,mmfe8) cells, and MC would need many trials PER such
combination for the tails to converge, while the DP's cost per
combination is fixed and tiny (~22 cells x a small table).

Uses the v2 rate grids (real_grids_v2.npz) directly -- lambda_noise and
lambda_signal are ALREADY per-relBCID-slot Poisson rates (no more
"reinterpret occupancy as an approximate rate, then re-thin by a separate
relBCID shape" hack the old (pre-pivot) version of this script needed).
Reuses toy_efficiency_core.touched_vmms/_mass_in_range directly rather
than reimplementing them. The per-cell probabilities themselves were
validated against a literal generative-model Monte Carlo (draw actual
candidate (channel,relBCID) positions for both origins, resolve
collisions explicitly, tally origin+window) before trusting this DP --
see --validate.

A muon's exact channel position within its home MMFE8 affects how the
+-16 window straddles VMM boundaries. Lacking a reason to think real muon
positions are non-uniform across a VMM, purity is averaged over
N_TC_SAMPLES track-channel positions within the MMFE8 (a uniform subsample
of the 512 possible positions, NOT all 512 -- see module docstring on
cost), THEN averaged across all valid (sector != -6, layer) cells for a
given MMFE8 (curves averaged, not parameters).

Usage:
  python3 signal_purity_lumi_sweep.py --lumi-lo 10000 --lumi-hi 1000000 --lumi-step 10000
  python3 signal_purity_lumi_sweep.py --validate   # brute-force MC cross-check only
"""

import argparse
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

import toy_efficiency_core as core
import toy_mc as tm

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

EXCLUDE_STORAGE = tm.human_to_storage(-6)

N_MMFE8         = 16
N_VMM_PER_MMFE8 = 8
CH_PER_VMM      = core.CH_PER_VMM      # 64
CH_PER_MMFE8    = N_VMM_PER_MMFE8 * CH_PER_VMM   # 512
WINDOW          = core.CHANNEL_WINDOW  # 16
MAX_COUNT       = 4                    # DP truncation on X,Y -- see module docstring
N_TC_SAMPLES    = 64                   # subsample of the 512 possible track-channel positions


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


# ── Per-cell probabilities (validated against a generative MC, see --validate) ──

def per_cell_probs(mmfe8_home, track_channel, lumis,
                   noise_intercept, noise_slope, noise_ch_pmf,
                   signal_lambda, signal_dist_pmf, dist_values, window=WINDOW):
    """Returns (p_sig_cells, p_noise_cells): lists over the up to ~22
    touched (VMM,relBCID) cells, each element an (n_lumi,) array --
    vectorised across lumi, Python-looped only over the small cell count.
    p_sig/p_noise are P(this cell's survivor exists, is that origin, AND
    lands in the window) -- lam_total (the competition denominator) uses
    the FULL-VMM-range signal mass, not the window-restricted piece (the
    (VMM,BCID) exclusivity competition is over the whole VMM, not just the
    window -- see toy_efficiency_core.crossing_success_probability)."""
    lo_win, hi_win = track_channel - window, track_channel + window
    n_bc_slot = noise_intercept.shape[1]
    p_sig_cells, p_noise_cells = [], []

    for vmm in core.touched_vmms(track_channel, window):
        vmm_lo, vmm_hi = vmm * CH_PER_VMM, vmm * CH_PER_VMM + CH_PER_VMM - 1
        local_win_lo = max(0, lo_win - vmm_lo)
        local_win_hi = min(CH_PER_VMM - 1, hi_win - vmm_lo)
        f_noise_win = core._mass_in_range(noise_ch_pmf[vmm], np.arange(CH_PER_VMM),
                                          local_win_lo, local_win_hi)

        d_lo, d_hi = vmm_lo - track_channel, vmm_hi - track_channel   # full VMM span
        d_win_lo   = max(d_lo, lo_win - track_channel)
        d_win_hi   = min(d_hi, hi_win - track_channel)

        for r in range(n_bc_slot):
            lam_noise = np.clip(noise_intercept[vmm, r] + noise_slope[vmm, r] * lumis, 0.0, None)  # (n_lumi,)

            pmf_r = signal_dist_pmf[mmfe8_home, r]
            f_signal_vmm = core._mass_in_range(pmf_r, dist_values, d_lo, d_hi)
            f_signal_win = core._mass_in_range(pmf_r, dist_values, d_win_lo, d_win_hi)
            lam_signal_agg = signal_lambda[mmfe8_home, r]
            lam_signal_vmm = lam_signal_agg * f_signal_vmm   # scalar, full-VMM mass

            lam_total = lam_noise + lam_signal_vmm           # (n_lumi,)
            lam_noise_win  = lam_noise * f_noise_win         # (n_lumi,)
            lam_signal_win = lam_signal_agg * f_signal_win   # scalar

            with np.errstate(divide="ignore", invalid="ignore"):
                p_any   = 1.0 - np.exp(-lam_total)
                p_sig   = np.where(lam_total > 0, p_any * lam_signal_win / lam_total, 0.0)
                p_noise = np.where(lam_total > 0, p_any * lam_noise_win  / lam_total, 0.0)
            p_sig_cells.append(p_sig)
            p_noise_cells.append(p_noise)

    return p_sig_cells, p_noise_cells


def purity_exact_ratio(p_sig_cells, p_noise_cells, max_count=MAX_COUNT):
    """Exact E[X/(X+Y) | X+Y>=1] via DP convolution across the independent
    cells, vectorised across the lumi axis (each p_sig/p_noise cell is an
    (n_lumi,) array; the DP table gains a matching leading lumi axis).
    Returns an (n_lumi,) array."""
    n_lumi = len(p_sig_cells[0]) if p_sig_cells else 0
    if n_lumi == 0:
        return np.array([])

    size = max_count + 1
    P = np.zeros((n_lumi, size, size))
    P[:, 0, 0] = 1.0
    for p_sig, p_noise in zip(p_sig_cells, p_noise_cells):
        p_neither = 1.0 - p_sig - p_noise
        newP = P * p_neither[:, None, None]
        newP[:, 1:, :] += P[:, :-1, :] * p_sig[:, None, None]
        newP[:, :, 1:] += P[:, :, :-1] * p_noise[:, None, None]
        # mass that would push X or Y beyond size-1 is dropped -- negligible
        # given how small each cell's own p_sig/p_noise are (see docstring)
        P = newP

    x_idx = np.arange(size)[None, :, None]
    y_idx = np.arange(size)[None, None, :]
    total = x_idx + y_idx
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(total > 0, x_idx / np.where(total > 0, total, 1), 0.0)

    mass_nonzero = P.sum(axis=(1, 2)) - P[:, 0, 0]
    numer = (P * ratio).sum(axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(mass_nonzero > 0, numer / mass_nonzero, np.nan)


def purity_curve_for_cell(noise_intercept_cell, noise_slope_cell, noise_ch_pmf,
                          signal_lambda_cell, signal_dist_pmf, dist_values,
                          mmfe8_home, lumis, rng, n_tc_samples=N_TC_SAMPLES):
    """Returns purity(L), shape (len(lumis),), averaged over n_tc_samples
    track-channel positions within the MMFE8, for one (sector,layer) cell."""
    tc_samples = rng.choice(CH_PER_MMFE8, size=min(n_tc_samples, CH_PER_MMFE8), replace=False)
    curves = np.empty((len(tc_samples), len(lumis)))
    for i, local_tc in enumerate(tc_samples):
        track_channel = mmfe8_home * CH_PER_MMFE8 + int(local_tc)
        p_sig_cells, p_noise_cells = per_cell_probs(
            mmfe8_home, track_channel, lumis,
            noise_intercept_cell, noise_slope_cell, noise_ch_pmf,
            signal_lambda_cell, signal_dist_pmf, dist_values)
        curves[i] = purity_exact_ratio(p_sig_cells, p_noise_cells)
    return np.nanmean(curves, axis=0)


# ── Validation: per-cell probabilities against a literal generative MC ──────

def validate():
    rng = np.random.default_rng(123)
    print("Validating per-cell (p_sig, p_noise) against a literal generative-model MC "
          "with explicit uniform-random collision resolution (draws actual candidate "
          "positions for both origins, resolves each (VMM,BCID) cell's competition "
          "explicitly) …\n")

    N_VMM, N_BC_SLOT, N_MMFE8 = 128, 11, 16
    noise_intercept = 0.01 + 0.05 * rng.random((N_VMM, N_BC_SLOT))
    noise_slope     = 1e-7 * (1 + rng.random((N_VMM, N_BC_SLOT)))
    ch = np.arange(CH_PER_VMM)
    noise_ch_pmf = np.empty((N_VMM, CH_PER_VMM))
    for v in range(N_VMM):
        shape = 1.0 + 3.0 * np.exp(-np.minimum(ch, CH_PER_VMM - 1 - ch) / 3.0) * (1 + 0.3 * np.sin(v))
        noise_ch_pmf[v] = shape / shape.sum()

    signal_lambda = 0.02 * rng.random((N_MMFE8, N_BC_SLOT))
    dist_values = np.arange(-511, 512)
    signal_dist_pmf = np.empty((N_MMFE8, N_BC_SLOT, len(dist_values)))
    for m in range(N_MMFE8):
        for r in range(N_BC_SLOT):
            centre, width = -3.0 - 0.2 * m, 12.0 + 0.3 * r
            shape = np.exp(-np.abs(dist_values - centre) / width)
            signal_dist_pmf[m, r] = shape / shape.sum()

    track_channel = 18 * CH_PER_VMM + 32   # spills into 2 touched VMMs
    mmfe8_home = track_channel // CH_PER_MMFE8
    lumi = np.array([487198.0668454389])

    p_sig_cells, p_noise_cells = per_cell_probs(
        mmfe8_home, track_channel, lumi,
        noise_intercept, noise_slope, noise_ch_pmf,
        signal_lambda, signal_dist_pmf, dist_values)
    e_sig = sum(p[0] for p in p_sig_cells)
    e_noise = sum(p[0] for p in p_noise_cells)
    print(f"  analytic E[sig-in-win], E[noise-in-win] = {e_sig:.6f}, {e_noise:.6f}")

    N_TRIALS = 500_000
    vmms = core.touched_vmms(track_channel, WINDOW)
    n_sig_win = n_noise_win = 0
    for v in vmms:
        for r in range(N_BC_SLOT):
            ln = max(0.0, noise_intercept[v, r] + noise_slope[v, r] * lumi[0])
            ls = signal_lambda[mmfe8_home, r]
            kn = rng.poisson(ln, size=N_TRIALS)
            ks = rng.poisson(ls, size=N_TRIALS)
            idx = np.where((kn + ks) > 0)[0]
            for i in idx:
                cands = []
                if kn[i] > 0:
                    chs = rng.choice(CH_PER_VMM, size=kn[i], p=noise_ch_pmf[v]) + v * CH_PER_VMM
                    cands += [("noise", c) for c in chs]
                if ks[i] > 0:
                    ds = rng.choice(dist_values, size=ks[i], p=signal_dist_pmf[mmfe8_home, r])
                    cands += [("signal", track_channel + d) for d in ds]
                origin, ch_sel = cands[rng.integers(0, len(cands))]
                if abs(ch_sel - track_channel) <= WINDOW:
                    if origin == "signal":
                        n_sig_win += 1
                    else:
                        n_noise_win += 1
    print(f"  MC E[sig-in-win], E[noise-in-win]       = {n_sig_win/N_TRIALS:.6f}, {n_noise_win/N_TRIALS:.6f}  "
          f"(N={N_TRIALS:,})")

    diff = max(abs(e_sig - n_sig_win/N_TRIALS), abs(e_noise - n_noise_win/N_TRIALS))
    print(f"  max|diff| = {diff:.5f}")
    print("PASS" if diff < 0.01 else "FAIL -- investigate before trusting this on real data")


# ── Main sweep ─────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validate", action="store_true", help="run the brute-force MC cross-check only")
    ap.add_argument("--grids-path", default=os.path.join(COATTO_DIR, "real_grids_v2.npz"))
    ap.add_argument("--lumi-lo", type=float, default=10000.0)
    ap.add_argument("--lumi-hi", type=float, default=1000000.0)
    ap.add_argument("--lumi-step", type=float, default=10000.0)
    ap.add_argument("--n-tc-samples", type=int, default=N_TC_SAMPLES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-cell-frac", type=float, default=0.5,
                    help="drop an MMFE8 line from the plot if its valid-cell count is "
                         "below this fraction of the median count across all MMFE8s "
                         "(default: 0.5 -- cleanly separates genuine outliers from "
                         "moderately-low-but-still-representative lines)")
    ap.add_argument("--out", default=os.path.join(
        COATTO_DIR, "plots_noise_saturation", "signal_purity_vs_lumi.png"))
    ap.add_argument("--ymin", type=float, default=None,
                    help="y-axis lower bound, percent (default: None, auto-scale to the data)")
    ap.add_argument("--color-by-eta", action="store_true",
                    help="label the colorbar by |eta| instead of MMFE8 index -- MMFE8 0 "
                         "-> |eta|=2.7, MMFE8 15 -> |eta|=1.3, linear in between. This is "
                         "an APPROXIMATION requested explicitly to relabel the existing "
                         "per-MMFE8 curves without recomputing anything -- the colors/"
                         "curves are identical to the MMFE8-indexed version, only the "
                         "colorbar tick labels change")
    ap.add_argument("--vline", action="append", default=[], metavar="LUMI:LABEL",
                    help="repeatable; draws a vertical reference line at LUMI with LABEL "
                         "(e.g. --vline 21000:'Run 2 & 3')")
    args = ap.parse_args()

    if args.validate:
        validate()
        return

    print(f"Loading grids from {args.grids_path} …")
    d = np.load(args.grids_path)
    noise_intercept, noise_slope = d["noise_intercept"], d["noise_slope"]   # (32,8,128,11)
    noise_ch_pmf = d["noise_ch_pmf"]                                        # (128,64)
    signal_lambda = d["signal_lambda"]                                      # (32,8,16,11)
    signal_dist_pmf, dist_values = d["signal_dist_pmf"], d["dist_values"]   # (16,11,N_DIST), (N_DIST,)

    lumis = np.arange(args.lumi_lo, args.lumi_hi + args.lumi_step / 2.0, args.lumi_step)
    print(f"Sweeping {len(lumis)} lumi points: {lumis[0]:.0f} .. {lumis[-1]:.0f} step {args.lumi_step:.0f}, "
          f"{args.n_tc_samples} track-channel samples per cell")

    valid = (np.isfinite(noise_intercept).all(axis=-1) & np.isfinite(noise_slope).all(axis=-1))
    valid = valid.reshape(32, 8, N_MMFE8, N_VMM_PER_MMFE8).all(axis=-1)     # per-(sector,layer,mmfe8)
    valid &= np.isfinite(signal_lambda).all(axis=-1)
    valid[EXCLUDE_STORAGE, :, :] = False

    purity_lines = np.full((N_MMFE8, len(lumis)), np.nan)
    n_cells_by_mmfe8 = np.zeros(N_MMFE8, dtype=int)
    rng = np.random.default_rng(args.seed)

    for m in range(N_MMFE8):
        cell_mask = valid[:, :, m]
        n_cells = int(cell_mask.sum())
        n_cells_by_mmfe8[m] = n_cells
        if n_cells == 0:
            print(f"  MMFE8 {m}: no valid cells, skipping")
            continue

        sec_idx, lyr_idx = np.where(cell_mask)
        curves = np.full((n_cells, len(lumis)), np.nan)
        for i, (s, l) in enumerate(zip(sec_idx, lyr_idx)):
            # NOTE: pass the FULL (128, N_BC_SLOT) per-(sector,layer) noise
            # slice, NOT restricted to this MMFE8's own 8 VMMs -- unlike
            # the old (pre-pivot) script's local/clipped touched_vmms
            # approximation, core.touched_vmms uses GLOBAL channel indices
            # and can legitimately return a VMM belonging to the
            # NEIGHBOURING MMFE8 near a track position close to the
            # MMFE8's own edge (matching how crossing_success_probability/
            # expected_count_in_window already handle this).
            curves[i] = purity_curve_for_cell(
                noise_intercept[s, l], noise_slope[s, l], noise_ch_pmf,
                signal_lambda[s, l], signal_dist_pmf, dist_values, m, lumis, rng, args.n_tc_samples)

        purity_lines[m] = np.nanmean(curves, axis=0)
        print(f"  MMFE8 {m}: {n_cells} valid cells, "
              f"purity@{lumis[0]:.0f}={100*purity_lines[m,0]:.1f}%  "
              f"purity@{lumis[-1]:.0f}={100*purity_lines[m,-1]:.1f}%")

    # Drop MMFE8 lines with too few valid cells relative to the typical
    # (median) count -- a thin line's curve is noisier/less representative
    # than the others and shouldn't be shown with equal visual weight.
    # Threshold is relative (not a fixed count) since "typical" varies
    # depending on --min-trials/exclusions upstream. Chosen empirically:
    # 0.5x median cleanly separates genuine outliers (e.g. MMFE8 0 and 15,
    # counts ~49/103 against a ~233 median) from moderately-but-not-
    # dramatically low ones (e.g. counts ~138/178), which are kept.
    nonzero = n_cells_by_mmfe8[n_cells_by_mmfe8 > 0]
    if nonzero.size:
        median_cells = float(np.median(nonzero))
        min_cells = args.min_cell_frac * median_cells
        dropped = [m for m in range(N_MMFE8)
                  if 0 < n_cells_by_mmfe8[m] < min_cells]
        if dropped:
            print(f"\nMedian valid-cell count across MMFE8s: {median_cells:.0f}  "
                  f"({args.min_cell_frac:.0%} threshold: {min_cells:.0f})")
            print(f"Dropping MMFE8 {dropped} from the plot (too few valid cells: "
                  f"{[int(n_cells_by_mmfe8[m]) for m in dropped]}) -- kept as printed "
                  f"diagnostics above, just not plotted")
            for m in dropped:
                purity_lines[m] = np.nan

    setup_style()
    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / (N_MMFE8 - 1)) for i in range(N_MMFE8)]
    for m in range(N_MMFE8):
        if np.all(np.isnan(purity_lines[m])):
            continue
        ax.plot(lumis, 100.0 * purity_lines[m], "-", color=colors[m], linewidth=1.6)

    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin=0, vmax=N_MMFE8 - 1))
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.046, ticks=range(N_MMFE8))
    if args.color_by_eta:
        eta_at = lambda m: 2.7 - m * (2.7 - 1.3) / (N_MMFE8 - 1)
        cbar.set_ticklabels([f"{eta_at(m):.2f}" for m in range(N_MMFE8)])
        cbar.set_label("|η| approximate", fontsize=11)
    else:
        cbar.set_label("MMFE8 index", fontsize=11)

    ax.set_xlabel(r"Instantaneous luminosity ($\mu\mathrm{b}^{-1}\mathrm{s}^{-1}$)", labelpad=4)
    ax.set_ylabel(r"Signal purity within $\pm$16 ch of track [%]", labelpad=4)
    if args.ymin is None:
        # auto-scale to the DATA's own range -- fixes --lumi-hi zoom variants,
        # where forcing a fixed 0-105 floor squashes the actually-visible
        # variation (purity typically stays in a narrow high band except at
        # the very high end of the full 1M lumi sweep).
        ax.relim()
        ax.autoscale_view()
        ylo, yhi = ax.get_ylim()
        pad = 0.05 * (yhi - ylo)
        ax.set_ylim(ylo - pad, yhi + pad)
    else:
        ax.set_ylim(args.ymin, 105)

    for spec in args.vline:
        lumi_str, _, label = spec.partition(":")
        lumi_v = float(lumi_str)
        ax.axvline(lumi_v, color="grey", linewidth=1.0, linestyle="--", alpha=0.8)
        if label:
            ax.text(lumi_v, ax.get_ylim()[1] - 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                    label, rotation=90, ha="right", va="top", fontsize=8, color="dimgrey")

    ax.set_title("E[signal / (signal+noise)] for observed in-window ART hits", pad=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
