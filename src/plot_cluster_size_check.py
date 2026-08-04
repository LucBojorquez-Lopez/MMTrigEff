#!/usr/bin/env python3
"""
Compares the REAL on-track cluster-size distribution (mmOnTrackNStrips,
from cluster_size_check.py's merged output) against what the fitted
noise+signal Poisson RATE model would predict for cluster size, for a
handful of illustrative (sector,layer,VMM) cells.

Why this check exists: the rate model (real_grids_v2.npz) is fit to ART's
per-(VMM,BCID) WINNING-channel rate -- i.e. the rate of CLUSTER
occurrences, not the physical WIDTH of a cluster in strips. Neighbouring
strips within one real cluster fire together (charge sharing / a single
particle depositing across several strips), a correlation the model says
nothing about. This script makes that gap visible directly: it simulates
what cluster width WOULD look like if every channel fired independently
at the model's own fitted per-channel rate, and plots that next to the
real distribution.

Per-channel rate decomposition (relBCID-SUMMED, since on-track clusters
carry no per-strip BCID field -- see cluster_size_check.py's docstring --
so the fair comparison sums each channel's rate over all N_BC_SLOT slots,
the same way cluster_poisson_check.py's lambda_expected already does):
  lambda_noise(c)  = sum_r max(0, noise_intercept[s,l,vmm(c),r]
                                 + noise_slope[s,l,vmm(c),r]*lumi) * noise_ch_pmf[vmm(c), c%64]
  lambda_signal(c) = sum_r signal_lambda[s,l,mmfe8_home,r] * signal_dist_pmf[mmfe8_home,r, c-track_channel]
  lambda(c)        = lambda_noise(c) + lambda_signal(c)
  p_fire(c)        = 1 - exp(-lambda(c))     (independent Bernoulli per channel)

For each real crossing, draws N_MC_REPLICAS independent per-channel
realisations over a +-WINDOW channel span, takes the contiguous run of
fired channels CONTAINING the track channel (0 if the track channel
itself didn't fire in that draw), and pools those run lengths -- this is
the "model-predicted cluster size" distribution. Compared against the
real n_strips distribution, CONDITIONED >=1 on both sides (matching:
real data only has rows where a cluster was actually found).

Usage:
  python3 plot_cluster_size_check.py \\
      --file cluster_size_check_509818.root --grids-path real_grids_v2.npz
"""

import argparse
import os

import numpy as np
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt
import ROOT
ROOT.gROOT.SetBatch(True)

import toy_efficiency_core as core

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")
DEFAULT_FILE = os.path.join(EOS_DATA_DIR, "cluster_size_check_509818.root")
DEFAULT_GRIDS_PATH = os.path.join(COATTO_DIR, "real_grids_v2.npz")

CH_PER_VMM = core.CH_PER_VMM   # 64
N_TRIPLES_TO_SHOW = 6
WINDOW = 45          # +-channels simulated around the track channel
N_MC_REPLICAS = 8     # independent draws per real crossing, pooled together
MIN_ROWS_PER_TRIPLE = 300

COLOR_REAL  = "#0072B2"   # Okabe-Ito blue
COLOR_MODEL = "#E69F00"   # Okabe-Ito orange -- colorblind-safe pair, good separation from blue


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
    rdf = ROOT.RDataFrame("cluster_size", path)
    arr = rdf.AsNumpy(["storage", "layer", "vmm", "mmfe8_home", "track_channel", "lumi", "n_strips"])
    return {k: np.asarray(v) for k, v in arr.items()}


def pick_triples(d, n_triples, min_rows):
    """Pick a handful of (storage, layer, vmm) cells with enough statistics,
    spread across the range of real mean cluster size (so the examples
    aren't all the same behaviour)."""
    key = (d["storage"].astype(np.int64) * 8 + (d["layer"] - 1)) * 128 + d["vmm"]
    uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    ok = counts >= min_rows
    if ok.sum() == 0:
        raise SystemExit(f"ERROR: no (storage,layer,vmm) cell has >= {min_rows} rows")

    sums = np.zeros(len(uniq)); np.add.at(sums, inv, d["n_strips"])
    means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)

    cand_idx = np.where(ok)[0]
    order = cand_idx[np.argsort(means[cand_idx])]
    pick_pos = np.linspace(0, len(order) - 1, n_triples).round().astype(int)
    picked = order[pick_pos]

    triples = []
    for idx in picked:
        k = uniq[idx]
        vmm = k % 128
        sl = k // 128
        layer = sl % 8 + 1
        storage = sl // 8
        triples.append((int(storage), int(layer), int(vmm), int(counts[idx]), float(means[idx])))
    return triples


def simulate_model_sizes(rows, grids, rng):
    """rows: dict of per-row arrays (storage, layer, vmm, mmfe8_home,
    track_channel, lumi), all for ONE (storage,layer,vmm) cell. Returns the
    pooled array of simulated cluster sizes (>=1 only, i.e. conditioned on
    the track channel itself firing in that draw -- matching the real
    data's implicit conditioning on a cluster having been found)."""
    noise_intercept, noise_slope = grids["noise_intercept"], grids["noise_slope"]
    noise_ch_pmf = grids["noise_ch_pmf"]
    signal_lambda = grids["signal_lambda"]
    signal_dist_pmf, dist_values = grids["signal_dist_pmf"], grids["dist_values"]
    dist_lo, n_dist = int(dist_values[0]), len(dist_values)

    storage = rows["storage"]; layer = rows["layer"]; vmm0 = rows["vmm"]
    mmfe8_home = rows["mmfe8_home"]; track_channel = rows["track_channel"]; lumi = rows["lumi"]
    n_rows = len(storage)

    offsets = np.arange(-WINDOW, WINDOW + 1)   # (2W+1,)
    n_win = len(offsets)
    center = WINDOW

    channels = track_channel[:, None] + offsets[None, :]                  # (n_rows, n_win)
    channels = np.clip(channels, 0, core.CH_PER_LAYER - 1)
    vmm_of_c = channels // CH_PER_VMM
    local_c  = channels % CH_PER_VMM

    lam = np.zeros((n_rows, n_win), dtype=np.float64)
    n_bc_slot = noise_intercept.shape[-1]
    for r in range(n_bc_slot):
        n_icpt = noise_intercept[storage[:, None], layer[:, None] - 1, vmm_of_c, r]
        n_slp  = noise_slope[storage[:, None], layer[:, None] - 1, vmm_of_c, r]
        lam_noise_vmm = np.clip(n_icpt + n_slp * lumi[:, None], 0.0, None)
        lam += lam_noise_vmm * noise_ch_pmf[vmm_of_c, local_c]

        dist_idx = np.clip(offsets[None, :] - dist_lo, 0, n_dist - 1)
        dist_idx = np.broadcast_to(dist_idx, (n_rows, n_win))
        s_lam = signal_lambda[storage[:, None], layer[:, None] - 1, mmfe8_home[:, None], r]
        s_pmf = signal_dist_pmf[mmfe8_home[:, None], r, dist_idx]
        lam += s_lam * s_pmf

    p_fire = 1.0 - np.exp(-lam)   # (n_rows, n_win)

    sizes = []
    for _ in range(N_MC_REPLICAS):
        fired = rng.random(p_fire.shape) < p_fire
        center_fired = fired[:, center]

        right = fired[:, center:]                    # (n_rows, W+1), col0 = center
        right_false = ~right
        has_false_r = right_false.any(axis=1)
        right_ext = np.where(has_false_r, np.argmax(right_false, axis=1), WINDOW + 1)

        left = fired[:, center::-1]                   # (n_rows, W+1), col0 = center
        left_false = ~left
        has_false_l = left_false.any(axis=1)
        left_ext = np.where(has_false_l, np.argmax(left_false, axis=1), WINDOW + 1)

        size = np.where(center_fired, right_ext + left_ext - 1, 0)
        sizes.append(size[center_fired])   # keep only where a "cluster" formed at all

    return np.concatenate(sizes)


def plot_pair(real_sizes, model_sizes, title, out_path, truncated_frac):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    max_show = max(int(np.percentile(real_sizes, 99.5)), int(np.percentile(model_sizes, 99.5)), 5) + 1
    bins = np.arange(0.5, max_show + 1.5)

    for ax, data, color, label, mean_ref in (
        (axes[0], real_sizes, COLOR_REAL, "Real on-track clusters\n(mmOnTrackNStrips)", None),
        (axes[1], model_sizes, COLOR_MODEL, "Model-predicted\n(independent per-channel firing)", None),
    ):
        ax.hist(data, bins=bins, color=color, alpha=0.85, edgecolor="white", linewidth=0.4,
               density=True)
        ax.axvline(data.mean(), color="black", linestyle="--", linewidth=1.2,
                  label=f"mean = {data.mean():.2f}")
        ax.set_xlabel("Cluster size [strips]", labelpad=4)
        ax.set_ylabel("Fraction of clusters", labelpad=4)
        ax.set_title(label, fontsize=9.5)
        ax.legend(framealpha=0.7, fontsize=8.5, loc="upper right")
        ax.set_xlim(0, max_show + 1)

    note = "" if truncated_frac == 0 else f"  (window truncated {100*truncated_frac:.2f}% of draws)"
    fig.suptitle(title + note, fontsize=10.5, y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--grids-path", default=DEFAULT_GRIDS_PATH)
    ap.add_argument("--out-dir", default=os.path.join(COATTO_DIR, "plots_cluster_size_check"))
    ap.add_argument("--n-triples", type=int, default=N_TRIPLES_TO_SHOW)
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS_PER_TRIPLE)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"Opening {args.file} …")
    d = read_tree(args.file)
    print(f"  {len(d['storage']):,} matched-cluster rows")

    grids = dict(np.load(args.grids_path))
    rng = np.random.default_rng(args.seed)
    setup_style()
    os.makedirs(args.out_dir, exist_ok=True)

    triples = pick_triples(d, args.n_triples, args.min_rows)
    print(f"\nSelected {len(triples)} (storage,layer,vmm) cells, spread across real mean cluster size:")
    for storage, layer, vmm, n, mean in triples:
        print(f"  storage={storage:2d} layer={layer} vmm={vmm:3d}  n_rows={n:5d}  real mean size={mean:.2f}")

    for storage, layer, vmm, n_rows_cell, real_mean in triples:
        mask = (d["storage"] == storage) & (d["layer"] == layer) & (d["vmm"] == vmm)
        rows = {k: d[k][mask] for k in ("storage", "layer", "vmm", "mmfe8_home", "track_channel", "lumi")}
        real_sizes = d["n_strips"][mask]

        model_sizes = simulate_model_sizes(rows, grids, rng)
        truncated_frac = float(np.mean(model_sizes > 2 * WINDOW - 5)) if len(model_sizes) else 0.0

        title = (f"Cluster size: sector-storage {storage}, layer {layer}, VMM {vmm}\n"
                f"(n_real={mask.sum():,}, n_model_draws={len(model_sizes):,})")
        out_path = os.path.join(args.out_dir, f"cluster_size_s{storage}_l{layer}_v{vmm}.png")
        plot_pair(real_sizes, model_sizes, title, out_path, truncated_frac)

        print(f"  storage={storage} layer={layer} vmm={vmm}: real mean={real_sizes.mean():.3f}  "
              f"model mean={model_sizes.mean():.3f}  "
              f"real P(size=1)={100*np.mean(real_sizes==1):.1f}%  "
              f"model P(size=1)={100*np.mean(model_sizes==1):.1f}%")


if __name__ == "__main__":
    main()
