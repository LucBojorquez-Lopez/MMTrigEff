#!/usr/bin/env python3
"""
Visualizes the structure of calibrate_vmm_systematic.py's output
(vmm_systematic_sigma.npz) -- is the real-vs-model per-VMM discrepancy
spread uniformly, or concentrated in specific sectors/layers/VMM
positions?

Produces:
  plots_vmm_systematic/sigma_heatmap_layer{L}.png -- (sector, VMM) heatmap, one per layer
  plots_vmm_systematic/sigma_hist.png             -- combined histogram of |real-toy| per cell
  plots_vmm_systematic/sigma_vs_vmm_position.png  -- mean sigma vs VMM-within-layer index (0-127),
                                                      averaged over sector -- checks for an edge effect

Usage:
  python3 plot_vmm_systematic_sigma.py
"""

import argparse
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

COATTO_DIR = os.path.dirname(os.path.abspath(__file__))
N_SECTORS, N_LAYERS, N_VMM = 32, 8, 128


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


def storage_to_human(s):
    return s + 1 if s < 16 else 15 - s


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=os.path.join(COATTO_DIR, "vmm_systematic_sigma.npz"))
    ap.add_argument("--out-dir", default=os.path.join(COATTO_DIR, "plots_vmm_systematic"))
    ap.add_argument("--min-den", type=int, default=50,
                    help="minimum real+toy trials for a cell to be shown (default: 50)")
    args = ap.parse_args()

    d = np.load(args.file)
    sigma = 100.0 * d["sigma_vmm"]   # percentage points
    real_eff, toy_eff = 100.0 * d["real_eff_vmm"], 100.0 * d["toy_eff_vmm"]
    real_den, toy_den = d["real_den_vmm"], d["toy_den_vmm"]
    both_ok = d["both_ok"] & (real_den >= args.min_den) & (toy_den >= args.min_den) & np.isfinite(sigma)
    sigma_masked = np.where(both_ok, sigma, np.nan)
    diff_masked  = np.where(both_ok, real_eff - toy_eff, np.nan)   # SIGNED: real - toy
    real_masked  = np.where(both_ok, real_eff, np.nan)
    toy_masked   = np.where(both_ok, toy_eff, np.nan)

    setup_style()
    os.makedirs(args.out_dir, exist_ok=True)

    # ── Per-layer heatmaps ───────────────────────────────────────────────────
    finite_all = sigma_masked[np.isfinite(sigma_masked)]
    vmax = float(np.percentile(finite_all, 95)) if finite_all.size else 30.0
    for layer in range(N_LAYERS):
        grid = sigma_masked[:, layer, :]   # (sector, vmm)
        fig, ax = plt.subplots(figsize=(10, 6))
        cmap = plt.get_cmap("inferno").copy()
        cmap.set_bad("lightgrey")
        im = ax.imshow(grid.T, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=vmax,
                       extent=[-0.5, N_SECTORS - 0.5, -0.5, N_VMM - 0.5])
        fig.colorbar(im, ax=ax, label="|real - toy| efficiency [pp]", fraction=0.04, pad=0.02)
        ax.set_xticks(range(N_SECTORS))
        ax.set_xticklabels([f"{storage_to_human(s):+d}" for s in range(N_SECTORS)],
                           rotation=90, fontsize=6)
        ax.set_xlabel("Sector", labelpad=6)
        ax.set_ylabel("VMM (within layer, 0-127)", labelpad=4)
        ax.set_title(f"Real-vs-model VMM efficiency discrepancy, layer {layer+1}", pad=10)
        ax.grid(False)
        fig.tight_layout()
        out_path = os.path.join(args.out_dir, f"sigma_heatmap_layer{layer+1}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")

    # ── Combined histogram (absolute |real-toy|) ─────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(finite_all, bins=60, range=(0, np.percentile(finite_all, 99)),
           color="#31688e", alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axvline(np.mean(finite_all), color="black", linestyle="--", linewidth=1.3,
              label=f"mean = {np.mean(finite_all):.1f}pp")
    ax.axvline(np.median(finite_all), color="firebrick", linestyle=":", linewidth=1.3,
              label=f"median = {np.median(finite_all):.1f}pp")
    ax.set_xlabel("|real - toy| efficiency per (sector,layer,VMM) cell [pp]", labelpad=4)
    ax.set_ylabel("Cells", labelpad=4)
    ax.set_title(f"Real-vs-model VMM efficiency discrepancy, all cells (N={finite_all.size:,})", pad=10)
    ax.legend(framealpha=0.7, fontsize=9.5)
    fig.tight_layout()
    out_path = os.path.join(args.out_dir, "sigma_hist.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

    # ── Combined histogram (SIGNED real-toy) -- shows over- vs under-prediction ──
    finite_diff = diff_masked[np.isfinite(diff_masked)]
    fig, ax = plt.subplots(figsize=(8, 6))
    dlo, dhi = np.percentile(finite_diff, [1, 99])
    ax.hist(finite_diff, bins=60, range=(dlo, dhi),
           color="#31688e", alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axvline(0.0, color="grey", linestyle="-", linewidth=1.0, alpha=0.7)
    ax.axvline(np.mean(finite_diff), color="black", linestyle="--", linewidth=1.3,
              label=f"mean = {np.mean(finite_diff):+.1f}pp")
    ax.axvline(np.median(finite_diff), color="firebrick", linestyle=":", linewidth=1.3,
              label=f"median = {np.median(finite_diff):+.1f}pp")
    n_real_higher = int((finite_diff > 0).sum()); n_toy_higher = int((finite_diff < 0).sum())
    ax.set_xlabel("real - toy efficiency per (sector,layer,VMM) cell [pp]  (SIGNED)", labelpad=4)
    ax.set_ylabel("Cells", labelpad=4)
    ax.set_title(f"Signed real-vs-model discrepancy, all cells (N={finite_diff.size:,})\n"
                f"real>toy: {n_real_higher:,} ({100*n_real_higher/finite_diff.size:.0f}%)   "
                f"toy>real: {n_toy_higher:,} ({100*n_toy_higher/finite_diff.size:.0f}%)", pad=10, fontsize=9.5)
    ax.legend(framealpha=0.7, fontsize=9.5)
    fig.tight_layout()
    out_path = os.path.join(args.out_dir, "diff_hist_signed.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

    # ── Per-layer SIGNED difference heatmaps (real - toy) ───────────────────
    diff_vmax = float(np.percentile(np.abs(finite_diff), 95))
    for layer in range(N_LAYERS):
        grid = diff_masked[:, layer, :]
        fig, ax = plt.subplots(figsize=(10, 6))
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("lightgrey")
        im = ax.imshow(grid.T, origin="lower", aspect="auto", cmap=cmap,
                       vmin=-diff_vmax, vmax=diff_vmax,
                       extent=[-0.5, N_SECTORS - 0.5, -0.5, N_VMM - 0.5])
        fig.colorbar(im, ax=ax, label="real - toy efficiency [pp]", fraction=0.04, pad=0.02)
        ax.set_xticks(range(N_SECTORS))
        ax.set_xticklabels([f"{storage_to_human(s):+d}" for s in range(N_SECTORS)],
                           rotation=90, fontsize=6)
        ax.set_xlabel("Sector", labelpad=6)
        ax.set_ylabel("VMM (within layer, 0-127)", labelpad=4)
        ax.set_title(f"Signed real-vs-model discrepancy (real-toy), layer {layer+1}", pad=10)
        ax.grid(False)
        fig.tight_layout()
        out_path = os.path.join(args.out_dir, f"diff_heatmap_signed_layer{layer+1}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")

    # ── Per-layer heatmaps of the ACTUAL real and toy values, side by side ──
    val_vmax = float(np.nanpercentile(np.concatenate([real_masked[np.isfinite(real_masked)],
                                                       toy_masked[np.isfinite(toy_masked)]]), 98))
    val_vmin = float(np.nanpercentile(np.concatenate([real_masked[np.isfinite(real_masked)],
                                                       toy_masked[np.isfinite(toy_masked)]]), 2))
    for layer in range(N_LAYERS):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("lightgrey")
        for ax, grid, label in ((axes[0], real_masked[:, layer, :], "Real"),
                                (axes[1], toy_masked[:, layer, :], "Toy (model)")):
            im = ax.imshow(grid.T, origin="lower", aspect="auto", cmap=cmap,
                           vmin=val_vmin, vmax=val_vmax,
                           extent=[-0.5, N_SECTORS - 0.5, -0.5, N_VMM - 0.5])
            ax.set_xticks(range(N_SECTORS))
            ax.set_xticklabels([f"{storage_to_human(s):+d}" for s in range(N_SECTORS)],
                               rotation=90, fontsize=6)
            ax.set_xlabel("Sector", labelpad=6)
            ax.set_ylabel("VMM (within layer, 0-127)", labelpad=4)
            ax.set_title(f"{label}, layer {layer+1}", pad=10)
            ax.grid(False)
        fig.colorbar(im, ax=axes, label="ART hit-match efficiency [%]", fraction=0.025, pad=0.02)
        fig.suptitle(f"Real vs toy per-crossing ART hit-match efficiency, layer {layer+1}", y=1.02)
        out_path = os.path.join(args.out_dir, f"values_real_toy_layer{layer+1}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")

    # ── Mean sigma vs VMM-within-layer index (checks for an edge effect) ────
    mean_by_vmm = np.nanmean(sigma_masked, axis=(0, 1))   # (128,)
    n_by_vmm = np.sum(both_ok, axis=(0, 1))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(N_VMM), mean_by_vmm, "-", color="#31688e", linewidth=1.3)
    ax.set_xlabel("VMM index within layer (0-127)", labelpad=4)
    ax.set_ylabel("Mean |real - toy| [pp]", labelpad=4)
    ax.set_title("Systematic vs VMM position (averaged over sector, layer)", pad=10)
    fig.tight_layout()
    out_path = os.path.join(args.out_dir, "sigma_vs_vmm_position.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

    # ── Printed summary breakdowns ───────────────────────────────────────────
    print(f"\nOverall: mean={np.mean(finite_all):.2f}pp  median={np.median(finite_all):.2f}pp  "
          f"std={np.std(finite_all):.2f}pp  N={finite_all.size:,}")
    mean_by_layer = np.nanmean(sigma_masked, axis=(0, 2))
    print("\nMean |real-toy| by layer:")
    for l in range(N_LAYERS):
        print(f"  layer {l+1}: {mean_by_layer[l]:.2f}pp")
    mean_by_sector = np.nanmean(sigma_masked, axis=(1, 2))
    order = np.argsort(-mean_by_sector)
    print("\nTop 8 worst sectors (mean |real-toy| across layers/VMMs):")
    for s in order[:8]:
        if np.isfinite(mean_by_sector[s]):
            print(f"  sector {storage_to_human(s):+d}: {mean_by_sector[s]:.2f}pp")


if __name__ == "__main__":
    main()
