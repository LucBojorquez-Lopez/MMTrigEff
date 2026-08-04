#!/usr/bin/env python3
"""
Overlays all three dropoff trigger-algorithm variants (current baseline:
11-BC window [-5,5] & >=4-different-layer threshold; threshold5: same
window, >=5 threshold; window8: 8-BC window [-4,3], same >=4 threshold)
on ONE figure, for direct visual comparison -- companion to the three
separate dropoff_vs_lumi_v2.png / _threshold5.png / _window8.png plots.

Baseline gets its real (fit-parameter + real-vs-model systematic)
corrected error bars (dropoff_rigorous_error_v2_516999.npz /
dropoff_systematic_error_516999.npz, already merged); threshold5/window8
are shown mean-only, per explicit request (no propagated error bars
computed for those two variants).

Usage:
  python3 plot_dropoff_variant_comparison.py
"""

import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

import plot_toy_mc as base
from plot_toy_mc_dropoff import overall_trigger_eff, setup_style

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

LUMIS = [20000, 50000, 75000]
ETA_LO_CUT, ETA_HI_CUT = 1.5, 2.5

VARIANTS = [
    dict(key="baseline", label="baseline (11-BC window, ≥4 layers)",
        file_fmt=os.path.join(EOS_DATA_DIR, "toy_mc_toylumi{L}_v2.root"), threshold=4,
        color="steelblue", has_errors=True),
    dict(key="threshold5", label="≥5 layers (same 11-BC window)",
        file_fmt=os.path.join(EOS_DATA_DIR, "toy_mc_toylumi{L}_v2.root"), threshold=5,
        color="seagreen", has_errors=False),
    dict(key="window8", label="8-BC window [-4,3] (≥4 layers)",
        file_fmt=os.path.join(EOS_DATA_DIR, "toy_mc_toylumi{L}_window8.root"), threshold=4,
        color="darkorange", has_errors=False),
]

RIGOROUS_PATH    = os.path.join(EOS_DATA_DIR, "dropoff_rigorous_error_v2_516999.npz")
SYSTEMATIC_PATH  = os.path.join(EOS_DATA_DIR, "dropoff_systematic_error_516999.npz")


def baseline_corrected_sigma():
    """(a_sigma, c_sigma) per lumi, fit-parameter + systematic combined
    in quadrature -- same computation as plot_toy_mc_dropoff.py's
    --rigorous-errors/--systematic-errors handling."""
    rig = np.load(RIGOROUS_PATH)
    sysd = np.load(SYSTEMATIC_PATH)
    sig_a, sig_c = {}, {}
    for lumi in LUMIS:
        i = int(np.where(np.isclose(rig["lumis"], lumi))[0][0])
        j = int(np.where(np.isclose(sysd["lumis"], lumi))[0][0])
        sig_a[lumi] = float(np.sqrt(rig["sigma_fit_a"][i] ** 2 + sysd["sigma_fit_a"][j] ** 2))
        sig_c[lumi] = float(np.sqrt(rig["sigma_fit_c"][i] ** 2 + sysd["sigma_fit_c"][j] ** 2))
    return sig_a, sig_c


def main():
    setup_style()
    sig_a_base, sig_c_base = baseline_corrected_sigma()

    fig, (ax_a, ax_c) = plt.subplots(1, 2, figsize=(13, 6), sharey=False)

    for v in VARIANTS:
        eff_a, err_a, eff_c, err_c = [], [], [], []
        for lumi in LUMIS:
            path = v["file_fmt"].format(L=lumi)
            print(f"[{v['key']}] reading lumi {lumi} -> {path}")
            scores, etas, phis = base.read_tree(path)
            abs_etas = np.abs(etas)
            in_range = (abs_etas >= ETA_LO_CUT) & (abs_etas <= ETA_HI_CUT)
            pos, neg = (etas > 0) & in_range, (etas < 0) & in_range
            pa, ea = overall_trigger_eff(scores[pos], v["threshold"])
            pc, ec = overall_trigger_eff(scores[neg], v["threshold"])
            if v["has_errors"]:
                ea, ec = sig_a_base[lumi], sig_c_base[lumi]
            eff_a.append(pa); err_a.append(ea)
            eff_c.append(pc); err_c.append(ec)
            print(f"  A-side {100*pa:.2f}% +/- {100*ea:.3f}%   C-side {100*pc:.2f}% +/- {100*ec:.3f}%")

        ax_a.errorbar(LUMIS, [100 * x for x in eff_a], yerr=[100 * x for x in err_a],
                     fmt="o-", color=v["color"], label=v["label"], capsize=3)
        ax_c.errorbar(LUMIS, [100 * x for x in eff_c], yerr=[100 * x for x in err_c],
                     fmt="o-", color=v["color"], label=v["label"], capsize=3)

    for ax, title in [(ax_a, r"A-side ($\eta>0$)"), (ax_c, r"C-side ($\eta<0$)")]:
        ax.set_xlabel(r"Instantaneous luminosity ($\mu\mathrm{b}^{-1}\mathrm{s}^{-1}$)", labelpad=4)
        ax.set_ylabel("Trigger Efficiency [%]", labelpad=4)
        ax.set_title(title, fontsize=11)
        ax.legend(framealpha=0.7, fontsize=8.5, loc="best")
    fig.suptitle("Trigger-efficiency drop-off vs luminosity — algorithm variant comparison", y=1.02)
    fig.tight_layout()

    out = os.path.join(COATTO_DIR, "plots_toy_mc", "dropoff_vs_lumi_v2_all_variants.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
