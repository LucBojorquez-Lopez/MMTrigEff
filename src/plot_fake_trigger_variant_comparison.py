#!/usr/bin/env python3
"""
Overlays all three fake-trigger algorithm variants (current baseline:
11-BC window [-5,5] & >=4-different-layer threshold; threshold5: same
window, >=5 threshold; window8: 8-BC window [-4,3], same >=4 threshold)
on ONE figure -- companion to the three separate fake_trigger_rate_vs_
lumi.png plots (see plots_fake_trigger_rate/, _threshold5/, _window8/).

Baseline gets its real (fit-parameter + real-vs-model systematic)
corrected error bars (fake_trigger_rigorous_error_516999.npz /
fake_trigger_systematic_error_516999.npz, already merged); threshold5/
window8 are shown mean-only, per explicit request.

Usage:
  python3 plot_fake_trigger_variant_comparison.py
"""

import os

import numpy as np
import matplotlib.pyplot as plt

from plot_fake_trigger_rate import read_muon_tree, mean_sem, setup_style

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

ETA_LO_CUT, ETA_HI_CUT = 1.5, 2.5

VARIANTS = [
    dict(key="baseline", label="baseline (11-BC window, ≥4 layers)",
        file=os.path.join(EOS_DATA_DIR, "fake_trigger_rate_516999.root"),
        color="steelblue", has_errors=True),
    dict(key="threshold5", label="≥5 layers (same 11-BC window)",
        file=os.path.join(EOS_DATA_DIR, "fake_trigger_rate_516999_threshold5.root"),
        color="seagreen", has_errors=False),
    dict(key="window8", label="8-BC window [-4,3] (≥4 layers)",
        file=os.path.join(EOS_DATA_DIR, "fake_trigger_rate_516999_window8.root"),
        color="darkorange", has_errors=False),
]

RIGOROUS_PATH   = os.path.join(EOS_DATA_DIR, "fake_trigger_rigorous_error_516999.npz")
SYSTEMATIC_PATH = os.path.join(EOS_DATA_DIR, "fake_trigger_systematic_error_516999.npz")


def baseline_corrected_sigma(lumis):
    """(sig_a, sig_c) dicts keyed by lumi, fit-parameter + systematic
    combined in quadrature -- same computation as plot_fake_trigger_
    rate.py's --rigorous-errors/--systematic-errors handling."""
    rig = np.load(RIGOROUS_PATH)
    sysd = np.load(SYSTEMATIC_PATH)
    sig_a, sig_c = {}, {}
    for lumi in lumis:
        i = int(np.where(np.isclose(rig["lumis"], lumi))[0][0])
        j = int(np.where(np.isclose(sysd["lumis"], lumi))[0][0])
        sig_a[lumi] = float(np.sqrt(rig["sigma_fit_a"][i] ** 2 + sysd["sigma_fit_a"][j] ** 2))
        sig_c[lumi] = float(np.sqrt(rig["sigma_fit_c"][i] ** 2 + sysd["sigma_fit_c"][j] ** 2))
    return sig_a, sig_c


def main():
    setup_style()

    fig, (ax_a, ax_c) = plt.subplots(1, 2, figsize=(13, 6), sharey=False)

    for v in VARIANTS:
        print(f"[{v['key']}] reading {v['file']}")
        etas, lumis, p_fake = read_muon_tree(v["file"])
        abs_etas = np.abs(etas)
        in_range = (abs_etas >= ETA_LO_CUT) & (abs_etas <= ETA_HI_CUT)
        pos, neg = (etas > 0) & in_range, (etas < 0) & in_range

        sig_a, sig_c = (baseline_corrected_sigma(lumis) if v["has_errors"] else ({}, {}))

        means_a, sems_a, means_c, sems_c = [], [], [], []
        for lumi in lumis:
            ma, sa = mean_sem(p_fake[lumi][pos])
            mc, sc = mean_sem(p_fake[lumi][neg])
            if v["has_errors"]:
                sa, sc = sig_a[lumi], sig_c[lumi]
            means_a.append(ma); sems_a.append(sa)
            means_c.append(mc); sems_c.append(sc)
            print(f"  lumi {lumi}: A-side {100*ma:.3f}% +/- {100*sa:.4f}%   "
                  f"C-side {100*mc:.3f}% +/- {100*sc:.4f}%")

        ax_a.errorbar(lumis, [100 * x for x in means_a], yerr=[100 * x for x in sems_a],
                     fmt="o-", color=v["color"], label=v["label"], capsize=3)
        ax_c.errorbar(lumis, [100 * x for x in means_c], yerr=[100 * x for x in sems_c],
                     fmt="o-", color=v["color"], label=v["label"], capsize=3)

    for ax, title in [(ax_a, r"A-side ($\eta>0$)"), (ax_c, r"C-side ($\eta<0$)")]:
        ax.set_xlabel(r"Instantaneous luminosity ($\mu\mathrm{b}^{-1}\mathrm{s}^{-1}$)", labelpad=4)
        ax.set_ylabel("Fake-trigger rate per muon path [%]", labelpad=4)
        ax.set_title(title, fontsize=11)
        ax.legend(framealpha=0.7, fontsize=8.5, loc="best")
    fig.suptitle("Noise-only fake-trigger rate vs luminosity — algorithm variant comparison", y=1.02)
    fig.tight_layout()

    out = os.path.join(COATTO_DIR, "plots_fake_trigger_rate", "fake_trigger_rate_vs_lumi_all_variants.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
