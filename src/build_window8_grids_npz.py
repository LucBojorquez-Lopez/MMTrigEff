#!/usr/bin/env python3
"""
Builds real_grids_v2_window8.npz: a copy of real_grids_v2.npz with every
relBCID-indexed array sliced to r=1..8 (8 slots, relBCID in [-4,3])
instead of the full 11 (relBCID in [-5,5]) -- see fake_trigger_rate_
variant.py's docstring for the r-index<->relBCID convention (r=0 <->
relBCID=-5, ..., r=10 <-> relBCID=+5).

Lets signal_purity_lumi_sweep.py compute the "window8" algorithm
variant's purity curves with ZERO code changes: its per_cell_probs()
derives n_bc_slot from noise_intercept.shape[1] directly and just sums
over range(n_bc_slot) -- a pure downstream resummation over already-fit
slots, no refit.

Usage:
  python3 build_window8_grids_npz.py
"""

import os
import numpy as np

COATTO_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(COATTO_DIR, "real_grids_v2.npz")
DST = os.path.join(COATTO_DIR, "real_grids_v2_window8.npz")
R_LO, R_HI = 1, 9   # relBCID -4..+3

RELBCID_LAST_AXIS = {"noise_intercept", "noise_slope", "noise_sigma_intercept",
                     "noise_sigma_slope", "noise_slope_mmfe8",
                     "signal_lambda", "signal_sigma_lambda"}
RELBCID_AXIS1 = {"signal_dist_pmf", "signal_dist_fallback"}   # (16,11,N_DIST) / (16,11)


def main():
    d = np.load(SRC)
    out = {}
    for k in d.files:
        arr = d[k]
        if k in RELBCID_LAST_AXIS:
            out[k] = arr[..., R_LO:R_HI]
        elif k in RELBCID_AXIS1:
            out[k] = arr[:, R_LO:R_HI, ...] if arr.ndim == 3 else arr[:, R_LO:R_HI]
        else:
            out[k] = arr
        print(f"{k}: {arr.shape} -> {out[k].shape}")
    np.savez(DST, **out)
    print(f"Saved {DST}")


if __name__ == "__main__":
    main()
