#!/usr/bin/env python3
"""
Corrected error bars for plot_toy_mc_dropoff.py's dropoff_vs_lumi.png: the
existing plot never had error bars at all (overall_trigger_eff() computed a
naive binomial SEM but main() never plotted it) -- and that naive SEM would
have been wrong anyway, understating the true uncertainty by the same
~70-260x factor diag_vmm_reuse_variance.py found (it treats every
muon-replica row as independent, when many muons in the same run share the
same real VMM and should share ONE draw of "how wrong is our p_hat_v
estimate", not independent draws each).

Method: the same "shared draw per universe" idea validated in
sensitivity_shared_vmm_variance.py, but fully vectorised (no per-muon
Python loop) so it scales to the full ~3M-muon sample used for the actual
toylumi20000/50000/75000 Stage-2 runs (confirmed identical muon population:
diag_vmm_reuse_516999.root's muon count matches toy_mc's own row count/20
replicas exactly, since both used muon_run=516999 with the same default
lumi-bin filter). For each of N_UNIVERSES independent "hypothetical
realities": draw ONE eff_v ~ Normal(p_hat_v, sigma_v) per distinct VMM
(shared by every muon crossing it), score every muon once, compute
P(score>=4) for that universe. The MEAN across universes is the point
estimate (already shown by the sensitivity check to match the existing
per-muon-independent scheme's point estimate closely); the STD across
universes is the corrected, properly-scaled error bar (this is the
parameter-uncertainty contribution; no separate replica dimension is
needed since each universe already averages over ~3M muons, making the
intrinsic per-universe Bernoulli SEM negligible by comparison).

Usage:
  python3 dropoff_rigorous_error.py
"""

import os

import numpy as np

import diag_vmm_reuse_variance as d
import toy_mc as tm

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")
MUONS_PATH = os.path.join(EOS_DATA_DIR, "diag_vmm_reuse_516999.root")
LUMIS = [20000, 50000, 75000]
N_UNIVERSES = 150
THRESHOLD = 4


def flatten(muons):
    """muons: list of (eta, phi, vmm_list). Returns etas, muon_ids, vmm_keys
    (flattened crossing list) and n_muons."""
    etas = np.array([m[0] for m in muons])
    muon_ids = []
    vmm_keys = []
    for i, (_, _, vmm_list) in enumerate(muons):
        for k in vmm_list:
            muon_ids.append(i)
            vmm_keys.append(k)
    return etas, np.array(muon_ids, dtype=np.int64), vmm_keys, len(muons)


def main():
    rng = np.random.default_rng(7)

    print(f"Loading real muon VMM-crossing lists from {MUONS_PATH} ...")
    muons = d.read_muons_tree(MUONS_PATH)
    print(f"  {len(muons):,} muons total")
    etas, muon_ids, vmm_keys, n_muons = flatten(muons)
    print(f"  {len(vmm_keys):,} total (muon,VMM) crossings")

    distinct_vmms = sorted(set(vmm_keys))
    vmm_index_map = {k: i for i, k in enumerate(distinct_vmms)}
    vmm_ids = np.array([vmm_index_map[k] for k in vmm_keys], dtype=np.int64)
    n_vmm = len(distinct_vmms)
    print(f"  {n_vmm:,} distinct VMMs")

    pos_mask, neg_mask = etas > 0, etas < 0

    results = {}
    for lumi in LUMIS:
        toy_eff_path = f"{EOS_DATA_DIR}/toy_efficiency_mmfe8_516999_lumi{lumi}.root"
        print(f"\nLoading efficiency map from {toy_eff_path} ...")
        eff_map = tm.load_efficiency_map_from_toy(toy_eff_path)
        p_hat = np.array([eff_map.get(k, (0.0, 0.0))[0] for k in distinct_vmms])
        sigma = np.array([eff_map.get(k, (0.0, 0.0))[1] for k in distinct_vmms])

        p_ge4_a = np.zeros(N_UNIVERSES)
        p_ge4_c = np.zeros(N_UNIVERSES)
        for u in range(N_UNIVERSES):
            eff_shared = np.clip(rng.normal(p_hat, sigma), 0.0, 1.0)   # (n_vmm,)
            per_pair_eff = eff_shared[vmm_ids]                         # (n_pairs,)
            draws = (rng.random(len(vmm_ids)) < per_pair_eff).astype(np.int64)
            score = np.bincount(muon_ids, weights=draws, minlength=n_muons)
            fires = score >= THRESHOLD
            p_ge4_a[u] = fires[pos_mask].mean()
            p_ge4_c[u] = fires[neg_mask].mean()
            if (u + 1) % 100 == 0:
                print(f"  universe {u+1}/{N_UNIVERSES}", flush=True)

        mean_a, err_a = p_ge4_a.mean(), p_ge4_a.std(ddof=1)
        mean_c, err_c = p_ge4_c.mean(), p_ge4_c.std(ddof=1)
        print(f"  lumi {lumi}: A-side {100*mean_a:.3f}% +/- {100*err_a:.3f}%  "
              f"C-side {100*mean_c:.3f}% +/- {100*err_c:.3f}%")
        results[lumi] = (mean_a, err_a, mean_c, err_c)

    print("\n=== Summary (rigorous shared-draw error bars) ===")
    for lumi in LUMIS:
        mean_a, err_a, mean_c, err_c = results[lumi]
        print(f"lumi={lumi}: A-side {100*mean_a:.3f}% +/- {100*err_a:.3f}%   "
              f"C-side {100*mean_c:.3f}% +/- {100*err_c:.3f}%")

    np.savez(f"{EOS_DATA_DIR}/dropoff_rigorous_error_516999.npz",
            lumis=np.array(LUMIS),
            mean_a=np.array([results[l][0] for l in LUMIS]),
            err_a=np.array([results[l][1] for l in LUMIS]),
            mean_c=np.array([results[l][2] for l in LUMIS]),
            err_c=np.array([results[l][3] for l in LUMIS]))
    print(f"\nSaved {EOS_DATA_DIR}/dropoff_rigorous_error_516999.npz")


if __name__ == "__main__":
    main()
