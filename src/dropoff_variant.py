#!/usr/bin/env python3
"""
Local, no-Condor recomputation of toy_mc.py's per-muon-replica dropoff
score for the "window8" algorithm variant (narrower 8-BC window [-4,3]
instead of the production 11-BC window [-5,5], same >=4-different-layer
threshold), for direct comparison against the current production result.
See fake_trigger_rate_variant.py's docstring for the r-index<->relBCID
convention (relBCID in [-4,3] <-> r in [1,8] of the already-fit 11-slot
grid) and dropoff_rigorous_error_v2.py's docstring for why this is a pure
downstream resummation, no refit needed.

("threshold5" needs NO new computation at all for dropoff -- unlike
fake_trigger_rate.py, toy_mc.py stores the RAW discrete per-replica score
before thresholding, and plot_toy_mc.py / plot_toy_mc_dropoff.py both
already apply --threshold at plot time. Just rerun those two scripts
with --threshold 5 on the EXISTING toy_mc_toylumi{lumi}_v2.root files --
no new file needed.)

Builds the "window8" per-VMM (p_hat, sigma_crossing) grid once from the
already-collected diag_stage1_crossings_516999.root (reusing stage1_
rigorous_error.py's geometry/aggregate machinery, r-loop restricted to
1..8, same sample-variance sigma formula as toy_mc.load_efficiency_map_
from_toy_v2), then replicates toy_mc.py's OWN per-muon replica-sampling
logic (resample eff ~ Normal(p_hat, sigma) ONCE per muon, shared across
that muon's n_replicas, Bernoulli-draw a score per replica) over each
real muon's own VMM crossing list (diag_vmm_reuse_516999.root, already
collected) -- statistically equivalent to toy_mc.py's actual worker, run
locally against a different p_hat/sigma source instead of rereading NTUP
files via Condor. Fully vectorised across muons and replicas (no per-
muon Python loop for the sampling itself).

Output ROOT tree schema matches toy_mc.py's own "toy_mc" tree (score,
eta, phi, sigma_sq_sum) so the EXISTING plot_toy_mc.py / plot_toy_mc_
dropoff.py work UNCHANGED against it.

Usage:
  python3 dropoff_variant.py --lumi 20000
  python3 dropoff_variant.py --lumi 50000
  python3 dropoff_variant.py --lumi 75000
"""

import argparse
import os
from array import array

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)

import dropoff_rigorous_error as dre
import dropoff_rigorous_error_v2 as drev2
import stage1_rigorous_error as s1
import toy_mc as tm

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

N_SECTORS, N_LAYERS, N_VMM = 32, 8, 128
N_REPLICAS = tm.DEFAULT_N_REPLICAS


def crossing_prob_from_grids_r_subset(geom, noise_intercept, noise_slope, signal_lambda,
                                      signal_dist_cache, target_lumi, r_values):
    """Exact copy of stage1_rigorous_error.crossing_prob_from_grids, with
    the relBCID sum restricted to r_values instead of range(N_BC_SLOT) --
    kept as a separate copy rather than editing that validated file."""
    row = geom["row"]; storage = geom["storage"]; layer = geom["layer"]; vmm = geom["vmm"]
    mmfe8_home = geom["mmfe8_home"]; f_noise_win = geom["f_noise_win"]
    idx_lo = geom["idx_lo"]; idx_hi = geom["idx_hi"]
    idx_wlo = geom["idx_wlo"]; idx_whi = geom["idx_whi"]
    win_overlap = geom["win_overlap"]; n_crossings = geom["n_crossings"]

    L = target_lumi[row] if np.ndim(target_lumi) > 0 else target_lumi

    log_no_hit_contrib = np.zeros(len(row), dtype=np.float64)
    for r in r_values:
        lam_noise = np.clip(noise_intercept[storage, layer - 1, vmm, r]
                            + noise_slope[storage, layer - 1, vmm, r] * L, 0.0, None)

        cum_r = signal_dist_cache[r]
        f_signal_vmm = cum_r[mmfe8_home, idx_hi] - cum_r[mmfe8_home, idx_lo]
        f_signal_win = np.where(win_overlap, cum_r[mmfe8_home, idx_whi] - cum_r[mmfe8_home, idx_wlo], 0.0)

        lam_signal_agg = signal_lambda[storage, layer - 1, mmfe8_home, r]
        lam_signal_vmm = lam_signal_agg * f_signal_vmm
        lam_total = lam_noise + lam_signal_vmm

        mu_win = lam_noise * f_noise_win + lam_signal_agg * f_signal_win
        with np.errstate(divide="ignore", invalid="ignore"):
            q_c = np.where(lam_total > 0, mu_win / lam_total, 0.0)
        p_cell = (1.0 - np.exp(-lam_total)) * q_c
        log_no_hit_contrib += np.log(np.clip(1.0 - p_cell, 1e-300, None))

    log_prob_no_hit = np.zeros(n_crossings)
    np.add.at(log_prob_no_hit, row, log_no_hit_contrib)
    return 1.0 - np.exp(log_prob_no_hit)


def write_tree(out_path, lumi, scores, etas, phis, sigma_sq_sum, n_replicas):
    scores_flat = scores.reshape(-1)
    eta_flat = np.repeat(etas, n_replicas)
    phi_flat = np.repeat(phis, n_replicas)
    sigmasq_flat = np.repeat(sigma_sq_sum, n_replicas)

    print(f"Writing {out_path} …")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fout = ROOT.TFile(out_path, "RECREATE")
    tree = ROOT.TTree("toy_mc", f"Toy tracking MC, window8 variant, lumi={lumi:.0f}")
    b_score   = array('H', [0])
    b_eta     = array('f', [0.])
    b_phi     = array('f', [0.])
    b_sigmasq = array('f', [0.])
    tree.Branch("score",    b_score,   "score/s")
    tree.Branch("eta",      b_eta,     "eta/F")
    tree.Branch("phi",      b_phi,     "phi/F")
    tree.Branch("sigma_sq_sum", b_sigmasq, "sigma_sq_sum/F")

    n_rows = len(scores_flat)
    for i in range(n_rows):
        if i % 5000000 == 0:
            print(f"  {i:,}/{n_rows:,}", end="\r", flush=True)
        b_score[0] = int(scores_flat[i])
        b_eta[0] = float(eta_flat[i])
        b_phi[0] = float(phi_flat[i])
        b_sigmasq[0] = float(sigmasq_flat[i])
        tree.Fill()
    print()

    fout.cd()
    tree.Write()
    fout.Close()
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lumis", default="20000,50000,75000",
                    help="comma-separated target lumis to run in ONE pass, sharing the "
                         "loaded muon crossing list (loading it once dominates the runtime)")
    ap.add_argument("--muons-path", default=dre.MUONS_PATH)
    ap.add_argument("--stage1-crossings-path", default=os.path.join(EOS_DATA_DIR, "diag_stage1_crossings_516999.root"))
    ap.add_argument("--grids-path", default=os.path.join(COATTO_DIR, "real_grids_v2.npz"))
    ap.add_argument("--n-replicas", type=int, default=N_REPLICAS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-fmt", default=os.path.join(EOS_DATA_DIR, "toy_mc_toylumi{lumi}_window8.root"))
    args = ap.parse_args()

    lumis = [float(x) for x in args.lumis.split(",")]

    print(f"Loading real muon VMM-crossing lists from {args.muons_path} …")
    etas, phis, storage_p, layer_p, vmm_p, valid = drev2.load_padded_crossings_fast(args.muons_path)
    print(f"  {len(etas):,} muons total")
    n_muons, max_c = storage_p.shape

    # Load Stage-1's geometry/crossings ONCE too (dominant cost, ~30M-row
    # ROOT loop) -- reused across every target lumi below, exactly like
    # stage1_rigorous_error.py's own load_everything/run_universes split.
    print(f"Loading Stage-1 crossing geometry from {args.stage1_crossings_path} …")
    loaded = s1.load_everything(args.stage1_crossings_path, args.grids_path)

    for lumi in lumis:
        print(f"\n=== window8 variant, lumi {lumi:.0f} ===")
        p = crossing_prob_from_grids_r_subset(
            loaded["geom"], loaded["icpt0"], loaded["slope0"], loaded["s_lam0"],
            loaded["signal_dist_cache"], target_lumi=lumi, r_values=range(1, 9))
        storage, layer, vmm_of = loaded["storage"], loaded["layer"], loaded["vmm_of"]

        key = (storage * N_LAYERS + (layer - 1)) * N_VMM + vmm_of
        n_cells = N_SECTORS * N_LAYERS * N_VMM
        n_sum, p_sum, p2_sum = np.zeros(n_cells), np.zeros(n_cells), np.zeros(n_cells)
        np.add.at(n_sum, key, 1.0)
        np.add.at(p_sum, key, p)
        np.add.at(p2_sum, key, p ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(n_sum > 0, p_sum / n_sum, np.nan)
            var = np.where(n_sum > 1, (p2_sum - n_sum * mean ** 2) / (n_sum - 1), np.nan)
            sigma = np.where(n_sum > 1, np.sqrt(np.clip(var, 0.0, None) / n_sum), 0.0)
        p_hat = np.nan_to_num(mean.reshape(N_SECTORS, N_LAYERS, N_VMM), nan=0.0)
        p_sigma = np.nan_to_num(sigma.reshape(N_SECTORS, N_LAYERS, N_VMM), nan=0.0)

        p_hat_c = np.where(valid, p_hat[storage_p, layer_p, vmm_p], 0.0)
        p_sig_c = np.where(valid, p_sigma[storage_p, layer_p, vmm_p], 0.0)
        sigma_sq_sum = (p_sig_c ** 2).sum(axis=1)

        print(f"Sampling {args.n_replicas} replicas per muon ({n_muons:,} muons, "
              f"{n_muons*args.n_replicas:,} output rows) …")
        rng = np.random.default_rng(args.seed + int(lumi))
        effs = np.clip(rng.normal(p_hat_c, p_sig_c), 0.0, 1.0)
        effs = np.where(valid, effs, 0.0)

        scores = np.empty((n_muons, args.n_replicas), dtype=np.int32)
        for rep in range(args.n_replicas):
            draws = rng.random((n_muons, max_c)) < effs
            scores[:, rep] = draws.sum(axis=1)

        out_path = args.out_fmt.format(lumi=int(lumi))
        write_tree(out_path, lumi, scores, etas, phis, sigma_sq_sum, args.n_replicas)


if __name__ == "__main__":
    main()
