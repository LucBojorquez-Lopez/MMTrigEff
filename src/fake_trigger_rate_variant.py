#!/usr/bin/env python3
"""
Local, no-Condor recomputation of fake_trigger_rate.py's per-muon
P(score>=k) tree for two algorithm variants, for direct comparison
against the current production result (11-BC window [-5,5], threshold
>=4 in different layers):

  threshold5 -- SAME 11-BC window [-5,5], but require >=5 hits in
                different layers instead of >=4.
  window8    -- narrower 8-BC window [-4,3] (relBCID in {-4..3}), same
                threshold >=4. relBCID r-index mapping: art_signal_vmm.py's
                h_signal_relbcid axis is TH1I(11,-5.5,5.5), so ROOT bin
                r+1 <-> relBCID r-5 (r=0 -> relBCID=-5, ..., r=10 ->
                relBCID=+5) -- relBCID in [-4,3] is r in [1,8] (8 slots).

Both are PURE DOWNSTREAM recomputations -- no refit needed, since
real_grids_v2.npz's noise_intercept/slope already carry an INDEPENDENT
fit per relBCID slot (last axis, size 11); "window8" just sums over a
SUBSET of those already-fit slots (the trigger's "OR of hits across the
window" logic is the r-loop in crossing_prob_from_grid, entirely
downstream of the fit). Reuses fake_trigger_rigorous_error.py's already-
validated load_crossings/precompute_window_geometry/crossing_prob_from_
grid/poisson_binomial_ge_k_vectorised directly, and the already-collected
diag_fake_trigger_crossings_516999.root -- no Condor, no NTUP rereading.

Output ROOT tree schema matches fake_trigger_rate.py's own "fake_trigger"
tree (eta, phi, n_crossings, p_fake_{lumi}) so the EXISTING
plot_fake_trigger_rate.py / plot_fake_trigger_rate_ratio.py work
UNCHANGED against it.

Usage:
  python3 fake_trigger_rate_variant.py --variant threshold5
  python3 fake_trigger_rate_variant.py --variant window8
"""

import argparse
import os
from array import array

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)

import fake_trigger_rigorous_error as ftr

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

DEFAULT_LUMIS = [20000.0, 50000.0, 75000.0]

# r_lo:r_hi is a Python slice into the already-fit 11-slot relBCID axis.
VARIANTS = {
    "threshold5": dict(threshold=5, r_lo=0, r_hi=11),   # full 11-slot window, k=5
    "window8":    dict(threshold=4, r_lo=1, r_hi=9),    # relBCID -4..+3 -> r=1..8, k=4
}


def load_crossings_with_phi(path, max_crossings=ftr.MAX_CROSSINGS):
    """Same as fake_trigger_rigorous_error.load_crossings, plus the phi
    branch that function doesn't bother reading (needed here for the 2D
    eta-phi comparison plots)."""
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie():
        raise RuntimeError(f"cannot open {path}")
    t = f.Get("crossings")
    n_muons = t.GetEntries()
    print(f"  loading {n_muons:,} muons from {path} …", flush=True)

    eta      = np.empty(n_muons, dtype=np.float32)
    phi      = np.empty(n_muons, dtype=np.float32)
    n_cross  = np.empty(n_muons, dtype=np.int32)
    storage  = np.zeros((n_muons, max_crossings), dtype=np.int16)
    layer    = np.zeros((n_muons, max_crossings), dtype=np.int16)
    vmm      = np.zeros((n_muons, max_crossings), dtype=np.int16)
    channel  = np.zeros((n_muons, max_crossings), dtype=np.int32)

    for i, entry in enumerate(t):
        if i % 500000 == 0:
            print(f"    {i:,}/{n_muons:,}", end="\r", flush=True)
        eta[i] = entry.eta
        phi[i] = entry.phi
        n = min(int(entry.n_crossings), max_crossings)
        n_cross[i] = n
        if n > 0:
            storage[i, :n] = list(entry.storage)[:n]
            layer[i, :n]   = list(entry.layer)[:n]
            vmm[i, :n]     = list(entry.vmm)[:n]
            channel[i, :n] = list(entry.channel)[:n]
    print()
    f.Close()
    return eta, phi, n_cross, storage, layer, vmm, channel


def run_variant(variant, eta, phi, n_cross, storage, layer, vmm, channel, d, lumis, out_path):
    cfg = VARIANTS[variant]
    n_muons, max_c = storage.shape
    print(f"\n=== variant '{variant}': threshold={cfg['threshold']}, "
          f"relBCID r-slice=[{cfg['r_lo']}:{cfg['r_hi']}] ({cfg['r_hi']-cfg['r_lo']} slots) ===")

    noise_intercept = np.nan_to_num(d["noise_intercept"], nan=0.0)[:, :, :, cfg["r_lo"]:cfg["r_hi"]]
    noise_slope     = np.nan_to_num(d["noise_slope"], nan=0.0)[:, :, :, cfg["r_lo"]:cfg["r_hi"]]
    noise_ch_pmf    = d["noise_ch_pmf"]

    print("Precomputing window-overlap geometry …")
    row_out, storage_out, layer_out, vmm_out, fwin_out, n_muons_chk, max_c_chk = \
        ftr.precompute_window_geometry(storage, layer, vmm, channel, n_cross, noise_ch_pmf)
    n_rows_total = n_muons * max_c
    print(f"  {len(row_out):,} (crossing, touched-VMM) rows from {n_rows_total:,} muon-crossing slots")

    p_fake_by_lumi = {}
    for lumi in lumis:
        print(f"  computing lumi {lumi:.0f} …")
        p_flat = ftr.crossing_prob_from_grid(row_out, storage_out, layer_out, vmm_out, fwin_out,
                                             n_rows_total, noise_intercept, noise_slope, lumi)
        p_per_crossing = p_flat.reshape(n_muons, max_c)
        p_fake_by_lumi[lumi] = ftr.poisson_binomial_ge_k_vectorised(p_per_crossing, cfg["threshold"])
        a = p_fake_by_lumi[lumi][eta > 0]
        c = p_fake_by_lumi[lumi][eta < 0]
        print(f"    A-side {100*a.mean():.4f}%   C-side {100*c.mean():.4f}%")

    print(f"Writing {out_path} …")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fout = ROOT.TFile(out_path, "RECREATE")
    tree = ROOT.TTree("fake_trigger", f"Fake-trigger probability per muon path vs lumi ({variant})")
    b_eta = array('f', [0.])
    b_phi = array('f', [0.])
    b_n_crossings = array('H', [0])
    tree.Branch("eta", b_eta, "eta/F")
    tree.Branch("phi", b_phi, "phi/F")
    tree.Branch("n_crossings", b_n_crossings, "n_crossings/s")
    b_p_fake = {}
    for lumi in lumis:
        b_p_fake[lumi] = array('f', [0.])
        tree.Branch(f"p_fake_{int(lumi)}", b_p_fake[lumi], f"p_fake_{int(lumi)}/F")

    for i in range(n_muons):
        b_eta[0] = float(eta[i])
        b_phi[0] = float(phi[i])
        b_n_crossings[0] = int(n_cross[i])
        for lumi in lumis:
            b_p_fake[lumi][0] = float(p_fake_by_lumi[lumi][i])
        tree.Fill()

    fout.cd()
    tree.Write()
    fout.Close()
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="threshold5,window8",
                    help="comma-separated variants to run in ONE pass, sharing the loaded "
                         "muon crossing list (loading it once dominates the runtime)")
    ap.add_argument("--crossings-path", default=os.path.join(EOS_DATA_DIR, "diag_fake_trigger_crossings_516999.root"))
    ap.add_argument("--grids-path", default=os.path.join(COATTO_DIR, "real_grids_v2.npz"))
    ap.add_argument("--lumis", default=",".join(str(int(l)) for l in DEFAULT_LUMIS))
    ap.add_argument("--out-fmt", default=os.path.join(EOS_DATA_DIR, "fake_trigger_rate_516999_{variant}.root"))
    args = ap.parse_args()

    variants = args.variants.split(",")
    lumis = [float(x) for x in args.lumis.split(",")]

    print("Loading real muon crossings …")
    eta, phi, n_cross, storage, layer, vmm, channel = load_crossings_with_phi(args.crossings_path)

    print("Loading real grids …")
    d = np.load(args.grids_path)

    for variant in variants:
        out_path = args.out_fmt.format(variant=variant)
        run_variant(variant, eta, phi, n_cross, storage, layer, vmm, channel, d, lumis, out_path)


if __name__ == "__main__":
    main()
