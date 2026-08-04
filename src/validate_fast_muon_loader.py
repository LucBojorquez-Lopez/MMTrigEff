#!/usr/bin/env python3
"""
Validates a vectorised RDataFrame.AsNumpy-based replacement for
diag_vmm_reuse_variance.read_muons_tree (a bare per-entry Python TTree
loop, ~30-40 min for the full ~3M-muon diag_vmm_reuse_516999.root -- the
dominant wall-clock cost of every dropoff_*.py script) against the
original, entry-by-entry, on a small subset -- must match EXACTLY before
trusting the fast version on real production runs.

Usage:
  python3 validate_fast_muon_loader.py
"""

import os

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")
MUONS_PATH = os.path.join(EOS_DATA_DIR, "diag_vmm_reuse_516999.root")
N_TEST = 5000


def read_muons_slow(path, n_max):
    f = ROOT.TFile.Open(path)
    tree = f.Get("muons")
    muons = []
    for i, entry in enumerate(tree):
        if i >= n_max:
            break
        n = int(entry.n_vmm)
        vmm_list = [(int(entry.vmm_sector[k]), int(entry.vmm_layer[k]), int(entry.vmm_vmm[k]))
                    for k in range(n)]
        muons.append((float(entry.eta), float(entry.phi), vmm_list))
    f.Close()
    return muons


def read_muons_fast(path, n_max):
    rdf = ROOT.RDataFrame("muons", path).Range(0, n_max)
    arr = rdf.AsNumpy(["eta", "phi", "n_vmm", "vmm_sector", "vmm_layer", "vmm_vmm"])
    etas = arr["eta"]; phis = arr["phi"]; n_vmm = arr["n_vmm"]
    sec = arr["vmm_sector"]; lay = arr["vmm_layer"]; vmm = arr["vmm_vmm"]

    muons = []
    for i in range(len(etas)):
        n = int(n_vmm[i])
        vmm_list = [(int(sec[i][k]), int(lay[i][k]), int(vmm[i][k])) for k in range(n)]
        muons.append((float(etas[i]), float(phis[i]), vmm_list))
    return muons


def main():
    print(f"Loading first {N_TEST} muons via the SLOW (original) reader …")
    slow = read_muons_slow(MUONS_PATH, N_TEST)
    print(f"Loading first {N_TEST} muons via the FAST (RDataFrame) reader …")
    fast = read_muons_fast(MUONS_PATH, N_TEST)

    assert len(slow) == len(fast), f"length mismatch: {len(slow)} vs {len(fast)}"
    n_mismatch = 0
    for i, ((e1, p1, v1), (e2, p2, v2)) in enumerate(zip(slow, fast)):
        ok = (e1 == e2) and (p1 == p2) and (sorted(v1) == sorted(v2))
        if not ok:
            n_mismatch += 1
            if n_mismatch <= 5:
                print(f"  MISMATCH at muon {i}: slow={(e1,p1,v1)}  fast={(e2,p2,v2)}")

    print(f"\n{len(slow)} muons compared, {n_mismatch} mismatches")
    print("PASS" if n_mismatch == 0 else "FAIL -- do not trust the fast reader")


if __name__ == "__main__":
    main()
