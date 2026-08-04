#!/usr/bin/env python3
"""
Combine several ALREADY-MERGED art_noise_{run}.root outputs into one pooled
dataset -- no Condor rerun needed. Unlike signal, a single run's noise
statistics are already ample (every event is a trial for 31 sectors), so
there's no statistical need to pool noise the way art_signal_vmm_multirun.py
pools signal; this exists purely to match a pooled-signal comparison against
a same-runs pooled-noise baseline, or to average out per-run fluctuations.

This is a plain bin-by-bin sum (TFileMerger, same as hadd) of the five
histograms art_noise_vmm.py writes (h_noise_hits, h_noise_hits_sq,
h_noise_trials, h_noise_relbcid, h_noise_channel_pos) across the given runs'
merged ROOT files -- procedurally identical to merging Condor partials,
since the lumi_bin axis is defined in absolute luminosity units shared
across runs.

Usage:
  python3 merge_noise_multirun.py 517009 516999 516749
  python3 merge_noise_multirun.py 517009 516999 516749 --out /path/to/out.root
"""

import argparse
import os
import sys

import ROOT
ROOT.gROOT.SetBatch(True)

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=int,
                    help="run numbers whose already-merged art_noise_{run}.root "
                         "to combine")
    ap.add_argument("--out", default=None, metavar="PATH",
                    help="output path (default: EOS art_noise_multirun_{tag}.root)")
    args = ap.parse_args()

    tag = "_".join(str(r) for r in args.runs)
    inputs = [os.path.join(EOS_DATA_DIR, f"art_noise_{r}.root") for r in args.runs]
    for p in inputs:
        if not os.path.exists(p):
            sys.exit(f"ERROR: {p} not found -- run art_noise_vmm.py {os.path.basename(p).split('_')[-1].replace('.root','')} "
                     f"and merge it first")

    out = args.out or os.path.join(EOS_DATA_DIR, f"art_noise_multirun_{tag}.root")

    print(f"Combining {len(inputs)} runs → {out}")
    merger = ROOT.TFileMerger(False, False)
    merger.SetFastMethod(True)
    if not merger.OutputFile(out, "RECREATE"):
        sys.exit(f"ERROR: cannot create {out}")
    for p in inputs:
        print(f"  + {p}")
        if not merger.AddFile(p, False):
            sys.exit(f"ERROR: cannot add {p}")
    if not merger.Merge():
        sys.exit("ERROR: TFileMerger::Merge() failed")

    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
