#!/usr/bin/env python3
"""
Writes allowed_lbs_{run}_{lumi_lo}_{lumi_hi}.txt: one LB number per line,
the LBs whose own measured lumi (lumi_{run}.csv) falls in [lumi_lo,
lumi_hi] -- for accumulate_real_score.C's --allowed-lb-file event filter.
Reuses calibrate_vmm_systematic.py's load_lumi_lbs directly.

Usage:
  python3 write_allowed_lbs.py 517009 516999 516749 --lumi-lo 20000 --lumi-hi 22000
"""

import argparse
import os

import calibrate_vmm_systematic as cvs

COATTO_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=int, nargs="+")
    ap.add_argument("--lumi-lo", type=float, default=20000.0)
    ap.add_argument("--lumi-hi", type=float, default=22000.0)
    args = ap.parse_args()

    for run in args.runs:
        lbs = cvs.load_lumi_lbs(run, args.lumi_lo, args.lumi_hi)
        out_path = os.path.join(COATTO_DIR, f"allowed_lbs_{run}_{int(args.lumi_lo)}_{int(args.lumi_hi)}.txt")
        with open(out_path, "w") as f:
            for lb in lbs:
                f.write(f"{lb}\n")
        print(f"run {run}: {len(lbs)} LBs -> {out_path}")


if __name__ == "__main__":
    main()
