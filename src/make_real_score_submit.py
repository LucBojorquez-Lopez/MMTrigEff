#!/usr/bin/env python3
"""
Generates an HTCondor submit file for accumulate_real_score.C, reusing
the existing efficiency_{run}_files.txt file list (same NTUP files
accumulate_efficiency.C already processes for that run -- no new EOS
listing needed).

Usage:
  python3 make_real_score_submit.py 517009 --lumi-lo 20000 --lumi-hi 22000
  python3 make_real_score_submit.py 517009 --merge   # after jobs finish
"""

import argparse
import os
import sys

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
CONDOR_DIR   = os.path.join(os.path.dirname(COATTO_DIR), "condor")
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")


def generate_submit(run, lumi_lo, lumi_hi, channels, min_relbcid, max_relbcid, timeout, engines, eta_lo, eta_hi):
    src_txt = os.path.join(COATTO_DIR, f"efficiency_{run}_files.txt")
    if not os.path.exists(src_txt):
        sys.exit(f"ERROR: {src_txt} not found -- run make_efficiency_submit.py {run} first.")

    allowed_lb_file = os.path.join(COATTO_DIR, f"allowed_lbs_{run}_{int(lumi_lo)}_{int(lumi_hi)}.txt")
    if not os.path.exists(allowed_lb_file):
        sys.exit(f"ERROR: {allowed_lb_file} not found -- run write_allowed_lbs.py {run} first.")

    partial_dir = os.path.join(EOS_DATA_DIR, f"real_score_partial_{run}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_real_score_{run}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"real_score_{run}_files.txt")
    n_jobs = 0
    with open(src_txt) as fin, open(files_txt, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",", 2)]
            xrd_url = parts[1]
            fname = xrd_url.split("/")[-1]
            file_idx = fname.split(".")[-2]
            outfile = os.path.join(partial_dir, f"real_score_{run}{file_idx}.root")
            fout.write(f"{xrd_url}, {outfile}\n")
            n_jobs += 1

    sub_path = os.path.join(COATTO_DIR, f"real_score_{run}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_accumulate_real_score.sh
arguments         = {run} $(eos_file) $(outfile) {allowed_lb_file} {channels} {min_relbcid} {max_relbcid} {timeout} {engines} {eta_lo} {eta_hi}
output            = {log_dir}/$(ClusterID).$(ProcID).out
error             = {log_dir}/$(ClusterID).$(ProcID).err
log               = {log_dir}/condor_$(ClusterID).log
request_cpus      = 1
request_memory    = 4000
+JobFlavour       = "longlunch"
use_x509userproxy = true
x509userproxy     = /afs/cern.ch/user/l/lbojorqu/private/x509up

queue eos_file, outfile from {files_txt}
""")

    print(f"Jobs        : {n_jobs}")
    print(f"Submit file : {sub_path}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Merge with  : python3 {os.path.abspath(__file__)} {run} --merge "
          f"--lumi-lo {lumi_lo} --lumi-hi {lumi_hi}")


def merge(run):
    import ROOT
    ROOT.gROOT.SetBatch(True)
    partial_dir = os.path.join(EOS_DATA_DIR, f"real_score_partial_{run}")
    merged_path = os.path.join(EOS_DATA_DIR, f"real_score_{run}.root")

    partials = sorted(
        os.path.join(partial_dir, fn)
        for fn in os.listdir(partial_dir)
        if fn.endswith(".root"))
    if not partials:
        sys.exit(f"ERROR: no partial ROOT files in {partial_dir}")

    print(f"Merging {len(partials)} partial files -> {merged_path} ...")
    merger = ROOT.TFileMerger(False, False)
    merger.SetFastMethod(True)
    if not merger.OutputFile(merged_path, "RECREATE"):
        sys.exit(f"ERROR: TFileMerger cannot create {merged_path}")
    for path in partials:
        if not merger.AddFile(path, False):
            sys.exit(f"ERROR: TFileMerger cannot add {path}")
    if not merger.Merge():
        sys.exit("ERROR: TFileMerger::Merge() failed")
    print(f"Saved {merged_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_number", type=int)
    ap.add_argument("--lumi-lo", type=float, default=20000.0)
    ap.add_argument("--lumi-hi", type=float, default=22000.0)
    ap.add_argument("--channels", type=int, default=16)
    ap.add_argument("--min-relbcid", type=int, default=-5)
    ap.add_argument("--max-relbcid", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=1)
    ap.add_argument("--engines", type=int, default=1)
    ap.add_argument("--eta-lo", type=float, default=1.3)
    ap.add_argument("--eta-hi", type=float, default=2.7)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    if args.merge:
        merge(args.run_number)
    else:
        generate_submit(args.run_number, args.lumi_lo, args.lumi_hi, args.channels,
                        args.min_relbcid, args.max_relbcid, args.timeout, args.engines,
                        args.eta_lo, args.eta_hi)


if __name__ == "__main__":
    main()
