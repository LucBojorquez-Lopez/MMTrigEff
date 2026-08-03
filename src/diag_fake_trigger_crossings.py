#!/usr/bin/env python3
"""
Collects, per qualifying muon (SAME selection as fake_trigger_rate.py's
collect_events -- reused directly, not reimplemented -- including its "no
lumi-bin filter" convention, so this muon population exactly matches what
fake_trigger_rate.py's own reported numbers are averaged over), the raw
crossing list: (sector_storage, layer, vmm_global, track_channel) for each
of its up to 16 track-state crossings.

Why this is needed: fake_trigger_rate.py's merged output only stores the
ALREADY-COMPUTED p_fake per muon, not the crossing geometry -- so there's
no way to ask "what would the aggregate fake-trigger rate be under a
DIFFERENT (perturbed) noise fit" without re-deriving it from the raw
crossings. This is exactly the same problem dropoff_rigorous_error.py /
diag_vmm_reuse_variance.py solved for the trigger-efficiency toy MC, applied
here to propagate the noise WLS fit's OWN parameter uncertainty
(intercept/slope sigma, already sitting unused in real_grids_v2.npz) into
the fake-trigger-rate vs-lumi plot's error bars -- see
fake_trigger_rigorous_error.py, which consumes this script's output.

Three modes:
  python3 diag_fake_trigger_crossings.py [muon_run]              -> generate HTCondor submit file
  python3 diag_fake_trigger_crossings.py [muon_run] --worker \\
      --file <xrd_url> --out-root <path>                         -> process one NTUP file (condor)
  python3 diag_fake_trigger_crossings.py [muon_run] --merge       -> merge all partial ROOT files
"""

import argparse
import os
import sys
from array import array

import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

import fake_trigger_rate as ftr

COATTO_DIR   = ftr.COATTO_DIR
CONDOR_DIR   = os.path.join(os.path.dirname(COATTO_DIR), "condor")
EOS_DATA_DIR = ftr.EOS_DATA_DIR

MAX_CROSSINGS = 16   # a muon has at most 16 track states -- generous cap, matches project convention


def worker(xrd_url, out_root):
    events = ftr.collect_events(xrd_url)
    n_muons_total = sum(len(ev) for ev in events)
    print(f"Collected {len(events):,} events with >=1 qualifying muon "
          f"({n_muons_total:,} qualifying muons total)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_root)), exist_ok=True)
    fout = ROOT.TFile(out_root, "RECREATE")
    tree = ROOT.TTree("crossings", "Per-muon raw crossing list, same selection as fake_trigger_rate.py")

    b_eta      = array('f', [0.])
    b_phi      = array('f', [0.])
    b_n        = array('H', [0])
    b_storage  = array('h', [0] * MAX_CROSSINGS)
    b_layer    = array('h', [0] * MAX_CROSSINGS)
    b_vmm      = array('h', [0] * MAX_CROSSINGS)
    b_channel  = array('i', [0] * MAX_CROSSINGS)
    tree.Branch("eta", b_eta, "eta/F")
    tree.Branch("phi", b_phi, "phi/F")
    tree.Branch("n_crossings", b_n, "n_crossings/s")
    tree.Branch("storage", b_storage, "storage[n_crossings]/S")
    tree.Branch("layer",   b_layer,   "layer[n_crossings]/S")
    tree.Branch("vmm",     b_vmm,     "vmm[n_crossings]/S")
    tree.Branch("channel", b_channel, "channel[n_crossings]/I")

    n_truncated = 0
    for event_muons in events:
        for eta, phi, crossings in event_muons:
            n = min(len(crossings), MAX_CROSSINGS)
            if len(crossings) > MAX_CROSSINGS:
                n_truncated += 1
            b_eta[0] = eta
            b_phi[0] = phi
            b_n[0]   = n
            for i in range(n):
                storage, layer, vmm, ch = crossings[i]
                b_storage[i] = storage
                b_layer[i]   = layer
                b_vmm[i]     = vmm
                b_channel[i] = ch
            tree.Fill()

    if n_truncated:
        print(f"WARNING: {n_truncated} muons had > {MAX_CROSSINGS} crossings, truncated")

    fout.cd()
    tree.Write()
    fout.Close()
    print(f"Saved {out_root}")


def merge(muon_run, out_tag=None):
    tag = out_tag or str(muon_run)
    partial_dir = os.path.join(EOS_DATA_DIR, f"diag_fake_trigger_crossings_partial_{tag}")
    merged_path = os.path.join(EOS_DATA_DIR, f"diag_fake_trigger_crossings_{tag}.root")

    partials = sorted(
        os.path.join(partial_dir, fn)
        for fn in os.listdir(partial_dir)
        if fn.endswith(".root"))
    if not partials:
        sys.exit(f"ERROR: no partial ROOT files in {partial_dir}")

    print(f"Merging {len(partials)} partial files → {merged_path} …")
    merger = ROOT.TFileMerger(False, False)
    merger.SetFastMethod(True)
    if not merger.OutputFile(merged_path, "RECREATE"):
        sys.exit(f"ERROR: TFileMerger cannot create {merged_path}")
    for path in partials:
        if not merger.AddFile(path, False):
            sys.exit(f"ERROR: TFileMerger cannot add {path}")
    if not merger.Merge():
        sys.exit("ERROR: TFileMerger::Merge() failed")
    print("Done.")


def generate_submit(muon_run, out_tag=None):
    src_txt = os.path.join(COATTO_DIR, f"art_bcid_vmm_{muon_run}_files.txt")
    if not os.path.exists(src_txt):
        sys.exit(f"ERROR: art_bcid_vmm_{muon_run}_files.txt not found — "
                 f"run 'python3 art_bcid_vmm.py {muon_run}' first.")

    tag = out_tag or str(muon_run)
    partial_dir = os.path.join(EOS_DATA_DIR, f"diag_fake_trigger_crossings_partial_{tag}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_diag_fake_trigger_crossings_{tag}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"diag_fake_trigger_crossings_{tag}_files.txt")
    n_jobs = 0
    with open(src_txt) as fin, open(files_txt, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            xrd_url  = line.split(",")[0].strip()
            fname    = xrd_url.split("/")[-1]
            file_idx = fname.split(".")[-2]
            outfile  = os.path.join(partial_dir, f"diag_fake_trigger_crossings_{tag}{file_idx}.root")
            fout.write(f"{xrd_url}, {outfile}\n")
            n_jobs += 1

    script   = os.path.abspath(__file__)
    sub_path = os.path.join(COATTO_DIR, f"diag_fake_trigger_crossings_{tag}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_diag_fake_trigger_crossings.sh
arguments         = $(xrd_url) $(outfile)
output            = {log_dir}/$(ClusterID).$(ProcID).out
error             = {log_dir}/$(ClusterID).$(ProcID).err
log               = {log_dir}/condor_$(ClusterID).log
request_cpus      = 1
request_memory    = 4000
+JobFlavour       = "longlunch"
use_x509userproxy = true
x509userproxy     = /afs/cern.ch/user/l/lbojorqu/private/x509up

queue xrd_url, outfile from {files_txt}
""")

    merged    = os.path.join(EOS_DATA_DIR, f"diag_fake_trigger_crossings_{tag}.root")
    merge_cmd = f"python3 {script} {muon_run} --merge" + (f" --out-tag {tag}" if out_tag else "")
    print(f"Jobs        : {n_jobs}")
    print(f"Submit file : {sub_path}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Merge with  : {merge_cmd}")
    print(f"Merged ROOT : {merged}  (written by --merge)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("muon_run", type=int, nargs="?", default=ftr.DEFAULT_MUON_RUN)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--file", default=None, metavar="XRD_URL")
    ap.add_argument("--out-root", default=None, metavar="PATH")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out-tag", default=None)
    args = ap.parse_args()

    if args.worker:
        if not args.file or not args.out_root:
            ap.error("--worker requires --file and --out-root")
        worker(args.file, args.out_root)
    elif args.merge:
        merge(args.muon_run, args.out_tag)
    else:
        generate_submit(args.muon_run, args.out_tag)


if __name__ == "__main__":
    main()
