#!/usr/bin/env python3
"""
Collects, per real muon track-state crossing, the raw geometry
(storage, layer, mmtp_channel, eta_block, own measured lumi) that
toy_efficiency_mmfe8_v2.py's worker computes internally but never saves --
needed to propagate the noise/signal WLS fits' OWN parameter uncertainty
(sigma_intercept/sigma_slope/sigma_lambda, already sitting unused in
real_grids_v2.npz) into Stage 1's sigma_p_hat, via the same shared-per-
universe grid-perturbation design as dropoff_rigorous_error.py and
fake_trigger_rigorous_error.py (see project memory, "Q7").

Selection is IDENTICAL to toy_efficiency_mmfe8_v2.py's worker (same
event/muon/track-state cuts, same lumi_bin_map restriction to
[14000,24000) via lumi_{muon_run}.csv) -- this is DELIBERATELY a close
duplicate of that worker's inner loop rather than a shared import, since
toy_efficiency_mmfe8_v2.py's worker is already validated production code
and this avoids risking a regression there; the selection logic is a
handful of lines, checked to match exactly.

One collection per muon_run covers EVERY downstream Stage 1 output for
that run (--target-lumi 20000/50000/75000 AND --use-own-lumi all read the
SAME underlying crossings, differing only in which lumi value gets fed
into crossing_success_probability) -- each crossing's own measured lumi is
saved so any of those modes can be reconstructed later without re-reading
NTUP files.

Three modes:
  python3 diag_stage1_crossings.py [muon_run]                          -> generate HTCondor submit file
  python3 diag_stage1_crossings.py [muon_run] --worker --file <xrd_url> --out-root <path>
                                                                        -> process one NTUP file (condor)
  python3 diag_stage1_crossings.py [muon_run] --merge                  -> merge all partial ROOT files
"""

import argparse
import os
import sys
from array import array

import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

import toy_efficiency_mmfe8_v2 as s1

COATTO_DIR   = s1.COATTO_DIR
CONDOR_DIR   = os.path.join(os.path.dirname(COATTO_DIR), "condor")
EOS_DATA_DIR = s1.EOS_DATA_DIR


def worker(muon_run, xrd_url, out_root):
    lumi_map = s1.build_lumi_bin_map(muon_run)
    if not lumi_map:
        sys.exit(f"ERROR: lumi_{muon_run}.csv produced an empty bin map")

    os.makedirs(os.path.dirname(os.path.abspath(out_root)), exist_ok=True)
    fout = ROOT.TFile(out_root, "RECREATE")
    tree = ROOT.TTree("crossings", "Per-crossing raw geometry, same selection as toy_efficiency_mmfe8_v2.py")

    b_storage = array('h', [0])
    b_layer   = array('h', [0])
    b_channel = array('i', [0])
    b_eta_blk = array('h', [0])
    b_lumi    = array('f', [0.])
    tree.Branch("storage",   b_storage, "storage/S")
    tree.Branch("layer",     b_layer,   "layer/S")
    tree.Branch("channel",   b_channel, "channel/I")
    tree.Branch("eta_block", b_eta_blk, "eta_block/S")
    tree.Branch("lumi",      b_lumi,    "lumi/F")

    f = ROOT.TFile.Open(xrd_url)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open {xrd_url}")
    intree = f.Get("BasicTesterTree")
    if not intree:
        sys.exit("ERROR: BasicTesterTree not found")

    intree.SetBranchStatus("*", 0)
    for br in ("lbNumber",
               "mmTrackState_stationEta", "mmTrackState_stationIndex",
               "mmTrackState_stationPhi", "mmTrackState_MuonLink",
               "mmTrackState_channel", "mmTrackState_multiplet",
               "mmTrackState_gas_gap",
               "muons_pt", "muons_eta", "muons_author",
               "MMTP_sourceID", "MMTP_moduleID"):
        intree.SetBranchStatus(br, 1)

    n_entries   = intree.GetEntries()
    n_lumi_skip = 0
    n_saved     = 0

    for iev, entry in enumerate(intree):
        if iev % 10000 == 0:
            print(f"  {iev}/{n_entries}", end="\r", flush=True)

        lb        = int(entry.lbNumber)
        lumi_here = lumi_map.get(lb)
        if lumi_here is None:
            n_lumi_skip += 1
            continue

        mu_pt   = entry.muons_pt
        mu_eta  = entry.muons_eta
        mu_auth = entry.muons_author
        n_muons = len(mu_pt)

        ts_eta  = entry.mmTrackState_stationEta
        ts_idx  = entry.mmTrackState_stationIndex
        ts_phi  = entry.mmTrackState_stationPhi
        ts_link = entry.mmTrackState_MuonLink
        ts_ch   = entry.mmTrackState_channel
        ts_mult = entry.mmTrackState_multiplet
        ts_gap  = entry.mmTrackState_gas_gap

        src = entry.MMTP_sourceID
        mod = entry.MMTP_moduleID
        active_sectors = {s1.get_sector(src[i], mod[i]) for i in range(len(src))}

        for k in range(len(ts_eta)):
            human_sec = s1.track_state_to_human_sector(ts_eta[k], ts_idx[k], ts_phi[k])
            if human_sec is None:
                continue
            mu = int(ts_link[k])
            if mu < 0 or mu >= n_muons:
                continue
            if int(mu_auth[mu]) != 1:
                continue
            if float(mu_pt[mu]) <= s1.MUON_PT_MIN:
                continue
            abs_eta = abs(float(mu_eta[mu]))
            if abs_eta < s1.ETA_LO or abs_eta >= s1.ETA_HI:
                continue
            eta_block = int((abs_eta - s1.ETA_LO) / 0.1)

            if human_sec not in active_sectors:
                continue

            layer = (s1._uc(ts_mult[k]) - 1) * 4 + s1._uc(ts_gap[k])
            if layer < 1 or layer > 8:
                continue
            mmtp_ch = s1.track_state_mmtp_channel(ts_eta[k], ts_ch[k])
            if mmtp_ch < 0 or mmtp_ch > 8191:
                continue

            b_storage[0] = s1.human_to_storage(human_sec)
            b_layer[0]   = layer
            b_channel[0] = mmtp_ch
            b_eta_blk[0] = eta_block
            b_lumi[0]    = lumi_here
            tree.Fill()
            n_saved += 1

    print(f"\n  {n_entries}/{n_entries} — lumi-skipped: {n_lumi_skip:,}  crossings saved: {n_saved:,}")
    f.Close()

    fout.cd()
    tree.Write()
    fout.Close()
    print(f"Saved {out_root}")


def merge(muon_run, out_tag=None):
    tag = out_tag or str(muon_run)
    partial_dir = os.path.join(EOS_DATA_DIR, f"diag_stage1_crossings_partial_{tag}")
    merged_path = os.path.join(EOS_DATA_DIR, f"diag_stage1_crossings_{tag}.root")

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
    partial_dir = os.path.join(EOS_DATA_DIR, f"diag_stage1_crossings_partial_{tag}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_diag_stage1_crossings_{tag}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"diag_stage1_crossings_{tag}_files.txt")
    n_jobs = 0
    with open(src_txt) as fin, open(files_txt, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            xrd_url  = line.split(",")[0].strip()
            fname    = xrd_url.split("/")[-1]
            file_idx = fname.split(".")[-2]
            outfile  = os.path.join(partial_dir, f"diag_stage1_crossings_{tag}{file_idx}.root")
            fout.write(f"{xrd_url}, {outfile}\n")
            n_jobs += 1

    script   = os.path.abspath(__file__)
    sub_path = os.path.join(COATTO_DIR, f"diag_stage1_crossings_{tag}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_diag_stage1_crossings.sh
arguments         = $(xrd_url) $(outfile) {muon_run}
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

    merged    = os.path.join(EOS_DATA_DIR, f"diag_stage1_crossings_{tag}.root")
    merge_cmd = f"python3 {script} {muon_run} --merge" + (f" --out-tag {tag}" if out_tag else "")
    print(f"Jobs        : {n_jobs}")
    print(f"Submit file : {sub_path}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Merge with  : {merge_cmd}")
    print(f"Merged ROOT : {merged}  (written by --merge)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("muon_run", type=int, nargs="?", default=s1.DEFAULT_MUON_RUN)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--file", default=None, metavar="XRD_URL")
    ap.add_argument("--out-root", default=None, metavar="PATH")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out-tag", default=None)
    args = ap.parse_args()

    if args.worker:
        if not args.file or not args.out_root:
            ap.error("--worker requires --file and --out-root")
        worker(args.muon_run, args.file, args.out_root)
    elif args.merge:
        merge(args.muon_run, args.out_tag)
    else:
        generate_submit(args.muon_run, args.out_tag)


if __name__ == "__main__":
    main()
