#!/usr/bin/env python3
"""
Collects, per matched on-track MM cluster (same track-state/cluster
selection as cluster_poisson_check.py -- run 509818, independent of the 3
runs used to fit the Poisson rate model), everything needed to compare the
REAL cluster-size distribution (mmOnTrackNStrips) against what the fitted
noise+signal rate model would predict for "cluster size" if every channel
fired independently (see plot_cluster_size_check.py for the simulation and
plots) -- a direct visual check of the "our model fits the rate of VMM
HITS, not of clusters, so within-cluster strip-correlations aren't
captured" concern.

Per matched cluster:
  storage        /S   0-31 (human-sector storage index, same convention as
                       elsewhere in this project: storage = sector-1 if
                       sector>0 else 15-sector)
  layer          /S   1-8
  vmm            /S   track_channel // 64 (0-127) -- the crossing's OWN
                       home VMM, used as the grouping key for both the real
                       and model-side histograms
  mmfe8_home     /S   track_channel // 512 (0-15)
  track_channel  /I   the track state's global channel (0-8191) -- the
                       simulation centres its window here
  lumi           /F   this event's own measured instantaneous luminosity
  n_strips       /S   mmOnTrackNStrips for this cluster -- the REAL
                       observable this whole script exists to collect

Note on strip-level BCID: checked the NTUP branch list directly --
mmOnTrack clusters carry mmOnTrackStripDriftTimes (a continuous drift
time in ns) but NO discretized per-strip BCID/relBCID field the way ART
hits do (MMTP_art_BCID exists, mmOnTrack has nothing analogous). So
on-track clusters are effectively BCID-INTEGRATED over the full readout
window -- there is no way to ask "which relBCID slot did this strip fire
in" for cluster strips, only for ART hits. The model-side simulation
(plot_cluster_size_check.py) accounts for this by summing each channel's
per-relBCID rate over ALL N_BC_SLOT slots before simulating, matching how
cluster_poisson_check.py's lambda_expected is already computed.

Three modes:
  python3 cluster_size_check.py [run]                                  -> generate HTCondor submit file
  python3 cluster_size_check.py [run] --worker --file X --out-root Y  -> process one NTUP file
  python3 cluster_size_check.py [run] --merge                         -> merge partial ROOT files

Prerequisite: efficiency_{run}_files.txt must exist (make_efficiency_submit.py <run>)
"""

import argparse
import os
import sys
from array import array

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

import toy_efficiency_core as core

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
CONDOR_DIR   = os.path.join(os.path.dirname(COATTO_DIR), "condor")
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

DEFAULT_RUN      = 509818
ETA_LO           = 1.3
ETA_HI           = 2.7
ENGINES_ALL_FAIL = 65280   # 0xFF00
MUON_PT_MIN      = 20.0
CH_PER_VMM       = core.CH_PER_VMM


def _ci(v):
    return ord(v) if isinstance(v, str) else int(v)


def load_lumi_csv(run):
    path = os.path.join(COATTO_DIR, f"lumi_{run}.csv")
    lb_lumi = {}
    with open(path) as f:
        next(f)
        for line in f:
            line = line.strip()
            if not line:
                continue
            lb_str, lumi_str = line.split(",")[:2]
            lumi = float(lumi_str)
            if lumi > 0:
                lb_lumi[int(lb_str)] = lumi
    return lb_lumi


# ── Worker ─────────────────────────────────────────────────────────────────────

def worker(run, xrd_url, out_root):
    lb_lumi = load_lumi_csv(run)

    f = ROOT.TFile.Open(xrd_url)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open {xrd_url}")
    tree = f.Get("BasicTesterTree")
    if not tree:
        sys.exit("ERROR: BasicTesterTree not found")

    tree.SetBranchStatus("*", 0)
    for br in (
        "lbNumber",
        "muons_pt", "muons_eta", "muons_author",
        "mmTrackState_MuonLink",
        "mmTrackState_stationEta", "mmTrackState_stationIndex", "mmTrackState_stationPhi",
        "mmTrackState_channel", "mmTrackState_gas_gap", "mmTrackState_multiplet",
        "MMTP_sourceID", "MMTP_moduleID", "MMTP_l1a_engines",
        "mmOnTrack_MuonLink", "mmOnTrack_gas_gap", "mmOnTrack_multiplet",
        "mmOnTrack_stationEta", "mmOnTrackNStrips",
    ):
        tree.SetBranchStatus(br, 1)

    os.makedirs(os.path.dirname(os.path.abspath(out_root)), exist_ok=True)
    fout = ROOT.TFile(out_root, "RECREATE")
    t_out = ROOT.TTree("cluster_size", f"Real on-track cluster size per crossing (run {run})")
    b_storage = array('h', [0])
    b_layer   = array('h', [0])
    b_vmm     = array('h', [0])
    b_mmfe8   = array('h', [0])
    b_channel = array('i', [0])
    b_lumi    = array('f', [0.])
    b_nstrips = array('h', [0])
    t_out.Branch("storage",       b_storage, "storage/S")
    t_out.Branch("layer",         b_layer,   "layer/S")
    t_out.Branch("vmm",           b_vmm,     "vmm/S")
    t_out.Branch("mmfe8_home",    b_mmfe8,   "mmfe8_home/S")
    t_out.Branch("track_channel", b_channel, "track_channel/I")
    t_out.Branch("lumi",          b_lumi,    "lumi/F")
    t_out.Branch("n_strips",      b_nstrips, "n_strips/S")

    n = tree.GetEntries()
    n_saved = 0

    for iev, entry in enumerate(tree):
        if iev % 10000 == 0:
            print(f"  {iev}/{n}  saved: {n_saved}", end="\r", flush=True)

        if len(entry.muons_pt) != 1:
            continue
        lb = int(entry.lbNumber)
        lumi_here = lb_lumi.get(lb)
        if lumi_here is None:
            continue
        if int(entry.muons_author[0]) != 1:
            continue
        if float(entry.muons_pt[0]) <= MUON_PT_MIN:
            continue
        abs_eta = abs(float(entry.muons_eta[0]))
        if abs_eta < ETA_LO or abs_eta >= ETA_HI:
            continue

        src = entry.MMTP_sourceID
        mod = entry.MMTP_moduleID
        eng = entry.MMTP_l1a_engines
        active_sectors = set()
        for i in range(len(src)):
            if int(eng[i]) == ENGINES_ALL_FAIL:
                continue
            side    = 1 if (int(src[i]) >> 16) == 0x6b else -1
            sec_num = (int(mod[i]) & 0xF) + 1
            active_sectors.add(side * sec_num)

        ts_mulink    = entry.mmTrackState_MuonLink
        ts_staeta    = entry.mmTrackState_stationEta
        ts_staidx    = entry.mmTrackState_stationIndex
        ts_staphi    = entry.mmTrackState_stationPhi
        ts_channel   = entry.mmTrackState_channel
        ts_gas_gap   = entry.mmTrackState_gas_gap
        ts_multiplet = entry.mmTrackState_multiplet

        mu_secs      = set()
        track_states = []   # (layer, mmtp_channel)
        for k in range(len(ts_mulink)):
            if int(ts_mulink[k]) != 0:
                continue
            sta_idx = _ci(ts_staidx[k])
            if sta_idx not in (55, 56):
                continue
            raw_eta = _ci(ts_staeta[k])
            if raw_eta > 127:
                raw_eta -= 256
            abs_st_eta = abs(raw_eta)
            if abs_st_eta not in (1, 2):
                continue
            sta_phi = _ci(ts_staphi[k])
            side    = 1 if raw_eta > 0 else -1
            sec_num = (sta_phi - 1) * 2 + (1 if sta_idx == 56 else 2)
            mu_secs.add(side * sec_num)

            layer = (_ci(ts_multiplet[k]) - 1) * 4 + _ci(ts_gas_gap[k])
            if layer < 1 or layer > 8:
                continue
            ch = int(ts_channel[k])
            mmtp_channel = (ch - 1) if abs_st_eta == 1 else (ch - 1 + 5120)
            if mmtp_channel < 0 or mmtp_channel > 8191:
                continue
            track_states.append((layer, mmtp_channel))

        if len(mu_secs) != 1:
            continue
        sector = next(iter(mu_secs))
        if sector not in active_sectors:
            continue
        storage = sector - 1 if sector > 0 else 15 - sector

        # ── On-track cluster candidates for this muon, grouped by layer ─────
        ot_mulink = entry.mmOnTrack_MuonLink
        ot_gasgap = entry.mmOnTrack_gas_gap
        ot_multi  = entry.mmOnTrack_multiplet
        ot_nstrips = entry.mmOnTrackNStrips

        cluster_by_layer = {}
        for i in range(len(ot_mulink)):
            if int(ot_mulink[i]) != 0:
                continue
            c_layer = (_ci(ot_multi[i]) - 1) * 4 + _ci(ot_gasgap[i])
            cluster_by_layer.setdefault(c_layer, []).append(int(ot_nstrips[i]))

        for layer, mmtp_channel in track_states:
            n_strips_list = cluster_by_layer.get(layer, [])
            if not n_strips_list:
                continue
            vmm = mmtp_channel // CH_PER_VMM
            mmfe8_home = mmtp_channel // (8 * CH_PER_VMM)

            for n_strips in n_strips_list:
                b_storage[0] = storage
                b_layer[0]   = layer
                b_vmm[0]     = vmm
                b_mmfe8[0]   = mmfe8_home
                b_channel[0] = mmtp_channel
                b_lumi[0]    = lumi_here
                b_nstrips[0] = n_strips
                t_out.Fill()
                n_saved += 1

    print(f"\n  {n}/{n}  saved: {n_saved:,}")
    f.Close()

    fout.cd()
    t_out.Write()
    fout.Close()
    print(f"Saved {out_root}")


# ── Merge ──────────────────────────────────────────────────────────────────────

def merge(run):
    partial_dir = os.path.join(EOS_DATA_DIR, f"cluster_size_check_partial_{run}")
    merged_path = os.path.join(EOS_DATA_DIR, f"cluster_size_check_{run}.root")

    partials = sorted(
        os.path.join(partial_dir, fn)
        for fn in os.listdir(partial_dir)
        if fn.endswith(".root"))
    if not partials:
        sys.exit(f"ERROR: no partial ROOT files in {partial_dir}")

    print(f"Merging {len(partials)} files → {merged_path} …")
    merger = ROOT.TFileMerger(False, False)
    merger.SetFastMethod(True)
    if not merger.OutputFile(merged_path, "RECREATE"):
        sys.exit(f"ERROR: TFileMerger cannot create {merged_path}")
    for p in partials:
        if not merger.AddFile(p, False):
            sys.exit(f"ERROR: TFileMerger cannot add {p}")
    if not merger.Merge():
        sys.exit("ERROR: TFileMerger::Merge() failed")
    print("Done.")


# ── Submit generation ──────────────────────────────────────────────────────────

def generate_submit(run):
    src_txt = os.path.join(COATTO_DIR, f"efficiency_{run}_files.txt")
    if not os.path.exists(src_txt):
        sys.exit(f"ERROR: efficiency_{run}_files.txt not found — "
                 f"run 'python3 make_efficiency_submit.py {run}' first.")

    partial_dir = os.path.join(EOS_DATA_DIR, f"cluster_size_check_partial_{run}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_cluster_size_check_{run}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"cluster_size_check_{run}_files.txt")
    n_jobs = 0
    with open(src_txt) as fin, open(files_txt, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            xrd_url  = line.split(",")[1].strip()
            fname    = xrd_url.split("/")[-1]
            file_idx = fname.split(".")[-2]
            outfile  = os.path.join(partial_dir, f"cluster_size_check_{run}{file_idx}.root")
            fout.write(f"{xrd_url}, {outfile}\n")
            n_jobs += 1

    script   = os.path.abspath(__file__)
    sub_path = os.path.join(COATTO_DIR, f"cluster_size_check_{run}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_cluster_size_check.sh
arguments         = $(xrd_url) $(outfile) {run}
output            = {log_dir}/$(ClusterID).$(ProcID).out
error             = {log_dir}/$(ClusterID).$(ProcID).err
log               = {log_dir}/condor_$(ClusterID).log
request_cpus      = 1
request_memory    = 2000
+JobFlavour       = "longlunch"
use_x509userproxy = true
x509userproxy     = /afs/cern.ch/user/l/lbojorqu/private/x509up

queue xrd_url, outfile from {files_txt}
""")

    merged = os.path.join(EOS_DATA_DIR, f"cluster_size_check_{run}.root")
    print(f"Jobs        : {n_jobs}")
    print(f"Submit file : {sub_path}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Merge with  : python3 {script} {run} --merge")
    print(f"Merged ROOT : {merged}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=int, nargs="?", default=DEFAULT_RUN)
    ap.add_argument("--worker",   action="store_true")
    ap.add_argument("--file",     default=None, metavar="XRD_URL")
    ap.add_argument("--out-root", default=None, metavar="PATH")
    ap.add_argument("--merge",    action="store_true")
    args = ap.parse_args()

    if args.worker:
        if not args.file or not args.out_root:
            ap.error("--worker requires --file and --out-root")
        worker(args.run, args.file, args.out_root)
    elif args.merge:
        merge(args.run)
    else:
        generate_submit(args.run)


if __name__ == "__main__":
    main()
