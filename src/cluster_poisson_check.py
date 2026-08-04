#!/usr/bin/env python3
"""
Independent sanity check of the noise+signal Poisson RATE model
(real_grids_v2.npz) against on-track clusters (mmOnTrack_*) -- built
directly from raw VMM strip data, completely independent of the ART/L1A
readout path this whole project's model was FIT from. Run 509818,
independent of the 3 runs (517009/516999/516749) used to fit the model.

Per track-state crossing of a qualifying muon (author==1, pT>20 GeV, |eta|
in [1.3,2.7), single muon+single sector event, same selection as
cluster_size.py/art_cluster_match.py -- NOT excluding timed-out sectors,
since cluster reconstruction is offline and independent of L1A/timeout):
  1. Find matched on-track clusters: mmOnTrack entries with MuonLink==this
     muon AND the same layer as the track state (identical definition to
     art_cluster_match.py's has_cluster). Skip if none.
  2. X = distance from the track channel to the FURTHEST activated strip
     across all matched clusters (defines a per-track, data-driven window
     -- clusters aren't restricted to any fixed channel window the way ART
     hits are).
  3. n_observed = number of matched clusters in that window (by
     construction, all of them: X was defined as the furthest one's
     strip). Deliberately a CLUSTER count, not a total strip count -- one
     ART-hit candidate in our rate model's units corresponds to one
     WINNING cluster (the hardware reports only one channel per
     (VMM,BCID) even when several neighbouring strips fire together from
     the same real hit), not one candidate per individual strip. An
     earlier version of this script used total strip count and found it
     inflated by a cluster's own typical strip-width (~3x on a local
     smoke test) -- a units mismatch, not a real physics discrepancy.
  4. lambda_expected = core.expected_count_in_window(...), evaluated at
     this EVENT's OWN measured luminosity (not a fixed target) -- the
     expected Poisson noise+signal candidate count within +-X channels.
  5. Skip if lambda_expected can't be computed (a touched cell's noise/
     signal fit is non-finite -- same "uncalibrated cell" convention used
     throughout this project).

Output TTree 'cluster_poisson' (one row per track state with >=1 matched
cluster and a finite model prediction):
  layer            /S   1-8
  n_observed       /S   number of matched clusters (NOT total strips, see above)
  lambda_expected  /F   model's expected count in the same +-X window
  window_x         /I   X (channels) -- the per-track window half-width used

The p-value itself (randomized Poisson GOF, for exact uniformity under a
correct model) is computed at PLOT time, not stored here -- see
plot_cluster_poisson_check.py.

Three modes:
  python3 cluster_poisson_check.py [run]                                  -> generate HTCondor submit file
  python3 cluster_poisson_check.py [run] --worker --file X --out-root Y  -> process one NTUP file
  python3 cluster_poisson_check.py [run] --merge                         -> merge partial ROOT files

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

DEFAULT_RUN        = 509818
DEFAULT_GRIDS_PATH = os.path.join(COATTO_DIR, "real_grids_v2.npz")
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

def worker(run, xrd_url, out_root, grids_path):
    d = np.load(grids_path)
    noise_intercept, noise_slope = d["noise_intercept"], d["noise_slope"]
    noise_ch_pmf = d["noise_ch_pmf"]
    signal_lambda = d["signal_lambda"]
    signal_dist_pmf, dist_values = d["signal_dist_pmf"], d["dist_values"]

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
        "mmOnTrack_stationEta", "mmOnTrackStripNumbers",
    ):
        tree.SetBranchStatus(br, 1)

    os.makedirs(os.path.dirname(os.path.abspath(out_root)), exist_ok=True)
    fout = ROOT.TFile(out_root, "RECREATE")
    t_out = ROOT.TTree("cluster_poisson", f"Cluster-vs-Poisson-model sanity check (run {run})")
    b_layer  = array('h', [0])
    b_nobs   = array('h', [0])
    b_lam    = array('f', [0.])
    b_x      = array('i', [0])
    t_out.Branch("layer",           b_layer, "layer/S")
    t_out.Branch("n_observed",      b_nobs,  "n_observed/S")
    t_out.Branch("lambda_expected", b_lam,   "lambda_expected/F")
    t_out.Branch("window_x",        b_x,     "window_x/I")

    n = tree.GetEntries()
    n_saved = 0
    n_no_cluster = 0
    n_uncalibrated = 0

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
        ot_staeta = entry.mmOnTrack_stationEta
        ot_strips = entry.mmOnTrackStripNumbers

        # NOTE: keep clusters SEPARATE (list of per-cluster strip-lists), not
        # flattened -- n_observed below is a CLUSTER count, not a strip
        # count (one ART-hit candidate in our model's units corresponds to
        # one winning CLUSTER, since the hardware reports only one channel
        # per (VMM,BCID) even when several neighbouring strips fired
        # together -- comparing against total strip count was found, via a
        # local smoke test, to be inflated by a cluster's own typical
        # strip-width, ~3x on real data).
        cluster_by_layer = {}
        for i in range(len(ot_mulink)):
            if int(ot_mulink[i]) != 0:
                continue
            c_layer   = (_ci(ot_multi[i]) - 1) * 4 + _ci(ot_gasgap[i])
            raw_c_eta = _ci(ot_staeta[i])
            if raw_c_eta > 127:
                raw_c_eta -= 256
            offset    = 5120 if abs(raw_c_eta) == 2 else 0
            converted = [int(s) - 1 + offset for s in ot_strips[i]]
            cluster_by_layer.setdefault(c_layer, []).append(converted)

        for layer, mmtp_channel in track_states:
            clusters = cluster_by_layer.get(layer, [])
            if not clusters:
                n_no_cluster += 1
                continue

            x = max(abs(s - mmtp_channel) for strip_list in clusters for s in strip_list)
            n_observed = len(clusters)
            mmfe8_home = mmtp_channel // (8 * CH_PER_VMM)

            vmms = core.touched_vmms(mmtp_channel, x)
            n_icpt_sl  = noise_intercept[storage, layer - 1][vmms]
            n_slope_sl = noise_slope[storage, layer - 1][vmms]
            s_lam_home = signal_lambda[storage, layer - 1, mmfe8_home]
            if not (np.all(np.isfinite(n_icpt_sl)) and np.all(np.isfinite(n_slope_sl))
                    and np.all(np.isfinite(s_lam_home))):
                n_uncalibrated += 1
                continue

            lam_expected = core.expected_count_in_window(
                mmfe8_home, mmtp_channel, lumi_here,
                noise_intercept[storage, layer - 1], noise_slope[storage, layer - 1], noise_ch_pmf,
                signal_lambda[storage, layer - 1], signal_dist_pmf, dist_values, window=x)

            b_layer[0] = layer
            b_nobs[0]  = n_observed
            b_lam[0]   = lam_expected
            b_x[0]     = x
            t_out.Fill()
            n_saved += 1

    print(f"\n  {n}/{n}  saved: {n_saved:,}  no-matched-cluster: {n_no_cluster:,}  "
          f"uncalibrated: {n_uncalibrated:,}")
    f.Close()

    fout.cd()
    t_out.Write()
    fout.Close()
    print(f"Saved {out_root}")


# ── Merge ──────────────────────────────────────────────────────────────────────

def merge(run):
    partial_dir = os.path.join(EOS_DATA_DIR, f"cluster_poisson_check_partial_{run}")
    merged_path = os.path.join(EOS_DATA_DIR, f"cluster_poisson_check_{run}.root")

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

def generate_submit(run, grids_path):
    src_txt = os.path.join(COATTO_DIR, f"efficiency_{run}_files.txt")
    if not os.path.exists(src_txt):
        sys.exit(f"ERROR: efficiency_{run}_files.txt not found — "
                 f"run 'python3 make_efficiency_submit.py {run}' first.")

    partial_dir = os.path.join(EOS_DATA_DIR, f"cluster_poisson_check_partial_{run}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_cluster_poisson_check_{run}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"cluster_poisson_check_{run}_files.txt")
    n_jobs = 0
    with open(src_txt) as fin, open(files_txt, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            xrd_url  = line.split(",")[1].strip()
            fname    = xrd_url.split("/")[-1]
            file_idx = fname.split(".")[-2]
            outfile  = os.path.join(partial_dir, f"cluster_poisson_check_{run}{file_idx}.root")
            fout.write(f"{xrd_url}, {outfile}\n")
            n_jobs += 1

    script   = os.path.abspath(__file__)
    sub_path = os.path.join(COATTO_DIR, f"cluster_poisson_check_{run}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_cluster_poisson_check.sh
arguments         = $(xrd_url) $(outfile) {run} {grids_path}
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

    merged = os.path.join(EOS_DATA_DIR, f"cluster_poisson_check_{run}.root")
    print(f"Jobs        : {n_jobs}")
    print(f"Submit file : {sub_path}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Merge with  : python3 {script} {run} --merge")
    print(f"Merged ROOT : {merged}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=int, nargs="?", default=DEFAULT_RUN)
    ap.add_argument("--grids-path", default=DEFAULT_GRIDS_PATH)
    ap.add_argument("--worker",   action="store_true")
    ap.add_argument("--file",     default=None, metavar="XRD_URL")
    ap.add_argument("--out-root", default=None, metavar="PATH")
    ap.add_argument("--merge",    action="store_true")
    args = ap.parse_args()

    if args.worker:
        if not args.file or not args.out_root:
            ap.error("--worker requires --file and --out-root")
        worker(args.run, args.file, args.out_root, args.grids_path)
    elif args.merge:
        merge(args.run)
    else:
        generate_submit(args.run, args.grids_path)


if __name__ == "__main__":
    main()
