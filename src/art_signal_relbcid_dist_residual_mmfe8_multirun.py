#!/usr/bin/env python3
"""
Per-event background-subtracted estimate of the muon-only 2D
(relBCID, dist-from-track) shape, per MMFE8 index -- the "residual"
counterpart of art_signal_vmm_mmfe8_multirun.py's h_signal_relbcid_vs_dist_by_mmfe8,
but background-subtracted event-by-event rather than left as a raw mixture
of muon-correlated hits + ambient background.

Motivation: h_signal_relbcid_vs_dist_by_mmfe8 mixes two populations: genuine
muon-correlated ART hits, and ambient background (electrical noise + cavern
background) that would be present in that same MMFE8 window even without
the muon. Naively subtracting a single AVERAGED background template
(computed once, independent of event) would be wrong: the background's
contribution to the DISTANCE-from-muon histogram is not translation
invariant -- it depends on exactly where within the MMFE8 that specific
event's muon happened to land. Subtracting per event, using that event's own
muon channel to align the shift, avoids this bias.

Method (same same-event noise/signal split used throughout this project --
noise = other sectors this event, signal = muon's own sector this event --
now applied to the full 2D shape instead of a single occupancy number):

For each qualifying signal event, for each (layer, mmfe8) the muon's track
actually crosses (with its own track-state channel ts_ch_here):
  - Observed  (weight +1 each): every in-time ART hit in the MUON'S OWN
    sector landing in that exact (layer, mmfe8) -> Fill(mmfe8, relBCID,
    dist=art_channel-ts_ch_here, +1). Identical selection to
    art_signal_vmm_mmfe8_multirun.py's h_signal_relbcid_vs_dist_by_mmfe8.
  - Background (weight -1/n_bg each): every in-time ART hit landing in that
    SAME (layer, mmfe8) in any of the OTHER active sectors this SAME event
    (excluding sector -6 and the muon's own sector) -> Fill(mmfe8, relBCID,
    dist=art_channel-ts_ch_here, -1/n_bg), where n_bg = however many other
    sectors were actually active this event (a true per-event average, not
    a fixed constant). Each sector's own relBCID is computed against ITS
    OWN MMTP_l1a_window_center, same as art_noise_vmm.py.
  - Events with n_bg == 0 (no usable background sector this event) are
    skipped entirely (both sides), to avoid an unpaired, purely-positive
    contribution.
"same layer only" for the background match (not pooled across layers) --
simpler, no cross-layer background-shape assumption needed, and per the
user's own reasoning, pooling across all 8 layers instead would give
~8x more raw background hits but also divide by ~8x more cells, netting
out to roughly the same result if the muon stays in the same MMFE8 index
across layers.

Summing over all events, paired same-event, automatically gives each
event's own luminosity the correct implicit weight in the final average --
no separate lumi axis is needed in the output (unlike the additive-model
fits elsewhere in this project): the output is a plain 3-axis (MMFE8,
relBCID, dist) histogram, mirroring h_signal_relbcid_vs_dist_by_mmfe8's
shape exactly.

Output is a THnD (weighted, can go slightly negative in individual bins
before enough statistics accumulate -- expected to average back to
non-negative; clip to zero at PLOT time, not baked into the stored data):
  h_signal_relbcid_dist_residual -- 3-axis THnD (MMFE8 [0-15], relBCID
                                     [11 bins], dist [1023 bins])

Same multi-run architecture as art_signal_vmm_mmfe8_multirun.py: default
runs 517009, 516999, 516749, override with --runs.

Three modes:
  python3 art_signal_relbcid_dist_residual_mmfe8_multirun.py                  generate HTCondor submit file
  python3 art_signal_relbcid_dist_residual_mmfe8_multirun.py --worker \\
      --run <run> --file <xrd_url> --out-root <path>                        process one NTUP file (condor)
  python3 art_signal_relbcid_dist_residual_mmfe8_multirun.py --merge          hadd all partial files, all runs

Prerequisite: efficiency_{run}_files.txt must exist for EVERY run in RUNS
  (run: python3 make_efficiency_submit.py <run>, once per run)
"""

import argparse
import os
import sys

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

import art_signal_vmm_mmfe8_multirun as core

COATTO_DIR   = core.COATTO_DIR
CONDOR_DIR   = os.path.join(os.path.dirname(COATTO_DIR), "condor")
EOS_DATA_DIR = core.EOS_DATA_DIR
DEFAULT_RUNS = core.DEFAULT_RUNS

N_MMFE8              = core.N_MMFE8
CH_PER_MMFE8         = core.CH_PER_MMFE8
BCID_LO              = core.BCID_LO
BCID_HI              = core.BCID_HI
ENGINES_ALL_FAIL     = core.ENGINES_ALL_FAIL
EXCLUDED_SECTOR_HUMAN = core.EXCLUDED_SECTOR_HUMAN
MUON_PT_MIN          = core.MUON_PT_MIN
ETA_LO               = core.ETA_LO
ETA_HI               = core.ETA_HI

N_DIST_BINS = 2 * (CH_PER_MMFE8 - 1) + 1   # 1023
DIST_LO, DIST_HI = -(CH_PER_MMFE8 - 0.5), CH_PER_MMFE8 - 0.5


def run_tag(runs):
    return core.run_tag(runs)


# ── Histogram factory ────────────────────────────────────────────────────────────

def make_histogram(tag):
    nbins = np.array([N_MMFE8, 11, N_DIST_BINS], dtype=np.int32)
    xlo   = np.array([0.0,     -5.5, DIST_LO],   dtype=np.float64)
    xhi   = np.array([float(N_MMFE8), 5.5, DIST_HI], dtype=np.float64)
    h = ROOT.THnD(
        "h_signal_relbcid_dist_residual",
        f"Per-event background-subtracted relBCID vs distance from track, "
        f"per MMFE8, sector {EXCLUDED_SECTOR_HUMAN:+d} excluded (Runs {tag});"
        f"MMFE8;relBCID;Strip pitches",
        3, nbins, xlo, xhi)
    h.Sumw2()
    return h


# ── Worker ───────────────────────────────────────────────────────────────────────

def worker(run, xrd_url, out_root):
    bin_map = core.build_lumi_bin_map(run)
    if not bin_map:
        sys.exit(f"ERROR: lumi_{run}.csv produced an empty bin map")

    h = make_histogram(run)
    coord = np.zeros(3, dtype=np.float64)

    f = ROOT.TFile.Open(xrd_url)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open {xrd_url}")
    tree = f.Get("BasicTesterTree")
    if not tree:
        sys.exit("ERROR: BasicTesterTree not found")

    tree.SetBranchStatus("*", 0)
    for br in ("lbNumber",
               "muons_pt", "muons_eta", "muons_author",
               "mmTrackState_MuonLink", "mmTrackState_stationEta",
               "mmTrackState_stationIndex", "mmTrackState_stationPhi",
               "mmTrackState_channel", "mmTrackState_multiplet", "mmTrackState_gas_gap",
               "MMTP_sourceID", "MMTP_moduleID",
               "MMTP_l1a_timeout", "MMTP_l1a_engines",
               "MMTP_art_channel", "MMTP_art_layer",
               "MMTP_art_BCID", "MMTP_l1a_window_center"):
        tree.SetBranchStatus(br, 1)

    n_entries       = tree.GetEntries()
    n_used          = 0
    n_no_background = 0
    n_pos_fills     = 0
    n_neg_fills     = 0

    for iev, entry in enumerate(tree):
        if iev % 10000 == 0:
            print(f"  {iev}/{n_entries}", end="\r", flush=True)

        if bin_map.get(int(entry.lbNumber)) is None:
            continue
        if len(entry.muons_pt) != 1:
            continue
        if int(entry.muons_author[0]) != 1:
            continue
        if float(entry.muons_pt[0]) <= MUON_PT_MIN:
            continue
        abs_eta = abs(float(entry.muons_eta[0]))
        if abs_eta < ETA_LO or abs_eta >= ETA_HI:
            continue

        ts_mulink = entry.mmTrackState_MuonLink
        ts_staeta = entry.mmTrackState_stationEta
        ts_staidx = entry.mmTrackState_stationIndex
        ts_staphi = entry.mmTrackState_stationPhi
        ts_ch     = entry.mmTrackState_channel
        ts_mult   = entry.mmTrackState_multiplet
        ts_gap    = entry.mmTrackState_gas_gap

        mu_secs     = set()
        ts_layer_ch = []
        for k in range(len(ts_mulink)):
            if int(ts_mulink[k]) != 0:
                continue
            sta_idx = core._uc(ts_staidx[k])
            if sta_idx not in (55, 56):
                continue
            raw_eta = core._signed(ts_staeta[k])
            if abs(raw_eta) not in (1, 2):
                continue
            sta_phi = core._uc(ts_staphi[k])
            side    = 1 if raw_eta > 0 else -1
            sec_num = (sta_phi - 1) * 2 + (1 if sta_idx == 56 else 2)
            mu_secs.add(side * sec_num)

            layer = (core._uc(ts_mult[k]) - 1) * 4 + core._uc(ts_gap[k])
            if layer < 1 or layer > 8:
                continue
            mmtp_ch = core.track_state_mmtp_channel(ts_staeta[k], ts_ch[k])
            if mmtp_ch < 0 or mmtp_ch > 8191:
                continue
            ts_layer_ch.append((layer, mmtp_ch))

        if len(mu_secs) != 1:
            continue
        muon_sector = next(iter(mu_secs))
        if muon_sector == EXCLUDED_SECTOR_HUMAN:
            continue

        mmfe8_to_ts_channel = {(layer, mmtp_ch // CH_PER_MMFE8): mmtp_ch
                               for layer, mmtp_ch in ts_layer_ch}
        active_mmfe8 = set(mmfe8_to_ts_channel.keys())
        if not active_mmfe8:
            continue

        src = entry.MMTP_sourceID
        mod = entry.MMTP_moduleID
        tmo = entry.MMTP_l1a_timeout
        eng = entry.MMTP_l1a_engines

        i0 = None
        other_active = []
        for i in range(len(src)):
            sec = core.get_sector(src[i], mod[i])
            active = not (int(eng[i]) == ENGINES_ALL_FAIL or int(tmo[i]) == 0)
            if sec == muon_sector:
                if active:
                    i0 = i
                continue
            if sec == EXCLUDED_SECTOR_HUMAN:
                continue
            if active:
                other_active.append(i)

        if i0 is None:
            continue
        if not other_active:
            n_no_background += 1
            continue

        n_bg      = len(other_active)
        weight_bg = -1.0 / n_bg
        n_used   += 1

        # ── One pass over every background sector's hits -> (layer, mmfe8)
        #    bucket lookup, avoids rescanning per active_mmfe8 crossing ──────
        bg_hits = {}
        for i in other_active:
            b_ch  = entry.MMTP_art_channel[i]
            b_lyr = entry.MMTP_art_layer[i]
            b_bc  = entry.MMTP_art_BCID[i]
            b_ctr = int(entry.MMTP_l1a_window_center[i])
            n_b   = min(len(b_ch), len(b_lyr), len(b_bc))
            for k in range(n_b):
                rel = core.art_bcid_diff(int(b_bc[k]), b_ctr)
                if rel < BCID_LO or rel > BCID_HI:
                    continue
                lyr = core._uc(b_lyr[k])
                if lyr < 1 or lyr > 8:
                    continue
                mmfe8 = int(b_ch[k]) // CH_PER_MMFE8
                bg_hits.setdefault((lyr, mmfe8), []).append((rel, int(b_ch[k])))

        # ── Muon's own sector's hits ─────────────────────────────────────────
        art_ch  = entry.MMTP_art_channel[i0]
        art_lyr = entry.MMTP_art_layer[i0]
        art_bc  = entry.MMTP_art_BCID[i0]
        ctr     = int(entry.MMTP_l1a_window_center[i0])
        n_hits  = min(len(art_ch), len(art_lyr), len(art_bc))

        obs_hits = {}
        for k in range(n_hits):
            rel = core.art_bcid_diff(int(art_bc[k]), ctr)
            if rel < BCID_LO or rel > BCID_HI:
                continue
            lyr = core._uc(art_lyr[k])
            if lyr < 1 or lyr > 8:
                continue
            mmfe8 = int(art_ch[k]) // CH_PER_MMFE8
            if (lyr, mmfe8) not in active_mmfe8:
                continue
            obs_hits.setdefault((lyr, mmfe8), []).append((rel, int(art_ch[k])))

        for (lyr, mmfe8), ts_ch_here in mmfe8_to_ts_channel.items():
            for rel, ch in obs_hits.get((lyr, mmfe8), []):
                coord[0] = float(mmfe8); coord[1] = float(rel)
                coord[2] = float(ch - ts_ch_here)
                h.Fill(coord, 1.0)
                n_pos_fills += 1
            for rel, ch in bg_hits.get((lyr, mmfe8), []):
                coord[0] = float(mmfe8); coord[1] = float(rel)
                coord[2] = float(ch - ts_ch_here)
                h.Fill(coord, weight_bg)
                n_neg_fills += 1

    print(f"  {n_entries}/{n_entries} — run {run} — "
          f"used: {n_used:,}  no-background-skipped: {n_no_background:,}  "
          f"positive fills: {n_pos_fills:,}  negative fills: {n_neg_fills:,}")
    f.Close()

    os.makedirs(os.path.dirname(os.path.abspath(out_root)), exist_ok=True)
    fout = ROOT.TFile(out_root, "RECREATE")
    h.Write()
    fout.Close()
    print(f"Saved {out_root}")


# ── Merge (hadds partials from EVERY run, all funneled into one partial dir) ────

def merge(runs):
    tag = run_tag(runs)
    partial_dir = os.path.join(EOS_DATA_DIR, f"art_signal_relbcid_dist_residual_partial_multirun_{tag}")
    merged_path = os.path.join(EOS_DATA_DIR, f"art_signal_relbcid_dist_residual_multirun_{tag}.root")

    partials = sorted(
        os.path.join(partial_dir, fn)
        for fn in os.listdir(partial_dir)
        if fn.endswith(".root")
    )
    if not partials:
        sys.exit(f"ERROR: no partial ROOT files in {partial_dir}")

    print(f"Merging {len(partials)} partial files (runs {tag}) → {merged_path} …")

    BATCH_SIZE = 15
    batches = [partials[i:i + BATCH_SIZE]
               for i in range(0, len(partials), BATCH_SIZE)]

    if len(batches) == 1:
        _tfilemerge(partials, merged_path)
    else:
        tmp_paths = []
        for idx, batch in enumerate(batches):
            tmp = os.path.join(COATTO_DIR, f"_tmp_artsignal_residual_mmfe8_multirun_{tag}_b{idx:03d}.root")
            print(f"  Batch {idx + 1}/{len(batches)}: "
                  f"{len(batch)} files → {os.path.basename(tmp)}", flush=True)
            _tfilemerge(batch, tmp)
            tmp_paths.append(tmp)
        print(f"  Final pass: {len(tmp_paths)} batches → {merged_path}", flush=True)
        _tfilemerge(tmp_paths, merged_path)
        for tmp in tmp_paths:
            os.remove(tmp)

    print("Done.")


def _tfilemerge(inputs, output):
    merger = ROOT.TFileMerger(False, False)
    merger.SetFastMethod(True)
    if not merger.OutputFile(output, "RECREATE"):
        sys.exit(f"ERROR: TFileMerger cannot create {output}")
    for path in inputs:
        if not merger.AddFile(path, False):
            sys.exit(f"ERROR: TFileMerger cannot add {path}")
    if not merger.Merge():
        sys.exit("ERROR: TFileMerger::Merge() failed")


# ── Submit generation (combines every run's efficiency_{run}_files.txt) ─────────

def generate_submit(runs):
    tag = run_tag(runs)
    partial_dir = os.path.join(EOS_DATA_DIR, f"art_signal_relbcid_dist_residual_partial_multirun_{tag}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_art_signal_relbcid_dist_residual_multirun_{tag}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"art_signal_relbcid_dist_residual_mmfe8_multirun_{tag}_files.txt")
    n_jobs = 0
    with open(files_txt, "w") as fout:
        for run in runs:
            src_txt = os.path.join(COATTO_DIR, f"efficiency_{run}_files.txt")
            if not os.path.exists(src_txt):
                sys.exit(f"ERROR: efficiency_{run}_files.txt not found — "
                         f"run 'python3 make_efficiency_submit.py {run}' first.")
            lumi_csv = os.path.join(COATTO_DIR, f"lumi_{run}.csv")
            if not os.path.exists(lumi_csv):
                sys.exit(f"ERROR: lumi_{run}.csv not found for run {run}")

            n_this_run = 0
            with open(src_txt) as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    parts    = [p.strip() for p in line.split(",", 2)]
                    xrd_url  = parts[1]
                    fname    = xrd_url.split("/")[-1]
                    file_idx = fname.split(".")[-2]
                    outfile  = os.path.join(partial_dir, f"art_signal_residual_mmfe8_{run}{file_idx}.root")
                    fout.write(f"{xrd_url}, {outfile}, {run}\n")
                    n_jobs += 1
                    n_this_run += 1
            print(f"  run {run}: {n_this_run} files")

    script   = os.path.abspath(__file__)
    sub_path = os.path.join(COATTO_DIR, f"art_signal_relbcid_dist_residual_mmfe8_multirun_{tag}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_art_signal_relbcid_dist_residual_mmfe8_multirun.sh
arguments         = $(xrd_url) $(outfile) $(run)
output            = {log_dir}/$(ClusterID).$(ProcID).out
error             = {log_dir}/$(ClusterID).$(ProcID).err
log               = {log_dir}/condor_$(ClusterID).log
request_cpus      = 1
request_memory    = 4000
+JobFlavour       = "longlunch"
use_x509userproxy = true
x509userproxy     = /afs/cern.ch/user/l/lbojorqu/private/x509up

queue xrd_url, outfile, run from {files_txt}
""")

    merged    = os.path.join(EOS_DATA_DIR, f"art_signal_relbcid_dist_residual_multirun_{tag}.root")
    merge_cmd = f"python3 {script} --runs {','.join(map(str, runs))} --merge"
    print(f"Runs        : {runs}")
    print(f"Jobs        : {n_jobs}")
    print(f"Submit file : {sub_path}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Merge with  : {merge_cmd}")
    print(f"Merged ROOT : {merged}  (written by --merge)")


# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=",".join(map(str, DEFAULT_RUNS)),
                    help=f"comma-separated run numbers to combine "
                         f"(default: {','.join(map(str, DEFAULT_RUNS))})")
    ap.add_argument("--worker",   action="store_true",
                    help="process one NTUP file (called by condor)")
    ap.add_argument("--run",      type=int, default=None,
                    help="(--worker) which run this one file belongs to")
    ap.add_argument("--file",     default=None, metavar="XRD_URL",
                    help="(--worker) XRootD URL of the input NTUP file")
    ap.add_argument("--out-root", default=None, metavar="PATH",
                    help="(--worker) output ROOT file path")
    ap.add_argument("--merge",    action="store_true",
                    help="hadd all partial files (every run) into one merged ROOT file")
    args = ap.parse_args()

    runs = [int(r) for r in args.runs.split(",") if r.strip()]

    if args.worker:
        if args.run is None or not args.file or not args.out_root:
            ap.error("--worker requires --run, --file, and --out-root")
        worker(args.run, args.file, args.out_root)
    elif args.merge:
        merge(runs)
    else:
        generate_submit(runs)


if __name__ == "__main__":
    main()
