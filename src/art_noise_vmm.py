#!/usr/bin/env python3
"""
ART hit noise occupancy per VMM, in sectors with NO muon — histogram-saving
pipeline.

Motivation / checks behind this design (see check_vmm_multiplicity.py and
check_vmm_same_bcid.py):
  - A VMM commonly registers more than one ART hit within a single event's
    readout window (measured ~35% of populated VMM/event groups have 2+
    hits) -- so a noise numerator must SUM every hit, never just flag
    presence/absence.
  - A VMM can never hold two ART hits at the same BCID (measured 0 collisions
    out of 607M hits scanned) -- so within the relBCID window each BC is a
    clean binary trial (fired / did not fire) for that VMM.
  - The in-time window is 11 BCs wide: relBCID in [-5, 5].

Event/sector selection:
  Exactly one entry in muons_pt for the event (checked before any quality
  cuts -- no author/pT/eta cuts are applied to this muon; its quality is
  irrelevant here, only its topology).
  All of that muon's mmTrackState entries must map to the SAME human sector
  (muons with track states in zero or >1 sectors are dropped, matching
  mmontrack_muon.py's convention). That single sector is excluded entirely
  from this study (no cuts applied to it either way).
  Each of the other 31 sectors is a "noise candidate" for this event if:
    - present in the MMTP data this event, AND
    - MMTP_l1a_engines != 65280 (not all-engines-failed), AND
    - MMTP_l1a_timeout != 0 (not timed out -- ART hits aren't recorded when
      timed out, so this is a hard requirement, same as art_cluster_match.py).

Output ROOT file contains two THnI histograms:
  h_noise_hits    -- 5-axis (sector, layer, VMM, relBCID, lumi_bin): number
                     of qualifying events (0 or 1 per event -- a VMM can
                     never hold two ART hits at the same BCID, measured 0
                     collisions out of 607M hits scanned) in which that
                     EXACT (VMM, relBCID) cell fired. This is the per-cell
                     rate model used everywhere downstream: rather than
                     fitting one aggregate rate per VMM (summed over all 11
                     in-time relBCID slots) and multiplying by an assumed
                     lumi-independent relBCID SHAPE, each of the 11 slots
                     now gets its own independently-fit intercept/slope vs
                     lumi -- there is no a priori reason a slot's own
                     candidate rate has to scale with lumi the same way its
                     neighbours do, and this had never actually been
                     measured (the old h_noise_relbcid shape histogram,
                     retired below, pooled every lumi bin together and so
                     could never have revealed a lumi-dependent skew even if
                     one existed).
                     Because each (VMM, relBCID) cell is an exact Bernoulli
                     trial (fires or doesn't, never more), a sum-of-squares
                     histogram is unnecessary: Var = p(1-p) follows directly
                     from the mean, so occupancy and its SEM are computed
                     with the same binomial-SEM formula used throughout this
                     project (see toy_mc.py's _binomial_sem), not a
                     Gaussian-sum-of-squares estimate.
  h_noise_trials  -- 2-axis (sector, lumi_bin): one fill per (event,
                     noise-candidate sector) pair. Deliberately has no
                     layer/VMM/relBCID axes: sector activity (present +
                     engines + timeout) doesn't vary by any of those, so a
                     wider trials histogram would cost many more Fill()
                     calls per event for numbers identical to broadcasting
                     this 2-axis one -- the SAME trials count is the correct
                     denominator for every relBCID slot of every VMM in that
                     sector, since each slot's occupancy question ("did
                     THIS cell fire this event?") is asked of the same set
                     of qualifying events regardless of which cell.

Occupancy fraction per (sector, layer, VMM, relBCID, lumi_bin):
  occupancy = h_noise_hits[s,l,v,r,lb] / h_noise_trials[s,lb]
  binomial SEM = sqrt(occupancy * (1 - occupancy) / h_noise_trials[s,lb]).

One additional 2D THnI histogram (VMM axis x channel axis -- NOT
luminosity-resolved and NOT relBCID-resolved, pooled over sector/layer only),
filled once per individual in-time noise ART hit (unlike h_noise_hits above,
which groups hits by event before filling -- this wants the raw per-hit
population):
  h_noise_channel_pos -- (128 VMM) x (64 bins [-0.5, 63.5]): MMTP_art_channel
                         % 64, i.e. the hit's position within its own VMM
                         (NOT relative to any muon -- noise sectors have no
                         muon track state to reference), by VMM index.
  Pooled by full VMM index (0-127), not MMFE8 (0-15) as an earlier version
  of this histogram did -- diag_noise_shape_by_mmfe8.py (a quick local
  diagnostic, not part of this pipeline) found the channel-position shape
  varies substantially by MMFE8, so it's worth checking at the finer VMM
  granularity too now that stats (and the fact h_noise_hits is already at
  VMM granularity) make it easy to do so; still assumed independent of
  relBCID slot (an assumption exact under the same Poisson-superposition
  argument validated in signal_purity_lumi_sweep.py's --validate mode,
  provided within-VMM multi-channel ties are negligible, which they are at
  every occupancy level checked so far -- see project memory).
  h_noise_relbcid (the old MMFE8 x relBCID shape histogram) is RETIRED:
  relBCID is no longer a "shape" multiplying an aggregate rate, it's a rate
  axis in its own right on h_noise_hits above.

Three modes:
  python3 art_noise_vmm.py <run>                    generate HTCondor submit file
  python3 art_noise_vmm.py <run> --worker \\
      --file <xrd_url> --out-root <path>            process one NTUP file (condor)
  python3 art_noise_vmm.py <run> --merge             hadd all partial files

Sector / channel conventions (identical to art_bcid_vmm.py):
  human = sgn((sourceID>>16)==0x6b) x ((moduleID & 0xF) + 1)
  A-side: +1..+16 -> storage 0..15;  C-side: -1..-16 -> storage 16..31
  VMM = MMTP_art_channel // 64   (0-127; 64 ch/VMM, 128 VMMs/layer)

Lumi binning: BIN_W = 200 lumi units, fixed range [14000, 24000) -> 50 bins.
LBs absent from lumi_{run}.csv or with lumi outside that range -> event skipped.

Prerequisite: efficiency_{run}_files.txt must exist
  (run: python3 make_efficiency_submit.py <run>)
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
CONDOR_DIR   = os.path.join(os.path.dirname(COATTO_DIR), "condor")
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

# ── relBCID window (11 slots: -5..5) ───────────────────────────────────────────
BCID_LO   = -5
BCID_HI   =  5
N_BC_SLOT =  11

# ── Electronics geometry ────────────────────────────────────────────────────────
N_SECTORS = 32
N_LAYERS  = 8
N_VMM     = 128   # 64 ch each, 8192 ch/layer
N_MMFE8   = N_VMM // 8   # 16, 8 adjacent VMMs each

ENGINES_ALL_FAIL = 65280   # 0xFF00

# ── Lumi binning ────────────────────────────────────────────────────────────────
BIN_W       = 200.0
LUMI_LO     = 14000.0
LUMI_HI     = 24000.0
N_LUMI_BINS = int((LUMI_HI - LUMI_LO) / BIN_W)   # 50


def _uc(c):
    return ord(c) if isinstance(c, str) else int(c)


def art_bcid_diff(bcid1, bcid2, rollover=3564, rollover_art=2048):
    """EltxHelpers.h getARTBCIDDifference (same port used throughout this codebase)."""
    d = int(bcid1) - int(bcid2)
    if   d >   rollover // 2:  d -= rollover
    elif d <= -(rollover // 2): d += rollover
    sec = rollover - rollover_art
    if   d >   sec // 2:  d -= sec
    elif d <= -(sec // 2): d += sec
    return d


def get_sector(sourceID, moduleID):
    side = 1 if ((int(sourceID) >> 16) == 0x6b) else -1
    return side * ((int(moduleID) & 0xF) + 1)


def human_to_storage(h):
    return h - 1 if h > 0 else 15 - h


# ── Lumi binning ────────────────────────────────────────────────────────────────

def build_lumi_bin_map(run):
    """Read lumi_{run}.csv -> dict {lb_number: lumi_bin_index}, fixed [LUMI_LO, LUMI_HI)."""
    path = os.path.join(COATTO_DIR, f"lumi_{run}.csv")
    result = {}
    with open(path) as f:
        next(f)   # skip header
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            lumi  = float(parts[1])
            if lumi <= 0 or lumi < LUMI_LO or lumi >= LUMI_HI:
                continue
            result[int(parts[0])] = int((lumi - LUMI_LO) / BIN_W)
    return result


# ── Histogram factory ────────────────────────────────────────────────────────────

def make_histograms(run):
    nbins_hits = np.array([N_SECTORS, N_LAYERS, N_VMM,  N_BC_SLOT, N_LUMI_BINS], dtype=np.int32)
    xlo_hits   = np.array([0.0,       1.0,      0.0,    -5.5,      0.0],         dtype=np.float64)
    xhi_hits   = np.array([32.0,      9.0,      128.0,   5.5,      float(N_LUMI_BINS)], dtype=np.float64)
    h_hits = ROOT.THnI("h_noise_hits",
                       f"Noise ART hit occupancy, per (VMM,relBCID) cell (Run {run});"
                       f"Sector;Layer;VMM;relBCID;Lumi bin",
                       5, nbins_hits, xlo_hits, xhi_hits)

    nbins_trials = np.array([N_SECTORS, N_LUMI_BINS], dtype=np.int32)
    xlo_trials   = np.array([0.0,       0.0],         dtype=np.float64)
    xhi_trials   = np.array([32.0,      float(N_LUMI_BINS)], dtype=np.float64)
    h_trials = ROOT.THnI("h_noise_trials",
                         f"Noise-candidate-sector trials (Run {run});Sector;Lumi bin",
                         2, nbins_trials, xlo_trials, xhi_trials)

    nbins_chpos = np.array([N_VMM, 64],   dtype=np.int32)
    xlo_chpos   = np.array([0.0,   -0.5], dtype=np.float64)
    xhi_chpos   = np.array([128.0,  63.5], dtype=np.float64)
    h_channel_pos = ROOT.THnI("h_noise_channel_pos",
                              f"Noise hit channel within its VMM, by VMM index (Run {run});"
                              f"VMM;MMTP_art_channel %% 64",
                              2, nbins_chpos, xlo_chpos, xhi_chpos)

    return h_hits, h_trials, h_channel_pos


# ── Worker ───────────────────────────────────────────────────────────────────────

def worker(run, xrd_url, out_root):
    bin_map = build_lumi_bin_map(run)
    if not bin_map:
        sys.exit(f"ERROR: lumi_{run}.csv produced an empty bin map")

    h_hits, h_trials, h_channel_pos = make_histograms(run)

    hit_coord   = np.zeros(5, dtype=np.float64)
    trial_coord = np.zeros(2, dtype=np.float64)
    shape_coord = np.zeros(2, dtype=np.float64)

    f = ROOT.TFile.Open(xrd_url)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open {xrd_url}")
    tree = f.Get("BasicTesterTree")
    if not tree:
        sys.exit("ERROR: BasicTesterTree not found")

    tree.SetBranchStatus("*", 0)
    for br in ("lbNumber",
               "muons_pt",
               "mmTrackState_MuonLink", "mmTrackState_stationEta",
               "mmTrackState_stationIndex", "mmTrackState_stationPhi",
               "MMTP_sourceID", "MMTP_moduleID",
               "MMTP_l1a_timeout", "MMTP_l1a_engines",
               "MMTP_art_channel", "MMTP_art_layer",
               "MMTP_art_BCID", "MMTP_l1a_window_center"):
        tree.SetBranchStatus(br, 1)

    n_entries       = tree.GetEntries()
    n_lumi_skip     = 0   # event skipped: LB not in lumi CSV
    n_not_single_mu = 0   # event skipped: != 1 muon
    n_ambig_sector  = 0   # event skipped: muon track states span != 1 sector
    n_hits_filled   = 0
    n_trials_filled = 0

    for iev, entry in enumerate(tree):
        if iev % 10000 == 0:
            print(f"  {iev}/{n_entries}", end="\r", flush=True)

        lb       = int(entry.lbNumber)
        lumi_bin = bin_map.get(lb)
        if lumi_bin is None:
            n_lumi_skip += 1
            continue

        if len(entry.muons_pt) != 1:
            n_not_single_mu += 1
            continue

        # ── This muon's track states must all map to ONE human sector ───────
        ts_mulink = entry.mmTrackState_MuonLink
        ts_staeta = entry.mmTrackState_stationEta
        ts_staidx = entry.mmTrackState_stationIndex
        ts_staphi = entry.mmTrackState_stationPhi

        mu_secs = set()
        for k in range(len(ts_mulink)):
            if int(ts_mulink[k]) != 0:
                continue
            sta_idx = _uc(ts_staidx[k])
            if sta_idx not in (55, 56):
                continue
            raw_eta = _uc(ts_staeta[k])
            if raw_eta > 127:
                raw_eta -= 256
            if abs(raw_eta) not in (1, 2):
                continue
            sta_phi = _uc(ts_staphi[k])
            side    = 1 if raw_eta > 0 else -1
            sec_num = (sta_phi - 1) * 2 + (1 if sta_idx == 56 else 2)
            mu_secs.add(side * sec_num)

        if len(mu_secs) != 1:
            n_ambig_sector += 1
            continue
        muon_sector = next(iter(mu_secs))

        # ── Noise-candidate sectors: present, engines OK, not timed out ─────
        src   = entry.MMTP_sourceID
        mod   = entry.MMTP_moduleID
        tmo   = entry.MMTP_l1a_timeout
        eng   = entry.MMTP_l1a_engines
        chs   = entry.MMTP_art_channel
        lyrs  = entry.MMTP_art_layer
        bcids = entry.MMTP_art_BCID
        ctrs  = entry.MMTP_l1a_window_center

        f_lumi = float(lumi_bin)

        for i in range(len(src)):
            sector = get_sector(src[i], mod[i])
            if sector == muon_sector:
                continue
            if int(eng[i]) == ENGINES_ALL_FAIL:
                continue
            if int(tmo[i]) == 0:
                continue

            storage = human_to_storage(sector)

            trial_coord[0] = float(storage)
            trial_coord[1] = f_lumi
            h_trials.Fill(trial_coord)
            n_trials_filled += 1

            inner_ch  = chs[i]
            inner_lyr = lyrs[i]
            inner_bc  = bcids[i]
            ctr       = int(ctrs[i])
            n_hits = min(len(inner_ch), len(inner_lyr), len(inner_bc))

            # Group this event's in-time hits by (layer, VMM, relBCID) BEFORE
            # filling -- each such cell is an exact Bernoulli trial (fires or
            # doesn't; a VMM can never hold two hits at the same BCID), but
            # grouping first still guards against filling twice for the same
            # cell in the (never yet observed at this granularity) event a
            # duplicate hit is present.
            cell_counts = {}
            for k in range(n_hits):
                rel = art_bcid_diff(int(inner_bc[k]), ctr)
                if rel < BCID_LO or rel > BCID_HI:
                    continue

                lyr = _uc(inner_lyr[k])
                if lyr < 1 or lyr > 8:
                    continue

                vmm = int(inner_ch[k]) // 64
                if vmm < 0 or vmm >= N_VMM:
                    continue

                shape_coord[0] = float(vmm)
                shape_coord[1] = float(int(inner_ch[k]) % 64)
                h_channel_pos.Fill(shape_coord)

                key = (lyr, vmm, rel)
                cell_counts[key] = cell_counts.get(key, 0) + 1

            for (lyr, vmm, rel), c in cell_counts.items():
                hit_coord[0] = float(storage)
                hit_coord[1] = float(lyr)
                hit_coord[2] = float(vmm)
                hit_coord[3] = float(rel)
                hit_coord[4] = f_lumi
                h_hits.Fill(hit_coord, float(c))
                n_hits_filled += c

    n_used = n_entries - n_lumi_skip - n_not_single_mu - n_ambig_sector
    print(f"  {n_entries}/{n_entries} — "
          f"lumi-skipped: {n_lumi_skip:,}  "
          f"not-single-muon: {n_not_single_mu:,}  "
          f"ambiguous-sector: {n_ambig_sector:,}  "
          f"used: {n_used:,}  "
          f"trials filled: {n_trials_filled:,}  "
          f"hits filled: {n_hits_filled:,}")
    f.Close()

    os.makedirs(os.path.dirname(os.path.abspath(out_root)), exist_ok=True)
    fout = ROOT.TFile(out_root, "RECREATE")
    h_hits.Write()
    h_trials.Write()
    h_channel_pos.Write()
    fout.Close()
    print(f"Saved {out_root}")


# ── Merge ────────────────────────────────────────────────────────────────────────

def merge(run):
    partial_dir = os.path.join(EOS_DATA_DIR, f"art_noise_partial_{run}")
    merged_path = os.path.join(EOS_DATA_DIR, f"art_noise_{run}.root")

    partials = sorted(
        os.path.join(partial_dir, fn)
        for fn in os.listdir(partial_dir)
        if fn.endswith(".root")
    )
    if not partials:
        sys.exit(f"ERROR: no partial ROOT files in {partial_dir}")

    print(f"Merging {len(partials)} partial files → {merged_path} …")

    BATCH_SIZE = 15
    batches = [partials[i:i + BATCH_SIZE]
               for i in range(0, len(partials), BATCH_SIZE)]

    if len(batches) == 1:
        _tfilemerge(partials, merged_path)
    else:
        tmp_paths = []
        for idx, batch in enumerate(batches):
            tmp = os.path.join(COATTO_DIR, f"_tmp_artnoise_{run}_b{idx:03d}.root")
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


# ── Submit generation ─────────────────────────────────────────────────────────────

def generate_submit(run):
    src_txt = os.path.join(COATTO_DIR, f"efficiency_{run}_files.txt")
    if not os.path.exists(src_txt):
        sys.exit(f"ERROR: efficiency_{run}_files.txt not found — "
                 f"run 'python3 make_efficiency_submit.py {run}' first.")

    partial_dir = os.path.join(EOS_DATA_DIR, f"art_noise_partial_{run}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_art_noise_{run}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"art_noise_vmm_{run}_files.txt")
    n_jobs = 0
    with open(src_txt) as fin, open(files_txt, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            parts   = [p.strip() for p in line.split(",", 2)]
            xrd_url = parts[1]
            fname   = xrd_url.split("/")[-1]
            file_idx = fname.split(".")[-2]
            outfile  = os.path.join(partial_dir, f"art_noise_{run}{file_idx}.root")
            fout.write(f"{xrd_url}, {outfile}\n")
            n_jobs += 1

    script   = os.path.abspath(__file__)
    sub_path = os.path.join(COATTO_DIR, f"art_noise_vmm_{run}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_art_noise_vmm.sh
arguments         = $(xrd_url) $(outfile) {run}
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

    merged    = os.path.join(EOS_DATA_DIR, f"art_noise_{run}.root")
    merge_cmd = f"python3 {script} {run} --merge"
    print(f"Jobs        : {n_jobs}")
    print(f"Submit file : {sub_path}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Merge with  : {merge_cmd}")
    print(f"Merged ROOT : {merged}  (written by --merge)")


# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_number", type=int)
    ap.add_argument("--worker",   action="store_true",
                    help="process one NTUP file (called by condor)")
    ap.add_argument("--file",     default=None, metavar="XRD_URL",
                    help="(--worker) XRootD URL of the input NTUP file")
    ap.add_argument("--out-root", default=None, metavar="PATH",
                    help="(--worker) output ROOT file path")
    ap.add_argument("--merge",    action="store_true",
                    help="hadd all partial files into one merged ROOT file")
    args = ap.parse_args()

    run = args.run_number

    if args.worker:
        if not args.file or not args.out_root:
            ap.error("--worker requires --file and --out-root")
        worker(run, args.file, args.out_root)
    elif args.merge:
        merge(run)
    else:
        generate_submit(run)


if __name__ == "__main__":
    main()
