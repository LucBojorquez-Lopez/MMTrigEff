#!/usr/bin/env python3
"""
ART hit occupancy per MMFE8 (8 adjacent VMMs = 512 channels), in the
specific MMFE8 board(s) a qualifying muon's track states pass through --
MMFE8-pooled counterpart to art_signal_vmm_multirun.py.

Motivation: art_signal_vmm.py / art_signal_vmm_multirun.py only count an ART
hit if it lands in the EXACT SAME VMM as the muon's own track state
((layer, art_channel // 64) in active_vmm). A hit that physically leaks into
the NEIGHBORING VMM -- still on the same physical MMFE8 front-end board --
is silently discarded by that matching. This script widens the matching
criterion from same-VMM to same-MMFE8 ((layer, art_channel // 512) in
active_mmfe8), which should recover those leaked hits, give ~8x more signal
statistics per cell (directly addressing the per-VMM statistics-starvation
problem plot_noise_signal_slope_compare.py found), and test whether some of
the periodic-bump / edge-effect structure found elsewhere is itself an
artifact of hits crossing VMM boundaries.

Trade-off: the matching window is now 512 channels instead of 64, so more
ambient background (uncorrelated with the muon) can also fall inside it --
the resulting occupancy is a mix of "recovered leaked muon-correlated hits"
and "wider background capture", not purely the former.

Event/muon/sector selection: IDENTICAL to art_signal_vmm_multirun.py (same
muon quality cuts, same sector-active requirement, same relBCID window).
Only the geometric matching granularity changes (MMFE8 instead of VMM).

Same multi-run architecture as art_signal_vmm_multirun.py: default runs
517009, 516999, 516749 (similar lumi coverage), override with --runs.

Output histograms (same names as art_signal_vmm.py, so
plot_art_signal_vmm_mmfe8.py / plot_signal_residual_mmfe8.py can mirror the
VMM-level plotting scripts almost exactly), but MMFE8-shaped:
  h_signal_hits    -- 5-axis (sector, layer, MMFE8 [0-15], relBCID [11 bins],
                       lumi_bin): RAW (not background-subtracted -- this is
                       the muon's own sector, a mix of genuine muon-correlated
                       hits and ambient background/noise) occupancy per
                       relBCID slot. Added so signal's own rate can be
                       background-subtracted per relBCID slot via Poisson
                       superposition (lambda_signal = lambda_total_raw -
                       lambda_noise, both evaluated per (MMFE8,relBCID) cell)
                       instead of the previous single aggregate-over-all-11-
                       slots fixed-slope regression -- mirrors art_noise_vmm.py's
                       h_noise_hits gaining the same axis for the same reason.
                       No sum-of-squares companion needed: matches the
                       existing convention in
                       plot_signal_residual_mmfe8.py's
                       fixed_slope_residual_grid_signal_mmfe8, which already
                       treats occupancy as exactly binomial (SEM =
                       sqrt(p(1-p)/N) from the mean alone), not a
                       Gaussian-sum-of-squares estimate.
  h_signal_trials  -- 4-axis (sector, layer, MMFE8 [0-15], lumi_bin), UNCHANGED
                       (no relBCID axis): the same set of qualifying
                       muon-crossed-MMFE8 events is the correct denominator
                       for every one of the 11 relBCID slots.
  h_signal_relbcid               -- flat 11-bin (unchanged -- relBCID window
                                     doesn't depend on channel granularity)
  h_signal_dist_from_track       -- flat 1023-bin [-511.5, 511.5], SIGNED
                                     (art_channel - track_channel). Range
                                     widened from +-63 to +-511 since a hit
                                     can now be captured anywhere across the
                                     whole 512-channel MMFE8, not just the
                                     64-channel VMM.
  h_signal_relbcid_vs_dist       -- 2D, relBCID (11 bins) x dist_from_track
                                     (1023 bins) -- same two quantities as
                                     the two 1D histograms above, but jointly,
                                     to check for relBCID/position
                                     correlations the 1D marginals can't show
                                     (e.g. hits landing far from the track
                                     channel arriving preferentially at
                                     different relBCID than in-VMM hits).
  h_signal_relbcid_vs_dist_by_mmfe8 -- 3-axis THnI (MMFE8 [0-15], relBCID
                                     [11 bins], dist_from_track [1023 bins]).
                                     Same joint quantity as the 2D histogram
                                     above, but kept SEPARATE per MMFE8 index
                                     (pooled over all sectors and layers)
                                     instead of pooling every MMFE8 together
                                     -- lets a per-MMFE8 2D relBCID/distance
                                     comparison be projected out later (e.g.
                                     interior vs. edge board), motivated by
                                     diag_mmfe8_dist_compare.py finding a real
                                     shape/statistics difference between
                                     MMFE8 3 and MMFE8 15. Sector -6 (human
                                     numbering) is EXCLUDED from this one
                                     histogram only -- it's known to behave
                                     badly and would otherwise skew every
                                     MMFE8's pooled average; the other
                                     histograms above keep it (fine there,
                                     since it's isolable per-sector).

Three modes:
  python3 art_signal_vmm_mmfe8_multirun.py                    generate HTCondor submit file
  python3 art_signal_vmm_mmfe8_multirun.py --worker \\
      --run <run> --file <xrd_url> --out-root <path>          process one NTUP file (condor)
  python3 art_signal_vmm_mmfe8_multirun.py --merge             hadd all partial files, all runs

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

COATTO_DIR   = os.path.dirname(os.path.abspath(__file__))
CONDOR_DIR   = os.path.join(os.path.dirname(COATTO_DIR), "condor")
EOS_DATA_DIR = os.path.join(os.path.dirname(COATTO_DIR), "data")

DEFAULT_RUNS = [517009, 516999, 516749]

# ── Muon acceptance (hardcoded, matches art_bcid_vmm.py / accumulate_efficiency.C) ──
MUON_PT_MIN = 20.0
ETA_LO      = 1.3
ETA_HI      = 2.7

# ── relBCID window (11 slots: -5..5) -- must match art_noise_vmm.py ────────────
BCID_LO   = -5
BCID_HI   =  5
N_BC_SLOT =  11

# ── Electronics geometry ────────────────────────────────────────────────────────
N_SECTORS      = 32
N_LAYERS       = 8
VMM_PER_MMFE8  = 8
N_MMFE8        = 16    # 128 VMMs / 8 per MMFE8
CH_PER_MMFE8   = 512   # 8 VMMs * 64 ch

ENGINES_ALL_FAIL = 65280   # 0xFF00

# Sector -6 (human numbering) behaves badly and would skew the pooled
# per-MMFE8 relBCID/distance average -- excluded from that one histogram only.
EXCLUDED_SECTOR_HUMAN = -6

# ── Lumi binning -- must match art_noise_vmm.py ─────────────────────────────────
BIN_W       = 200.0
LUMI_LO     = 14000.0
LUMI_HI     = 24000.0
N_LUMI_BINS = int((LUMI_HI - LUMI_LO) / BIN_W)   # 50


def run_tag(runs):
    return "_".join(str(r) for r in runs)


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


def track_state_mmtp_channel(eta_signed, ts_ch):
    """1-indexed offline strip -> 0-indexed MMTP channel (same as art_bcid_vmm.py)."""
    ch = int(ts_ch) - 1
    if abs(_signed(eta_signed)) == 2:
        ch += 5120
    return ch


def _signed(raw):
    v = _uc(raw)
    return v - 256 if v > 127 else v


# ── Lumi binning ────────────────────────────────────────────────────────────────

def build_lumi_bin_map(run):
    """Read lumi_{run}.csv -> dict {lb_number: lumi_bin_index}, fixed [LUMI_LO, LUMI_HI).
    Each run has its own LB numbering, hence its own CSV."""
    path = os.path.join(COATTO_DIR, f"lumi_{run}.csv")
    result = {}
    with open(path) as f:
        next(f)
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

def make_histograms(tag):
    nbins = np.array([N_SECTORS, N_LAYERS, N_MMFE8, N_LUMI_BINS], dtype=np.int32)
    xlo   = np.array([0.0,       1.0,      0.0,     0.0],         dtype=np.float64)
    xhi   = np.array([32.0,      9.0,      float(N_MMFE8), float(N_LUMI_BINS)], dtype=np.float64)

    nbins_hits = np.array([N_SECTORS, N_LAYERS, N_MMFE8, N_BC_SLOT, N_LUMI_BINS], dtype=np.int32)
    xlo_hits   = np.array([0.0,       1.0,      0.0,     -5.5,      0.0],         dtype=np.float64)
    xhi_hits   = np.array([32.0,      9.0,      float(N_MMFE8), 5.5, float(N_LUMI_BINS)], dtype=np.float64)
    h_hits = ROOT.THnI("h_signal_hits",
                       f"Signal ART hit occupancy, raw (not background-subtracted), "
                       f"per (MMFE8,relBCID) cell (Runs {tag});Sector;Layer;MMFE8;relBCID;Lumi bin",
                       5, nbins_hits, xlo_hits, xhi_hits)
    h_trials = ROOT.THnI("h_signal_trials",
                         f"Muon-crossed-MMFE8 trials (Runs {tag});Sector;Layer;MMFE8;Lumi bin",
                         4, nbins, xlo, xhi)

    h_relbcid = ROOT.TH1I("h_signal_relbcid",
                          f"relBCID of every in-time signal hit (Runs {tag});relBCID;Hits",
                          11, -5.5, 5.5)
    h_dist_from_track = ROOT.TH1I(
        "h_signal_dist_from_track",
        f"ART channel - track-state channel, signed, MMFE8-wide (Runs {tag});Strip pitches;Hits",
        2 * (CH_PER_MMFE8 - 1) + 1, -(CH_PER_MMFE8 - 0.5), CH_PER_MMFE8 - 0.5)

    h_relbcid_vs_dist = ROOT.TH2I(
        "h_signal_relbcid_vs_dist",
        f"relBCID vs ART channel - track-state channel, signed (Runs {tag});"
        f"relBCID;Strip pitches;Hits",
        11, -5.5, 5.5,
        2 * (CH_PER_MMFE8 - 1) + 1, -(CH_PER_MMFE8 - 0.5), CH_PER_MMFE8 - 0.5)

    nbins_bm = np.array([N_MMFE8, 11, 2 * (CH_PER_MMFE8 - 1) + 1], dtype=np.int32)
    xlo_bm   = np.array([0.0,     -5.5, -(CH_PER_MMFE8 - 0.5)],   dtype=np.float64)
    xhi_bm   = np.array([float(N_MMFE8), 5.5, CH_PER_MMFE8 - 0.5], dtype=np.float64)
    h_relbcid_vs_dist_by_mmfe8 = ROOT.THnI(
        "h_signal_relbcid_vs_dist_by_mmfe8",
        f"relBCID vs distance from track, per MMFE8, sector {EXCLUDED_SECTOR_HUMAN:+d} "
        f"excluded (Runs {tag});MMFE8;relBCID;Strip pitches",
        3, nbins_bm, xlo_bm, xhi_bm)

    return (h_hits, h_trials, h_relbcid, h_dist_from_track, h_relbcid_vs_dist,
            h_relbcid_vs_dist_by_mmfe8)


# ── Worker ───────────────────────────────────────────────────────────────────────

def worker(run, xrd_url, out_root):
    bin_map = build_lumi_bin_map(run)
    if not bin_map:
        sys.exit(f"ERROR: lumi_{run}.csv produced an empty bin map")

    (h_hits, h_trials, h_relbcid, h_dist_from_track, h_relbcid_vs_dist,
     h_relbcid_vs_dist_by_mmfe8) = make_histograms(run)

    hit_coord      = np.zeros(5, dtype=np.float64)
    trial_coord    = np.zeros(4, dtype=np.float64)
    bm_coord       = np.zeros(3, dtype=np.float64)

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

    n_entries        = tree.GetEntries()
    n_lumi_skip      = 0   # LB not in lumi CSV
    n_not_single_mu  = 0   # != 1 muon in event
    n_muon_cut       = 0   # muon fails author/pT/eta
    n_ambig_sector   = 0   # track states span != 1 sector
    n_sector_inactive = 0  # muon's sector absent / engines-failed / timed out
    n_used           = 0
    n_hits_filled    = 0
    n_trials_filled  = 0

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

        if int(entry.muons_author[0]) != 1:
            n_muon_cut += 1
            continue
        if float(entry.muons_pt[0]) <= MUON_PT_MIN:
            n_muon_cut += 1
            continue
        abs_eta = abs(float(entry.muons_eta[0]))
        if abs_eta < ETA_LO or abs_eta >= ETA_HI:
            n_muon_cut += 1
            continue

        # ── This muon's track states: collect sector(s) crossed + per-track-state
        #    (layer, mmtp_channel) for later MMFE8 lookup ──────────────────────────
        ts_mulink = entry.mmTrackState_MuonLink
        ts_staeta = entry.mmTrackState_stationEta
        ts_staidx = entry.mmTrackState_stationIndex
        ts_staphi = entry.mmTrackState_stationPhi
        ts_ch     = entry.mmTrackState_channel
        ts_mult   = entry.mmTrackState_multiplet
        ts_gap    = entry.mmTrackState_gas_gap

        mu_secs   = set()
        ts_layer_ch = []   # list of (layer, mmtp_channel) for valid track states

        for k in range(len(ts_mulink)):
            if int(ts_mulink[k]) != 0:
                continue
            sta_idx = _uc(ts_staidx[k])
            if sta_idx not in (55, 56):
                continue
            raw_eta = _signed(ts_staeta[k])
            if abs(raw_eta) not in (1, 2):
                continue
            sta_phi = _uc(ts_staphi[k])
            side    = 1 if raw_eta > 0 else -1
            sec_num = (sta_phi - 1) * 2 + (1 if sta_idx == 56 else 2)
            mu_secs.add(side * sec_num)

            layer = (_uc(ts_mult[k]) - 1) * 4 + _uc(ts_gap[k])
            if layer < 1 or layer > 8:
                continue
            mmtp_ch = track_state_mmtp_channel(ts_staeta[k], ts_ch[k])
            if mmtp_ch < 0 or mmtp_ch > 8191:
                continue
            ts_layer_ch.append((layer, mmtp_ch))

        if len(mu_secs) != 1:
            n_ambig_sector += 1
            continue
        muon_sector = next(iter(mu_secs))

        # (layer, mmfe8) -> the track state's own mmtp_channel in that MMFE8,
        # needed for h_signal_dist_from_track below.
        mmfe8_to_ts_channel = {(layer, mmtp_ch // CH_PER_MMFE8): mmtp_ch
                               for layer, mmtp_ch in ts_layer_ch}
        active_mmfe8 = set(mmfe8_to_ts_channel.keys())
        if not active_mmfe8:
            n_ambig_sector += 1
            continue

        # ── Locate this sector's MMTP entry this event; require active ──────────
        src = entry.MMTP_sourceID
        mod = entry.MMTP_moduleID
        tmo = entry.MMTP_l1a_timeout
        eng = entry.MMTP_l1a_engines

        i0 = None
        for i in range(len(src)):
            if get_sector(src[i], mod[i]) == muon_sector:
                i0 = i
                break
        if i0 is None:
            n_sector_inactive += 1
            continue
        if int(eng[i0]) == ENGINES_ALL_FAIL or int(tmo[i0]) == 0:
            n_sector_inactive += 1
            continue

        storage = human_to_storage(muon_sector)
        f_lumi  = float(lumi_bin)
        sector_excluded = (muon_sector == EXCLUDED_SECTOR_HUMAN)
        n_used += 1

        for (layer, mmfe8) in active_mmfe8:
            trial_coord[0] = float(storage); trial_coord[1] = float(layer)
            trial_coord[2] = float(mmfe8);   trial_coord[3] = f_lumi
            h_trials.Fill(trial_coord)
            n_trials_filled += 1

        art_ch   = entry.MMTP_art_channel[i0]
        art_lyr  = entry.MMTP_art_layer[i0]
        art_bc   = entry.MMTP_art_BCID[i0]
        ctr      = int(entry.MMTP_l1a_window_center[i0])
        n_hits   = min(len(art_ch), len(art_lyr), len(art_bc))

        for k in range(n_hits):
            rel = art_bcid_diff(int(art_bc[k]), ctr)
            if rel < BCID_LO or rel > BCID_HI:
                continue
            lyr = _uc(art_lyr[k])
            if lyr < 1 or lyr > 8:
                continue
            mmfe8 = int(art_ch[k]) // CH_PER_MMFE8
            if (lyr, mmfe8) not in active_mmfe8:
                continue

            hit_coord[0] = float(storage); hit_coord[1] = float(lyr)
            hit_coord[2] = float(mmfe8);   hit_coord[3] = float(rel)
            hit_coord[4] = f_lumi
            h_hits.Fill(hit_coord)
            n_hits_filled += 1

            h_relbcid.Fill(float(rel))
            ts_ch_here = mmfe8_to_ts_channel[(lyr, mmfe8)]
            dist = float(int(art_ch[k]) - ts_ch_here)
            h_dist_from_track.Fill(dist)
            h_relbcid_vs_dist.Fill(float(rel), dist)

            if not sector_excluded:
                bm_coord[0] = float(mmfe8); bm_coord[1] = float(rel); bm_coord[2] = dist
                h_relbcid_vs_dist_by_mmfe8.Fill(bm_coord)

    print(f"  {n_entries}/{n_entries} — run {run} — "
          f"lumi-skipped: {n_lumi_skip:,}  "
          f"not-single-muon: {n_not_single_mu:,}  "
          f"muon-cut: {n_muon_cut:,}  "
          f"ambiguous-sector: {n_ambig_sector:,}  "
          f"sector-inactive: {n_sector_inactive:,}  "
          f"used: {n_used:,}  "
          f"trials filled: {n_trials_filled:,}  "
          f"hits filled: {n_hits_filled:,}")
    f.Close()

    os.makedirs(os.path.dirname(os.path.abspath(out_root)), exist_ok=True)
    fout = ROOT.TFile(out_root, "RECREATE")
    h_hits.Write()
    h_trials.Write()
    h_relbcid.Write()
    h_dist_from_track.Write()
    h_relbcid_vs_dist.Write()
    h_relbcid_vs_dist_by_mmfe8.Write()
    fout.Close()
    print(f"Saved {out_root}")


# ── Merge (hadds partials from EVERY run, all funneled into one partial dir) ────

def merge(runs):
    tag = run_tag(runs)
    partial_dir = os.path.join(EOS_DATA_DIR, f"art_signal_mmfe8_partial_multirun_{tag}")
    merged_path = os.path.join(EOS_DATA_DIR, f"art_signal_mmfe8_multirun_{tag}.root")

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
            tmp = os.path.join(COATTO_DIR, f"_tmp_artsignal_mmfe8_multirun_{tag}_b{idx:03d}.root")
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
    partial_dir = os.path.join(EOS_DATA_DIR, f"art_signal_mmfe8_partial_multirun_{tag}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_art_signal_mmfe8_multirun_{tag}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"art_signal_vmm_mmfe8_multirun_{tag}_files.txt")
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
                    parts   = [p.strip() for p in line.split(",", 2)]
                    xrd_url = parts[1]
                    fname   = xrd_url.split("/")[-1]
                    file_idx = fname.split(".")[-2]
                    outfile  = os.path.join(partial_dir, f"art_signal_mmfe8_{run}{file_idx}.root")
                    fout.write(f"{xrd_url}, {outfile}, {run}\n")
                    n_jobs += 1
                    n_this_run += 1
            print(f"  run {run}: {n_this_run} files")

    script   = os.path.abspath(__file__)
    sub_path = os.path.join(COATTO_DIR, f"art_signal_vmm_mmfe8_multirun_{tag}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_art_signal_vmm_mmfe8_multirun.sh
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

    merged    = os.path.join(EOS_DATA_DIR, f"art_signal_mmfe8_multirun_{tag}.root")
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
