#!/usr/bin/env python3
"""
ART relative-BCID per VMM chip — histogram-saving pipeline.

Output ROOT file contains nine THnI histograms:
  h_vmm / h_hpcb / h_pcb         — 5-axis (sector, layer, comp, relBCID, lumi_bin)
  h_vmm_ts / h_hpcb_ts / h_pcb_ts — 4-axis (sector, layer, comp, lumi_bin) denominator
  h_vmm_num / h_hpcb_num / h_pcb_num — same 4-axis shape; numerator (cells with ≥1
      in-time ART hit, |relBCID|≤6).  Efficiency = h_*_num / h_*_ts.

Three modes:
  python3 art_bcid_vmm.py <run>                    generate HTCondor submit file
  python3 art_bcid_vmm.py <run> --worker \\
      --file <xrd_url> --out-root <path>            process one NTUP file (condor)
  python3 art_bcid_vmm.py <run> --merge             hadd all partial files

Fixed muon selection (hardcoded):
  muon_author == 1,  muon_pt > 20 GeV,  |muon_eta| in [1.3, 2.7)
  Run: data26_13p6TeV (run 517009)

For each qualifying muon track state (sector S, layer L, MMTP channel C):
  VMM  = C // 64   (0–127;  64 ch/VMM,   128 VMMs/layer)
  hPCB = C // 256  (0–31;  256 ch/hPCB,   32 hPCBs/layer)
  PCB  = C // 512  (0–15;  512 ch/PCB,    16 PCBs/layer)

ART hits in the same (sector, layer, electrical component) as any qualifying
muon are stored in three separate dense THnI histograms, one per coarse-graining
level.  Each histogram axes:
  0: sector_storage  [0, 32)   — A-side: storage=human−1; C-side: storage=15−human
  1: layer           [1,  9)   — (multiplet−1)×4 + gas_gap,  1..8
  2: component       [0,  N)   — VMM (N=128), hPCB (N=32), PCB (N=16)
  3: relBCID         [−6.5, 6.5)  — 13 integer-centered bins, −6..6
  4: lumi_bin        [0, 35)   — BIN_W=400 lumi units; fixed range 9000–23000

relBCID = art_bcid_diff(MMTP_art_BCID, MMTP_l1a_window_center).
Hits with |relBCID| > 6 are discarded.

Lumi binning: BIN_W = 400 lumi units, fixed range [9000, 23000) → 35 bins.
LBs absent from lumi_{run}.csv or with lumi outside [9000, 23000) → event skipped.

Channel convention assumed (to be confirmed by check_channel_convention.py):
  MMTP_art_channel        : 0-indexed, range [0, 8191]
  mmTrackState_channel    : 1-indexed, range [1, 5120] (|eta|=1)
                                              [1, 3072] (|eta|=2)
  MMTP channel from TS    : ts_ch − 1  [+ 5120 for |eta|=2]  → [0, 8191]
  VMM from TS or ART hit  : mmtp_ch // 64   (same formula for both)

Sector convention (identical to art_relBCID.py / accumulate_efficiency.C):
  human = sgn((sourceID>>16)==0x6b) × ((moduleID & 0xF) + 1)
  A-side: +1..+16  →  storage 0..15
  C-side: −1..−16  →  storage 16..31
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

# ── Physics cuts (hardcoded) ───────────────────────────────────────────────────
MUON_PT_MIN = 20.0
ETA_LO      = 1.3
ETA_HI      = 2.7

# ── relBCID window ─────────────────────────────────────────────────────────────
BCID_LO = -6
BCID_HI =  6
N_BCID  = 13   # integer values −6, −5, …, 6; bin edges at ±0.5

# ── Electronics geometry (channels 0-indexed, 0..8191 per layer per sector) ───
N_VMM  = 128   # 64 ch each
N_HPCB =  32   # 256 ch each (4 VMMs)
N_PCB  =  16   # 512 ch each (8 VMMs)

# ── Lumi binning ───────────────────────────────────────────────────────────────
BIN_W       = 400.0     # lumi units per bin
LUMI_LO     = 9000.0   # fixed lower edge (centralised across runs)
LUMI_HI     = 23000.0  # fixed upper edge; events outside are skipped
N_LUMI_BINS = 35        # = (LUMI_HI − LUMI_LO) / BIN_W

# ── Detector ───────────────────────────────────────────────────────────────────
N_SECTORS = 32
N_LAYERS  = 8


# ── Helpers (identical to art_relBCID.py) ──────────────────────────────────────

def _uc(c):
    return ord(c) if isinstance(c, str) else int(c)

def _sc(c):
    v = _uc(c)
    return v - 256 if v >= 128 else v

def art_bcid_diff(bcid1, bcid2, rollover=3564, rollover_art=2048):
    """EltxHelpers.h getARTBCIDDifference."""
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

def track_state_to_human_sector(eta_signed, stIdx, stPhi):
    """Returns human sector ±1..±16, or None if not in MM geometry."""
    eta_val = _sc(eta_signed)
    abs_eta = abs(eta_val)
    if abs_eta not in (1, 2):
        return None
    idx = _uc(stIdx)
    if idx < 55 or idx > 56:
        return None
    phi        = _uc(stPhi)
    side       = 1 if eta_val > 0 else -1
    sector_num = (phi - 1) * 2 + (1 if idx == 56 else 2)
    return side * sector_num

def track_state_mmtp_channel(eta_signed, ts_ch):
    """
    Convert 1-indexed offline strip to 0-indexed MMTP channel.
    |eta|=1: MMTP ch = ts_ch − 1           ∈ [0, 5119]
    |eta|=2: MMTP ch = ts_ch − 1 + 5120    ∈ [5120, 8191]
    """
    ch = int(ts_ch) - 1
    if abs(_sc(eta_signed)) == 2:
        ch += 5120
    return ch


# ── Lumi binning ───────────────────────────────────────────────────────────────

def build_lumi_bin_map(run):
    """
    Read lumi_{run}.csv → dict {lb_number: lumi_bin_index}.
    Fixed range [LUMI_LO, LUMI_HI) in BIN_W-wide bins.
    LBs with zero lumi, missing from the CSV, or outside [LUMI_LO, LUMI_HI) are excluded;
    events for those LBs are skipped.
    """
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


# ── Histogram factory ──────────────────────────────────────────────────────────

def make_histograms(run):
    """
    Return (h_vmm, h_hpcb, h_pcb,
            h_vmm_ts, h_hpcb_ts, h_pcb_ts,
            h_vmm_num, h_hpcb_num, h_pcb_num).

    h_vmm / h_hpcb / h_pcb        — 5-axis THnI: sector, layer, component, relBCID, lumi_bin
    h_vmm_ts / h_hpcb_ts / h_pcb_ts — 4-axis THnI: sector, layer, component, lumi_bin
        counts qualifying muon track states per cell (efficiency denominator).
    h_vmm_num / h_hpcb_num / h_pcb_num — same 4-axis shape as _ts
        counts cells with ≥1 in-time ART hit (|relBCID|≤6) per event (efficiency numerator).
    """
    art_specs = [
        ("h_vmm",  f"relBCID per VMM (Run {run})",      N_VMM,  0.0, float(N_VMM)),
        ("h_hpcb", f"relBCID per half-PCB (Run {run})", N_HPCB, 0.0, float(N_HPCB)),
        ("h_pcb",  f"relBCID per PCB (Run {run})",      N_PCB,  0.0, float(N_PCB)),
    ]
    art_hists = []
    for name, title, comp_n, comp_lo, comp_hi in art_specs:
        nbins = np.array([N_SECTORS, N_LAYERS, comp_n,   N_BCID,  N_LUMI_BINS], dtype=np.int32)
        xlo   = np.array([0.0,       1.0,      comp_lo, -6.5,     0.0],         dtype=np.float64)
        xhi   = np.array([32.0,      9.0,      comp_hi,  6.5,     float(N_LUMI_BINS)], dtype=np.float64)
        h = ROOT.THnI(name, title, 5, nbins, xlo, xhi)
        art_hists.append(h)

    ts_specs = [
        ("h_vmm_ts",  f"Track states per VMM (Run {run})",      N_VMM,  0.0, float(N_VMM)),
        ("h_hpcb_ts", f"Track states per half-PCB (Run {run})", N_HPCB, 0.0, float(N_HPCB)),
        ("h_pcb_ts",  f"Track states per PCB (Run {run})",      N_PCB,  0.0, float(N_PCB)),
    ]
    ts_hists = []
    for name, title, comp_n, comp_lo, comp_hi in ts_specs:
        nbins = np.array([N_SECTORS, N_LAYERS, comp_n,   N_LUMI_BINS], dtype=np.int32)
        xlo   = np.array([0.0,       1.0,      comp_lo,  0.0],         dtype=np.float64)
        xhi   = np.array([32.0,      9.0,      comp_hi,  float(N_LUMI_BINS)], dtype=np.float64)
        h = ROOT.THnI(name, title, 4, nbins, xlo, xhi)
        ts_hists.append(h)

    num_specs = [
        ("h_vmm_num",  f"ART-hit numerator per VMM (Run {run})",      N_VMM,  0.0, float(N_VMM)),
        ("h_hpcb_num", f"ART-hit numerator per half-PCB (Run {run})", N_HPCB, 0.0, float(N_HPCB)),
        ("h_pcb_num",  f"ART-hit numerator per PCB (Run {run})",      N_PCB,  0.0, float(N_PCB)),
    ]
    num_hists = []
    for name, title, comp_n, comp_lo, comp_hi in num_specs:
        nbins = np.array([N_SECTORS, N_LAYERS, comp_n,   N_LUMI_BINS], dtype=np.int32)
        xlo   = np.array([0.0,       1.0,      comp_lo,  0.0],         dtype=np.float64)
        xhi   = np.array([32.0,      9.0,      comp_hi,  float(N_LUMI_BINS)], dtype=np.float64)
        h = ROOT.THnI(name, title, 4, nbins, xlo, xhi)
        num_hists.append(h)

    return art_hists + ts_hists + num_hists   # h_vmm, h_hpcb, h_pcb, h_vmm_ts, h_hpcb_ts, h_pcb_ts, h_vmm_num, h_hpcb_num, h_pcb_num


# ── Worker ─────────────────────────────────────────────────────────────────────

def worker(run, xrd_url, out_root):
    """Process one NTUP file and save three THnI histograms to out_root."""

    bin_map = build_lumi_bin_map(run)
    if not bin_map:
        sys.exit(f"ERROR: lumi_{run}.csv produced an empty bin map")

    (h_vmm, h_hpcb, h_pcb,
     h_vmm_ts, h_hpcb_ts, h_pcb_ts,
     h_vmm_num, h_hpcb_num, h_pcb_num) = make_histograms(run)

    # Pre-allocated Fill coordinate arrays (reused every hit to avoid GC pressure)
    cv  = np.zeros(5, dtype=np.float64)   # ART hit: vmm
    ch  = np.zeros(5, dtype=np.float64)   # ART hit: hpcb
    cp  = np.zeros(5, dtype=np.float64)   # ART hit: pcb
    cvt = np.zeros(4, dtype=np.float64)   # track state: vmm
    cht = np.zeros(4, dtype=np.float64)   # track state: hpcb
    cpt = np.zeros(4, dtype=np.float64)   # track state: pcb

    # ── Open file ─────────────────────────────────────────────────────────────
    f = ROOT.TFile.Open(xrd_url)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open {xrd_url}")
    tree = f.Get("BasicTesterTree")
    if not tree:
        sys.exit("ERROR: BasicTesterTree not found")

    tree.SetBranchStatus("*", 0)
    for br in ("lbNumber",
               "MMTP_sourceID", "MMTP_moduleID",
               "MMTP_art_BCID", "MMTP_l1a_window_center",
               "MMTP_art_channel", "MMTP_art_layer",
               "mmTrackState_stationEta", "mmTrackState_stationIndex",
               "mmTrackState_stationPhi", "mmTrackState_MuonLink",
               "mmTrackState_channel", "mmTrackState_multiplet",
               "mmTrackState_gas_gap",
               "muons_pt", "muons_eta", "muons_author"):
        tree.SetBranchStatus(br, 1)

    n_entries     = tree.GetEntries()
    n_vmm_filled  = 0
    n_lumi_skip   = 0   # events skipped because LB not in lumi CSV
    n_no_muon     = 0   # events with qualifying LB but no qualifying muon

    # ── Event loop ────────────────────────────────────────────────────────────
    for iev, entry in enumerate(tree):
        if iev % 10000 == 0:
            print(f"  {iev}/{n_entries}", end="\r", flush=True)

        # Lumi bin for this event — skip if LB not in physics data
        lb       = int(entry.lbNumber)
        lumi_bin = bin_map.get(lb)
        if lumi_bin is None:
            n_lumi_skip += 1
            continue

        # ── Build active (sector_storage, layer, component) sets ───────────
        # Each set contains unique triplets from qualifying muon track states.
        # Using a set guarantees each (sector, layer, component) is counted
        # once even if multiple muons fall in the same chip.
        active_vmm  = set()
        active_hpcb = set()
        active_pcb  = set()

        ts_eta  = entry.mmTrackState_stationEta
        ts_idx  = entry.mmTrackState_stationIndex
        ts_phi  = entry.mmTrackState_stationPhi
        ts_link = entry.mmTrackState_MuonLink
        ts_ch   = entry.mmTrackState_channel
        ts_mult = entry.mmTrackState_multiplet
        ts_gap  = entry.mmTrackState_gas_gap
        mu_pt   = entry.muons_pt
        mu_eta  = entry.muons_eta
        mu_auth = entry.muons_author

        for k in range(len(ts_eta)):
            human_sec = track_state_to_human_sector(ts_eta[k], ts_idx[k], ts_phi[k])
            if human_sec is None:
                continue

            # Muon quality cuts
            mu = int(ts_link[k])
            if mu < 0 or mu >= len(mu_pt):
                continue
            if int(mu_auth[mu]) != 1:
                continue
            if float(mu_pt[mu]) <= MUON_PT_MIN:
                continue
            abs_eta = abs(float(mu_eta[mu]))
            if abs_eta < ETA_LO or abs_eta >= ETA_HI:
                continue

            # Track-state layer (1–8)
            layer = (_uc(ts_mult[k]) - 1) * 4 + _uc(ts_gap[k])
            if layer < 1 or layer > 8:
                continue

            # Track-state MMTP channel → electronics component
            mmtp_ch = track_state_mmtp_channel(ts_eta[k], ts_ch[k])
            if mmtp_ch < 0 or mmtp_ch > 8191:
                continue

            storage = human_to_storage(human_sec)
            active_vmm.add( (storage, layer, mmtp_ch // 64))
            active_hpcb.add((storage, layer, mmtp_ch // 256))
            active_pcb.add( (storage, layer, mmtp_ch // 512))

        if not active_vmm:
            n_no_muon += 1
            continue   # no qualifying muons in this event

        f_lumi = float(lumi_bin)

        # ── Fill track-state count histograms ─────────────────────────────────
        for (storage, layer, comp) in active_vmm:
            cvt[0] = float(storage); cvt[1] = float(layer)
            cvt[2] = float(comp);    cvt[3] = f_lumi
            h_vmm_ts.Fill(cvt)

        for (storage, layer, comp) in active_hpcb:
            cht[0] = float(storage); cht[1] = float(layer)
            cht[2] = float(comp);    cht[3] = f_lumi
            h_hpcb_ts.Fill(cht)

        for (storage, layer, comp) in active_pcb:
            cpt[0] = float(storage); cpt[1] = float(layer)
            cpt[2] = float(comp);    cpt[3] = f_lumi
            h_pcb_ts.Fill(cpt)

        # Cells that received ≥1 in-time ART hit this event — filled into _num hists after the loop
        art_matched_vmm  = set()
        art_matched_hpcb = set()
        art_matched_pcb  = set()

        # ── ART hit loop ──────────────────────────────────────────────────────
        src      = entry.MMTP_sourceID
        mod      = entry.MMTP_moduleID
        bcids    = entry.MMTP_art_BCID
        ctrs     = entry.MMTP_l1a_window_center
        art_chs  = entry.MMTP_art_channel
        art_lyrs = entry.MMTP_art_layer
        n_mmtp   = len(src)


        for s in range(n_mmtp):
            sector  = get_sector(src[s], mod[s])
            storage = human_to_storage(sector)
            ctr     = int(ctrs[s])

            inner_bcids = bcids[s]
            inner_chs   = art_chs[s]
            inner_lyrs  = art_lyrs[s]
            n_hits = min(len(inner_bcids), len(inner_chs), len(inner_lyrs))

            for k in range(n_hits):
                art_ch  = int(inner_chs[k])
                art_lyr = _uc(inner_lyrs[k])

                rel = art_bcid_diff(int(inner_bcids[k]), ctr)
                if rel < BCID_LO or rel > BCID_HI:
                    continue

                f_storage = float(storage)
                f_lyr     = float(art_lyr)
                f_rel     = float(rel)

                if (storage, art_lyr, art_ch // 64) in active_vmm:
                    cv[0] = f_storage;  cv[1] = f_lyr
                    cv[2] = float(art_ch // 64)
                    cv[3] = f_rel;      cv[4] = f_lumi
                    h_vmm.Fill(cv)
                    n_vmm_filled += 1
                    art_matched_vmm.add((storage, art_lyr, art_ch // 64))

                if (storage, art_lyr, art_ch // 256) in active_hpcb:
                    ch[0] = f_storage;  ch[1] = f_lyr
                    ch[2] = float(art_ch // 256)
                    ch[3] = f_rel;      ch[4] = f_lumi
                    h_hpcb.Fill(ch)
                    art_matched_hpcb.add((storage, art_lyr, art_ch // 256))

                if (storage, art_lyr, art_ch // 512) in active_pcb:
                    cp[0] = f_storage;  cp[1] = f_lyr
                    cp[2] = float(art_ch // 512)
                    cp[3] = f_rel;      cp[4] = f_lumi
                    h_pcb.Fill(cp)
                    art_matched_pcb.add((storage, art_lyr, art_ch // 512))

        # ── Fill efficiency numerator histograms (once per matched cell per event) ──
        for (storage, layer, comp) in art_matched_vmm:
            cvt[0] = float(storage); cvt[1] = float(layer)
            cvt[2] = float(comp);    cvt[3] = f_lumi
            h_vmm_num.Fill(cvt)

        for (storage, layer, comp) in art_matched_hpcb:
            cht[0] = float(storage); cht[1] = float(layer)
            cht[2] = float(comp);    cht[3] = f_lumi
            h_hpcb_num.Fill(cht)

        for (storage, layer, comp) in art_matched_pcb:
            cpt[0] = float(storage); cpt[1] = float(layer)
            cpt[2] = float(comp);    cpt[3] = f_lumi
            h_pcb_num.Fill(cpt)

    n_active = n_entries - n_lumi_skip - n_no_muon
    print(f"  {n_entries}/{n_entries} — "
          f"lumi-skipped: {n_lumi_skip:,}  "
          f"no-muon: {n_no_muon:,}  "
          f"active: {n_active:,}  "
          f"VMM hits filled: {n_vmm_filled:,}")
    f.Close()

    # ── Save ─────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(out_root)), exist_ok=True)
    fout = ROOT.TFile(out_root, "RECREATE")
    h_vmm.Write()
    h_hpcb.Write()
    h_pcb.Write()
    h_vmm_ts.Write()
    h_hpcb_ts.Write()
    h_pcb_ts.Write()
    h_vmm_num.Write()
    h_hpcb_num.Write()
    h_pcb_num.Write()
    fout.Close()
    print(f"Saved {out_root}")


# ── Merge ──────────────────────────────────────────────────────────────────────

def merge(run):
    partial_dir = os.path.join(EOS_DATA_DIR, f"art_vmm_partial_{run}")
    merged_path = os.path.join(EOS_DATA_DIR, f"art_vmm_{run}.root")

    partials = sorted(
        os.path.join(partial_dir, fn)
        for fn in os.listdir(partial_dir)
        if fn.endswith(".root")
    )
    if not partials:
        sys.exit(f"ERROR: no partial ROOT files in {partial_dir}")

    print(f"Merging {len(partials)} partial files → {merged_path} …")

    # Use TFileMerger in-process (same ROOT as the caller) to avoid the
    # subprocess hadd losing its EOS XRootD session after ~50 files.
    # Batch into groups of BATCH_SIZE; intermediate files land on AFS (stable).
    BATCH_SIZE = 15
    batches = [partials[i:i + BATCH_SIZE]
               for i in range(0, len(partials), BATCH_SIZE)]

    if len(batches) == 1:
        _tfilemerge(partials, merged_path)
    else:
        tmp_paths = []
        for idx, batch in enumerate(batches):
            tmp = os.path.join(COATTO_DIR,
                               f"_tmp_artvm_{run}_b{idx:03d}.root")
            print(f"  Batch {idx + 1}/{len(batches)}: "
                  f"{len(batch)} files → {os.path.basename(tmp)}", flush=True)
            _tfilemerge(batch, tmp)
            tmp_paths.append(tmp)
        print(f"  Final pass: {len(tmp_paths)} batches → {merged_path}",
              flush=True)
        _tfilemerge(tmp_paths, merged_path)
        for tmp in tmp_paths:
            os.remove(tmp)

    print("Done.")


def _tfilemerge(inputs, output):
    """Merge ROOT files using TFileMerger (in-process, no subprocess)."""
    merger = ROOT.TFileMerger(False, False)
    merger.SetFastMethod(True)
    if not merger.OutputFile(output, "RECREATE"):
        sys.exit(f"ERROR: TFileMerger cannot create {output}")
    for path in inputs:
        if not merger.AddFile(path, False):   # False = don't open yet
            sys.exit(f"ERROR: TFileMerger cannot add {path}")
    if not merger.Merge():
        sys.exit("ERROR: TFileMerger::Merge() failed")


# ── Submit generation ──────────────────────────────────────────────────────────

def generate_submit(run):
    src_txt = os.path.join(COATTO_DIR, f"efficiency_{run}_files.txt")
    if not os.path.exists(src_txt):
        sys.exit(f"ERROR: efficiency_{run}_files.txt not found — "
                 f"run 'python3 make_efficiency_submit.py {run}' first.")

    partial_dir = os.path.join(EOS_DATA_DIR, f"art_vmm_partial_{run}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_art_vmm_{run}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"art_bcid_vmm_{run}_files.txt")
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
            outfile  = os.path.join(partial_dir,
                                    f"art_vmm_{run}{file_idx}.root")
            fout.write(f"{xrd_url}, {outfile}\n")
            n_jobs += 1

    script   = os.path.abspath(__file__)
    sub_path = os.path.join(COATTO_DIR, f"art_bcid_vmm_{run}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_art_bcid_vmm.sh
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

    merged    = os.path.join(EOS_DATA_DIR, f"art_vmm_{run}.root")
    merge_cmd = f"python3 {script} {run} --merge"
    print(f"Jobs        : {n_jobs}")
    print(f"Submit file : {sub_path}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Merge with  : {merge_cmd}")
    print(f"Merged ROOT : {merged}  (written by --merge)")


# ── Main ───────────────────────────────────────────────────────────────────────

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
