#!/usr/bin/env python3
"""
Diagnostic (not part of the main pipeline): empirically quantifies how much
toy_mc.py's per-muon-independent resampling scheme undercounts the TRUE
aggregate parameter-uncertainty variance, by measuring how often DIFFERENT
muons landing in the SAME (eta, phi) bin cross the SAME VMM.

Background: toy_mc.py resamples p ~ Normal(p_hat_v, sigma_v) independently
for each muon, to fold Stage-1's own estimation uncertainty into the
simulated score. This is exact when a bin's muons never reuse the same
VMM, but undercounts the added variance when they do -- a VMM used by c_v
distinct muons in a bin contributes ~c_v^2*sigma_v^2 to the TRUE variance
(shared draw, every one of those muons moves together if the true
efficiency differs from our estimate) but only ~c_v*sigma_v^2 under
independent-per-muon resampling (see the design discussion this script
codifies). This script measures, per (eta,phi) bin, the actual c_v
distribution among REAL muons and reports the ratio of the two predictions
-- i.e. how much of a problem this really is for the real dataset, rather
than reasoning about it in the abstract.

Same event/muon/track-state selection as toy_mc.py's worker() (lumi-bin
filter via --lumi-bins, quality cuts). Runs as a Condor job like the rest of
the pipeline (xrootd NTUP reads over many files are too slow/flaky to do
interactively from an AFS session):

  python3 diag_vmm_reuse_variance.py <muon_run>
      → generate HTCondor submit file (collects raw per-muon VMM lists,
        no efficiency source needed yet -- that's applied at --analyze time)
  python3 diag_vmm_reuse_variance.py <muon_run> --worker --file <xrd_url> --out-root <path>
      → process one NTUP file (called by Condor)
  python3 diag_vmm_reuse_variance.py <muon_run> --merge
      → merge all partial ROOT files into one
  python3 diag_vmm_reuse_variance.py <muon_run> --analyze --muons-path <merged path> \\
      [--run <eff_run> --lumi-bins ...] [--toy-eff-path PATH]
      → fast local step: load the efficiency source, read the merged muon
        list, compute ratio grids and plots

For each (eta, phi) bin (SAME 28x80 grid as plot_toy_mc.py):
  M          = number of distinct qualifying muons in the bin
  c_v        = how many of those M muons cross VMM v, for each v that's
               crossed by at least one of them
  per_muon   = sum_v c_v   * sigma_v^2 / M^2   (what toy_mc.py's resampling
                                                 scheme actually captures)
  rigorous   = sum_v c_v^2 * sigma_v^2 / M^2   (the true added variance,
                                                 shared-draw-per-VMM)
  ratio      = rigorous / per_muon  (>=1 always; how much of an
                                      underestimate toy_mc.py's approach is,
                                      for THIS bin's real muon population)

Produces:
  ratio_heatmap_Aside.png / _Cside.png  -- 2D (eta,phi) map of the ratio
  usage_count_hist.png                  -- histogram of c_v across all
                                            (bin, VMM) combinations, to see
                                            how common VMM-reuse actually is
  printed summary: mean/median/max ratio, fraction of bins with ratio > 1.5/2/5
"""

import argparse
import os
import sys
from array import array

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import ROOT
ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

import toy_mc as tm
import plot_toy_mc as ptm

COATTO_DIR   = tm.COATTO_DIR
CONDOR_DIR   = os.path.join(os.path.dirname(COATTO_DIR), "condor")
EOS_DATA_DIR = tm.EOS_DATA_DIR

N_ETA_BINS, N_PHI_BINS = ptm.N_ETA_BINS, ptm.N_PHI_BINS
ETA_LO, ETA_HI = ptm.ETA_LO, ptm.ETA_HI

MAX_VMM_PER_MUON = 20   # a muon has at most 16 track states -- generous cap


def setup_style():
    mpl.rcParams.update({
        "font.family":        "serif",
        "font.serif":         ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset":   "stix",
        "font.size":          11,
        "axes.titlesize":     11,
        "axes.labelsize":     10,
        "axes.grid":          True,
        "grid.alpha":         0.35,
        "grid.linestyle":     "--",
        "grid.linewidth":     0.6,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "figure.facecolor":   "white",
    })


# ── Collection (Condor worker) ────────────────────────────────────────────────

def worker(muon_run, xrd_url, out_root, lumi_bins_set):
    lumi_bin_map = tm.build_lumi_bin_map(muon_run)
    muons_out = []

    f = ROOT.TFile.Open(xrd_url)
    if not f or f.IsZombie():
        print(f"  WARNING: cannot open {xrd_url}, skipping")
    else:
        tree = f.Get("BasicTesterTree")
        if not tree:
            print(f"  WARNING: no BasicTesterTree in {xrd_url}, skipping")
            f.Close()
        else:
            tree.SetBranchStatus("*", 0)
            for br in ("lbNumber",
                       "mmTrackState_stationEta", "mmTrackState_stationIndex",
                       "mmTrackState_stationPhi", "mmTrackState_MuonLink",
                       "mmTrackState_channel", "mmTrackState_multiplet",
                       "mmTrackState_gas_gap",
                       "muons_pt", "muons_eta", "muons_phi", "muons_author"):
                tree.SetBranchStatus(br, 1)

            for entry in tree:
                lb = int(entry.lbNumber)
                lumi_bin = lumi_bin_map.get(lb)
                if lumi_bin is None or lumi_bin not in lumi_bins_set:
                    continue

                mu_pt, mu_eta, mu_phi, mu_auth = (entry.muons_pt, entry.muons_eta,
                                                  entry.muons_phi, entry.muons_author)
                n_muons = len(mu_pt)

                ts_eta, ts_idx, ts_phi = (entry.mmTrackState_stationEta,
                                          entry.mmTrackState_stationIndex,
                                          entry.mmTrackState_stationPhi)
                ts_link, ts_ch = entry.mmTrackState_MuonLink, entry.mmTrackState_channel
                ts_mult, ts_gap = entry.mmTrackState_multiplet, entry.mmTrackState_gas_gap

                muon_vmms = [set() for _ in range(n_muons)]
                for k in range(len(ts_eta)):
                    human_sec = tm.track_state_to_human_sector(ts_eta[k], ts_idx[k], ts_phi[k])
                    if human_sec is None:
                        continue
                    mu = int(ts_link[k])
                    if mu < 0 or mu >= n_muons:
                        continue
                    layer = (tm._uc(ts_mult[k]) - 1) * 4 + tm._uc(ts_gap[k])
                    if layer < 1 or layer > 8:
                        continue
                    mmtp_ch = tm.track_state_mmtp_channel(ts_eta[k], ts_ch[k])
                    if mmtp_ch < 0 or mmtp_ch > 8191:
                        continue
                    storage = tm.human_to_storage(human_sec)
                    muon_vmms[mu].add((storage, layer, mmtp_ch // 64))

                for mu in range(n_muons):
                    if int(mu_auth[mu]) != 1:
                        continue
                    if float(mu_pt[mu]) <= tm.MUON_PT_MIN:
                        continue
                    abs_eta = abs(float(mu_eta[mu]))
                    if abs_eta < tm.ETA_LO or abs_eta >= tm.ETA_HI:
                        continue
                    vmm_list = list(muon_vmms[mu])
                    if not vmm_list:
                        continue
                    muons_out.append((float(mu_eta[mu]), float(mu_phi[mu]), vmm_list))

            f.Close()

    print(f"Collected {len(muons_out):,} qualifying muons", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_root)), exist_ok=True)
    fout = ROOT.TFile(out_root, "RECREATE")
    tree_out = ROOT.TTree("muons", "Per-muon (eta,phi,VMM list) for VMM-reuse diagnostic")
    b_eta   = array('f', [0.])
    b_phi   = array('f', [0.])
    b_n_vmm = array('H', [0])
    b_sector = array('h', [0] * MAX_VMM_PER_MUON)
    b_layer  = array('h', [0] * MAX_VMM_PER_MUON)
    b_vmm    = array('h', [0] * MAX_VMM_PER_MUON)
    tree_out.Branch("eta", b_eta, "eta/F")
    tree_out.Branch("phi", b_phi, "phi/F")
    tree_out.Branch("n_vmm", b_n_vmm, "n_vmm/s")
    tree_out.Branch("vmm_sector", b_sector, "vmm_sector[n_vmm]/S")
    tree_out.Branch("vmm_layer",  b_layer,  "vmm_layer[n_vmm]/S")
    tree_out.Branch("vmm_vmm",    b_vmm,    "vmm_vmm[n_vmm]/S")

    n_truncated = 0
    for eta, phi, vmm_list in muons_out:
        b_eta[0] = eta
        b_phi[0] = phi
        n = min(len(vmm_list), MAX_VMM_PER_MUON)
        if len(vmm_list) > MAX_VMM_PER_MUON:
            n_truncated += 1
        b_n_vmm[0] = n
        for i in range(n):
            s, l, v = vmm_list[i]
            b_sector[i], b_layer[i], b_vmm[i] = s, l, v
        tree_out.Fill()

    if n_truncated:
        print(f"WARNING: {n_truncated} muons had > {MAX_VMM_PER_MUON} VMMs, truncated")

    fout.cd()
    tree_out.Write()
    fout.Close()
    print(f"Saved {out_root}")


def merge(muon_run, out_tag=None):
    tag = out_tag or str(muon_run)
    partial_dir = os.path.join(EOS_DATA_DIR, f"diag_vmm_reuse_partial_{tag}")
    merged_path = os.path.join(EOS_DATA_DIR, f"diag_vmm_reuse_{tag}.root")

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


def generate_submit(muon_run, lumi_bins_str, out_tag=None):
    src_txt = os.path.join(COATTO_DIR, f"art_bcid_vmm_{muon_run}_files.txt")
    if not os.path.exists(src_txt):
        sys.exit(f"ERROR: art_bcid_vmm_{muon_run}_files.txt not found — "
                 f"run 'python3 art_bcid_vmm.py {muon_run}' first.")

    tag = out_tag or str(muon_run)
    partial_dir = os.path.join(EOS_DATA_DIR, f"diag_vmm_reuse_partial_{tag}")
    log_dir     = os.path.join(COATTO_DIR,   f"logs_diag_vmm_reuse_{tag}")
    os.makedirs(partial_dir, exist_ok=True)
    os.makedirs(log_dir,     exist_ok=True)

    files_txt = os.path.join(COATTO_DIR, f"diag_vmm_reuse_{tag}_files.txt")
    n_jobs = 0
    with open(src_txt) as fin, open(files_txt, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            xrd_url  = line.split(",")[0].strip()
            fname    = xrd_url.split("/")[-1]
            file_idx = fname.split(".")[-2]
            outfile  = os.path.join(partial_dir, f"diag_vmm_reuse_{tag}{file_idx}.root")
            fout.write(f"{xrd_url}, {outfile}\n")
            n_jobs += 1

    script   = os.path.abspath(__file__)
    sub_path = os.path.join(COATTO_DIR, f"diag_vmm_reuse_{tag}.sub")
    with open(sub_path, "w") as f:
        f.write(f"""\
executable        = {CONDOR_DIR}/run_diag_vmm_reuse.sh
arguments         = $(xrd_url) $(outfile) {muon_run} {lumi_bins_str}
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

    merged    = os.path.join(EOS_DATA_DIR, f"diag_vmm_reuse_{tag}.root")
    merge_cmd = f"python3 {script} {muon_run} --merge" + (f" --out-tag {tag}" if out_tag else "")
    print(f"Jobs        : {n_jobs}")
    print(f"Submit file : {sub_path}")
    print(f"Muon run    : {muon_run}")
    print(f"Lumi bins   : {lumi_bins_str}")
    print(f"Submit with : condor_submit {sub_path}")
    print(f"Merge with  : {merge_cmd}")
    print(f"Merged ROOT : {merged}  (written by --merge)")
    print(f"Analyze with: python3 {script} {muon_run} --analyze --muons-path {merged} "
          f"[--run <eff_run> --lumi-bins {lumi_bins_str} | --toy-eff-path PATH]")


# ── Analysis (fast, local) ─────────────────────────────────────────────────────

def read_muons_tree(muons_path):
    """Reads the merged 'muons' tree back into the (eta, phi, vmm_list) list
    format compute_ratio_grid expects."""
    f = ROOT.TFile.Open(muons_path)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open {muons_path}")
    tree = f.Get("muons")
    if not tree:
        sys.exit("ERROR: 'muons' tree not found")

    muons = []
    for entry in tree:
        n = int(entry.n_vmm)
        vmm_list = [(int(entry.vmm_sector[i]), int(entry.vmm_layer[i]), int(entry.vmm_vmm[i]))
                    for i in range(n)]
        muons.append((float(entry.eta), float(entry.phi), vmm_list))
    f.Close()
    return muons


def compute_ratio_grid(muons, eff_map, eta_edges, phi_edges):
    n_eta, n_phi = len(eta_edges) - 1, len(phi_edges) - 1
    per_muon_grid  = np.zeros((n_eta, n_phi))
    rigorous_grid  = np.zeros((n_eta, n_phi))
    count_grid     = np.zeros((n_eta, n_phi), dtype=np.int64)
    usage_counts   = []   # c_v across all (bin, VMM) combos, for the histogram

    etas = np.array([m[0] for m in muons])
    phis = np.array([m[1] for m in muons])
    ei = np.digitize(etas, eta_edges) - 1
    pi = np.digitize(phis, phi_edges) - 1

    by_bin = {}
    for idx, (eta, phi, vmm_list) in enumerate(muons):
        e, p = ei[idx], pi[idx]
        if e < 0 or e >= n_eta or p < 0 or p >= n_phi:
            continue
        by_bin.setdefault((e, p), []).append(vmm_list)

    for (e, p), vmm_lists in by_bin.items():
        M = len(vmm_lists)
        count_grid[e, p] = M
        if M == 0:
            continue
        vmm_usage = {}
        for vmm_list in vmm_lists:
            for key in vmm_list:
                vmm_usage[key] = vmm_usage.get(key, 0) + 1

        per_muon_sum = 0.0
        rigorous_sum = 0.0
        for key, c_v in vmm_usage.items():
            _, sigma_v = eff_map.get(key, (0.0, 0.0))
            per_muon_sum += c_v * sigma_v ** 2
            rigorous_sum += (c_v ** 2) * sigma_v ** 2
            usage_counts.append(c_v)

        per_muon_grid[e, p] = per_muon_sum / (M ** 2)
        rigorous_grid[e, p] = rigorous_sum / (M ** 2)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_grid = np.where((count_grid > 0) & (per_muon_grid > 0),
                              rigorous_grid / np.where(per_muon_grid > 0, per_muon_grid, 1.0),
                              np.nan)
    return ratio_grid, count_grid, np.array(usage_counts)


def plot_ratio_heatmap(ratio_grid, eta_edges, phi_edges, title, out_path):
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("lightgrey")
    fig, ax = plt.subplots(figsize=(14, 5))
    finite = ratio_grid[np.isfinite(ratio_grid)]
    vmax = float(np.percentile(finite, 98)) if finite.size else 2.0
    mesh = ax.pcolormesh(phi_edges, eta_edges, np.ma.masked_invalid(ratio_grid),
                         cmap=cmap, vmin=1.0, vmax=max(vmax, 1.01), shading="flat")
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("rigorous / per-muon variance ratio", fontsize=12)
    ax.set_xlabel(r"$\varphi$", fontsize=13)
    ax.set_ylabel(r"$\eta$", fontsize=13)
    ax.set_title(title, fontsize=13, pad=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def analyze(muon_run, muons_path, eff_map, out_dir):
    muons = read_muons_tree(muons_path)
    print(f"Read {len(muons):,} qualifying muons from {muons_path}")

    setup_style()
    phi_edges     = np.linspace(-np.pi,  np.pi,  N_PHI_BINS + 1)
    eta_edges_pos = np.linspace( ETA_LO,  ETA_HI, N_ETA_BINS + 1)
    eta_edges_neg = np.linspace(-ETA_HI, -ETA_LO, N_ETA_BINS + 1)

    pos_muons = [m for m in muons if m[0] > 0]
    neg_muons = [m for m in muons if m[0] < 0]

    out_dir = os.path.join(out_dir, str(muon_run))
    os.makedirs(out_dir, exist_ok=True)

    all_usage = []
    for label, side_muons, eta_edges, fname in [
        ("A-side", pos_muons, eta_edges_pos, "ratio_heatmap_Aside.png"),
        ("C-side", neg_muons, eta_edges_neg, "ratio_heatmap_Cside.png"),
    ]:
        if not side_muons:
            print(f"  {label}: no muons, skipping")
            continue
        ratio_grid, count_grid, usage_counts = compute_ratio_grid(
            side_muons, eff_map, eta_edges, phi_edges)
        all_usage.append(usage_counts)

        finite = ratio_grid[np.isfinite(ratio_grid)]
        if finite.size:
            print(f"\n{label}: {len(side_muons):,} muons, {int((count_grid>0).sum())} populated bins")
            print(f"  ratio  mean={np.mean(finite):.2f}  median={np.median(finite):.2f}  max={np.max(finite):.2f}")
            for thresh in (1.5, 2.0, 5.0):
                frac = 100.0 * (finite > thresh).sum() / finite.size
                print(f"  fraction of bins with ratio > {thresh}: {frac:.1f}%")

        plot_ratio_heatmap(ratio_grid, eta_edges, phi_edges,
                           f"Rigorous/per-muon variance ratio — {label}, run {muon_run}",
                           os.path.join(out_dir, fname))

    usage_all = np.concatenate(all_usage) if all_usage else np.array([])
    if usage_all.size:
        fig, ax = plt.subplots(figsize=(8, 6))
        max_c = int(usage_all.max())
        ax.hist(usage_all, bins=np.arange(0.5, max_c + 1.5, 1), color="#2166ac", alpha=0.85, edgecolor="white")
        ax.set_xlabel("c_v: number of distinct muons in a bin sharing one VMM", labelpad=4)
        ax.set_ylabel("Count (bin, VMM) combinations", labelpad=4)
        ax.set_title(f"VMM-reuse-within-bin distribution — run {muon_run}", pad=10)
        ax.set_yscale("log")
        fig.tight_layout()
        out_path = os.path.join(out_dir, "usage_count_hist.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")
        print(f"\nOverall: mean c_v = {usage_all.mean():.2f}, "
              f"fraction with c_v==1 (no sharing) = {100*(usage_all==1).mean():.1f}%")

    print(f"\nDone. Plots under {out_dir}")


# ── Argument parsing ───────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("muon_run", type=int, help="run to take muons/track-states from")
    ap.add_argument("--lumi-bins", type=str, default=tm.DEFAULT_LUMI_BINS)
    ap.add_argument("--worker", action="store_true", help="process one NTUP file (called by Condor)")
    ap.add_argument("--file", default=None, metavar="XRD_URL")
    ap.add_argument("--out-root", default=None, metavar="PATH")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out-tag", default=None)
    ap.add_argument("--analyze", action="store_true", help="fast local step: load efficiency + ratio grids + plots")
    ap.add_argument("--muons-path", default=None, metavar="PATH", help="(--analyze) merged muons ROOT file")
    ap.add_argument("--run", type=int, default=tm.DEFAULT_EFF_RUN, dest="eff_run",
                    help="(--analyze) real efficiency source run (art_vmm_{run}.root); ignored if --toy-eff-path given")
    ap.add_argument("--toy-eff-path", default=None, metavar="PATH",
                    help="(--analyze) use a toy_efficiency_mmfe8.py Stage-1 output instead of art_vmm_{run}.root")
    ap.add_argument("--out-dir", default=os.path.join(COATTO_DIR, "plots_diag_vmm_reuse_variance"))
    args = ap.parse_args()

    lumi_bins_set = tm.parse_lumi_bins(args.lumi_bins)

    if args.worker:
        if not args.file or not args.out_root:
            ap.error("--worker requires --file and --out-root")
        worker(args.muon_run, args.file, args.out_root, lumi_bins_set)
    elif args.merge:
        merge(args.muon_run, args.out_tag)
    elif args.analyze:
        if not args.muons_path:
            ap.error("--analyze requires --muons-path")
        if args.toy_eff_path:
            print(f"Loading efficiency from toy Stage-1 output {args.toy_eff_path} ...")
            eff_map = tm.load_efficiency_map_from_toy(args.toy_eff_path)
        else:
            print(f"Loading efficiency from run {args.eff_run}, lumi bins {sorted(lumi_bins_set)} ...")
            eff_map = tm.load_efficiency_map(args.eff_run, lumi_bins_set)
        analyze(args.muon_run, args.muons_path, eff_map, args.out_dir)
    else:
        generate_submit(args.muon_run, args.lumi_bins, args.out_tag)


if __name__ == "__main__":
    main()
