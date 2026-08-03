
#include <iostream>
#include <vector>
#include <cmath>
#include <set>

// Port of EltxHelpers.h getARTBCIDDifference
int art_bcid_diff(int bcid1, int bcid2) {
    const int rollover     = 3564;
    const int rollover_art = 2048;
    int d = bcid1 - bcid2;
    if      (d >   rollover / 2)  d -= rollover;
    else if (d <= -(rollover / 2)) d += rollover;
    int secondary = rollover - rollover_art;  // 1516
    if      (d >   secondary / 2)  d -= secondary;
    else if (d <= -(secondary / 2)) d += secondary;
    return d;
}

void accumulate_efficiency(
    int run_number = 520310,
    const char* eos_file =
        "root://eosatlas.cern.ch//eos/atlas/atlasgroupdisk/det-muon/dq2/rucio/data26_13p6TeV/"
        "bb/89/data26_13p6TeV.00517009.physics_Main.merge.NTUP_MUTEST.f1694_m2283_c1404_m2220._0001.1",
    const char* output_file = "efficiency_517009.root",
    int channel_window = 16,
    int min_relbcid    = -10000,
    int max_relbcid    =  10000,
    int timeout_cut    = 0,
    int engines_cut    = 0,
    double eta_cut_lo  = 1.3,
    double eta_cut_hi  = 2.7) {

    const int    LB_MAX         = 2000;
    const int    CHANNEL_WINDOW = channel_window;
    // Fixed binning anchor for the eta_block histogram axis -- kept constant
    // regardless of eta_cut_lo/eta_cut_hi so eta_block's meaning (0 = [1.3,1.4),
    // etc) stays comparable across default and eta-restricted runs; narrowing
    // the cut just leaves the outer blocks empty, it doesn't relabel anything.
    const double ETA_LO         = 1.3;
    const double ETA_HI         = 2.7;
    const int    N_ETA_BLOCKS   = 14;  // [1.3,1.4), [1.4,1.5), ..., [2.6,2.7)

    // Sentinels -10000/10000 mean "no filter"; anything tighter activates per-hit filtering.
    // When active, an ART hit only counts as a match if its relBCID is within
    // [min_relbcid, max_relbcid].  The denominator is always filled regardless.
    bool filter_bcid = (min_relbcid > -10000 || max_relbcid < 10000);

    TChain* tree = new TChain("BasicTesterTree");
    tree->Add(eos_file);

    tree->SetBranchStatus("*",                        0);
    tree->SetBranchStatus("lbNumber",                 1);
    tree->SetBranchStatus("mmTrackState_MuonLink",    1);
    tree->SetBranchStatus("mmTrackState_channel",     1);
    tree->SetBranchStatus("mmTrackState_gas_gap",     1);
    tree->SetBranchStatus("mmTrackState_multiplet",   1);
    tree->SetBranchStatus("mmTrackState_stationEta",  1);
    tree->SetBranchStatus("mmTrackState_stationIndex",1);
    tree->SetBranchStatus("mmTrackState_stationPhi",  1);
    tree->SetBranchStatus("MMTP_art_channel",         1);
    tree->SetBranchStatus("MMTP_art_layer",           1);
    tree->SetBranchStatus("MMTP_sourceID",            1);
    tree->SetBranchStatus("MMTP_moduleID",            1);
    if (timeout_cut) tree->SetBranchStatus("MMTP_l1a_timeout", 1);
    if (engines_cut) tree->SetBranchStatus("MMTP_l1a_engines", 1);
    tree->SetBranchStatus("muons_pt",                 1);
    tree->SetBranchStatus("muons_eta",                1);
    tree->SetBranchStatus("muons_author",             1);
    if (filter_bcid) {
        tree->SetBranchStatus("MMTP_art_BCID",           1);
        tree->SetBranchStatus("MMTP_l1a_window_center",  1);
    }

    unsigned int lbNum = 0;
    std::vector<unsigned short>* ts_MuonLink   = nullptr;
    std::vector<unsigned short>* ts_channel    = nullptr;
    std::vector<unsigned char>*  ts_gas_gap    = nullptr;
    std::vector<unsigned char>*  ts_multiplet  = nullptr;
    std::vector<signed char>*    ts_stationEta = nullptr;
    std::vector<unsigned char>*  ts_stationIdx = nullptr;
    std::vector<unsigned char>*  ts_stationPhi = nullptr;
    std::vector<std::vector<unsigned short>>* art_channel  = nullptr;
    std::vector<std::vector<unsigned char>>*  art_layer    = nullptr;
    std::vector<unsigned int>*                mmtp_sourceID   = nullptr;
    std::vector<unsigned short>*              mmtp_moduleID   = nullptr;
    std::vector<unsigned short>*              mmtp_l1a_timeout = nullptr;
    std::vector<unsigned short>*              mmtp_l1a_engines = nullptr;
    std::vector<float>*          muons_pt     = nullptr;
    std::vector<float>*          muons_eta    = nullptr;
    std::vector<unsigned short>* muons_author = nullptr;
    // relBCID filter branches (only used when filter_bcid is true)
    std::vector<std::vector<unsigned short>>* art_bcid_vec = nullptr;
    std::vector<unsigned short>*              l1a_win_ctr  = nullptr;

    tree->SetBranchAddress("lbNumber",                  &lbNum);
    tree->SetBranchAddress("mmTrackState_MuonLink",      &ts_MuonLink);
    tree->SetBranchAddress("mmTrackState_channel",       &ts_channel);
    tree->SetBranchAddress("mmTrackState_gas_gap",       &ts_gas_gap);
    tree->SetBranchAddress("mmTrackState_multiplet",     &ts_multiplet);
    tree->SetBranchAddress("mmTrackState_stationEta",    &ts_stationEta);
    tree->SetBranchAddress("mmTrackState_stationIndex",  &ts_stationIdx);
    tree->SetBranchAddress("mmTrackState_stationPhi",    &ts_stationPhi);
    tree->SetBranchAddress("MMTP_art_channel",           &art_channel);
    tree->SetBranchAddress("MMTP_art_layer",             &art_layer);
    tree->SetBranchAddress("MMTP_sourceID",              &mmtp_sourceID);
    tree->SetBranchAddress("MMTP_moduleID",              &mmtp_moduleID);
    if (timeout_cut) tree->SetBranchAddress("MMTP_l1a_timeout", &mmtp_l1a_timeout);
    if (engines_cut) tree->SetBranchAddress("MMTP_l1a_engines", &mmtp_l1a_engines);
    tree->SetBranchAddress("muons_pt",                   &muons_pt);
    tree->SetBranchAddress("muons_eta",                  &muons_eta);
    tree->SetBranchAddress("muons_author",               &muons_author);
    if (filter_bcid) {
        tree->SetBranchAddress("MMTP_art_BCID",          &art_bcid_vec);
        tree->SetBranchAddress("MMTP_l1a_window_center", &l1a_win_ctr);
    }

    const int N_VMM = 128;

    // 4D histogram: sector [0,32) x layer [1,9) x eta_block [0,14) x LB [1,2001)
    int    nbins[4] = {32,    8,             N_ETA_BLOCKS,          LB_MAX};
    double lo[4]    = { 0.0,  1.0,           0.0,                   1.0};
    double hi[4]    = {32.0,  9.0, (double)N_ETA_BLOCKS, (double)(LB_MAX + 1)};

    THnI* h_num = new THnI("h_num",
        Form("Efficiency Numerator (Run %d);Sector;Layer;Eta Block;LB", run_number),
        4, nbins, lo, hi);
    THnI* h_den = new THnI("h_den",
        Form("Efficiency Denominator (Run %d);Sector;Layer;Eta Block;LB", run_number),
        4, nbins, lo, hi);

    // Parallel 4D histogram at VMM granularity instead of eta_block: sector
    // [0,32) x layer [1,9) x VMM [0,128) x LB [1,2001) -- same event loop,
    // same cuts, just binned by VMM (mmtp_channel/64) instead of eta_block.
    // Added for the held-out real-vs-model systematic calibration (see
    // project memory/ONBOARDING.md) -- does not change h_num/h_den at all.
    int    nbins_vmm[4] = {32,    8,      N_VMM,          LB_MAX};
    double lo_vmm[4]    = { 0.0,  1.0,      0.0,            1.0};
    double hi_vmm[4]    = {32.0,  9.0, (double)N_VMM, (double)(LB_MAX + 1)};

    THnI* h_num_vmm = new THnI("h_num_vmm",
        Form("Efficiency Numerator by VMM (Run %d);Sector;Layer;VMM;LB", run_number),
        4, nbins_vmm, lo_vmm, hi_vmm);
    THnI* h_den_vmm = new THnI("h_den_vmm",
        Form("Efficiency Denominator by VMM (Run %d);Sector;Layer;VMM;LB", run_number),
        4, nbins_vmm, lo_vmm, hi_vmm);

    Long64_t nEntries = tree->GetEntries();
    std::cout << "Total entries: " << nEntries << "\n";
    if (filter_bcid)
        std::cout << "relBCID filter: only ART hits with relBCID in ["
                  << min_relbcid << ", " << max_relbcid
                  << "] count as a match\n";

    long long n_trials = 0, n_successes = 0;

    for (Long64_t iev = 0; iev < nEntries; ++iev) {
        tree->GetEntry(iev);

        // Build set of healthy human sectors for this event.
        // A sector is excluded if it was absent from the MMTP data, or if it was
        // present but kaputt: l1a_timeout == 0 (no valid L1A received) or
        // l1a_engines == 65280 (0xFF00: all engines in failure state).
        std::set<int> active_sectors;
        int n_mmtp = (int)mmtp_sourceID->size();
        for (int i = 0; i < n_mmtp; ++i) {
            if ((timeout_cut && mmtp_l1a_timeout->at(i) == 0) ||
                (engines_cut && mmtp_l1a_engines->at(i) == 65280)) continue;
            int side = ((mmtp_sourceID->at(i) >> 16) == 0x6bu) ? 1 : -1;
            int sec  = side * (int)((mmtp_moduleID->at(i) & 0xFu) + 1u);
            active_sectors.insert(sec);
        }

        int nTS = (int)ts_MuonLink->size();
        for (int k = 0; k < nTS; ++k) {

            // --- muon quality cuts ---
            int mu = (int)ts_MuonLink->at(k);
            if (mu < 0 || mu >= (int)muons_pt->size()) continue;
            if (muons_author->at(mu) != 1)  continue;
            if (muons_pt->at(mu) <= 20.0f)  continue;

            double abs_eta = std::fabs(muons_eta->at(mu));
            if (abs_eta < eta_cut_lo || abs_eta >= eta_cut_hi) continue;
            int eta_block = (int)((abs_eta - ETA_LO) / 0.1);  // 0..13, ETA_LO fixed regardless of eta_cut_lo

            // --- track-state geometry → MMTP conventions ---

            signed char eta_signed = ts_stationEta->at(k);
            int abs_station_eta = (eta_signed < 0) ? -(int)eta_signed : (int)eta_signed;
            if (abs_station_eta != 1 && abs_station_eta != 2) continue;

            int stationIdx = (int)ts_stationIdx->at(k);
            int stationPhi = (int)ts_stationPhi->at(k);
            if (stationIdx < 55 || stationIdx > 56) continue;

            // Human sector: sgn(stationEta) * sector_number(stationPhi, stationIndex)
            // sector_number: LS (idx=56) → odd (1,3,...,15), SS (idx=55) → even (2,4,...,16)
            int side         = (eta_signed > 0) ? 1 : -1;
            int sector_num   = (stationPhi - 1) * 2 + (stationIdx == 56 ? 1 : 2);  // 1..16
            int human_sector = side * sector_num;  // -16..-1, 1..16

            // Skip track states from sectors the MMTP wasn't processing this event
            if (active_sectors.find(human_sector) == active_sectors.end()) continue;

            // Convert to 0-31 storage index for the histogram
            int mmtp_sector = (human_sector > 0) ? human_sector - 1 : 15 - human_sector;

            int mmtp_layer = ((int)ts_multiplet->at(k) - 1) * 4 + (int)ts_gas_gap->at(k);
            if (mmtp_layer < 1 || mmtp_layer > 8) continue;

            int ts_ch = (int)ts_channel->at(k);
            // |stationEta|==1: MMTP channel 0..5119; |stationEta|==2: 5120..8191
            int mmtp_channel = (abs_station_eta == 1) ? ts_ch - 1 : ts_ch - 1 + 5120;
            if (mmtp_channel < 0 || mmtp_channel > 8191) continue;

            // --- ART hit matching: loop over MMTP entries, match by human sector ---
            bool matched = false;
            for (int i = 0; i < n_mmtp && !matched; ++i) {
                if (i >= (int)art_channel->size() || i >= (int)art_layer->size()) continue;
                if (filter_bcid && (i >= (int)art_bcid_vec->size() || i >= (int)l1a_win_ctr->size())) continue;
                int sec_side = ((mmtp_sourceID->at(i) >> 16) == 0x6bu) ? 1 : -1;
                int sec_i    = sec_side * (int)((mmtp_moduleID->at(i) & 0xFu) + 1u);
                if (sec_i != human_sector) continue;

                const std::vector<unsigned short>& ach  = art_channel->at(i);
                const std::vector<unsigned char>&  alyr = art_layer->at(i);
                int nhits = (int)std::min(ach.size(), alyr.size());
                int l1a_ctr = 0;
                if (filter_bcid) {
                    nhits   = (int)std::min((size_t)nhits, art_bcid_vec->at(i).size());
                    l1a_ctr = (int)l1a_win_ctr->at(i);
                }

                for (int j = 0; j < nhits && !matched; ++j) {
                    if ((int)alyr[j] != mmtp_layer) continue;
                    if (std::abs((int)ach[j] - mmtp_channel) > CHANNEL_WINDOW) continue;
                    if (filter_bcid) {
                        int rel = art_bcid_diff((int)art_bcid_vec->at(i)[j], l1a_ctr);
                        if (rel < min_relbcid || rel > max_relbcid) continue;
                    }
                    matched = true;
                }
            }

            // --- fill histograms ---
            double coords[4] = {(double)mmtp_sector, (double)mmtp_layer,
                                 (double)eta_block,   (double)(int)lbNum};
            h_den->Fill(coords);
            if (matched) h_num->Fill(coords);

            int vmm = mmtp_channel / 64;
            double coords_vmm[4] = {(double)mmtp_sector, (double)mmtp_layer,
                                     (double)vmm,         (double)(int)lbNum};
            h_den_vmm->Fill(coords_vmm);
            if (matched) h_num_vmm->Fill(coords_vmm);

            ++n_trials;
            if (matched) ++n_successes;
        }

        if (iev % 100000 == 0)
            std::cout << "  " << iev << "/" << nEntries
                      << "  trials=" << n_trials
                      << "  matched=" << n_successes << "\r" << std::flush;
    }

    double eff = (n_trials > 0) ? 100.0 * n_successes / n_trials : 0.0;
    std::cout << "\nDone. Trials: " << n_trials
              << "  Successes: " << n_successes
              << "  Overall eff: " << eff << "%\n";

    TFile* fout = new TFile(output_file, "RECREATE");
    h_num->Write();
    h_den->Write();
    h_num_vmm->Write();
    h_den_vmm->Write();
    fout->Close();
    std::cout << "Saved to " << output_file << "\n";
}
