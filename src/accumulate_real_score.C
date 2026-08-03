#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <set>
#include <map>

// Port of EltxHelpers.h getARTBCIDDifference -- identical to
// accumulate_efficiency.C's own copy (kept duplicated rather than shared,
// same reasoning as diag_stage1_crossings.py: avoid risking a regression
// in the already-validated original by refactoring it into a shared header).
int art_bcid_diff_score(int bcid1, int bcid2) {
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

// Per-REAL-muon analogue of toy_mc.py's per-muon-replica score: for each
// qualifying muon, sums "matched a real ART hit" (the SAME per-crossing
// check accumulate_efficiency.C uses, byte-for-byte) across every one of
// that muon's track-state crossings this event, and writes ONE row
// (score, eta, phi) per muon -- toy_mc.py's own "toy_mc" TTree schema
// exactly, so plot_toy_mc.py's mean/cv/density/trigger_efficiency panels
// work UNCHANGED on real data, for a direct real-vs-toy comparison (see
// project memory / this session's dropoff-vs-real investigation).
//
// allowed_lb_file: optional path to a text file, one LB number per line --
// if non-empty, only events whose lbNumber is in that set are processed
// (used to restrict real muons to a specific real-measured-lumi window,
// e.g. [20000,22000], for a fair comparison against the toy model's own
// FIXED target-lumi prediction -- an event-level cut, not per-hit).
void accumulate_real_score(
    int run_number = 517009,
    const char* eos_file = "",
    const char* output_file = "real_score_517009.root",
    int channel_window = 16,
    int min_relbcid    = -5,
    int max_relbcid    =  5,
    int timeout_cut    = 1,
    int engines_cut    = 1,
    double eta_cut_lo  = 1.3,
    double eta_cut_hi  = 2.7,
    const char* allowed_lb_file = "") {

    bool filter_bcid = (min_relbcid > -10000 || max_relbcid < 10000);

    bool filter_lb = (allowed_lb_file != nullptr && std::string(allowed_lb_file).size() > 0);
    std::set<int> allowed_lbs;
    if (filter_lb) {
        std::ifstream fin(allowed_lb_file);
        if (!fin.is_open()) {
            std::cerr << "ERROR: cannot open allowed_lb_file " << allowed_lb_file << "\n";
            return;
        }
        int lb;
        while (fin >> lb) allowed_lbs.insert(lb);
        std::cout << "Restricting to " << allowed_lbs.size() << " allowed LBs from "
                  << allowed_lb_file << "\n";
    }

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
    tree->SetBranchStatus("muons_phi",                1);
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
    std::vector<float>*          muons_phi    = nullptr;
    std::vector<unsigned short>* muons_author = nullptr;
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
    tree->SetBranchAddress("muons_phi",                  &muons_phi);
    tree->SetBranchAddress("muons_author",               &muons_author);
    if (filter_bcid) {
        tree->SetBranchAddress("MMTP_art_BCID",          &art_bcid_vec);
        tree->SetBranchAddress("MMTP_l1a_window_center", &l1a_win_ctr);
    }

    TFile* fout = new TFile(output_file, "RECREATE");
    TTree* tree_out = new TTree("toy_mc", Form("Real per-muon ART-hit score (Run %d)", run_number));
    UShort_t b_score = 0;
    Float_t  b_eta = 0., b_phi = 0.;
    tree_out->Branch("score", &b_score, "score/s");
    tree_out->Branch("eta",   &b_eta,   "eta/F");
    tree_out->Branch("phi",   &b_phi,   "phi/F");

    Long64_t nEntries = tree->GetEntries();
    std::cout << "Total entries: " << nEntries << "\n";
    long long n_muons_written = 0, n_events_skipped_lb = 0;

    for (Long64_t iev = 0; iev < nEntries; ++iev) {
        tree->GetEntry(iev);

        if (filter_lb && allowed_lbs.find((int)lbNum) == allowed_lbs.end()) {
            ++n_events_skipped_lb;
            continue;
        }

        std::set<int> active_sectors;
        int n_mmtp = (int)mmtp_sourceID->size();
        for (int i = 0; i < n_mmtp; ++i) {
            if ((timeout_cut && mmtp_l1a_timeout->at(i) == 0) ||
                (engines_cut && mmtp_l1a_engines->at(i) == 65280)) continue;
            int side = ((mmtp_sourceID->at(i) >> 16) == 0x6bu) ? 1 : -1;
            int sec  = side * (int)((mmtp_moduleID->at(i) & 0xFu) + 1u);
            active_sectors.insert(sec);
        }

        // Per-muon running (n_matched, n_trials) accumulated across every
        // track-state crossing belonging to that muon this event.
        std::map<int, std::pair<int,int>> muon_score;

        int nTS = (int)ts_MuonLink->size();
        for (int k = 0; k < nTS; ++k) {

            int mu = (int)ts_MuonLink->at(k);
            if (mu < 0 || mu >= (int)muons_pt->size()) continue;
            if (muons_author->at(mu) != 1)  continue;
            if (muons_pt->at(mu) <= 20.0f)  continue;

            double abs_eta = std::fabs(muons_eta->at(mu));
            if (abs_eta < eta_cut_lo || abs_eta >= eta_cut_hi) continue;

            signed char eta_signed = ts_stationEta->at(k);
            int abs_station_eta = (eta_signed < 0) ? -(int)eta_signed : (int)eta_signed;
            if (abs_station_eta != 1 && abs_station_eta != 2) continue;

            int stationIdx = (int)ts_stationIdx->at(k);
            int stationPhi = (int)ts_stationPhi->at(k);
            if (stationIdx < 55 || stationIdx > 56) continue;

            int side         = (eta_signed > 0) ? 1 : -1;
            int sector_num   = (stationPhi - 1) * 2 + (stationIdx == 56 ? 1 : 2);
            int human_sector = side * sector_num;

            if (active_sectors.find(human_sector) == active_sectors.end()) continue;

            int mmtp_layer = ((int)ts_multiplet->at(k) - 1) * 4 + (int)ts_gas_gap->at(k);
            if (mmtp_layer < 1 || mmtp_layer > 8) continue;

            int ts_ch = (int)ts_channel->at(k);
            int mmtp_channel = (abs_station_eta == 1) ? ts_ch - 1 : ts_ch - 1 + 5120;
            if (mmtp_channel < 0 || mmtp_channel > 8191) continue;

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
                    if (std::abs((int)ach[j] - mmtp_channel) > channel_window) continue;
                    if (filter_bcid) {
                        int rel = art_bcid_diff_score((int)art_bcid_vec->at(i)[j], l1a_ctr);
                        if (rel < min_relbcid || rel > max_relbcid) continue;
                    }
                    matched = true;
                }
            }

            auto& acc = muon_score[mu];
            acc.second += 1;
            if (matched) acc.first += 1;
        }

        for (auto const& kv : muon_score) {
            int mu = kv.first;
            b_score = (UShort_t) kv.second.first;   // number of matched layers
            b_eta   = muons_eta->at(mu);
            b_phi   = muons_phi->at(mu);
            tree_out->Fill();
            ++n_muons_written;
        }

        if (iev % 100000 == 0)
            std::cout << "  " << iev << "/" << nEntries
                      << "  muons_written=" << n_muons_written << "\r" << std::flush;
    }

    std::cout << "\nDone. Events skipped (LB filter): " << n_events_skipped_lb
              << "  Muons written: " << n_muons_written << "\n";

    fout->cd();
    tree_out->Write();
    fout->Close();
    std::cout << "Saved to " << output_file << "\n";
}
