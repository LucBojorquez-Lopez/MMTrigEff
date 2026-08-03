#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <set>

// Port of EltxHelpers.h getARTBCIDDifference -- identical to
// accumulate_efficiency.C's own copy.
int art_bcid_diff_edge(int bcid1, int bcid2) {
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

// Per-CROSSING (not per-muon) diagnostic: for every qualifying track-state
// crossing, records its own mmtp_channel [0,8191] (NOTE: this indexes
// position along eta/precision-coordinate WITHIN one sector, NOT phi --
// see this session's discussion; it is NOT a proxy for phi-distance to a
// sector boundary), its OWN muon's global (eta,phi), its layer [1-8], and
// whether it matched a real ART hit. Layer lets the phi-boundary dip be
// stratified by strip orientation -- NSW MM's XXUVUVXX quadruplet layout
// means layers {1,2,7,8} are X (0-degree/precision) strips while
// {3,4,5,6} are U/V (small stereo-angle) strips; near a sector's phi
// edge, the simple channel-window match (|art_channel-track_channel|<=W)
// is an increasingly poor approximation for STEREO layers specifically
// (a fixed channel on a tilted strip traces a phi-dependent line, not a
// fixed phi), which could look like a real efficiency loss when it's
// actually the matching algorithm looking at a channel range that no
// longer corresponds to the true hit position -- i.e. "looking in the
// wrong place," not a real dead zone. If the phi-boundary dip is present
// in X layers too (not just U/V), that argues against this explanation
// and for a genuine hardware/geometric effect instead.
//
// Same event/muon/track-state selection as accumulate_real_score.C.
void diag_edge_channel_efficiency(
    int run_number = 517009,
    const char* eos_file = "",
    const char* output_file = "diag_edge_517009.root",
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
    TTree* tree_out = new TTree("crossings", Form("Per-crossing channel/layer/phi/matched (Run %d)", run_number));
    Int_t   b_channel = 0;
    Short_t b_sector = 0, b_layer = 0;
    Bool_t  b_matched = false;
    Float_t b_eta = 0., b_phi = 0.;
    tree_out->Branch("channel", &b_channel, "channel/I");
    tree_out->Branch("sector",  &b_sector,  "sector/S");
    tree_out->Branch("layer",   &b_layer,   "layer/S");
    tree_out->Branch("matched", &b_matched, "matched/O");
    tree_out->Branch("eta",     &b_eta,     "eta/F");
    tree_out->Branch("phi",     &b_phi,     "phi/F");

    Long64_t nEntries = tree->GetEntries();
    std::cout << "Total entries: " << nEntries << "\n";
    long long n_written = 0;

    for (Long64_t iev = 0; iev < nEntries; ++iev) {
        tree->GetEntry(iev);

        if (filter_lb && allowed_lbs.find((int)lbNum) == allowed_lbs.end()) continue;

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

            int mmtp_sector = (human_sector > 0) ? human_sector - 1 : 15 - human_sector;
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
                        int rel = art_bcid_diff_edge((int)art_bcid_vec->at(i)[j], l1a_ctr);
                        if (rel < min_relbcid || rel > max_relbcid) continue;
                    }
                    matched = true;
                }
            }

            b_channel = mmtp_channel;
            b_sector  = (Short_t) mmtp_sector;
            b_layer   = (Short_t) mmtp_layer;
            b_matched = matched;
            b_eta     = muons_eta->at(mu);
            b_phi     = muons_phi->at(mu);
            tree_out->Fill();
            ++n_written;
        }

        if (iev % 100000 == 0)
            std::cout << "  " << iev << "/" << nEntries
                      << "  crossings_written=" << n_written << "\r" << std::flush;
    }

    std::cout << "\nDone. Crossings written: " << n_written << "\n";

    fout->cd();
    tree_out->Write();
    fout->Close();
    std::cout << "Saved to " << output_file << "\n";
}
