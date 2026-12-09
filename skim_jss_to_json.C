// Jet substructure (JSS) skim for the Pythia vs Herwig dark-shower comparison.
//
// Reads a Delphes ROOT file and clusters jets as process_to_json.C of the
// Lund-jet-plane code (https://github.com/cesarecazzaniga/LJP) does: the same
// particle stages and jet definition (anti-kt, R = 1.0, 200 < pT < 8000 GeV).
// The one difference is that the "visible" stage also drops stable
// dark-sector particles (see select_particles); for Pythia samples the jets
// are identical. By default it reads the first 100000 events (maxEvents).
// For every selected jet it writes the jet kinematics and these observables:
//
//   mass, rho  m_J, and rho = m_J^2 / (pT_J R)^2 (the Lund-plane slide);
//              a negative m_J^2 is set to 0, as in SVJanalysis's
//              PtEtaPhiMLorentzVectorUtilities.py
//   msd        soft-drop (groomed) mass, with beta = 0 and z_cut = 0.1 (the
//              CMS default): recluster the jet with C/A, then follow the
//              harder branch, dropping the softer one until
//              min(pT1, pT2) / (pT1 + pT2) > z_cut. This is the primary
//              Lund-plane declustering, so msd is also the p_m of the first
//              Lund-JSON entry with z > z_cut
//   lha        Les Houches angularity: sum_i z_i theta_i^0.5, where
//              z_i = pT_i / sum_j pT_j and theta_i = DeltaR(i, jet axis) / R
//   e2, e3     ECF2 / ECF1^2 and ECF3 / ECF1^3, with beta_ECF = 1 and
//              ECF1 = sum_i pT_i
//   c2         e1 e3 / e2^2, with e1 = 1
//   tauN       (1 / R^beta) sum_i z_i min_a c(DeltaR(i, a)) for N = 1, 2, 3,
//              with c = DeltaR for beta = 1 and c = DeltaR^2 / 2 for beta = 2
//   tau21      tau2 / tau1, and tau32 = tau3 / tau2
//
// Every observable follows the conventions of jetVariables.py in
// eth-svj/SVJanalysis (utilities/variablesComputation/awkwardArray/):
//   - lha, as calculate_lha: DeltaR in (pseudorapidity, azimuth), measured
//     from the jet four-momentum.
//   - e2, e3 and c2, as calculate_ecf_e2, calculate_ecfs_e3 and
//     calculate_ecf_c: DeltaR in (rapidity, azimuth).
//   - tauN, as calculate_nsubjettiness, which returns pyshaper's value: the
//     optimal-transport distance, with geomloss's ground cost c above,
//     between the jet (constituents in (rapidity, azimuth), weights z_i) and
//     the closest set of N weighted points, divided by R^beta. pyshaper finds
//     the N axes by gradient descent from kT axes. Here the FastJet
//     Nsubjettiness contrib built into libDelphes finds them by one-pass
//     minimisation from exclusive kT axes (OnePass_KT_Axes). Both minimise
//     the same quantity, so they agree up to how well each one converges.
//     geomloss, and therefore pyshaper, supports only beta = 1 and 2. The
//     default beta = 1 also reproduces CMS NanoAOD's FatJet_tauN definition
//     (NormalizedMeasure, beta = 1, OnePass_KT_Axes), up to R0 = R instead
//     of 0.8, which cancels in tau21 and tau32.
//
// Output is one JSON document:
//   {"settings": {...},
//    "fields": ["event", "jet", "pt", ...],
//    "jets": [[...], [...], ...],      <- one row per jet, ordered as "fields"
//    "n_events_read": N, "n_jets": M}
// "event" is the entry number in the input tree and "jet" is the pT rank of
// the jet among the selected jets of that event (0 = leading). A value that
// cannot be computed is written as -1, like NAN_VALUE in jetVariables.py.
// The document only parses once it has been completely written.
//
// Environment:
//   delphes=/path/to/Delphes   # the Delphes build directory (holds libDelphes.so)
//   export LD_LIBRARY_PATH="$delphes:$LD_LIBRARY_PATH"
//   export ROOT_INCLUDE_PATH="$delphes:$delphes/external:$ROOT_INCLUDE_PATH"
//   # if libDelphes.so was built with Pythia 8 (ldd lists libpythia8.so):
//   export LD_LIBRARY_PATH="/path/to/pythia8/lib:$LD_LIBRARY_PATH"
//
// Usage:
//   root -l -b -q 'skim_jss_to_json.C("input.root", "output.json", "visible")'
// Arguments after the stage, all optional, in order:
//   R, ptmin, ptmax, maxEvents (<= 0 reads all), tauBeta (1 or 2, default 1),
//   ecfMaxConstituents (> 0 keeps only the hardest constituents for e2 and
//   e3, as max_constituents in jetVariables.py; <= 0 uses all of them)

#ifdef __CLING__
R__LOAD_LIBRARY(libDelphes.so)
#include "classes/DelphesClasses.h"
#include "external/ExRootAnalysis/ExRootTreeReader.h"
#include "fastjet/ClusterSequence.hh"
#include "fastjet/PseudoJet.hh"
#include "fastjet/contribs/Nsubjettiness/Nsubjettiness.hh"
#include "fastjet/contribs/RecursiveTools/SoftDrop.hh"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>


const double JSS_INVALID = -1.;


// Builds the input to jet clustering, with the selection of read_event in
// the LJP code's process_to_json.C, except that "visible" also drops stable
// dark-sector particles (|PID| > 4900000). Pythia decays every dark hadron
// (the invisible ones to 51/53), so this changes nothing there; some Herwig
// setups leave the invisible dark pions (PID 4900ij1) stable.
void select_particles(std::vector<fastjet::PseudoJet> &event, TClonesArray *branchParticle, const std::string &stage) {

    for (int i = 0; i < branchParticle->GetEntriesFast(); i++) {
        GenParticle *particle = (GenParticle*) branchParticle->At(i);
        if (particle == nullptr) continue;

        const int pid = std::abs(particle->PID);
        if (std::abs(particle->Status) != 1) continue;

        bool keep = false;
        if (stage == "darkHadron") {
            keep = pid > 4900000;
        }
        else if (stage == "smHadron") {
            keep = pid > 100 && pid < 1000000000;
        }
        else {  // "visible": drop neutrinos, the invisible HV particles 51 and 53,
                // and any stable dark-sector particle
            keep = pid != 12 && pid != 14 && pid != 16 && pid != 51 && pid != 53 && (pid <= 4900000 || pid > 5000000 );
        }

        if (keep) {
            const TLorentzVector p4 = particle->P4();
            event.push_back(fastjet::PseudoJet(p4.Px(), p4.Py(), p4.Pz(), p4.E()));
        }
    }
}


double finite_or_invalid(double value) {
    return std::isfinite(value) ? value : JSS_INVALID;
}


double ratio_or_invalid(double numerator, double denominator) {
    return denominator > 0. ? finite_or_invalid(numerator / denominator) : JSS_INVALID;
}


// Les Houches angularity, lambda^1_0.5, with DeltaR in (pseudorapidity,
// azimuth) as in calculate_lha (jetVariables.py uses coffea's delta_r there).
double les_houches_angularity(const fastjet::PseudoJet &jet, const std::vector<fastjet::PseudoJet> &constituents, double R) {

    double sum_pt = 0.;
    double numerator = 0.;
    for (const fastjet::PseudoJet &constituent : constituents) {
        const double delta_eta = constituent.eta() - jet.eta();
        const double delta_phi = constituent.delta_phi_to(jet);
        const double delta_r = std::sqrt(delta_eta * delta_eta + delta_phi * delta_phi);
        sum_pt += constituent.pt();
        numerator += constituent.pt() * std::sqrt(delta_r / R);
    }
    return ratio_or_invalid(numerator, sum_pt);
}


// Normalised 2- and 3-point energy correlation functions e2 and e3.
void energy_correlators(std::vector<fastjet::PseudoJet> constituents, double beta, int maxConstituents, double &e2, double &e3) {

    if (maxConstituents > 0 && (int) constituents.size() > maxConstituents) {
        constituents = fastjet::sorted_by_pt(constituents);
        constituents.resize(maxConstituents);
    }

    const size_t n = constituents.size();
    double sum_pt = 0.;
    for (const fastjet::PseudoJet &constituent : constituents) sum_pt += constituent.pt();
    if (!(sum_pt > 0.)) {
        e2 = JSS_INVALID;
        e3 = JSS_INVALID;
        return;
    }

    // z_i = pT_i / ECF1 and d_ij = DeltaR_ij^beta, so that
    // e2 = sum_{i<j} z_i z_j d_ij and e3 = sum_{i<j<k} z_i z_j z_k d_ij d_ik d_jk.
    std::vector<double> z(n);
    std::vector<double> d(n * n, 0.);
    for (size_t i = 0; i < n; i++) {
        z[i] = constituents[i].pt() / sum_pt;
        for (size_t j = i + 1; j < n; j++) {
            const double dij = std::pow(constituents[i].delta_R(constituents[j]), beta);
            d[i * n + j] = dij;
            d[j * n + i] = dij;
        }
    }

    e2 = 0.;
    e3 = 0.;
    for (size_t i = 0; i < n; i++) {
        const double *di = &d[i * n];
        for (size_t j = i + 1; j < n; j++) {
            const double *dj = &d[j * n];
            const double zij_dij = z[i] * z[j] * di[j];
            e2 += zij_dij;
            double sum_k = 0.;
            for (size_t k = j + 1; k < n; k++) sum_k += z[k] * di[k] * dj[k];
            e3 += zij_dij * sum_k;
        }
    }
}


std::string json_string(const std::string &text) {

    std::string quoted = "\"";
    for (char c : text) {
        if (c == '"' || c == '\\') quoted += '\\';
        quoted += c;
    }
    return quoted + "\"";
}


void skim_jss_to_json(const char *inputFile, const char *outputFile, const char *stage = "visible",
                      double R = 1.0, double ptmin = 200.0, double ptmax = 8000.0,
                      Long64_t maxEvents = 100000, double tauBeta = 1.0, int ecfMaxConstituents = 0) {

    const std::string stageName = stage;
    if (stageName != "darkHadron" && stageName != "smHadron" && stageName != "visible") {
        std::cerr << "Invalid stage '" << stageName << "'. Choose 'darkHadron', 'smHadron' or 'visible'." << std::endl;
        exit(1);
    }

    if (tauBeta != 1.0 && tauBeta != 2.0) {
        std::cerr << "tauBeta must be 1 or 2, the values pyshaper (geomloss) supports; got " << tauBeta << std::endl;
        exit(1);
    }

    const double lhaBeta = 0.5;
    const double ecfBeta = 1.0;

    // NormalizedMeasure(beta, R) gives sum_i pT_i min_a DeltaR^beta / (sum_i pT_i R^beta).
    // geomloss's ground cost for beta = 2 is DeltaR^2 / 2, hence the factor 1/2.
    using namespace fastjet::contrib;
    const OnePass_KT_Axes axes;
    const NormalizedMeasure measure(tauBeta, R);
    const Nsubjettiness nsub1(1, axes, measure);
    const Nsubjettiness nsub2(2, axes, measure);
    const Nsubjettiness nsub3(3, axes, measure);
    const double tauCostFactor = (tauBeta == 2.0) ? 0.5 : 1.0;

    // Soft drop with the CMS default parameters; R0 does not enter for beta = 0.
    const double sdBeta = 0.0;
    const double sdZcut = 0.1;
    const SoftDrop softDrop(sdBeta, sdZcut, R);

    const fastjet::JetDefinition jetDef(fastjet::antikt_algorithm, R);

    TChain chain("Delphes");
    chain.Add(inputFile);
    ExRootTreeReader *treeReader = new ExRootTreeReader(&chain);
    TClonesArray *branchParticle = treeReader->UseBranch("Particle");
    const Long64_t numberOfEntries = treeReader->GetEntries();
    const Long64_t nToRead = (maxEvents > 0 && maxEvents < numberOfEntries) ? maxEvents : numberOfEntries;

    std::cout << "# input: " << inputFile << " (" << numberOfEntries << " events, reading " << nToRead << ")" << std::endl;
    std::cout << "# output: " << outputFile << std::endl;
    std::cout << "# stage " << stageName << ", anti-kt R = " << R << ", " << ptmin << " < pT < " << ptmax << " GeV" << std::endl;
    std::cout << "# jetVariables.py conventions; N-subjettiness beta = " << tauBeta << " with OnePass_KT_Axes"
              << "; ECF beta = " << ecfBeta << ", constituents used: "
              << (ecfMaxConstituents > 0 ? std::to_string(ecfMaxConstituents) : std::string("all"))
              << "; soft drop beta = " << sdBeta << ", z_cut = " << sdZcut << std::endl;

    std::ofstream outfile(outputFile);
    if (!outfile) {
        std::cerr << "Cannot open output file " << outputFile << std::endl;
        exit(1);
    }
    outfile << std::setprecision(6);

    outfile << "{\n\"settings\": {"
            << "\"input\": " << json_string(inputFile)
            << ", \"stage\": " << json_string(stageName)
            << ", \"visible_drops\": \"status-1 particles with |PID| in {12, 14, 16, 51, 53} or |PID| > 4900000\""
            << ", \"jet_algorithm\": \"anti-kt\""
            << ", \"R\": " << R
            << ", \"ptmin\": " << ptmin
            << ", \"ptmax\": " << ptmax
            << ", \"max_events\": " << maxEvents
            << ", \"convention\": \"plotter/jetVariables.py (eth-svj/SVJanalysis)\""
            << ", \"lha_kappa\": 1, \"lha_beta\": " << lhaBeta
            << ", \"lha_angles\": \"DeltaR in (pseudorapidity, azimuth) to the jet axis\""
            << ", \"ecf_beta\": " << ecfBeta
            << ", \"ecf_max_constituents\": " << ecfMaxConstituents
            << ", \"ecf_angles\": \"DeltaR in (rapidity, azimuth)\""
            << ", \"tau_beta\": " << tauBeta
            << ", \"tau_axes\": \"OnePass_KT_Axes\""
            << ", \"tau_definition\": \"(1/R^beta) sum_i z_i min_a c(DeltaR_ia), z_i = pT_i/sum pT, "
            << "c = DeltaR (beta=1) or DeltaR^2/2 (beta=2), DeltaR in (rapidity, azimuth)\""
            << ", \"mass_definition\": \"sqrt(max(m^2, 0)) of the jet four-momentum\""
            << ", \"softdrop_beta\": " << sdBeta
            << ", \"softdrop_zcut\": " << sdZcut
            << ", \"softdrop_R0\": " << R
            << ", \"msd_definition\": \"sqrt(max(m^2, 0)) of the soft-drop groomed jet (C/A reclustering, larger-pT branch)\""
            << ", \"invalid_value\": " << JSS_INVALID
            << "},\n";
    outfile << "\"fields\": [\"event\", \"jet\", \"pt\", \"eta\", \"phi\", \"mass\", \"rho\", \"msd\", \"nconst\", "
            << "\"lha\", \"e2\", \"e3\", \"c2\", \"tau1\", \"tau2\", \"tau3\", \"tau21\", \"tau32\"],\n";
    outfile << "\"jets\": [";

    const auto start = std::chrono::steady_clock::now();
    auto seconds_elapsed = [&start]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };

    Long64_t nJets = 0;
    for (Long64_t entry = 0; entry < nToRead; ++entry) {
        treeReader->ReadEntry(entry);
        if (entry % 1000 == 0) {
            std::cout << "# event " << entry << " / " << nToRead << ", jets so far: " << nJets
                      << ", " << std::fixed << std::setprecision(1) << seconds_elapsed() << " s" << std::endl;
            std::cout.unsetf(std::ios::floatfield);
        }

        std::vector<fastjet::PseudoJet> particles;
        select_particles(particles, branchParticle, stageName);

        fastjet::ClusterSequence cs(particles, jetDef);
        std::vector<fastjet::PseudoJet> jets = fastjet::sorted_by_pt(cs.inclusive_jets(ptmin));

        int jetRank = 0;
        for (const fastjet::PseudoJet &jet : jets) {
            if (jet.pt() > ptmax) continue;

            const std::vector<fastjet::PseudoJet> constituents = jet.constituents();
            const double pt = jet.pt();

            const double lha = les_houches_angularity(jet, constituents, R);

            double e2 = JSS_INVALID;
            double e3 = JSS_INVALID;
            energy_correlators(constituents, ecfBeta, ecfMaxConstituents, e2, e3);
            const double c2 = (e2 > 0.) ? ratio_or_invalid(e3, e2 * e2) : JSS_INVALID;

            const double tau1 = finite_or_invalid(tauCostFactor * nsub1(jet));
            const double tau2 = finite_or_invalid(tauCostFactor * nsub2(jet));
            const double tau3 = finite_or_invalid(tauCostFactor * nsub3(jet));
            const double tau21 = (tau2 >= 0.) ? ratio_or_invalid(tau2, tau1) : JSS_INVALID;
            const double tau32 = (tau3 >= 0.) ? ratio_or_invalid(tau3, tau2) : JSS_INVALID;

            const double mass2 = std::max(jet.m2(), 0.);
            const fastjet::PseudoJet groomedJet = softDrop(jet);
            const double msd = std::sqrt(std::max(groomedJet.m2(), 0.));

            outfile << (nJets == 0 ? "\n" : ",\n")
                    << "[" << entry << ", " << jetRank
                    << ", " << finite_or_invalid(pt)
                    << ", " << finite_or_invalid(jet.eta())
                    << ", " << finite_or_invalid(jet.phi_std())
                    << ", " << finite_or_invalid(std::sqrt(mass2))
                    << ", " << ratio_or_invalid(mass2, pt * pt * R * R)
                    << ", " << finite_or_invalid(msd)
                    << ", " << constituents.size()
                    << ", " << lha
                    << ", " << finite_or_invalid(e2)
                    << ", " << finite_or_invalid(e3)
                    << ", " << c2
                    << ", " << tau1 << ", " << tau2 << ", " << tau3
                    << ", " << tau21 << ", " << tau32 << "]";

            ++jetRank;
            ++nJets;
        }
    }

    outfile << "\n],\n\"n_events_read\": " << nToRead << ",\n\"n_jets\": " << nJets << "\n}\n";
    outfile.close();
    delete treeReader;

    if (!outfile.good()) {
        std::cerr << "Writing " << outputFile << " failed" << std::endl;
        exit(1);
    }
    std::cout << "# Wrote " << nJets << " jets from " << nToRead << " events in "
              << std::fixed << std::setprecision(1) << seconds_elapsed() << " s" << std::endl;
    std::cout << "# Completed JSS extraction" << std::endl;
}
