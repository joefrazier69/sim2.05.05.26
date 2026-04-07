#include "RunAction.hh"
#include "G4Run.hh"
#include "G4AnalysisManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4ios.hh"

RunAction::RunAction()
    : G4UserRunAction(),
      fNtupleID(-1),
      fHID_Beam(-1),
      fHID_Ep(-1), fHID_En(-1), fHID_Theta(-1),
      fHID_L(-1),  fHID_Edep(-1), fHID_dEdx(-1)
{
    auto* am = G4AnalysisManager::Instance();
    am->SetVerboseLevel(1);
    am->SetNtupleMerging(true);
    BookHistograms();
    BookNtuple();
}

RunAction::~RunAction() {}

void RunAction::BookHistograms()
{
    auto* am = G4AnalysisManager::Instance();

    // 0. Incident neutron beam energy — filled every event
    fHID_Beam = am->CreateH1("hBeamEnergy",
        "Incident Neutron Energy (Watt); E_{n} [MeV]; Counts",
        200, 0., 15.);

    // 1. Recoil proton energy (0-100 MeV)
    fHID_Ep = am->CreateH1("h_Ep",
        "Recoil Proton Energy; E_{p} [MeV]; Counts",
        200, 0., 100.);

    // 2. Reconstructed neutron energy (0-150 MeV)
    fHID_En = am->CreateH1("h_En",
        "Reconstructed Neutron Energy; E_{n} [MeV]; Counts",
        200, 0., 150.);

    // 3. Recoil proton angle (0-90 deg)
    fHID_Theta = am->CreateH1("h_Theta",
        "Recoil Proton Angle; #theta_{p} [deg]; Counts",
        90, 0., 90.);

    // 4. Proton track length (0-10 mm)
    fHID_L = am->CreateH1("h_TrackLength",
        "Proton Track Length; L [mm]; Counts",
        200, 0., 10.);

    // 5. Proton energy deposit
    fHID_Edep = am->CreateH1("h_Edep",
        "Proton Energy Deposit; E_{dep} [MeV]; Counts",
        200, 0., 100.);

    // 6. Max dE/dx (Bragg peak identifier)
    fHID_dEdx = am->CreateH1("h_dEdx",
        "Max dE/dx; dE/dx [MeV/mm]; Counts",
        200, 0., 50.);
}

void RunAction::BookNtuple()
{
    auto* am = G4AnalysisManager::Instance();
    fNtupleID = am->CreateNtuple("EMULSION", "Emulsion detector data");

    am->CreateNtupleDColumn(fNtupleID, "Ep");          // col 0
    am->CreateNtupleDColumn(fNtupleID, "En_reco");     // col 1
    am->CreateNtupleDColumn(fNtupleID, "En_true");     // col 2
    am->CreateNtupleDColumn(fNtupleID, "theta_p");     // col 3
    am->CreateNtupleDColumn(fNtupleID, "TrackLength"); // col 4
    am->CreateNtupleDColumn(fNtupleID, "Edep");        // col 5
    am->CreateNtupleDColumn(fNtupleID, "MaxdEdx");     // col 6
    am->CreateNtupleIColumn(fNtupleID, "Plate");       // col 7
    am->CreateNtupleDColumn(fNtupleID, "StartX");      // col 8
    am->CreateNtupleDColumn(fNtupleID, "StartY");      // col 9
    am->CreateNtupleDColumn(fNtupleID, "StartZ");      // col 10
    am->CreateNtupleDColumn(fNtupleID, "EndX");        // col 11
    am->CreateNtupleDColumn(fNtupleID, "EndY");        // col 12
    am->CreateNtupleDColumn(fNtupleID, "EndZ");        // col 13
    am->CreateNtupleDColumn(fNtupleID, "L_Plate1");    // col 14
    am->CreateNtupleDColumn(fNtupleID, "L_Plate2");    // col 15

    am->FinishNtuple(fNtupleID);
}

void RunAction::BeginOfRunAction(const G4Run* run)
{
    auto* am = G4AnalysisManager::Instance();
    am->OpenFile("EMULSION_output.root");

    G4cout << G4endl;
    G4cout << "=====================================================" << G4endl;
    G4cout << "  EMULSION SIMULATION — RUN " << run->GetRunID() << G4endl;
    G4cout << "  Neutron energy : Watt fission (peak ~0.72 MeV, mean ~2 MeV)" << G4endl;
    G4cout << "  Material       : OPERA/Fuji emulsion (2.71 g/cm3)" << G4endl;
    G4cout << "  Geometry       : Boron(1um)+Emul(70um)+Base(210um)+Emul(70um)" << G4endl;
    G4cout << "  Output         : EMULSION_output.root" << G4endl;
    G4cout << "=====================================================" << G4endl;
}

void RunAction::EndOfRunAction(const G4Run* run)
{
    auto* am = G4AnalysisManager::Instance();
    am->Write();
    am->CloseFile();

    G4cout << G4endl;
    G4cout << "  Events processed : " << run->GetNumberOfEvent() << G4endl;
    G4cout << "  Output written   : EMULSION_output.root" << G4endl;
    G4cout << "=====================================================" << G4endl;
}

// ── Fill methods ──────────────────────────────────────────────

void RunAction::FillBeamEnergy(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fHID_Beam  >= 0) am->FillH1(fHID_Beam, v/MeV);
}
void RunAction::FillEp(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fHID_Ep    >= 0) am->FillH1(fHID_Ep,   v/MeV);
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 0, v/MeV);
}
void RunAction::FillEn(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fHID_En    >= 0) am->FillH1(fHID_En,   v/MeV);
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 1, v/MeV);
}
void RunAction::FillTrueEn(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 2, v/MeV);
}
void RunAction::FillTheta(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fHID_Theta >= 0) am->FillH1(fHID_Theta, v);
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 3, v);
}
void RunAction::FillTrackLength(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fHID_L     >= 0) am->FillH1(fHID_L,    v/mm);
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 4, v/mm);
}
void RunAction::FillEdep(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fHID_Edep  >= 0) am->FillH1(fHID_Edep, v/MeV);
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 5, v/MeV);
}
void RunAction::FillMaxdEdx(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fHID_dEdx  >= 0) am->FillH1(fHID_dEdx, v/(MeV/mm));
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 6, v/(MeV/mm));
}
void RunAction::FillInteractionPlate(G4int v) {
    auto* am = G4AnalysisManager::Instance();
    if (fNtupleID  >= 0) am->FillNtupleIColumn(fNtupleID, 7, v+1);
}
void RunAction::FillStartX(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 8,  v/mm);
}
void RunAction::FillStartY(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 9,  v/mm);
}
void RunAction::FillStartZ(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 10, v/mm);
}
void RunAction::FillEndX(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 11, v/mm);
}
void RunAction::FillEndY(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 12, v/mm);
}
void RunAction::FillEndZ(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 13, v/mm);
}
void RunAction::FillTrackPlate1(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 14, v/mm);
}
void RunAction::FillTrackPlate2(G4double v) {
    auto* am = G4AnalysisManager::Instance();
    if (fNtupleID  >= 0) am->FillNtupleDColumn(fNtupleID, 15, v/mm);
}
void RunAction::AddNtupleRow() {
    auto* am = G4AnalysisManager::Instance();
    if (fNtupleID >= 0) am->AddNtupleRow(fNtupleID);
}