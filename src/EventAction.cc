#include "EventAction.hh"
#include "SteppingAction.hh"
#include "RunAction.hh"
#include "G4Event.hh"
#include "G4PrimaryVertex.hh"
#include "G4PrimaryParticle.hh"
#include "G4SystemOfUnits.hh"
#include "G4PhysicalConstants.hh"
#include "G4ios.hh"

EventAction::EventAction(SteppingAction* sa, RunAction* ra)
    : G4UserEventAction(),
      fNTotalEvents(0),
      fNElasticEvents(0),
      fSteppingAction(sa),
      fRunAction(ra)
{}

EventAction::~EventAction() {}

void EventAction::BeginOfEventAction(const G4Event*)
{
    fSteppingAction->Reset();
    fNTotalEvents++;
}

void EventAction::EndOfEventAction(const G4Event* event)
{
    G4bool npElastic  = fSteppingAction->GetNPElasticOccurred();
    G4bool inEmulsion = fSteppingAction->GetProtonCreatedInEmulsion();
    G4double Ep       = fSteppingAction->GetRecoilProtonEnergy();

    // Only fill ROOT if a valid n-p elastic scatter occurred
    // inside an emulsion layer
    if (!npElastic || !inEmulsion || Ep <= 0.) return;

    fNElasticEvents++;

    if (!fRunAction) return;

    G4double theta_deg = fSteppingAction->GetRecoilProtonAngle()
                         * (180.0 / CLHEP::pi);

    // ── True neutron energy from primary vertex ────────────────
    G4double En_true = 0.;
    G4PrimaryVertex* pv = event->GetPrimaryVertex();
    if (pv) {
        G4PrimaryParticle* pp = pv->GetPrimary();
        if (pp) En_true = pp->GetKineticEnergy();
    }

    // ── Fill all observables ──────────────────────────────────
    fRunAction->FillEp         (Ep);
    fRunAction->FillEn         (fSteppingAction->GetReconstructedNeutronEnergy());
    fRunAction->FillTrueEn     (En_true);
    fRunAction->FillTheta      (theta_deg);
    fRunAction->FillTrackLength(fSteppingAction->GetProtonTrackLength());
    fRunAction->FillEdep       (fSteppingAction->GetProtonEnergyDeposit());
    fRunAction->FillMaxdEdx    (fSteppingAction->GetMaxdEdx());

    // Interaction layer (0-based → stored as 1-based in ROOT)
    fRunAction->FillInteractionPlate(fSteppingAction->GetInteractionLayer());

    // Vertex and endpoint positions
    G4ThreeVector start = fSteppingAction->GetProtonStartPoint();
    G4ThreeVector end   = fSteppingAction->GetProtonEndPoint();
    fRunAction->FillStartX(start.x());
    fRunAction->FillStartY(start.y());
    fRunAction->FillStartZ(start.z());
    fRunAction->FillEndX  (end.x());
    fRunAction->FillEndY  (end.y());
    fRunAction->FillEndZ  (end.z());

    // Per-layer track lengths — 2 emulsion layers
    fRunAction->FillTrackPlate1(fSteppingAction->GetTrackLengthLayer(0));
    fRunAction->FillTrackPlate2(fSteppingAction->GetTrackLengthLayer(1));

    fRunAction->AddNtupleRow();

    // ── Print every 1000 events ───────────────────────────────
    G4int evID = event->GetEventID();
    if (evID % 1000 == 0)
    {
        G4double eff = 100. * fNElasticEvents / (G4double)fNTotalEvents;
        G4cout << "[Event " << evID << "]"
               << "  Layer=" << fSteppingAction->GetInteractionLayer() + 1
               << "  Ep="   << Ep/MeV                                  << " MeV"
               << "  θ="    << theta_deg                               << " deg"
               << "  L="    << fSteppingAction->GetProtonTrackLength()/mm << " mm"
               << "  Eff="  << eff                                     << "%"
               << G4endl;
    }
}