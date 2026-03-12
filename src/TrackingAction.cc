#include "TrackingAction.hh"
#include "G4Proton.hh"
#include "G4Neutron.hh"
#include "G4Track.hh"
#include "G4ios.hh"
#include "G4SystemOfUnits.hh"

TrackingAction::TrackingAction()
    : G4UserTrackingAction()
{}

TrackingAction::~TrackingAction() {}

void TrackingAction::PreUserTrackingAction(const G4Track* track)
{
    G4ParticleDefinition* pd = track->GetDefinition();

    // Keep primary neutron — beam particle
    if (pd == G4Neutron::NeutronDefinition()) return;

    // Keep ALL protons — both primary and secondary
    // Secondary protons = recoil protons from n-p scatter
    if (pd == G4Proton::ProtonDefinition())
    {
        G4cout << "[TRACKING] Proton kept alive"
               << " | parentID=" << track->GetParentID()
               << " | Ep=" << track->GetKineticEnergy()/MeV << " MeV"
               << G4endl;
        return;
    }

    // Kill everything else
    const_cast<G4Track*>(track)->SetTrackStatus(fStopAndKill);
}

void TrackingAction::PostUserTrackingAction(const G4Track*) {}