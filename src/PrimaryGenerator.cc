#include "PrimaryGenerator.hh"
#include "RunAction.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4ParticleDefinition.hh"
#include "G4SystemOfUnits.hh"
#include "Randomize.hh"
#include "G4ThreeVector.hh"
#include "G4RunManager.hh"
#include "CLHEP/Random/RandLandau.h"

PrimaryGenerator::PrimaryGenerator()
    : fLastEnergy(0.)
{
    fParticleGun = new G4ParticleGun(1);

    G4ParticleTable* table = G4ParticleTable::GetParticleTable();
    fParticleGun->SetParticleDefinition(table->FindParticle("neutron"));

    fParticleGun->SetParticlePosition(G4ThreeVector(0., 0., -15.*cm));
    fParticleGun->SetParticleMomentumDirection(G4ThreeVector(0., 0., 1.));
}

PrimaryGenerator::~PrimaryGenerator()
{
    delete fParticleGun;
}

void PrimaryGenerator::GeneratePrimaries(G4Event* anEvent)
{
    const G4double mpv   = 7.0 * MeV;
    const G4double sigma =  3.0 * MeV;
    const G4double Emin  =  2.0 * MeV;
    const G4double Emax  = 70.0 * MeV;

    G4double energy = 0.;
    do {
        G4double L = CLHEP::RandLandau::shoot();
        energy = mpv + sigma * L;
    } while (energy < Emin || energy > Emax);

    fParticleGun->SetParticleEnergy(energy);
    fLastEnergy = energy;

    // ── Fill beam energy histogram every event ────────────────
    // This records ALL 100000 neutrons regardless of interaction
    const RunAction* ra = static_cast<const RunAction*>(
        G4RunManager::GetRunManager()->GetUserRunAction());
    if (ra) const_cast<RunAction*>(ra)->FillBeamEnergy(energy);

    fParticleGun->GeneratePrimaryVertex(anEvent);
}