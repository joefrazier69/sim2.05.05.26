#include "PrimaryGenerator.hh"
#include "RunAction.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4ParticleDefinition.hh"
#include "G4SystemOfUnits.hh"
#include "Randomize.hh"
#include "G4ThreeVector.hh"
#include "G4RunManager.hh"
#include <cmath>

PrimaryGenerator::PrimaryGenerator()
    : fLastEnergy(0.),
      fGammasPerEvent(7)
{
    fParticleGun = new G4ParticleGun(1);
}

PrimaryGenerator::~PrimaryGenerator()
{
    delete fParticleGun;
}

// Watt fission spectrum: P(E) = 0.4865 * sinh(sqrt(2E)) * exp(-E)
// For 235U thermal fission neutrons
// Peak ~ 0.72 MeV, Mean ~ 2.0 MeV
G4double PrimaryGenerator::WattSpectrum(G4double E)
{
    return 0.4865 * std::sinh(std::sqrt(2.0 * E)) * std::exp(-E);
}

// Rejection sampling from Watt spectrum
G4double PrimaryGenerator::SampleNeutronEnergy()
{
    const G4double Emin = 0.1;    // MeV
    const G4double Emax = 12.0;   // MeV
    const G4double maxVal = 0.36; // just above peak value of 0.3574

    G4double E, val;
    do {
        E   = Emin + (Emax - Emin) * G4UniformRand();
        val = WattSpectrum(E);
    } while (G4UniformRand() * maxVal > val);

    return E * MeV;
}

// VVER-1200 in-core gamma spectrum shape
G4double PrimaryGenerator::GammaSpectrumShape(G4double E)
{
    const G4double continuum_soft = 1.00 * std::exp(-E / 0.75);
    const G4double continuum_hard = 0.22 * std::exp(-E / 2.20);
    const G4double g511  = 0.10 * std::exp(-0.5 * std::pow((E - 0.511) / 0.08, 2.0));
    const G4double g2223 = 0.18 * std::exp(-0.5 * std::pow((E - 2.223) / 0.18, 2.0));
    const G4double g6MeV = 0.05 * std::exp(-0.5 * std::pow((E - 6.10)  / 0.45, 2.0));
    return continuum_soft + continuum_hard + g511 + g2223 + g6MeV;
}

// Rejection sampling from the gamma spectrum
G4double PrimaryGenerator::SampleGammaEnergy()
{
    const G4double Emin = 0.1;
    const G4double Emax = 10.0;
    const G4double maxVal = GammaSpectrumShape(Emin) * 1.1;

    G4double E, val;
    do {
        E   = Emin + (Emax - Emin) * G4UniformRand();
        val = GammaSpectrumShape(E);
    } while (G4UniformRand() * maxVal > val);

    return E * MeV;
}

void PrimaryGenerator::GeneratePrimaries(G4Event* anEvent)
{
    G4ParticleTable* table = G4ParticleTable::GetParticleTable();

    // ==========================================================
    // 1. NEUTRON — square-pyramid cone from -z (left side)
    //    Watt fission spectrum for 235U
    // ==========================================================
    fParticleGun->SetParticleDefinition(table->FindParticle("neutron"));

    G4double sourceZ  = -15.0 * cm;
    G4double detHalfX =   2.5 * cm;
    G4double detHalfY =   2.5 * cm;
    G4double dist     =  15.0 * cm;

    fParticleGun->SetParticlePosition(G4ThreeVector(0., 0., sourceZ));

    G4double tanThetaX = detHalfX / dist;
    G4double tanThetaY = detHalfY / dist;
    G4double tx = tanThetaX * (2.0 * G4UniformRand() - 1.0);
    G4double ty = tanThetaY * (2.0 * G4UniformRand() - 1.0);

    G4ThreeVector nDir(tx, ty, 1.0);
    fParticleGun->SetParticleMomentumDirection(nDir.unit());

    // Sample from Watt fission spectrum
    G4double energy = SampleNeutronEnergy();

    fParticleGun->SetParticleEnergy(energy);
    fLastEnergy = energy;

    const RunAction* ra = static_cast<const RunAction*>(
        G4RunManager::GetRunManager()->GetUserRunAction());
    if (ra) const_cast<RunAction*>(ra)->FillBeamEnergy(energy);

    fParticleGun->GeneratePrimaryVertex(anEvent);

    // ==========================================================
    // 2. GAMMA BACKGROUND — rectangular sheet from -z (left side)
    // ==========================================================
    fParticleGun->SetParticleDefinition(table->FindParticle("gamma"));

    G4double gammaZ     = -14.0 * cm;
    G4double sheetHalfX =   3.0 * cm;
    G4double sheetHalfY =   3.0 * cm;

    for (G4int i = 0; i < fGammasPerEvent; i++)
    {
        G4double gX = sheetHalfX * (2.0 * G4UniformRand() - 1.0);
        G4double gY = sheetHalfY * (2.0 * G4UniformRand() - 1.0);

        fParticleGun->SetParticlePosition(G4ThreeVector(gX, gY, gammaZ));
        fParticleGun->SetParticleMomentumDirection(G4ThreeVector(0., 0., 1.));
        fParticleGun->SetParticleEnergy(SampleGammaEnergy());
        fParticleGun->GeneratePrimaryVertex(anEvent);
    }
}