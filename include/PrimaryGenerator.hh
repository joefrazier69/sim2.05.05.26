#ifndef PRIMARYGENERATOR_HH
#define PRIMARYGENERATOR_HH

#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4ParticleGun.hh"
#include "G4Event.hh"

class PrimaryGenerator : public G4VUserPrimaryGeneratorAction
{
public:
    PrimaryGenerator();
    ~PrimaryGenerator() override;
    void GeneratePrimaries(G4Event* anEvent) override;

    G4double GetLastEnergy() const { return fLastEnergy; }

    void SetGammasPerEvent(G4int n) { fGammasPerEvent = n; }
    G4int GetGammasPerEvent() const { return fGammasPerEvent; }

private:
    G4ParticleGun* fParticleGun;
    G4double       fLastEnergy;
    G4int          fGammasPerEvent;

    // Watt fission spectrum for neutron energy sampling
    G4double WattSpectrum(G4double E);
    G4double SampleNeutronEnergy();

    // VVER-1200 gamma background spectrum
    G4double GammaSpectrumShape(G4double E);
    G4double SampleGammaEnergy();
};

#endif