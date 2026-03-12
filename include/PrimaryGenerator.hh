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

private:
    G4ParticleGun* fParticleGun;
    G4double       fLastEnergy;
};

#endif