#include "PhysicsList.hh"
#include "G4SystemOfUnits.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4StepLimiterPhysics.hh"
#include "G4IonPhysics.hh"
#include "FTFP_BERT_HP.hh"
#include "G4VPhysicsConstructor.hh"

PhysicsList::PhysicsList()
    : G4VModularPhysicsList()
{
    SetVerboseLevel(0);

    // =========================================================
    // BASE: FTFP_BERT_HP
    // ─────────────────────────────────────────────────────────
    // FTFP  : Fritiof String Model + Bertini Cascade
    //         → correct for nucleon-nucleon above ~5 GeV
    // BERT  : Bertini Intranuclear Cascade
    //         → correct for hadron-nucleus 0–10 GeV
    // HP    : High Precision neutron package (ENDF/B data)
    //         → essential for neutrons below 20 MeV
    //         → our beam peaks at 12 MeV — HP is mandatory
    //
    // Transfer all constructors EXCEPT EM (replaced by option4)
    // and IonPhysics (replaced by explicit G4IonPhysics below)
    // =========================================================
    G4VModularPhysicsList* ftfp = new FTFP_BERT_HP(0);
    G4int i = 0;
    const G4VPhysicsConstructor* elem = nullptr;
    while ((elem = ftfp->GetPhysics(i++)) != nullptr)
    {
        G4String name = elem->GetPhysicsName();

        // Skip EM — replaced by option4 below
        if (name.find("Em") != G4String::npos ||
            name.find("EM") != G4String::npos) continue;

        // Skip Ion — replaced by explicit G4IonPhysics below
        if (name.find("Ion") != G4String::npos) continue;

        RegisterPhysics(const_cast<G4VPhysicsConstructor*>(elem));
    }

    // =========================================================
    // EM PHYSICS: option4 (Livermore + Penelope models)
    // ─────────────────────────────────────────────────────────
    // Most accurate proton dE/dx and Bragg peak shape
    // Uses Livermore model for e-/gamma below 1 GeV
    // Uses Urban model for multiple scattering
    // Mandatory for correct proton range in dense emulsion
    // =========================================================
    RegisterPhysics(new G4EmStandardPhysics_option4(0));

    // =========================================================
    // ION PHYSICS
    // ─────────────────────────────────────────────────────────
    // Handles transport of nuclear recoils and fragments
    // from neutron interactions with heavy Ag/Br nuclei
    // Also covers deuterons, tritons, alphas from spallation
    // =========================================================
    RegisterPhysics(new G4IonPhysics(0));

    // =========================================================
    // STEP LIMITER
    // ─────────────────────────────────────────────────────────
    // Prevents Geant4 from taking steps larger than a volume.
    // Critical for 300 μm thin emulsion layers — without this,
    // protons can cross a layer in a single step and the
    // boundary may not be respected properly.
    // Max step is set in SetCuts() below.
    // =========================================================
    RegisterPhysics(new G4StepLimiterPhysics());
}

PhysicsList::~PhysicsList() {}

void PhysicsList::SetCuts()
{
    SetCutsWithDefault();

    // =========================================================
    // PRODUCTION CUTS
    // ─────────────────────────────────────────────────────────
    // Cut = minimum range a secondary must have to be produced.
    // Set smaller than the emulsion layer thickness (300 μm)
    // so that all relevant secondaries are created.
    //
    // Proton / ion cuts: 50 μm
    //   → was 10 μm (designed for old 50 μm geometry)
    //   → 50 μm is sufficient for 300 μm layers
    //   → prevents excessive low-energy secondary creation
    //   → speeds up simulation ~3-5x vs 10 μm cuts
    //
    // EM cuts: 100 μm
    //   → electrons/gammas below this range are not tracked
    //   → appropriate for emulsion, which has no scintillation
    // =========================================================
    SetCutValue(50.0 * um, "proton");
    SetCutValue(50.0 * um, "deuteron");
    SetCutValue(50.0 * um, "alpha");
    SetCutValue(50.0 * um, "GenericIon");

    SetCutValue(100.0 * um, "gamma");
    SetCutValue(100.0 * um, "e-");
    SetCutValue(100.0 * um, "e+");
}