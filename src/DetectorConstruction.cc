#include "DetectorConstruction.hh"
#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4SystemOfUnits.hh"
#include "G4Material.hh"
#include "G4Element.hh"
#include "G4VisAttributes.hh"
#include "G4Colour.hh"

DetectorConstruction::DetectorConstruction() {}
DetectorConstruction::~DetectorConstruction() {}

G4VPhysicalVolume* DetectorConstruction::Construct()
{
    G4bool checkOverlaps = true;
    G4NistManager* nist = G4NistManager::Instance();

    // =========================================================
    // DIMENSIONS — Kodak Nuclear Track Emulsion Type A
    //   Single packet: 2 emulsion layers + 1 plastic base
    // =========================================================
    G4double plate_X   =  5.0 * cm;
    G4double plate_Y   =  5.0 * cm;

    G4double emul_Z    = 300.0 * um;   // 300 μm thickness
    G4double base_Z    = 200.0 * um;   // cellulose triacetate base
    G4double gelatin_Z =  1.0 * um;    // front gelatin protection

    G4int nBases    = 1;               // single packet
    G4int nEmulsion = nBases + 1;      // 2 emulsion layers

    // Total: 1 + 2×300 + 1×200 = 801 μm ≈ 0.8 mm
    G4double stack_Z = gelatin_Z
                     + nEmulsion * emul_Z
                     + nBases    * base_Z;

    G4double world_XY = 10.0 * cm;
    G4double world_Z  = 40.0 * cm;

    // =========================================================
    // MATERIALS
    // =========================================================
    G4Material* vacuum = nist->FindOrBuildMaterial("G4_Galactic");

    // Elements — defined once, shared across all materials
    G4Element* elH  = nist->FindOrBuildElement("H");
    G4Element* elC  = nist->FindOrBuildElement("C");
    G4Element* elN  = nist->FindOrBuildElement("N");
    G4Element* elO  = nist->FindOrBuildElement("O");
    G4Element* elAg = nist->FindOrBuildElement("Ag");
    G4Element* elBr = nist->FindOrBuildElement("Br");
    G4Element* elI  = nist->FindOrBuildElement("I");

    // ── Kodak Nuclear Track Emulsion Type A ───────────────────
    // Composition from Barkas (1963) and Geant4 nuclear emulsion
    // standard values for Kodak NTE:
    //   AgBr dominant crystal phase (~76%)
    //   Small AgI fraction (~0.3%) — "Type A" characteristic
    //   Gelatin binder provides H, C, N, O
    //
    // Mass fractions:
    //   H  : 3.81%   — gelatin (key neutron target!)
    //   C  : 10.50%  — gelatin
    //   N  : 2.10%   — gelatin
    //   O  : 6.60%   — gelatin
    //   Ag : 44.26%  — AgBr + AgI crystal phase
    //   Br : 32.40%  — AgBr
    //   I  : 0.33%   — AgI (small fraction, "Type A")
    //
    // Density: 3.3 g/cm³ (effective, from datasheet)
    // Sum: 3.81+10.50+2.10+6.60+44.26+32.40+0.33 = 100.00%
    G4Material* emulsion = new G4Material("Kodak_NTE_TypeA",
                                           3.3 * g/cm3, 7);
    emulsion->AddElement(elH,  0.0381);
    emulsion->AddElement(elC,  0.1050);
    emulsion->AddElement(elN,  0.0210);
    emulsion->AddElement(elO,  0.0660);
    emulsion->AddElement(elAg, 0.4426);
    emulsion->AddElement(elBr, 0.3240);
    emulsion->AddElement(elI,  0.0033);

    // ── Gelatin protection layer ───────────────────────────────
    // High-purity photographic gelatin (collagen-based protein)
    // Density: 1.3 g/cm³
    G4Material* gelatin = new G4Material("Gelatin",
                                          1.3 * g/cm3, 4);
    gelatin->AddElement(elH, 0.0700);
    gelatin->AddElement(elC, 0.5000);
    gelatin->AddElement(elN, 0.1700);
    gelatin->AddElement(elO, 0.2600);

    // ── Cellulose triacetate base (TAC) ───────────────────────
    // From image: "Cellulose triacetate or glass plate support"
    // Formula C12H16O8, MW=288
    // Mass fractions: C=144/288=0.500, H=16/288=0.056, O=128/288=0.444
    // Density: 1.28 g/cm³
    G4Material* triacetate = new G4Material("Triacetate",
                                             1.28 * g/cm3, 3);
    triacetate->AddElement(elC, 0.5000);
    triacetate->AddElement(elH, 0.0556);
    triacetate->AddElement(elO, 0.4444);

    // =========================================================
    // WORLD
    // =========================================================
    G4Box* solidWorld = new G4Box("World",
                                   0.5*world_XY,
                                   0.5*world_XY,
                                   0.5*world_Z);
    G4LogicalVolume* logicWorld = new G4LogicalVolume(solidWorld,
                                                       vacuum, "World");
    logicWorld->SetVisAttributes(G4VisAttributes::GetInvisible());

    G4VPhysicalVolume* physWorld = new G4PVPlacement(0,
                                    G4ThreeVector(), logicWorld,
                                    "World", 0, false, 0, checkOverlaps);

    // =========================================================
    // BUILD STACK
    //
    //   [Gelatin        1 μm ]  front protection
    //   [EmulsionLayer1 300 μm]  front emulsion (Kodak NTE Type A)
    //   [PlasticBase1   200 μm]  cellulose triacetate
    //   [EmulsionLayer2 300 μm]  back emulsion  (Kodak NTE Type A)
    //
    //   Total: 801 μm ≈ 0.8 mm
    // =========================================================

    G4VisAttributes* emulVis = new G4VisAttributes(
        G4Colour(1.0, 0.6, 0.0, 0.8));   // orange
    emulVis->SetForceSolid(true);

    G4VisAttributes* baseVis = new G4VisAttributes(
        G4Colour(0.6, 0.8, 1.0, 0.5));   // light blue
    baseVis->SetForceSolid(true);

    G4VisAttributes* gelatinVis = new G4VisAttributes(
        G4Colour(0.8, 1.0, 0.8, 0.9));   // pale green
    gelatinVis->SetForceSolid(true);

    G4Box* solidEmul = new G4Box("EmulsionLayer",
                                  0.5*plate_X, 0.5*plate_Y, 0.5*emul_Z);
    G4Box* solidBase = new G4Box("PlasticBase",
                                  0.5*plate_X, 0.5*plate_Y, 0.5*base_Z);
    G4Box* solidGel  = new G4Box("GelatinLayer",
                                  0.5*plate_X, 0.5*plate_Y, 0.5*gelatin_Z);

    G4double zCursor = -0.5 * stack_Z;

    // Gelatin protection
    {
        G4double zCenter = zCursor + 0.5*gelatin_Z;
        G4LogicalVolume* lv = new G4LogicalVolume(solidGel, gelatin,
                                                   "GelatinLayer");
        lv->SetVisAttributes(gelatinVis);
        new G4PVPlacement(0, G4ThreeVector(0.,0.,zCenter),
                          lv, "GelatinLayer", logicWorld,
                          false, 0, checkOverlaps);
        zCursor += gelatin_Z;
    }

    // Emulsion layers + base
    for (G4int i = 0; i < nEmulsion; i++)
    {
        G4double zEmul    = zCursor + 0.5*emul_Z;
        G4String emulName = "EmulsionLayer" + std::to_string(i+1);

        G4LogicalVolume* lvEmul = new G4LogicalVolume(solidEmul, emulsion,
                                                       emulName);
        lvEmul->SetVisAttributes(emulVis);
        new G4PVPlacement(0, G4ThreeVector(0.,0.,zEmul),
                          lvEmul, emulName, logicWorld,
                          false, i, checkOverlaps);
        zCursor += emul_Z;

        if (i < nBases)
        {
            G4double zBase    = zCursor + 0.5*base_Z;
            G4String baseName = "PlasticBase" + std::to_string(i+1);

            G4LogicalVolume* lvBase = new G4LogicalVolume(solidBase, triacetate,
                                                           baseName);
            lvBase->SetVisAttributes(baseVis);
            new G4PVPlacement(0, G4ThreeVector(0.,0.,zBase),
                              lvBase, baseName, logicWorld,
                              false, i, checkOverlaps);
            zCursor += base_Z;
        }
    }

    // =========================================================
    // SUMMARY
    // =========================================================
    G4cout << G4endl;
    G4cout << "=====================================================" << G4endl;
    G4cout << "  KODAK NTE TYPE A — SINGLE PACKET GEOMETRY" << G4endl;
    G4cout << "=====================================================" << G4endl;
    G4cout << "  Gelatin layer   : 1 × 1   μm  (front protection)" << G4endl;
    G4cout << "  Emulsion layers : " << nEmulsion
           << " × 300 μm  (Kodak NTE Type A, 3.3 g/cm³)" << G4endl;
    G4cout << "  Plastic base    : " << nBases
           << " × 200 μm  (triacetate, 1.28 g/cm³)" << G4endl;
    G4cout << "  Plate face      : 5 × 5 cm" << G4endl;
    G4cout << "  Total stack     : " << stack_Z/um << " μm = "
                                     << stack_Z/mm << " mm" << G4endl;
    G4cout << "  H mass fraction : 3.81% (key neutron target)" << G4endl;
    G4cout << "  AgI fraction    : 0.33% (Type A characteristic)" << G4endl;
    G4cout << "=====================================================" << G4endl;
    G4cout << G4endl;

    return physWorld;
}