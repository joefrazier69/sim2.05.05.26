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

    // Detector dimensions
    G4double plate_X = 5.0 * cm;
    G4double plate_Y = 5.0 * cm;

    G4double boron_Z = 1.0 * um;
    G4double emul_Z  = 70.0 * um;
    G4double base_Z  = 210.0 * um;

    G4double stack_Z = boron_Z + 2*emul_Z + base_Z;

    G4double world_XY = 10.0 * cm;
    G4double world_Z  = 40.0 * cm;

    // Materials

    G4Material* vacuum = nist->FindOrBuildMaterial("G4_Galactic");

    // Elements
    G4Element* elH  = new G4Element("Hydrogen",  "H",  1.,   1.01*g/mole);
    G4Element* elC  = new G4Element("Carbon",    "C",  6.,  12.01*g/mole);
    G4Element* elN  = new G4Element("Nitrogen",  "N",  7.,  14.01*g/mole);
    G4Element* elO  = new G4Element("Oxygen",    "O",  8.,  16.00*g/mole);
    G4Element* elNa = new G4Element("Sodium",    "Na", 11., 22.99*g/mole);
    G4Element* elSi = new G4Element("Silicon",   "Si", 14., 28.09*g/mole);
    G4Element* elS  = new G4Element("Sulphur",   "S",  16., 32.07*g/mole);
    G4Element* elK  = new G4Element("Potassium", "K",  19., 39.10*g/mole);
    G4Element* elBr = new G4Element("Bromine",   "Br", 35., 79.90*g/mole);
    G4Element* elSr = new G4Element("Strontium", "Sr", 38., 87.62*g/mole);
    G4Element* elAg = new G4Element("Silver",    "Ag", 47., 107.87*g/mole);
    G4Element* elI  = new G4Element("Iodine",    "I",  53., 126.91*g/mole);
    G4Element* elBa = new G4Element("Barium",    "Ba", 56., 137.33*g/mole);

    // OPERA emulsion (Fuji film industries, 2.71 g/cm3, 13 elements)
    // AgBr(I) crystal phase + gelatin binder + trace elements
    G4Material* emulsion = new G4Material("OPERAem", 2.71*g/cm3, 13);
    emulsion->AddElement(elAg, 0.3834);
    emulsion->AddElement(elBr, 0.2786);
    emulsion->AddElement(elI,  0.0081);
    emulsion->AddElement(elC,  0.1300);
    emulsion->AddElement(elN,  0.0481);
    emulsion->AddElement(elO,  0.1243);
    emulsion->AddElement(elH,  0.0240);
    emulsion->AddElement(elS,  0.0009);
    emulsion->AddElement(elSi, 0.0008);
    emulsion->AddElement(elNa, 0.0008);
    emulsion->AddElement(elSr, 0.0002);
    emulsion->AddElement(elBa, 0.0001);
    emulsion->AddElement(elK,  0.0005);

    // Boron converter
    G4Material* boron = nist->FindOrBuildMaterial("G4_B");

    // Polystyrene base (C8H8, 1.06 g/cm3)
    G4Material* base = nist->FindOrBuildMaterial("G4_POLYSTYRENE");

    // --- World volume ---

    G4Box* solidWorld = new G4Box("World", 0.5*world_XY, 0.5*world_XY, 0.5*world_Z);
    G4LogicalVolume* logicWorld = new G4LogicalVolume(solidWorld, vacuum, "World");
    logicWorld->SetVisAttributes(G4VisAttributes::GetInvisible());

    G4VPhysicalVolume* physWorld = new G4PVPlacement(
        0, G4ThreeVector(), logicWorld, "World", 0, false, 0, checkOverlaps);

    // --- Stack: Boron(1) + Emulsion(70) + Base(210) + Emulsion(70) ---

    G4VisAttributes* boronVis = new G4VisAttributes(G4Colour(0.6, 0.2, 0.6, 0.9));
    boronVis->SetForceSolid(true);
    G4VisAttributes* emulVis = new G4VisAttributes(G4Colour(1.0, 0.6, 0.0, 0.8));
    emulVis->SetForceSolid(true);
    G4VisAttributes* baseVis = new G4VisAttributes(G4Colour(0.6, 0.8, 1.0, 0.5));
    baseVis->SetForceSolid(true);

    G4double zCursor = -0.5 * stack_Z;

    // Boron converter (1 um)
    {
        G4Box* solid = new G4Box("BoronLayer", 0.5*plate_X, 0.5*plate_Y, 0.5*boron_Z);
        G4LogicalVolume* lv = new G4LogicalVolume(solid, boron, "BoronLayer");
        lv->SetVisAttributes(boronVis);
        new G4PVPlacement(0, G4ThreeVector(0,0, zCursor + 0.5*boron_Z),
                          lv, "BoronLayer", logicWorld, false, 0, checkOverlaps);
        zCursor += boron_Z;
    }

    // Front emulsion (OPERA/Fuji)
    {
        G4Box* solid = new G4Box("EmulsionLayer", 0.5*plate_X, 0.5*plate_Y, 0.5*emul_Z);
        G4LogicalVolume* lv = new G4LogicalVolume(solid, emulsion, "EmulsionLayer1");
        lv->SetVisAttributes(emulVis);
        new G4PVPlacement(0, G4ThreeVector(0,0, zCursor + 0.5*emul_Z),
                          lv, "EmulsionLayer1", logicWorld, false, 0, checkOverlaps);
        zCursor += emul_Z;
    }

    // Plastic base (Polystyrene)
    {
        G4Box* solid = new G4Box("PlasticBase", 0.5*plate_X, 0.5*plate_Y, 0.5*base_Z);
        G4LogicalVolume* lv = new G4LogicalVolume(solid, base, "PlasticBase1");
        lv->SetVisAttributes(baseVis);
        new G4PVPlacement(0, G4ThreeVector(0,0, zCursor + 0.5*base_Z),
                          lv, "PlasticBase1", logicWorld, false, 0, checkOverlaps);
        zCursor += base_Z;
    }

    // Back emulsion (OPERA/Fuji)
    {
        G4Box* solid = new G4Box("EmulsionLayer", 0.5*plate_X, 0.5*plate_Y, 0.5*emul_Z);
        G4LogicalVolume* lv = new G4LogicalVolume(solid, emulsion, "EmulsionLayer2");
        lv->SetVisAttributes(emulVis);
        new G4PVPlacement(0, G4ThreeVector(0,0, zCursor + 0.5*emul_Z),
                          lv, "EmulsionLayer2", logicWorld, false, 1, checkOverlaps);
        zCursor += emul_Z;
    }

    // Print summary
    G4cout << "---\n"
           << "  Single pocket emulsion detector (OPERA/Fuji)\n"
           << "  Boron:    1 um    |  Emulsion: 2 x 70 um (2.71 g/cm3)\n"
           << "  Base:     210 um  |  Polystyrene (1.06 g/cm3)\n"
           << "  Total:    " << stack_Z/um << " um\n"
           << "  Face:     5 x 5 cm\n"
           << "  H fraction: 2.40%\n"
           << "---" << G4endl;

    return physWorld;
}