#ifndef EVENTACTION_HH
#define EVENTACTION_HH

#include "G4UserEventAction.hh"
#include "G4ThreeVector.hh"
#include "globals.hh"

class SteppingAction;
class RunAction;

class EventAction : public G4UserEventAction
{
public:
    EventAction(SteppingAction* steppingAction, RunAction* runAction);
    ~EventAction() override;

    void BeginOfEventAction(const G4Event* event) override;
    void EndOfEventAction  (const G4Event* event) override;

    // Running totals for efficiency tracking
    G4int fNTotalEvents;
    G4int fNElasticEvents;

private:
    SteppingAction* fSteppingAction;
    RunAction*      fRunAction;
};

#endif