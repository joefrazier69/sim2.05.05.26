// plot.C — NIT EMULSION detector analysis
// Single pocket: Boron(100um) + Emul(70um) + Base(210um) + Emul(70um)
// Run: root -l → .L plot.C → plot()

void plot()
{
    TFile* f = TFile::Open("EMULSION_output.root");
    if (!f || f->IsZombie()) { printf("Cannot open file!\n"); return; }

    TTree* tree = (TTree*)f->Get("EMULSION");
    if (!tree) { printf("Cannot find EMULSION tree!\n"); return; }

    gStyle->SetOptStat(1111);
    gStyle->SetPadGridX(true);
    gStyle->SetPadGridY(true);
    gStyle->SetPalette(kBird);

    // ── Beam energy histogram (all events, from PrimaryGenerator) ──
    TH1* hBeam = (TH1*)f->Get("hBeamEnergy");
    if (hBeam) {
        hBeam->SetFillColor(kGray);
        hBeam->SetLineColor(kBlack);
        hBeam->SetLineWidth(2);
        hBeam->GetXaxis()->SetRangeUser(0, 12);
    } else {
        printf("WARNING: hBeamEnergy not found in file!\n");
    }

    // Minimum proton energy cut to reject nuclear reaction products
    const char* epCut = "Ep>0.05";

    // ── Recoil proton energy (0-10 MeV) ──
    TH1D* hEp = new TH1D("hEp",
        "Recoil Proton Energy; E_{p} [MeV]; Counts",
        100, 0, 10);
    tree->Draw("Ep >> hEp", epCut, "goff");
    hEp->SetFillColor(kBlue-7);
    hEp->SetLineColor(kBlue+1);
    hEp->SetLineWidth(2);

    // ── Reconstructed neutron energy (0-20 MeV) ──
    TH1D* hEn = new TH1D("hEn",
        "Reconstructed Neutron Energy; E_{n,reco} [MeV]; Counts",
        100, 0, 20);
    tree->Draw("En_reco >> hEn", epCut, "goff");
    hEn->SetFillColor(kRed-7);
    hEn->SetLineColor(kRed+1);
    hEn->SetLineWidth(2);

    // ── True neutron energy (0-20 MeV) ──
    TH1D* hEtrue = new TH1D("hEtrue",
        "True Neutron Energy (Landau input); E_{n,true} [MeV]; Counts",
        100, 0, 20);
    tree->Draw("En_true >> hEtrue", epCut, "goff");
    hEtrue->SetFillColor(kCyan-7);
    hEtrue->SetLineColor(kCyan+1);
    hEtrue->SetLineWidth(2);

    // ── Recoil proton angle in radians ──
    TH1D* hTheta = new TH1D("hTheta",
        "Recoil Proton Angle; #theta_{p} [rad]; Counts",
        90, 0, TMath::PiOver2());
    tree->Draw("theta_p*TMath::DegToRad() >> hTheta", epCut, "goff");
    hTheta->SetFillColor(kGreen-7);
    hTheta->SetLineColor(kGreen+1);
    hTheta->SetLineWidth(2);

    // ── Track length in micrometers (0-100 um) ──
    TH1D* hL = new TH1D("hL",
        "Proton Track Length; L [#mum]; Counts",
        100, 0, 100);
    tree->Draw("TrackLength*1000 >> hL", epCut, "goff");
    hL->SetFillColor(kOrange-3);
    hL->SetLineColor(kOrange+1);
    hL->SetLineWidth(2);

    // ── Interaction layer (1-2) ──
    TH1D* hLayer = new TH1D("hLayer",
        "Interaction Layer; Layer Number; Counts",
        2, 0.5, 2.5);
    tree->Draw("Plate >> hLayer", epCut, "goff");
    hLayer->SetFillColor(kViolet-7);
    hLayer->SetLineColor(kViolet+1);
    hLayer->SetLineWidth(2);

    // ── En_reco vs Ep 2D (tightened) ──
    TH2D* h2 = new TH2D("h2",
        "E_{n,reco} vs E_{p}; E_{p} [MeV]; E_{n,reco} [MeV]",
        50, 0, 10, 50, 0, 20);
    tree->Draw("En_reco:Ep >> h2", epCut, "goff");

    TLine* diag = new TLine(0., 0., 10., 10.);
    diag->SetLineColor(kWhite);
    diag->SetLineStyle(2);
    diag->SetLineWidth(2);

    // ── Combined canvas — 3×3 grid ──
    TCanvas* c1 = new TCanvas("c1", "EMULSION Results", 1800, 1200);
    c1->Divide(3, 3);

    c1->cd(1); gPad->SetLeftMargin(0.15); if (hBeam) hBeam->Draw("HIST");
    c1->cd(2); gPad->SetLeftMargin(0.15); hEtrue->Draw("HIST");
    c1->cd(3); gPad->SetLeftMargin(0.15); hEp->Draw("HIST");
    c1->cd(4); gPad->SetLeftMargin(0.15); hEn->Draw("HIST");
    c1->cd(5); gPad->SetLeftMargin(0.15); hTheta->Draw("HIST");
    c1->cd(6); gPad->SetLeftMargin(0.15); hL->Draw("HIST");
    c1->cd(7); gPad->SetLeftMargin(0.15); hLayer->Draw("HIST");
    c1->cd(8); gPad->SetLeftMargin(0.15); gPad->SetRightMargin(0.15);
    h2->Draw("COLZ"); diag->Draw("same");

    c1->Update();
    c1->SaveAs("EMULSION_plots.png");

    // ── Individual canvases ──

    TCanvas* cBeam = new TCanvas("cBeam", "Beam Neutron Energy (all events)", 800, 600);
    cBeam->SetLeftMargin(0.15); if (hBeam) hBeam->Draw("HIST");
    cBeam->SaveAs("EMULSION_Beam.png");

    TCanvas* cEt = new TCanvas("cEt", "True Neutron Energy", 800, 600);
    cEt->SetLeftMargin(0.15); hEtrue->Draw("HIST");
    cEt->SaveAs("EMULSION_En_true.png");

    TCanvas* cEp = new TCanvas("cEp", "Recoil Proton Energy", 800, 600);
    cEp->SetLeftMargin(0.15); hEp->Draw("HIST");
    cEp->SaveAs("EMULSION_Ep.png");

    TCanvas* cEn = new TCanvas("cEn", "Reconstructed Neutron Energy", 800, 600);
    cEn->SetLeftMargin(0.15); hEn->Draw("HIST");
    cEn->SaveAs("EMULSION_En.png");

    TCanvas* cTheta = new TCanvas("cTheta", "Recoil Proton Angle", 800, 600);
    cTheta->SetLeftMargin(0.15); hTheta->Draw("HIST");
    cTheta->SaveAs("EMULSION_Theta.png");

    TCanvas* cL = new TCanvas("cL", "Proton Track Length", 800, 600);
    cL->SetLeftMargin(0.15); hL->Draw("HIST");
    cL->SaveAs("EMULSION_TrackLength.png");

    TCanvas* cLay = new TCanvas("cLay", "Interaction Layer", 800, 600);
    cLay->SetLeftMargin(0.15); hLayer->Draw("HIST");
    cLay->SaveAs("EMULSION_Layer.png");

    TCanvas* c2D = new TCanvas("c2D", "En vs Ep", 800, 600);
    c2D->SetLeftMargin(0.15); c2D->SetRightMargin(0.15);
    h2->Draw("COLZ"); diag->Draw("same");
    c2D->SaveAs("EMULSION_En_vs_Ep.png");

    // ── Statistics ──
    printf("\n========================================\n");
    printf("  NIT EMULSION — Landau spectrum\n");
    printf("  Single pocket: B(100)+Emul(70)+Base(210)+Emul(70)\n");
    printf("========================================\n");
    if (hBeam) {
        printf("  Total beam neutrons: %.0f\n",   hBeam->GetEntries());
        printf("  Mean E_n (beam)    : %.2f MeV\n", hBeam->GetMean());
    }
    printf("  n-p elastic events : %lld\n",  tree->GetEntries());
    if (hBeam && hBeam->GetEntries() > 0)
        printf("  Detection eff.     : %.4f %%\n",
               tree->GetEntries() / hBeam->GetEntries() * 100.);
    printf("  Mean E_n (true)    : %.2f MeV\n", hEtrue->GetMean());
    printf("  Mean E_p           : %.2f MeV\n", hEp->GetMean());
    printf("  Mean E_n (reco)    : %.2f MeV\n", hEn->GetMean());
    printf("  Mean theta_p       : %.3f rad\n", hTheta->GetMean());
    printf("  Mean track length  : %.1f um\n", hL->GetMean());
    printf("========================================\n\n");
}