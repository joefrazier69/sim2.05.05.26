// plot.C — NIT EMULSION detector analysis
// Kodak NTE Type A | Landau spectrum peak ~12 MeV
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

    // ── 1. Beam energy — ALL 100000 neutrons ─────────────────
    TH1D* hBeam = (TH1D*)f->Get("hBeamEnergy");
    if (hBeam) {
        hBeam->SetFillColor(kCyan-7);
        hBeam->SetLineColor(kCyan+2);
        hBeam->SetLineWidth(2);
    }

    // ── 2. Recoil proton energy ───────────────────────────────
    TH1D* hEp = new TH1D("hEp",
        "Recoil Proton Energy; E_{p} [MeV]; Counts",
        100, 0, 100);
    tree->Draw("Ep >> hEp", "", "goff");
    hEp->SetFillColor(kBlue-7);
    hEp->SetLineColor(kBlue+1);
    hEp->SetLineWidth(2);

    // ── 3. Reconstructed neutron energy ──────────────────────
    TH1D* hEn = new TH1D("hEn",
        "Reconstructed Neutron Energy; E_{n} [MeV]; Counts",
        100, 0, 150);
    tree->Draw("En_reco >> hEn", "", "goff");
    hEn->SetFillColor(kRed-7);
    hEn->SetLineColor(kRed+1);
    hEn->SetLineWidth(2);

    // ── 4. Recoil proton angle ────────────────────────────────
    TH1D* hTheta = new TH1D("hTheta",
        "Recoil Proton Angle; #theta_{p} [deg]; Counts",
        90, 0, 90);
    tree->Draw("theta_p >> hTheta", "", "goff");
    hTheta->SetFillColor(kGreen-7);
    hTheta->SetLineColor(kGreen+1);
    hTheta->SetLineWidth(2);

    // ── 5. Proton track length ────────────────────────────────
    TH1D* hL = new TH1D("hL",
        "Proton Track Length; L [mm]; Counts",
        100, 0, 10);
    tree->Draw("TrackLength >> hL", "", "goff");
    hL->SetFillColor(kOrange-3);
    hL->SetLineColor(kOrange+1);
    hL->SetLineWidth(2);

    // ── 6. Interaction layer (1 or 2) ────────────────────────
    TH1D* hLayer = new TH1D("hLayer",
        "Interaction Layer; Layer Number; Counts",
        2, 0.5, 2.5);
    tree->Draw("Plate >> hLayer", "", "goff");
    hLayer->SetFillColor(kViolet-7);
    hLayer->SetLineColor(kViolet+1);
    hLayer->SetLineWidth(2);

    // ── 7. En vs Ep 2D ───────────────────────────────────────
    TH2D* h2 = new TH2D("h2",
        "E_{n} vs E_{p}; E_{p} [MeV]; E_{n} [MeV]",
        50, 0, 100, 50, 0, 150);
    tree->Draw("En_reco:Ep >> h2", "", "goff");

    TLine* diag = new TLine(0., 0., 100., 100.);
    diag->SetLineColor(kWhite);
    diag->SetLineStyle(2);
    diag->SetLineWidth(2);

    // ── Combined canvas — 3×3 ────────────────────────────────
    TCanvas* c1 = new TCanvas("c1", "EMULSION Results", 1800, 1200);
    c1->Divide(3, 3);

    c1->cd(1); gPad->SetLeftMargin(0.15);
    if (hBeam) hBeam->Draw("HIST");

    c1->cd(2); gPad->SetLeftMargin(0.15);
    hEp->Draw("HIST");

    c1->cd(3); gPad->SetLeftMargin(0.15);
    hEn->Draw("HIST");

    c1->cd(4); gPad->SetLeftMargin(0.15);
    hTheta->Draw("HIST");

    c1->cd(5); gPad->SetLeftMargin(0.15);
    hL->Draw("HIST");

    c1->cd(6); gPad->SetLeftMargin(0.15);
    hLayer->Draw("HIST");

    c1->cd(7); gPad->SetLeftMargin(0.15); gPad->SetRightMargin(0.15);
    h2->Draw("COLZ"); diag->Draw("same");

    c1->Update();
    c1->SaveAs("EMULSION_plots.png");

    // ── Individual canvases ───────────────────────────────────
    if (hBeam) {
        TCanvas* cB = new TCanvas("cB", "Beam Energy", 800, 600);
        cB->SetLeftMargin(0.12); hBeam->Draw("HIST");
        cB->SaveAs("EMULSION_BeamEnergy.png");
    }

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

    // ── Statistics ────────────────────────────────────────────
    printf("\n========================================\n");
    printf("  NIT EMULSION — Kodak Type A\n");
    printf("  Landau beam: peak ~12 MeV, tail 100 MeV\n");
    printf("  Single packet: 2x300um + 1x200um base\n");
    printf("========================================\n");
    if (hBeam) {
        printf("  Beam peak (gun)   : %.2f MeV\n",
               hBeam->GetXaxis()->GetBinCenter(hBeam->GetMaximumBin()));
        printf("  Beam mean (gun)   : %.2f MeV\n", hBeam->GetMean());
        printf("  Total neutrons    : %.0f\n",      hBeam->GetEntries());
    }
    printf("  n-p elastic events: %lld\n",  tree->GetEntries());
    if (hBeam && hBeam->GetEntries() > 0)
        printf("  Detection eff.    : %.2f %%\n",
               tree->GetEntries() / hBeam->GetEntries() * 100.);
    printf("  Mean E_p          : %.2f MeV\n", hEp->GetMean());
    printf("  Mean E_n (reco)   : %.2f MeV\n", hEn->GetMean());
    printf("  Mean theta_p      : %.2f deg\n", hTheta->GetMean());
    printf("  Mean track length : %.4f mm\n",  hL->GetMean());
    printf("========================================\n\n");
}