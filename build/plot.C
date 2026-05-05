// plot.C — Dual-Emulsion Detector (NIT + OPERA)
// NIT(10um)|OPERA(70um)|Base(205um)|OPERA(70um)|NIT(10um)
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

    TH1* hBeam = (TH1*)f->Get("hBeamEnergy");
    if (hBeam) {
        hBeam->SetFillColor(kGray);
        hBeam->SetLineColor(kBlack);
        hBeam->SetLineWidth(2);
        hBeam->GetXaxis()->SetRangeUser(0, 12);
    }

    const char* epCut = "Ep>0.05";

    // ── Ep: all, OPERA, NIT ──
    TH1D* hEp = new TH1D("hEp",
        "Recoil Proton Energy; E_{p} [MeV]; Counts", 100, 0, 10);
    TH1D* hEpOPERA = new TH1D("hEpOPERA",
        "Ep (OPERA); E_{p} [MeV]; Counts", 100, 0, 10);
    TH1D* hEpNIT = new TH1D("hEpNIT",
        "Ep (NIT); E_{p} [MeV]; Counts", 100, 0, 10);
    tree->Draw("Ep >> hEp",      epCut, "goff");
    tree->Draw("Ep >> hEpOPERA", Form("%s && InOPERA==1", epCut), "goff");
    tree->Draw("Ep >> hEpNIT",   Form("%s && InNIT==1",   epCut), "goff");
    hEp->SetFillColor(kBlue-7);       hEp->SetLineColor(kBlue+1);       hEp->SetLineWidth(2);
    hEpOPERA->SetLineColor(kOrange+1); hEpOPERA->SetLineWidth(2);
    hEpNIT->SetLineColor(kGreen+2);    hEpNIT->SetLineWidth(2); hEpNIT->SetLineStyle(2);

    // ── En reco ──
    TH1D* hEn = new TH1D("hEn",
        "Reconstructed Neutron Energy; E_{n,reco} [MeV]; Counts", 100, 0, 20);
    tree->Draw("En_reco >> hEn", epCut, "goff");
    hEn->SetFillColor(kRed-7); hEn->SetLineColor(kRed+1); hEn->SetLineWidth(2);

    // ── En true ──
    TH1D* hEtrue = new TH1D("hEtrue",
        "True Neutron Energy; E_{n,true} [MeV]; Counts", 100, 0, 20);
    tree->Draw("En_true >> hEtrue", epCut, "goff");
    hEtrue->SetFillColor(kCyan-7); hEtrue->SetLineColor(kCyan+1); hEtrue->SetLineWidth(2);

    // ── Angle ──
    TH1D* hTheta = new TH1D("hTheta",
        "Recoil Proton Angle; #theta_{p} [rad]; Counts", 90, 0, TMath::PiOver2());
    tree->Draw("theta_p*TMath::DegToRad() >> hTheta", epCut, "goff");
    hTheta->SetFillColor(kGreen-7); hTheta->SetLineColor(kGreen+1); hTheta->SetLineWidth(2);

    // ── Track length (um) ──
    TH1D* hL = new TH1D("hL",
        "Proton Track Length; L [#mum]; Counts", 100, 0, 100);
    tree->Draw("TrackLength*1000 >> hL", epCut, "goff");
    hL->SetFillColor(kOrange-3); hL->SetLineColor(kOrange+1); hL->SetLineWidth(2);

    // ── Layer (0=NIT1, 1=OPERA1, 2=OPERA2, 3=NIT2) ──
    TH1D* hLayer = new TH1D("hLayer",
        "Interaction Layer; Layer; Counts", 4, -0.5, 3.5);
    tree->Draw("Layer >> hLayer", epCut, "goff");
    hLayer->SetFillColor(kViolet-7); hLayer->SetLineColor(kViolet+1); hLayer->SetLineWidth(2);
    hLayer->GetXaxis()->SetBinLabel(1, "NIT1");
    hLayer->GetXaxis()->SetBinLabel(2, "OPERA1");
    hLayer->GetXaxis()->SetBinLabel(3, "OPERA2");
    hLayer->GetXaxis()->SetBinLabel(4, "NIT2");

    // ── MaxdEdx ──
    TH1D* hDedx = new TH1D("hDedx",
        "Max dE/dx; dE/dx [MeV/mm]; Counts", 100, 0, 50);
    tree->Draw("MaxdEdx >> hDedx", epCut, "goff");
    hDedx->SetFillColor(kMagenta-7); hDedx->SetLineColor(kMagenta+1); hDedx->SetLineWidth(2);

    // ── En vs Ep 2D ──
    TH2D* h2 = new TH2D("h2",
        "E_{n,reco} vs E_{p}; E_{p} [MeV]; E_{n,reco} [MeV]", 50, 0, 10, 50, 0, 20);
    tree->Draw("En_reco:Ep >> h2", epCut, "goff");
    TLine* diag = new TLine(0., 0., 10., 10.);
    diag->SetLineColor(kWhite); diag->SetLineStyle(2); diag->SetLineWidth(2);

    // ── Per-layer track lengths ──
    TH1D* hLNIT1   = new TH1D("hLNIT1",   "Track in NIT1; L [#mum]; Counts",   50, 0, 20);
    TH1D* hLOPERA1 = new TH1D("hLOPERA1", "Track in OPERA1; L [#mum]; Counts", 100, 0, 100);
    TH1D* hLOPERA2 = new TH1D("hLOPERA2", "Track in OPERA2; L [#mum]; Counts", 100, 0, 100);
    TH1D* hLNIT2   = new TH1D("hLNIT2",   "Track in NIT2; L [#mum]; Counts",   50, 0, 20);
    tree->Draw("L_NIT1*1000 >> hLNIT1",     Form("%s && L_NIT1>0",   epCut), "goff");
    tree->Draw("L_OPERA1*1000 >> hLOPERA1", Form("%s && L_OPERA1>0", epCut), "goff");
    tree->Draw("L_OPERA2*1000 >> hLOPERA2", Form("%s && L_OPERA2>0", epCut), "goff");
    tree->Draw("L_NIT2*1000 >> hLNIT2",     Form("%s && L_NIT2>0",   epCut), "goff");
    hLNIT1->SetLineColor(kGreen+2);    hLNIT1->SetLineWidth(2);   hLNIT1->SetFillColor(kGreen-9);
    hLOPERA1->SetLineColor(kOrange+1); hLOPERA1->SetLineWidth(2); hLOPERA1->SetFillColor(kOrange-9);
    hLOPERA2->SetLineColor(kRed+1);    hLOPERA2->SetLineWidth(2); hLOPERA2->SetFillColor(kRed-9);
    hLNIT2->SetLineColor(kBlue+1);     hLNIT2->SetLineWidth(2);   hLNIT2->SetFillColor(kBlue-9);

    // ── Canvas 1: Main results (3x3) ──
    TCanvas* c1 = new TCanvas("c1", "Dual-Emulsion Results", 1800, 1200);
    c1->Divide(3, 3);

    c1->cd(1); gPad->SetLeftMargin(0.15);
    if (hBeam) hBeam->Draw("HIST");

    c1->cd(2); gPad->SetLeftMargin(0.15);
    hEtrue->Draw("HIST");

    c1->cd(3); gPad->SetLeftMargin(0.15);
    hEp->Draw("HIST");
    hEpOPERA->Draw("HIST SAME");
    hEpNIT->Draw("HIST SAME");
    TLegend* leg1 = new TLegend(0.55, 0.65, 0.88, 0.88);
    leg1->AddEntry(hEp,      "All",   "f");
    leg1->AddEntry(hEpOPERA, "OPERA", "l");
    leg1->AddEntry(hEpNIT,   "NIT",   "l");
    leg1->Draw();

    c1->cd(4); gPad->SetLeftMargin(0.15); hEn->Draw("HIST");
    c1->cd(5); gPad->SetLeftMargin(0.15); hTheta->Draw("HIST");
    c1->cd(6); gPad->SetLeftMargin(0.15); hL->Draw("HIST");
    c1->cd(7); gPad->SetLeftMargin(0.15); hLayer->Draw("HIST");
    c1->cd(8); gPad->SetLeftMargin(0.15); hDedx->Draw("HIST");
    c1->cd(9); gPad->SetLeftMargin(0.15); gPad->SetRightMargin(0.15);
    h2->Draw("COLZ"); diag->Draw("same");

    c1->Update();
    c1->SaveAs("EMULSION_main.png");

    // ── Canvas 2: Per-layer tracks ──
    TCanvas* c2 = new TCanvas("c2", "Per-Layer Track Lengths", 1200, 800);
    c2->Divide(2, 2);
    c2->cd(1); gPad->SetLeftMargin(0.15); hLNIT1->Draw("HIST");
    c2->cd(2); gPad->SetLeftMargin(0.15); hLOPERA1->Draw("HIST");
    c2->cd(3); gPad->SetLeftMargin(0.15); hLOPERA2->Draw("HIST");
    c2->cd(4); gPad->SetLeftMargin(0.15); hLNIT2->Draw("HIST");
    c2->Update();
    c2->SaveAs("EMULSION_layers.png");

    // ================================================================
    // Canvas 3: Neutron Energy vs Proton Track Length correlation
    //   Each entry = one recoil proton and the neutron that made it
    // ================================================================

    // 2D correlation: track length (um) vs true neutron energy (MeV)
    TH2D* hCorr = new TH2D("hCorr",
        "Parent Neutron Energy vs Recoil Proton Track Length;"
        "Proton Track Length [#mum]; E_{n,true} [MeV]",
        100, 0, 100, 100, 0, 15);
    tree->Draw("En_true:TrackLength*1000 >> hCorr", epCut, "goff");

    // Same but split by emulsion type
    TH2D* hCorrOPERA = new TH2D("hCorrOPERA",
        "OPERA: E_{n,true} vs Track Length;"
        "Proton Track Length [#mum]; E_{n,true} [MeV]",
        100, 0, 100, 100, 0, 15);
    TH2D* hCorrNIT = new TH2D("hCorrNIT",
        "NIT: E_{n,true} vs Track Length;"
        "Proton Track Length [#mum]; E_{n,true} [MeV]",
        100, 0, 100, 100, 0, 15);
    tree->Draw("En_true:TrackLength*1000 >> hCorrOPERA",
               Form("%s && InOPERA==1", epCut), "goff");
    tree->Draw("En_true:TrackLength*1000 >> hCorrNIT",
               Form("%s && InNIT==1", epCut), "goff");

    // Profile: mean neutron energy in each track length bin
    TProfile* hProf = new TProfile("hProf",
        "Mean Neutron Energy vs Track Length;"
        "Proton Track Length [#mum]; <E_{n,true}> [MeV]",
        50, 0, 100, 0, 15);
    tree->Draw("En_true:TrackLength*1000 >> hProf", epCut, "goff");
    hProf->SetLineColor(kRed+1);
    hProf->SetLineWidth(2);
    hProf->SetMarkerStyle(20);
    hProf->SetMarkerSize(0.6);
    hProf->SetMarkerColor(kRed+1);

    // 1D: neutron energy spectrum of ONLY the neutrons that produced protons
    TH1D* hEnProducers = new TH1D("hEnProducers",
        "Neutron Energy (events with recoil proton);"
        "E_{n,true} [MeV]; Counts",
        100, 0, 15);
    tree->Draw("En_true >> hEnProducers", epCut, "goff");
    hEnProducers->SetFillColor(kTeal-7);
    hEnProducers->SetLineColor(kTeal+2);
    hEnProducers->SetLineWidth(2);

    // 1D: proton energy vs parent neutron (Ep/En ratio)
    TH1D* hTransfer = new TH1D("hTransfer",
        "Energy Transfer Fraction E_{p}/E_{n};"
        "E_{p} / E_{n,true}; Counts",
        100, 0, 1.05);
    tree->Draw("Ep/En_true >> hTransfer", Form("%s && En_true>0.01", epCut), "goff");
    hTransfer->SetFillColor(kViolet-7);
    hTransfer->SetLineColor(kViolet+1);
    hTransfer->SetLineWidth(2);

    // Canvas 3: 2x2 correlation analysis
    TCanvas* c3 = new TCanvas("c3",
        "Neutron-Proton Correlation", 1400, 1000);
    c3->Divide(2, 2);

    // (1) 2D correlation — all events
    c3->cd(1); gPad->SetLeftMargin(0.15); gPad->SetRightMargin(0.15);
    hCorr->Draw("COLZ");

    // (2) Profile — mean En vs track length
    c3->cd(2); gPad->SetLeftMargin(0.15);
    hProf->Draw("E");
    // Add a text showing the correlation
    TLatex* ltx = new TLatex();
    ltx->SetNDC();
    ltx->SetTextSize(0.035);
    ltx->SetTextColor(kBlack);
    ltx->DrawLatex(0.45, 0.85,
        Form("Entries: %d", (int)hProf->GetEntries()));
    ltx->DrawLatex(0.45, 0.80,
        "Longer tracks #rightarrow higher E_{n}");

    // (3) Neutron energy of producers only
    c3->cd(3); gPad->SetLeftMargin(0.15);
    hEnProducers->Draw("HIST");
    // Overlay beam spectrum (normalized) for comparison
    if (hBeam && hBeam->GetEntries() > 0 && hEnProducers->GetEntries() > 0) {
        TH1* hBeamNorm = (TH1*)hBeam->Clone("hBeamNorm");
        hBeamNorm->Scale(hEnProducers->Integral() / hBeam->Integral());
        hBeamNorm->SetLineColor(kGray+1);
        hBeamNorm->SetLineStyle(2);
        hBeamNorm->SetLineWidth(2);
        hBeamNorm->SetFillStyle(0);
        hBeamNorm->Draw("HIST SAME");
        TLegend* leg3 = new TLegend(0.45, 0.7, 0.88, 0.88);
        leg3->AddEntry(hEnProducers, "Producers", "f");
        leg3->AddEntry(hBeamNorm,    "All beam (norm.)", "l");
        leg3->Draw();
    }

    // (4) Energy transfer fraction
    c3->cd(4); gPad->SetLeftMargin(0.15);
    hTransfer->Draw("HIST");

    c3->Update();
    c3->SaveAs("EMULSION_correlation.png");

    // Canvas 4: OPERA vs NIT 2D comparison
    TCanvas* c4 = new TCanvas("c4",
        "OPERA vs NIT Correlation", 1400, 500);
    c4->Divide(2, 1);

    c4->cd(1); gPad->SetLeftMargin(0.15); gPad->SetRightMargin(0.15);
    hCorrOPERA->Draw("COLZ");

    c4->cd(2); gPad->SetLeftMargin(0.15); gPad->SetRightMargin(0.15);
    hCorrNIT->Draw("COLZ");

    c4->Update();
    c4->SaveAs("EMULSION_corr_OPERA_vs_NIT.png");

    // ── Statistics ──
    printf("\n==========================================================\n");
    printf("  DUAL-EMULSION DETECTOR (NIT + OPERA)\n");
    printf("  NIT(10um)|OPERA(70um)|Base(205um)|OPERA(70um)|NIT(10um)\n");
    printf("==========================================================\n");
    if (hBeam) {
        printf("  Total beam neutrons  : %.0f\n",   hBeam->GetEntries());
        printf("  Mean E_n (beam)      : %.2f MeV\n", hBeam->GetMean());
    }
    printf("  n-p elastic events   : %lld\n", tree->GetEntries());
    Long64_t nOPERA = tree->GetEntries(Form("%s && InOPERA==1", epCut));
    Long64_t nNIT   = tree->GetEntries(Form("%s && InNIT==1",   epCut));
    printf("  In OPERA             : %lld\n", nOPERA);
    printf("  In NIT               : %lld\n", nNIT);
    if (hBeam && hBeam->GetEntries() > 0)
        printf("  Detection eff.       : %.4f %%\n",
               tree->GetEntries() / hBeam->GetEntries() * 100.);
    printf("  Mean E_p             : %.2f MeV\n", hEp->GetMean());
    printf("  Mean E_n (reco)      : %.2f MeV\n", hEn->GetMean());
    printf("  Mean theta_p         : %.3f rad\n", hTheta->GetMean());
    printf("  Mean track length    : %.1f um\n",  hL->GetMean());
    printf("  Mean MaxdEdx         : %.2f MeV/mm\n", hDedx->GetMean());
    printf("\n  --- Neutron-Proton Correlation ---\n");
    printf("  Mean E_n (producers) : %.2f MeV\n", hEnProducers->GetMean());
    printf("  Mean Ep/En transfer  : %.3f\n",      hTransfer->GetMean());
    printf("  Correlation (2D)     : %.3f\n",      hCorr->GetCorrelationFactor());
    printf("==========================================================\n\n");
}