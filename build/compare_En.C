// compare_En.C — Compare parent neutron energy (Geant4 truth)
// vs neutron energy reconstructed from proton track length
// Run: root -l → .L compare_En.C → compare_En()

void compare_En()
{
    TFile* f = TFile::Open("EMULSION_output.root");
    if (!f || f->IsZombie()) { printf("Cannot open file!\n"); return; }

    TTree* tree = (TTree*)f->Get("EMULSION");
    if (!tree) { printf("Cannot find EMULSION tree!\n"); return; }

    gStyle->SetOptStat(0);
    gStyle->SetPadGridX(true);
    gStyle->SetPadGridY(true);

    const char* cut = "Ep>0.05";

    // ================================================================
    // STEP 1: Build the Range-Energy calibration from simulation
    //   Profile: mean Ep vs track length → fit with power law
    //   This gives us: Ep = a * R^b
    // ================================================================
    TProfile* profRE = new TProfile("profRE", "", 50, 0, 100, 0, 15);
    tree->Draw("Ep:TrackLength*1000 >> profRE", cut, "goff");

    TF1* fitRE = new TF1("fitRE", "[0]*pow(x,[1])", 2, 95);
    fitRE->SetParameters(0.1, 0.6);
    profRE->Fit(fitRE, "RQ", "", 2, 95);

    double a = fitRE->GetParameter(0);
    double b = fitRE->GetParameter(1);
    printf("\n  Range-Energy fit: Ep = %.4f * R^%.4f\n", a, b);

    // ================================================================
    // STEP 2: For each event, reconstruct En two ways:
    //
    //   Method A (track + angle): En = Ep / cos²θ
    //     where Ep = a * R^b (from calibration above)
    //     This is stored as En_reco in tree already
    //
    //   Method B (track only):  En estimated from Ep alone
    //     Since <cos²θ> = 0.5 for isotropic CM scattering,
    //     En ≈ 2 * Ep = 2 * a * R^b
    //
    //   We compare both against En_true (Geant4 parent neutron)
    // ================================================================

    // ── Histograms ──

    // True parent neutron energy (from Geant4)
    TH1D* hTrue = new TH1D("hTrue",
        ";E_{n} [MeV]; Counts / 0.15 MeV",
        100, 0, 15);
    tree->Draw("En_true >> hTrue", cut, "goff");
    hTrue->SetLineColor(kBlack);
    hTrue->SetLineWidth(3);
    hTrue->SetFillStyle(0);

    // Reconstructed: En = Ep/cos²θ (uses measured angle)
    TH1D* hRecoAngle = new TH1D("hRecoAngle",
        ";E_{n} [MeV]; Counts / 0.15 MeV",
        100, 0, 15);
    tree->Draw("En_reco >> hRecoAngle", cut, "goff");
    hRecoAngle->SetLineColor(kBlue+1);
    hRecoAngle->SetLineWidth(2);
    hRecoAngle->SetLineStyle(1);
    hRecoAngle->SetFillStyle(0);

    // Reconstructed from track length only: En ≈ 2*a*R^b
    TH1D* hRecoTrack = new TH1D("hRecoTrack",
        ";E_{n} [MeV]; Counts / 0.15 MeV",
        100, 0, 15);
    tree->Draw(Form("2.0*%.4f*pow(TrackLength*1000,%.4f) >> hRecoTrack", a, b),
               cut, "goff");
    hRecoTrack->SetLineColor(kRed+1);
    hRecoTrack->SetLineWidth(2);
    hRecoTrack->SetLineStyle(2);
    hRecoTrack->SetFillStyle(0);

    // ================================================================
    // CANVAS 1: All three overlaid
    // ================================================================
    TCanvas* c1 = new TCanvas("c1",
        "Neutron Energy Comparison", 900, 650);
    c1->SetLeftMargin(0.14);
    c1->SetRightMargin(0.05);

    // Find max for Y axis
    double ymax = 1.3 * TMath::Max(hTrue->GetMaximum(),
                        TMath::Max(hRecoAngle->GetMaximum(),
                                   hRecoTrack->GetMaximum()));
    hTrue->SetMaximum(ymax);
    hTrue->SetTitle("Parent Neutron Energy: True vs Reconstructed");

    hTrue->Draw("HIST");
    hRecoAngle->Draw("HIST SAME");
    hRecoTrack->Draw("HIST SAME");

    TLegend* leg = new TLegend(0.45, 0.65, 0.93, 0.88);
    leg->SetBorderSize(0);
    leg->SetFillStyle(0);
    leg->SetTextSize(0.035);
    leg->AddEntry(hTrue,      Form("E_{n,true} (Geant4)  <%.2f> MeV",
                                    hTrue->GetMean()), "l");
    leg->AddEntry(hRecoAngle, Form("E_{p}/cos^{2}#theta  <%.2f> MeV",
                                    hRecoAngle->GetMean()), "l");
    leg->AddEntry(hRecoTrack, Form("2a#upointR^{b}  (track only)  <%.2f> MeV",
                                    hRecoTrack->GetMean()), "l");
    leg->Draw();

    c1->Update();
    c1->SaveAs("EMULSION_En_comparison.png");

    // ================================================================
    // CANVAS 2: Event-by-event scatter plots (true vs reco)
    // ================================================================
    TCanvas* c2 = new TCanvas("c2",
        "Event-by-Event Correlation", 1200, 500);
    c2->Divide(2, 1);

    // Left: En_reco (angle method) vs En_true
    TH2D* h2A = new TH2D("h2A",
        "E_{p}/cos^{2}#theta  vs  E_{n,true};"
        "E_{n,true} [MeV]; E_{n,reco} [MeV]",
        80, 0, 12, 80, 0, 12);
    tree->Draw("En_reco:En_true >> h2A", cut, "goff");

    // Right: En from track only vs En_true
    TH2D* h2B = new TH2D("h2B",
        "2a#upointR^{b}  vs  E_{n,true};"
        "E_{n,true} [MeV]; E_{n,calib} [MeV]",
        80, 0, 12, 80, 0, 12);
    tree->Draw(Form("2.0*%.4f*pow(TrackLength*1000,%.4f):En_true >> h2B",
                     a, b), cut, "goff");

    TLine* diag = new TLine(0, 0, 12, 12);
    diag->SetLineColor(kRed);
    diag->SetLineStyle(2);
    diag->SetLineWidth(2);

    c2->cd(1); gPad->SetLeftMargin(0.15); gPad->SetRightMargin(0.15);
    h2A->Draw("COLZ");
    diag->Draw("same");
    TLatex* t1 = new TLatex();
    t1->SetNDC(); t1->SetTextSize(0.04);
    t1->DrawLatex(0.2, 0.85, "Angle method");
    t1->DrawLatex(0.2, 0.80,
        Form("Corr = %.3f", h2A->GetCorrelationFactor()));

    c2->cd(2); gPad->SetLeftMargin(0.15); gPad->SetRightMargin(0.15);
    h2B->Draw("COLZ");
    diag->Draw("same");
    TLatex* t2 = new TLatex();
    t2->SetNDC(); t2->SetTextSize(0.04);
    t2->DrawLatex(0.2, 0.85, "Track-only method");
    t2->DrawLatex(0.2, 0.80,
        Form("Corr = %.3f", h2B->GetCorrelationFactor()));

    c2->Update();
    c2->SaveAs("EMULSION_En_scatter.png");

    // ================================================================
    // CANVAS 3: Residuals (event-by-event difference)
    // ================================================================
    TCanvas* c3 = new TCanvas("c3",
        "Residuals", 1200, 500);
    c3->Divide(2, 1);

    // Left: (En_reco - En_true) for angle method
    TH1D* hResA = new TH1D("hResA",
        "Residual: E_{p}/cos^{2}#theta - E_{n,true};"
        "E_{n,reco} - E_{n,true} [MeV]; Counts",
        100, -5, 10);
    tree->Draw("(En_reco - En_true) >> hResA",
               Form("%s && En_true>0.1", cut), "goff");
    hResA->SetFillColor(kBlue-9);
    hResA->SetLineColor(kBlue+1);
    hResA->SetLineWidth(2);

    TF1* gausA = new TF1("gausA", "gaus", -3, 3);
    hResA->Fit(gausA, "RQ", "", -3, 3);

    // Right: (En_calib - En_true) for track-only method
    TH1D* hResB = new TH1D("hResB",
        "Residual: 2a#upointR^{b} - E_{n,true};"
        "E_{n,calib} - E_{n,true} [MeV]; Counts",
        100, -5, 10);
    tree->Draw(Form("(2.0*%.4f*pow(TrackLength*1000,%.4f) - En_true) >> hResB",
                     a, b),
               Form("%s && En_true>0.1", cut), "goff");
    hResB->SetFillColor(kRed-9);
    hResB->SetLineColor(kRed+1);
    hResB->SetLineWidth(2);

    TF1* gausB = new TF1("gausB", "gaus", -3, 3);
    hResB->Fit(gausB, "RQ", "", -3, 3);

    c3->cd(1); gPad->SetLeftMargin(0.15);
    hResA->Draw("HIST");
    gausA->Draw("same");
    TLatex* t3 = new TLatex();
    t3->SetNDC(); t3->SetTextSize(0.04);
    t3->DrawLatex(0.55, 0.85, Form("#mu = %.2f MeV", gausA->GetParameter(1)));
    t3->DrawLatex(0.55, 0.80, Form("#sigma = %.2f MeV", gausA->GetParameter(2)));

    c3->cd(2); gPad->SetLeftMargin(0.15);
    hResB->Draw("HIST");
    gausB->Draw("same");
    TLatex* t4 = new TLatex();
    t4->SetNDC(); t4->SetTextSize(0.04);
    t4->DrawLatex(0.55, 0.85, Form("#mu = %.2f MeV", gausB->GetParameter(1)));
    t4->DrawLatex(0.55, 0.80, Form("#sigma = %.2f MeV", gausB->GetParameter(2)));

    c3->Update();
    c3->SaveAs("EMULSION_En_residuals.png");

    // ================================================================
    // Summary
    // ================================================================
    printf("\n==========================================================\n");
    printf("  NEUTRON ENERGY RECONSTRUCTION COMPARISON\n");
    printf("==========================================================\n");
    printf("  Calibration: Ep = %.4f * R^%.4f\n", a, b);
    printf("  Events: %lld\n\n", tree->GetEntries(cut));
    printf("  %-25s  %-10s  %-10s  %-10s\n",
           "Method", "Mean [MeV]", "RMS [MeV]", "Corr");
    printf("  %-25s  %-10.3f  %-10.3f  %-10s\n",
           "En_true (Geant4)",
           hTrue->GetMean(), hTrue->GetRMS(), "---");
    printf("  %-25s  %-10.3f  %-10.3f  %-10.3f\n",
           "Ep/cos²θ (angle)",
           hRecoAngle->GetMean(), hRecoAngle->GetRMS(),
           h2A->GetCorrelationFactor());
    printf("  %-25s  %-10.3f  %-10.3f  %-10.3f\n",
           "2a·R^b (track only)",
           hRecoTrack->GetMean(), hRecoTrack->GetRMS(),
           h2B->GetCorrelationFactor());
    printf("\n  Residuals (Gaussian fit):\n");
    printf("  %-25s  bias=%.2f MeV  σ=%.2f MeV\n",
           "Angle method", gausA->GetParameter(1), gausA->GetParameter(2));
    printf("  %-25s  bias=%.2f MeV  σ=%.2f MeV\n",
           "Track-only", gausB->GetParameter(1), gausB->GetParameter(2));
    printf("==========================================================\n\n");
}