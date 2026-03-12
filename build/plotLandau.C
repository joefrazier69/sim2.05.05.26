// plotLandau.C — visualise the Landau neutron gun spectrum
// Same parameters as PrimaryGenerator.cc:
//   mpv = 15 MeV, sigma = 5 MeV, Emin = 5, Emax = 100 MeV
// Run: root -l → .L plotLandau.C → plotLandau()

void plotLandau()
{
    const int    N     = 1000000;   // samples
    const double mpv   = 15.0;     // MeV
    const double sigma =  5.0;     // MeV
    const double Emin  =  5.0;     // MeV
    const double Emax  = 90.0;    // MeV

    TH1D* h = new TH1D("hLandau",
        "Neutron Gun Energy (Landau); E_{n} [MeV]; Counts",
        200, 0, 110);

    h->SetFillColor(kCyan-7);
    h->SetLineColor(kCyan+2);
    h->SetLineWidth(2);

    TRandom3 rng(0);

    int accepted = 0;
    while (accepted < N)
    {
        double L      = gRandom->Landau(0., 1.);   // standard Landau(0,1)
        double energy = mpv + sigma * L;
        if (energy < Emin || energy > Emax) continue;
        h->Fill(energy);
        accepted++;
    }

    // Draw vertical lines for Emin, peak, Emax
    double peak = h->GetXaxis()->GetBinCenter(h->GetMaximumBin());

    TLine* lMin  = new TLine(Emin, 0, Emin, h->GetMaximum());
    lMin->SetLineColor(kGray+1); lMin->SetLineStyle(2); lMin->SetLineWidth(2);

    TLine* lPeak = new TLine(peak, 0, peak, h->GetMaximum());
    lPeak->SetLineColor(kRed);   lPeak->SetLineStyle(2); lPeak->SetLineWidth(2);

    TLine* lMax  = new TLine(Emax, 0, Emax, h->GetMaximum());
    lMax->SetLineColor(kGray+1); lMax->SetLineStyle(2); lMax->SetLineWidth(2);

    // Labels
    TLatex* tMin  = new TLatex(Emin+1,  h->GetMaximum()*0.85, "E_{min}=5 MeV");
    TLatex* tPeak = new TLatex(peak+1,  h->GetMaximum()*1.00, Form("Peak=%.1f MeV", peak));
    TLatex* tMax  = new TLatex(Emax-18, h->GetMaximum()*0.85, "E_{max}=100 MeV");
    tMin ->SetTextSize(0.033); tMin ->SetTextColor(kGray+2);
    tPeak->SetTextSize(0.033); tPeak->SetTextColor(kRed);
    tMax ->SetTextSize(0.033); tMax ->SetTextColor(kGray+2);

    TCanvas* c = new TCanvas("cLandau", "Neutron Gun Landau Spectrum", 900, 600);
    gPad->SetLeftMargin(0.12);
    gPad->SetBottomMargin(0.12);
    gStyle->SetOptStat(1110);
    gStyle->SetPadGridX(true);
    gStyle->SetPadGridY(true);

    h->Draw("HIST");
    lMin ->Draw("same");
    lPeak->Draw("same");
    lMax ->Draw("same");
    tMin ->Draw("same");
    tPeak->Draw("same");
    tMax ->Draw("same");

    c->Update();
    c->SaveAs("Landau_spectrum.png");

    printf("\n========================================\n");
    printf("  Landau gun spectrum parameters\n");
    printf("========================================\n");
    printf("  mpv          : %.1f MeV\n", mpv);
    printf("  sigma        : %.1f MeV\n", sigma);
    printf("  E range      : %.1f - %.1f MeV\n", Emin, Emax);
    printf("  Peak (filled): %.2f MeV\n", peak);
    printf("  Mean         : %.2f MeV\n", h->GetMean());
    printf("  Std dev      : %.2f MeV\n", h->GetStdDev());
    printf("  Samples      : %d\n",       N);
    printf("========================================\n\n");
}