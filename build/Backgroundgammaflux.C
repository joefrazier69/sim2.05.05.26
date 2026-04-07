// backgroundgammaflux.C
// Approximate in-core gamma background spectrum for a VVER-1200-like PWR.
//
// IMPORTANT:
// This is an engineering placeholder spectrum, not a licensed design-basis value.
// It is meant for detector-background / transport sensitivity studies when a
// rough in-core gamma field is needed in the 0.1-10 MeV range.
//
// Assumptions:
//   - Energy range: 0.1 to 10.0 MeV
//   - Total gamma flux: default 5.0e14 photons/cm^2/s (editable)
//   - Spectrum shape: continuum-dominated, with a few broad capture/annihilation features
//   - Output differential units: photons / (cm^2 s MeV)
//
// Usage in ROOT:
//   root -l backgroundgammaflux.C
//   root [0] .x backgroundgammaflux.C
//   root [1] auto h = MakeGammaBackgroundHist();
//   root [2] h->Draw("hist")
//   root [3] PrintGammaSpectrumTable();
//
// You can edit kTotalFlux, kEmin, kEmax below.

#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>

#if defined(__CLING__) || defined(__ROOTCLING__)
#include "TH1D.h"
#include "TCanvas.h"
#include "TStyle.h"
#include "TAxis.h"
#endif

namespace BackgroundGamma {

static const double kEmin = 0.1;   // MeV
static const double kEmax = 10.0;  // MeV
static const double kTotalFlux = 5.0e14; // photons / cm^2 / s

// Unnormalized spectral shape S(E). Final differential flux is:
//   phi(E) = Norm * S(E)
// with Norm chosen so that integral(phi(E), Emin, Emax) = kTotalFlux.
//
// Shape rationale:
//   1) soft continuum from prompt + delayed gammas
//   2) harder tail for capture gammas
//   3) broad features near 0.511, 2.223, and ~6 MeV
// These are broad on purpose: source spectrum, not detector-resolution peaks.
double Shape(double E)
{
    if (E < kEmin || E > kEmax) return 0.0;

    const double continuum_soft = 1.00 * std::exp(-E / 0.75);
    const double continuum_hard = 0.22 * std::exp(-E / 2.20);

    const double g511  = 0.10 * std::exp(-0.5 * std::pow((E - 0.511) / 0.08, 2.0));
    const double g2223 = 0.18 * std::exp(-0.5 * std::pow((E - 2.223) / 0.18, 2.0));
    const double g6MeV = 0.05 * std::exp(-0.5 * std::pow((E - 6.10)  / 0.45, 2.0));

    return continuum_soft + continuum_hard + g511 + g2223 + g6MeV;
}

double IntegrateShape(int nSteps = 200000)
{
    const double dE = (kEmax - kEmin) / nSteps;
    double sum = 0.0;
    for (int i = 0; i < nSteps; ++i) {
        const double E1 = kEmin + i * dE;
        const double E2 = E1 + dE;
        const double Em = 0.5 * (E1 + E2);
        sum += (Shape(E1) + 4.0 * Shape(Em) + Shape(E2)) * dE / 6.0;
    }
    return sum;
}

double Norm()
{
    static const double norm = kTotalFlux / IntegrateShape();
    return norm;
}

// Differential gamma flux in photons / (cm^2 s MeV)
double GammaFlux_dNdE(double E)
{
    return Norm() * Shape(E);
}

// Integral gamma flux between E1 and E2 in photons / (cm^2 s)
double GammaFlux_Integral(double E1, double E2, int nSteps = 10000)
{
    E1 = std::max(E1, kEmin);
    E2 = std::min(E2, kEmax);
    if (E2 <= E1) return 0.0;

    const double dE = (E2 - E1) / nSteps;
    double sum = 0.0;
    for (int i = 0; i < nSteps; ++i) {
        const double a = E1 + i * dE;
        const double b = a + dE;
        const double m = 0.5 * (a + b);
        sum += (GammaFlux_dNdE(a) + 4.0 * GammaFlux_dNdE(m) + GammaFlux_dNdE(b)) * dE / 6.0;
    }
    return sum;
}

// Mean gamma energy over the configured range.
double MeanGammaEnergy(int nSteps = 200000)
{
    const double dE = (kEmax - kEmin) / nSteps;
    double num = 0.0;
    double den = 0.0;
    for (int i = 0; i < nSteps; ++i) {
        const double E = kEmin + (i + 0.5) * dE;
        const double y = GammaFlux_dNdE(E);
        num += E * y * dE;
        den += y * dE;
    }
    return (den > 0.0) ? num / den : 0.0;
}

#if defined(__CLING__) || defined(__ROOTCLING__)
TH1D* MakeGammaBackgroundHist(int nBins = 200)
{
    TH1D* h = new TH1D("hGammaBackground",
                       "Approximate in-core gamma background;E_{#gamma} [MeV];d#Phi/dE [photons/(cm^{2} s MeV)]",
                       nBins, kEmin, kEmax);

    for (int i = 1; i <= nBins; ++i) {
        const double e1 = h->GetXaxis()->GetBinLowEdge(i);
        const double e2 = h->GetXaxis()->GetBinUpEdge(i);
        const double fluxBin = GammaFlux_Integral(e1, e2); // photons/cm2/s in the bin
        const double width = e2 - e1;
        h->SetBinContent(i, fluxBin / width); // back to differential form
    }
    return h;
}

void DrawGammaBackground(int nBins = 200)
{
    gStyle->SetOptStat(0);
    auto c = new TCanvas("cGammaBackground", "Gamma Background Spectrum", 900, 600);
    auto h = MakeGammaBackgroundHist(nBins);
    h->SetLineWidth(2);
    h->Draw("hist");
    c->SetLogy();
    c->SetGrid();
    c->Update();

    std::printf("\nConfigured total flux  : %.6e photons/cm^2/s\n", kTotalFlux);
    std::printf("Check integral [0.1,10]: %.6e photons/cm^2/s\n", GammaFlux_Integral(kEmin, kEmax));
    std::printf("Mean gamma energy      : %.4f MeV\n\n", MeanGammaEnergy());
}
#endif

void PrintGammaSpectrumTable()
{
    const std::vector<double> edges = {
        0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0
    };

    std::printf("# Approximate VVER-1200-like in-core gamma background\n");
    std::printf("# Total flux over %.2f-%.2f MeV = %.6e photons/cm^2/s\n", kEmin, kEmax, GammaFlux_Integral(kEmin, kEmax));
    std::printf("# Mean gamma energy            = %.6f MeV\n", MeanGammaEnergy());
    std::printf("#\n");
    std::printf("#   E_low(MeV)   E_high(MeV)     group_flux(photons/cm^2/s)    avg_dPhi_dE(photons/cm^2/s/MeV)\n");

    for (size_t i = 0; i + 1 < edges.size(); ++i) {
        const double e1 = edges[i];
        const double e2 = edges[i + 1];
        const double g  = GammaFlux_Integral(e1, e2);
        const double avg = g / (e2 - e1);
        std::printf("    %8.3f     %8.3f        %14.6e              %14.6e\n", e1, e2, g, avg);
    }
}

} // namespace BackgroundGamma

#if defined(__CLING__) || defined(__ROOTCLING__)
void backgroundgammaflux()
{
    BackgroundGamma::DrawGammaBackground();
    BackgroundGamma::PrintGammaSpectrumTable();
}
#endif