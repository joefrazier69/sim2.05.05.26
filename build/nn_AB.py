#!/usr/bin/env python3
"""
nn_AB.py — Two-version honest reconstruction:

  OPTION A — IDEALISED dE/dx proxy
      GrainDensity = Edep / TrackLength  (continuous, no noise)
      Best-case bound. Defensible because microscopists DO measure
      grain density per um; the simulation just gives it perfectly.

  OPTION B — REALISTIC discretised grain counting with Poisson noise
      GrainCount = Poisson( k_layer * Edep )      [integer]
      GrainsPerUm = GrainCount / TrackLength_um
      where k_layer is grains-per-MeV deposited, calibrated
      separately for NIT (~11 grains/um at MIP) and OPERA
      (~25 grains/100 um at MIP).
      This is what a real microscopist would actually read off
      the developed plate.

Both versions are run in the SAME script with identical NN architecture,
training schedule, train/val/test split and random seed so the only
difference is the grain feature.

Usage: python nn_AB.py EMULSION_output.root
"""

import sys, os
import numpy as np
import uproot
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.optimize import curve_fit

torch.manual_seed(42)
np.random.seed(42)

# ================================================================
# CALIBRATION CONSTANTS — grains per MeV deposited
# ================================================================
# NIT  : ~11 grains/um at MIP (Natsume et al.); MIP dE/dx ~ 1.5 MeV/(g/cm^2)
#        density 2.80 g/cm^3 -> ~0.42 MeV/cm = 0.0042 MeV/um
#        => grains per MeV = 11 / 0.0042 ~ 2600 grains / MeV
#
# OPERA: ~25 grains per 100 um at MIP (= 0.25 grains/um)
#        dE/dx_MIP same -> 0.0042 MeV/um  (density 2.71 g/cm^3 ~ same)
#        Wait: 0.25 grains/um at MIP is too low -> use Nagoya value
#        Better OPERA reference: ~30 grains/100 um at MIP -> 0.30 g/um
#        => grains per MeV = 0.30 / 0.0042 ~ 70 grains / MeV
#
# These are the grain-yield calibration constants used in Option B.
K_GRAINS_PER_MEV = {
    "NIT":   2600.0,   # ultra-fine grain emulsion
    "OPERA":   70.0,   # standard nuclear emulsion
}

# ================================================================
# 1. LOAD & ENGINEER
# ================================================================
def load_and_engineer(root_file):
    f = uproot.open(root_file)
    df = f["EMULSION"].arrays(library="pd")
    df = df[df["Ep"] > 0.05].reset_index(drop=True)
    print(f"\n  Loaded {len(df)} events from {root_file}")

    TL_um   = np.maximum(df["TrackLength"].values * 1000., 1e-3)   # mm -> um
    TL_safe = TL_um / 1000.                                         # mm

    # Layer-aware grain yield constant per event (which layer dominated edep)
    # Use the layer with the largest deposited path length as proxy
    L_NIT   = df["L_NIT1"].values + df["L_NIT2"].values
    L_OPERA = df["L_OPERA1"].values + df["L_OPERA2"].values
    is_NIT_dominant = (L_NIT > L_OPERA).astype(float)
    k_per_event = is_NIT_dominant * K_GRAINS_PER_MEV["NIT"] + \
                  (1.0 - is_NIT_dominant) * K_GRAINS_PER_MEV["OPERA"]
    df["k_grains_per_MeV"] = k_per_event

    # ---- OPTION A : idealised continuous grain density proxy ----
    df["GrainDensity_A"] = df["Edep"].values / TL_safe   # MeV/mm = continuous dE/dx

    # ---- OPTION B : realistic discretised grain count + Poisson noise ----
    expected_grains = k_per_event * df["Edep"].values     # mean grain count
    expected_grains = np.clip(expected_grains, 0.01, None)
    grain_count = np.random.poisson(expected_grains).astype(float)
    df["GrainCount_B"]    = grain_count
    df["GrainsPerUm_B"]   = grain_count / TL_um           # integer / um (with shot noise)

    # ---- Other engineered features (truly measurable, used by both A & B) ----
    dx = df["EndX"] - df["StartX"]
    dy = df["EndY"] - df["StartY"]
    dz = df["EndZ"] - df["StartZ"]
    df["Displacement"]  = np.sqrt(dx**2 + dy**2 + dz**2)
    df["Straightness"]  = (df["Displacement"].values / TL_safe).clip(0, 1)

    th = df["theta_p"].values * np.pi / 180.0
    df["cos2theta"]     = np.cos(th)**2
    df["sin2theta"]     = np.sin(2*th)
    df["TrackLength2"]  = df["TrackLength"]**2
    df["LogTrackLength"]= np.log(TL_um + 1.0)

    n_hit = ((df["L_NIT1"]>0).astype(int) + (df["L_OPERA1"]>0).astype(int) +
             (df["L_OPERA2"]>0).astype(int) + (df["L_NIT2"]>0).astype(int))
    df["NLayersHit"]    = n_hit
    df["Contained"]     = (n_hit == 1).astype(float)
    df["RelZ"]          = df["StartZ"]

    return df


def get_feature_sets(df):
    """Two parallel feature sets — identical except for the grain feature."""

    # Common geometric & kinematic backbone (truly measurable)
    common = [
        "TrackLength", "theta_p", "Layer",
        "L_NIT1", "L_OPERA1", "L_OPERA2", "L_NIT2",
        "StartZ",
        "Displacement", "Straightness",
        "cos2theta", "sin2theta",
        "TrackLength2", "LogTrackLength",
        "RelZ", "NLayersHit", "Contained",
    ]

    feat_A = common + ["GrainDensity_A"]               # idealised dE/dx
    feat_B = common + ["GrainCount_B", "GrainsPerUm_B"] # discretised + noisy
    feat_baseline = common                              # NO grain info

    feat_A         = [f for f in feat_A         if f in df.columns]
    feat_B         = [f for f in feat_B         if f in df.columns]
    feat_baseline  = [f for f in feat_baseline  if f in df.columns]

    return {
        "Baseline (no grain)":     feat_baseline,
        "Option A (idealised)":    feat_A,
        "Option B (realistic)":    feat_B,
    }

# ================================================================
# 2. NETWORK
# ================================================================
class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim),
        )
        self.act = nn.ReLU()
    def forward(self, x):
        return self.act(x + self.net(x))

class Net(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(0.05),
            ResBlock(128), ResBlock(128),
            nn.Linear(128, 64), nn.ReLU(), ResBlock(64),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )
    def forward(self, x):
        return self.net(x)

# ================================================================
# 3. TRAIN
# ================================================================
def train_model(X_tr, y_tr, X_vl, y_vl, in_dim, name,
                epochs=500, lr=1e-3, batch=256):
    Xt = torch.FloatTensor(X_tr); yt = torch.FloatTensor(y_tr).unsqueeze(1)
    Xv = torch.FloatTensor(X_vl); yv = torch.FloatTensor(y_vl).unsqueeze(1)
    dl = DataLoader(TensorDataset(Xt, yt), batch_size=batch,
                    shuffle=True, drop_last=True)

    model = Net(in_dim)
    opt   = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sch   = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit  = nn.MSELoss()

    tl, vl = [], []
    best_v, best_state = float("inf"), None

    for ep in range(epochs):
        model.train(); s = 0.
        for xb, yb in dl:
            p = model(xb); loss = crit(p, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            s += loss.item()*len(xb)
        tr = s / len(X_tr)
        model.eval()
        with torch.no_grad():
            v = crit(model(Xv), yv).item()
        tl.append(tr); vl.append(v); sch.step()
        if v < best_v:
            best_v, best_state = v, model.state_dict().copy()
        if (ep+1) % 100 == 0:
            print(f"    [{name}] ep {ep+1:3d}/{epochs}  train={tr:.4f}  val={v:.4f}")

    model.load_state_dict(best_state)
    return model, tl, vl

# ================================================================
# 4. MAIN
# ================================================================
def main():
    rf = sys.argv[1] if len(sys.argv) > 1 else "EMULSION_output.root"
    df = load_and_engineer(rf)
    sets = get_feature_sets(df)
    y = df["En_true"].values

    # Analytical baselines
    En_angle = df["En_reco"].values
    Rum = df["TrackLength"].values * 1000.
    Ep  = df["Ep"].values
    m   = Rum > 1
    (a_fit, b_fit), _ = curve_fit(lambda R,a,b: a*np.power(R,b),
                                  Rum[m], Ep[m], p0=[0.1, 0.6])
    En_track_anal = 2.0 * a_fit * np.power(Rum, b_fit)

    # Common test split (identical for all models)
    idx = np.arange(len(y))
    _, idx_test = train_test_split(idx, test_size=0.15, random_state=42)
    y_te = y[idx_test]
    Ea_te = En_angle[idx_test]
    Et_te = En_track_anal[idx_test]

    results = {}
    for name, feats in sets.items():
        print(f"\n{'='*65}")
        print(f"  {name}: {len(feats)} features")
        print(f"  {feats}")
        print(f"{'='*65}")

        X = df[feats].values
        Xtmp, Xte, ytmp, yte = train_test_split(X, y, test_size=0.15, random_state=42)
        Xtr, Xvl, ytr, yvl = train_test_split(Xtmp, ytmp, test_size=0.176, random_state=42)

        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr)
        Xvl_s = sc.transform(Xvl)
        Xte_s = sc.transform(Xte)

        model, tl, vl = train_model(Xtr_s, ytr, Xvl_s, yvl,
                                    in_dim=len(feats), name=name)
        model.eval()
        with torch.no_grad():
            pred = model(torch.FloatTensor(Xte_s)).numpy().flatten()

        res  = pred - yte
        rmse = np.sqrt(np.mean(res**2))
        bias = np.mean(pred) - np.mean(yte)
        corr = np.corrcoef(yte, pred)[0,1]

        print(f"\n    RMSE = {rmse:.3f} MeV")
        print(f"    Bias = {bias:+.3f} MeV ({bias/np.mean(yte)*100:+.1f} %)")
        print(f"    Corr = {corr:.4f}")

        results[name] = dict(pred=pred, y_test=yte, residual=res,
                             rmse=rmse, bias=bias, corr=corr,
                             train_loss=tl, val_loss=vl, features=feats)

    # ============================================================
    # PLOTS
    # ============================================================
    colors = {
        "Baseline (no grain)":  "gray",
        "Option A (idealised)": "magenta",
        "Option B (realistic)": "darkorange",
    }

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Idealised (A) vs. Realistic Grain-Counting (B) Reconstruction",
                 fontsize=14, fontweight="bold")

    # 1. Training curves
    ax = axes[0,0]
    for n, r in results.items():
        c = colors[n]
        ax.semilogy(r["train_loss"], color=c, alpha=0.7, label=f"{n} (train)")
        ax.semilogy(r["val_loss"],   color=c, alpha=0.7, linestyle="--")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE")
    ax.set_title("Training Convergence")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # 2. Spectra
    ax = axes[0,1]
    bins = np.linspace(0, 12, 80)
    ax.hist(y_te, bins=bins, histtype="step", color="black", linewidth=2.5,
            label=f"True <{np.mean(y_te):.2f}>")
    ax.hist(Ea_te, bins=bins, histtype="step", color="blue", linewidth=1.5,
            label=f"Ep/cos²θ <{np.mean(Ea_te):.2f}>")
    ax.hist(Et_te, bins=bins, histtype="step", color="red", linewidth=1.5,
            linestyle="--", label=f"2aR^b <{np.mean(Et_te):.2f}>")
    for n, r in results.items():
        ax.hist(r["pred"], bins=bins, histtype="step", color=colors[n],
                linewidth=1.5, label=f"{n} <{np.mean(r['pred']):.2f}>")
    ax.set_xlabel("En [MeV]"); ax.set_ylabel("Counts")
    ax.set_title("Energy Spectra")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # 3. Scatter — Option B
    ax = axes[0,2]
    r = results["Option B (realistic)"]
    ax.scatter(r["y_test"], r["pred"], s=3, alpha=0.3, color="darkorange")
    ax.plot([0,12],[0,12],"r--", linewidth=1.5)
    ax.set_xlabel("En,true [MeV]"); ax.set_ylabel("En,pred [MeV]")
    ax.set_title(f"Option B (realistic) — Corr = {r['corr']:.4f}")
    ax.set_xlim(0,12); ax.set_ylim(0,12); ax.grid(True, alpha=0.3)

    # 4. Residuals
    ax = axes[1,0]
    bres = np.linspace(-5, 5, 80)
    ax.hist(Ea_te - y_te, bins=bres, histtype="step", color="blue", linewidth=1.5,
            label=f"Ep/cos²θ (σ={np.std(Ea_te-y_te):.2f})")
    for n, r in results.items():
        ax.hist(r["residual"], bins=bres, histtype="step", color=colors[n],
                linewidth=1.5, label=f"{n} (σ={np.std(r['residual']):.2f})")
    ax.axvline(0, color="gray", alpha=0.5)
    ax.set_xlabel("En,pred − En,true [MeV]"); ax.set_ylabel("Counts")
    ax.set_title("Residuals"); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # 5. Resolution vs energy — A vs B
    ax = axes[1,1]
    eb = np.linspace(0.5, 10, 20); bc = 0.5*(eb[:-1]+eb[1:])
    for n in ["Option A (idealised)", "Option B (realistic)"]:
        r = results[n]
        rel = []
        for i in range(len(eb)-1):
            mm = (r["y_test"]>=eb[i]) & (r["y_test"]<eb[i+1])
            rel.append(np.std(r["residual"][mm])/bc[i] if mm.sum()>5 else np.nan)
        ax.plot(bc, rel, "-o", color=colors[n], markersize=4, label=n)
    ax.set_xlabel("En,true [MeV]"); ax.set_ylabel("σ(En)/En")
    ax.set_title("Energy Resolution: A vs B")
    ax.set_ylim(0, 1.0); ax.legend(); ax.grid(True, alpha=0.3)

    # 6. Bias bar
    ax = axes[1,2]
    tm = np.mean(y_te)
    methods = ["Ep/cos²θ", "2aR^b"]
    means   = [np.mean(Ea_te), np.mean(Et_te)]
    cbar    = ["blue", "red"]
    for n, r in results.items():
        methods.append(n.split(" (")[0])
        means.append(np.mean(r["pred"]))
        cbar.append(colors[n])
    sh = [(m-tm)/tm*100 for m in means]
    bars = ax.bar(methods, sh, color=cbar, alpha=0.7, edgecolor="black")
    ax.axhline(0, color="black", linewidth=2)
    ax.set_ylabel("Shift [%]"); ax.set_title(f"Bias (true = {tm:.2f} MeV)")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    for b, v in zip(bars, sh):
        yp = b.get_height() + (0.3 if b.get_height()>=0 else -1.2)
        ax.text(b.get_x()+b.get_width()/2, yp, f"{v:+.1f}%",
                ha="center", fontsize=8, fontweight="bold")

    plt.tight_layout()
    out_png = "EMULSION_nn_AB.png"
    out_pdf = "EMULSION_nn_AB.pdf"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"\n  Saved: {out_png} / {out_pdf}")

    # ============================================================
    # SUMMARY
    # ============================================================
    print(f"\n{'='*78}")
    print(f"  OPTION A vs OPTION B SUMMARY")
    print(f"{'='*78}")
    print(f"  {'Method':<26s}{'Feat':>5s}{'Mean':>8s}{'Shift':>8s}{'RMSE':>8s}{'Corr':>8s}")
    print(f"  {'-'*26}{'-'*5}{'-'*8}{'-'*8}{'-'*8}{'-'*8}")
    print(f"  {'True (Geant4)':<26s}{'--':>5s}{tm:>8.3f}{'--':>8s}{'--':>8s}{'--':>8s}")
    print(f"  {'Ep/cos²θ':<26s}{'2':>5s}{np.mean(Ea_te):>8.3f}"
          f"{(np.mean(Ea_te)-tm)/tm*100:>+7.1f}%"
          f"{np.sqrt(np.mean((Ea_te-y_te)**2)):>8.3f}{'--':>8s}")
    print(f"  {'2aR^b':<26s}{'1':>5s}{np.mean(Et_te):>8.3f}"
          f"{(np.mean(Et_te)-tm)/tm*100:>+7.1f}%"
          f"{np.sqrt(np.mean((Et_te-y_te)**2)):>8.3f}{'--':>8s}")
    for n, r in results.items():
        m = np.mean(r["pred"])
        print(f"  {'NN '+n:<26s}{len(r['features']):>5d}{m:>8.3f}"
              f"{(m-tm)/tm*100:>+7.1f}%"
              f"{r['rmse']:>8.3f}{r['corr']:>8.4f}")
    print(f"\n  Calibration constants used in Option B:")
    print(f"    NIT   : {K_GRAINS_PER_MEV['NIT']:.0f} grains / MeV deposited")
    print(f"    OPERA : {K_GRAINS_PER_MEV['OPERA']:.0f} grains / MeV deposited")
    print(f"  Grain count drawn from Poisson(k * Edep) — discretised + shot noise")
    print(f"{'='*78}\n")


if __name__ == "__main__":
    main()