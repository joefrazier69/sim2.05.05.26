#!/usr/bin/env python3
"""
nn_honest.py — Neural Network with ONLY experimentally measurable features
No Geant4-internal quantities (Ep, Edep, MaxdEdx) are used.

Usage: python nn_honest.py EMULSION_output.root
"""

import sys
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

# ================================================================
# 1. LOAD DATA
# ================================================================
def load_data(root_file):
    f = uproot.open(root_file)
    df = f["EMULSION"].arrays(library="pd")
    df = df[df["Ep"] > 0.05]
    print(f"\n  Loaded {len(df)} events from {root_file}\n")
    return df

# ================================================================
# 2. DEFINE FEATURE SETS
# ================================================================
def get_feature_sets(df):
    """
    Only features measurable from emulsion under a microscope.
    
    MEASURABLE (what you see on the emulsion):
      TrackLength  — measure with microscope ruler
      theta_p      — angle of track vs beam direction
      Layer        — which emulsion layer (you know this)
      L_NIT1..     — track length in each layer (visible)
      StartX,Y,Z   — where the track begins
      EndX,Y,Z     — where the track ends
    
    NOT USED (only Geant4 knows these):
      Ep           — true proton energy (you'd infer from TrackLength)
      Edep         — exact deposited energy in MeV
      MaxdEdx      — exact stopping power in MeV/mm
      Edep_NIT     — exact energy deposit per layer
      Edep_OPERA   — exact energy deposit per layer
      En_reco      — already uses the formula we're trying to beat
      En_true      — the answer (target only, never input)
    """
    
    # Set 1: Track length only (simplest real measurement)
    feat_1 = ["TrackLength"]
    
    # Set 2: Track + angle (what the formula uses)
    feat_2 = ["TrackLength", "theta_p"]
    
    # Set 3: All measurable quantities
    feat_3_candidates = [
        "TrackLength", "theta_p", "Layer",
        "L_NIT1", "L_OPERA1", "L_OPERA2", "L_NIT2",
        "StartX", "StartY", "StartZ",
        "EndX", "EndY", "EndZ",
    ]
    feat_3 = [f for f in feat_3_candidates if f in df.columns]
    
    sets = {
        "Track Only (1)":           feat_1,
        "Track+Angle (2)":          feat_2,
        "All Measurable (honest)":  feat_3,
    }
    
    return sets

# ================================================================
# 3. NEURAL NETWORK
# ================================================================
class NeutronNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    
    def forward(self, x):
        return self.net(x)

# ================================================================
# 4. TRAIN
# ================================================================
def train_model(X_train, y_train, X_val, y_val, input_dim,
                epochs=300, lr=0.001, batch_size=128, name="model"):
    
    X_tr = torch.FloatTensor(X_train)
    y_tr = torch.FloatTensor(y_train).unsqueeze(1)
    X_vl = torch.FloatTensor(X_val)
    y_vl = torch.FloatTensor(y_val).unsqueeze(1)
    
    train_ds = TensorDataset(X_tr, y_tr)
    train_dl = DataLoader(train_ds, batch_size=batch_size, 
                          shuffle=True, drop_last=True)
    
    model = NeutronNet(input_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)
    
    train_losses, val_losses = [], []
    best_val = float('inf')
    best_state = None
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for xb, yb in train_dl:
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        
        train_loss = epoch_loss / len(X_train)
        
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_vl), y_vl).item()
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)
        
        if val_loss < best_val:
            best_val = val_loss
            best_state = model.state_dict().copy()
        
        if (epoch + 1) % 50 == 0:
            print(f"    [{name}] Epoch {epoch+1}/{epochs}  "
                  f"train={train_loss:.4f}  val={val_loss:.4f}")
    
    model.load_state_dict(best_state)
    return model, train_losses, val_losses

# ================================================================
# 5. MAIN
# ================================================================
def main():
    root_file = sys.argv[1] if len(sys.argv) > 1 else "EMULSION_output.root"
    
    df = load_data(root_file)
    feature_sets = get_feature_sets(df)
    y = df["En_true"].values
    
    # Analytical methods for comparison
    En_angle = df["En_reco"].values
    
    from scipy.optimize import curve_fit
    R_um = df["TrackLength"].values * 1000
    Ep = df["Ep"].values
    mask = R_um > 1
    popt, _ = curve_fit(lambda R, a, b: a * np.power(R, b),
                        R_um[mask], Ep[mask], p0=[0.1, 0.6])
    a_fit, b_fit = popt
    En_track_analytical = 2.0 * a_fit * np.power(R_um, b_fit)
    
    # Common test split
    idx = np.arange(len(y))
    idx_temp, idx_test = train_test_split(idx, test_size=0.15, random_state=42)
    
    y_test_common = y[idx_test]
    En_angle_test = En_angle[idx_test]
    En_track_test = En_track_analytical[idx_test]
    
    # ── Train each honest feature set ──
    results = {}
    
    for name, features in feature_sets.items():
        print(f"\n{'='*60}")
        print(f"  {name}: {features}")
        print(f"{'='*60}")
        
        X = df[features].values
        
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.15, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.176, random_state=42)
        
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_test_s = scaler.transform(X_test)
        
        model, t_loss, v_loss = train_model(
            X_train_s, y_train, X_val_s, y_val,
            input_dim=len(features), name=name)
        
        model.eval()
        with torch.no_grad():
            pred = model(torch.FloatTensor(X_test_s)).numpy().flatten()
        
        residual = pred - y_test
        rmse = np.sqrt(np.mean(residual**2))
        bias = np.mean(pred) - np.mean(y_test)
        corr = np.corrcoef(y_test, pred)[0, 1]
        
        print(f"\n    RMSE = {rmse:.3f} MeV")
        print(f"    Bias = {bias:+.3f} MeV ({bias/np.mean(y_test)*100:+.1f}%)")
        print(f"    Corr = {corr:.4f}")
        
        results[name] = {
            "pred": pred, "y_test": y_test, "residual": residual,
            "rmse": rmse, "bias": bias, "corr": corr,
            "train_loss": t_loss, "val_loss": v_loss,
            "features": features,
        }
    
    # ================================================================
    # PLOTTING
    # ================================================================
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Honest Reconstruction: Only Experimentally Measurable Features",
                 fontsize=15, fontweight='bold')
    
    # ── Plot 1: Training curves ──
    ax = axes[0, 0]
    colors_nn = {"Track Only (1)": "green",
                 "Track+Angle (2)": "orange",
                 "All Measurable (honest)": "magenta"}
    for name, r in results.items():
        c = colors_nn.get(name, "gray")
        ax.semilogy(r["train_loss"], color=c, alpha=0.7, label=f"{name} (train)")
        ax.semilogy(r["val_loss"], color=c, alpha=0.7, linestyle='--', label=f"{name} (val)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.set_title("Training Convergence"); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    
    # ── Plot 2: Spectra comparison ──
    ax = axes[0, 1]
    bins = np.linspace(0, 12, 80)
    
    ax.hist(y_test_common, bins=bins, histtype='step', linewidth=2.5,
            color='black', label=f'True (Geant4) <{np.mean(y_test_common):.2f}>')
    ax.hist(En_angle_test, bins=bins, histtype='step', linewidth=1.5,
            color='blue', label=f'Ep/cos²θ <{np.mean(En_angle_test):.2f}>')
    ax.hist(En_track_test, bins=bins, histtype='step', linewidth=1.5,
            color='red', linestyle='--', label=f'2aR^b <{np.mean(En_track_test):.2f}>')
    
    for name, r in results.items():
        c = colors_nn.get(name, "gray")
        ls = ':' if '1' in name else ('-.' if '2' in name else '-')
        ax.hist(r["pred"], bins=bins, histtype='step', linewidth=1.5,
                color=c, linestyle=ls,
                label=f'NN {name.split("(")[0].strip()} <{np.mean(r["pred"]):.2f}>')
    
    ax.set_xlabel("En [MeV]"); ax.set_ylabel("Counts")
    ax.set_title("Energy Spectra (Honest Features Only)")
    ax.legend(fontsize=6.5); ax.grid(True, alpha=0.3)
    
    # ── Plot 3: Scatter — honest all measurable ──
    ax = axes[0, 2]
    r = results["All Measurable (honest)"]
    ax.scatter(r["y_test"], r["pred"], s=3, alpha=0.3, color='magenta')
    ax.plot([0, 12], [0, 12], 'r--', linewidth=1.5)
    ax.set_xlabel("En,true [MeV]"); ax.set_ylabel("En,pred [MeV]")
    ax.set_title(f"NN Honest — Corr = {r['corr']:.4f}")
    ax.set_xlim(0, 12); ax.set_ylim(0, 12); ax.grid(True, alpha=0.3)
    
    # ── Plot 4: Residuals ──
    ax = axes[1, 0]
    bins_res = np.linspace(-5, 5, 80)
    
    ax.hist(En_angle_test - y_test_common, bins=bins_res, histtype='step',
            linewidth=1.5, color='blue',
            label=f'Ep/cos²θ (σ={np.std(En_angle_test - y_test_common):.2f})')
    ax.hist(En_track_test - y_test_common, bins=bins_res, histtype='step',
            linewidth=1.5, color='red', linestyle='--',
            label=f'2aR^b (σ={np.std(En_track_test - y_test_common):.2f})')
    
    for name, r in results.items():
        c = colors_nn.get(name, "gray")
        ax.hist(r["residual"], bins=bins_res, histtype='step', linewidth=1.5,
                color=c, label=f'NN {name.split("(")[0].strip()} (σ={np.std(r["residual"]):.2f})')
    
    ax.set_xlabel("En,pred - En,true [MeV]"); ax.set_ylabel("Counts")
    ax.set_title("Residuals"); ax.legend(fontsize=7)
    ax.axvline(0, color='gray', alpha=0.5); ax.grid(True, alpha=0.3)
    
    # ── Plot 5: Resolution vs energy ──
    ax = axes[1, 1]
    en_bins = np.linspace(0.5, 10, 20)
    bin_centers = 0.5 * (en_bins[:-1] + en_bins[1:])
    
    for name, r in results.items():
        c = colors_nn.get(name, "gray")
        rel_err = []
        for i in range(len(en_bins)-1):
            m = (r["y_test"] >= en_bins[i]) & (r["y_test"] < en_bins[i+1])
            if np.sum(m) > 5:
                rel_err.append(np.std(r["residual"][m]) / bin_centers[i])
            else:
                rel_err.append(np.nan)
        ax.plot(bin_centers, rel_err, '-o', color=c, markersize=4,
                label=f'NN {name.split("(")[0].strip()}')
    
    ax.set_xlabel("En,true [MeV]"); ax.set_ylabel("σ(En) / En")
    ax.set_title("Energy Resolution"); ax.legend(fontsize=8)
    ax.set_ylim(0, 1.5); ax.grid(True, alpha=0.3)
    
    # ── Plot 6: Bias bar chart ──
    ax = axes[1, 2]
    true_mean = np.mean(y_test_common)
    
    methods = ['Ep/cos²θ', '2aR^b']
    means = [np.mean(En_angle_test), np.mean(En_track_test)]
    colors_bar = ['blue', 'red']
    
    for name, r in results.items():
        short = name.split("(")[0].strip()
        methods.append(f'NN {short}')
        means.append(np.mean(r["pred"]))
        colors_bar.append(colors_nn.get(name, "gray"))
    
    shifts = [(m - true_mean) / true_mean * 100 for m in means]
    bars = ax.bar(methods, shifts, color=colors_bar, alpha=0.7, edgecolor='black')
    ax.axhline(0, color='black', linewidth=2)
    ax.set_ylabel("Shift from true mean [%]")
    ax.set_title(f"Mean Energy Bias (true = {true_mean:.2f} MeV)")
    ax.grid(True, alpha=0.3, axis='y')
    plt.setp(ax.get_xticklabels(), rotation=25, ha='right', fontsize=9)
    
    for bar, val in zip(bars, shifts):
        y_pos = bar.get_height() + (0.5 if bar.get_height() >= 0 else -1.5)
        ax.text(bar.get_x() + bar.get_width()/2, y_pos,
                f'{val:+.1f}%', ha='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig("EMULSION_nn_honest.png", dpi=200, bbox_inches='tight')
    plt.savefig("EMULSION_nn_honest.pdf", bbox_inches='tight')
    print(f"\n  Saved: EMULSION_nn_honest.png/pdf")
    
    # ── Summary table ──
    print(f"\n{'='*70}")
    print(f"  HONEST RECONSTRUCTION SUMMARY")
    print(f"  (Only experimentally measurable features — no Geant4 internals)")
    print(f"{'='*70}")
    print(f"  {'Method':<30s}  {'Features':>3s}  {'Mean':>6s}  {'Shift':>7s}  {'RMSE':>6s}  {'Corr':>6s}")
    print(f"  {'-'*30}  {'-'*3}  {'-'*6}  {'-'*7}  {'-'*6}  {'-'*6}")
    print(f"  {'True (Geant4)':<30s}  {'---':>3s}  {true_mean:>6.3f}  {'---':>7s}  {'---':>6s}  {'---':>6s}")
    print(f"  {'Ep/cos²θ (formula)':<30s}  {'2':>3s}  {np.mean(En_angle_test):>6.3f}"
          f"  {(np.mean(En_angle_test)-true_mean)/true_mean*100:>+6.1f}%"
          f"  {np.sqrt(np.mean((En_angle_test-y_test_common)**2)):>6.3f}  {'---':>6s}")
    print(f"  {'2aR^b (formula)':<30s}  {'1':>3s}  {np.mean(En_track_test):>6.3f}"
          f"  {(np.mean(En_track_test)-true_mean)/true_mean*100:>+6.1f}%"
          f"  {np.sqrt(np.mean((En_track_test-y_test_common)**2)):>6.3f}  {'---':>6s}")
    
    for name, r in results.items():
        m = np.mean(r["pred"])
        print(f"  {'NN '+name:<30s}  {len(r['features']):>3d}  {m:>6.3f}"
              f"  {(m-true_mean)/true_mean*100:>+6.1f}%"
              f"  {r['rmse']:>6.3f}  {r['corr']:>6.4f}")
    
    print(f"\n  Honest features used:")
    for name, r in results.items():
        print(f"    {name}: {r['features']}")
    
    print(f"\n  NOT used (Geant4-only): Ep, Edep, MaxdEdx, Edep_NIT, Edep_OPERA")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()