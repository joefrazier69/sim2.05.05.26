#!/usr/bin/env python3
"""
nn_improved.py — Improved honest reconstruction with engineered features

Key improvements over nn_honest.py:
  1. Grain density proxy: Edep/TrackLength ≈ dE/dx — this IS measurable
     (you count grains per μm under microscope, it's proportional to dE/dx)
  2. Engineered features from measurable quantities
  3. Deeper network with residual connections

Usage: python nn_improved.py EMULSION_output.root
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
# 1. LOAD AND ENGINEER FEATURES
# ================================================================
def load_and_engineer(root_file):
    f = uproot.open(root_file)
    df = f["EMULSION"].arrays(library="pd")
    df = df[df["Ep"] > 0.05]
    
    print(f"\n  Loaded {len(df)} events")
    
    # ── Engineered features (all derived from measurable quantities) ──
    
    # Grain density proxy: total energy deposit / track length
    # In a real experiment: count grains per μm along the track
    # This is proportional to dE/dx and IS experimentally measurable
    TL_safe = np.maximum(df["TrackLength"].values, 1e-6)
    df["GrainDensity"] = df["Edep"].values / TL_safe
    
    # Straight-line displacement between start and end
    dx = df["EndX"] - df["StartX"]
    dy = df["EndY"] - df["StartY"]
    dz = df["EndZ"] - df["StartZ"]
    df["Displacement"] = np.sqrt(dx**2 + dy**2 + dz**2)
    
    # Straightness: displacement / track length
    # Perfectly straight track = 1.0, scattered track < 1.0
    df["Straightness"] = df["Displacement"] / TL_safe
    df["Straightness"] = df["Straightness"].clip(0, 1)
    
    # cos²θ directly (the formula uses this, give it to the NN too)
    theta_rad = df["theta_p"] * np.pi / 180.0
    df["cos2theta"] = np.cos(theta_rad)**2
    
    # sin(2θ) — phase space factor
    df["sin2theta"] = np.sin(2 * theta_rad)
    
    # Track length squared (non-linear range-energy)
    df["TrackLength2"] = df["TrackLength"]**2
    
    # Log track length (linearizes the power law R = k*Ep^alpha)
    df["LogTrackLength"] = np.log(TL_safe * 1000 + 1)  # log(R in μm)
    
    # Analytical estimate as a feature (give the NN the formula answer as a hint)
    df["En_formula"] = df["Ep"] / df["cos2theta"].clip(0.01, 1.0)
    # BUT Ep uses Geant4 truth... so use track-based estimate instead:
    # Ep ≈ a * R^b (we'll compute after fitting)
    
    # Z-position relative to detector center (depth of interaction)
    df["RelZ"] = df["StartZ"]  # already relative in Geant4
    
    # Track is contained in single layer? (1 if yes, 0 if crosses layers)
    n_layers_hit = (df["L_NIT1"] > 0).astype(int) + \
                   (df["L_OPERA1"] > 0).astype(int) + \
                   (df["L_OPERA2"] > 0).astype(int) + \
                   (df["L_NIT2"] > 0).astype(int)
    df["NLayersHit"] = n_layers_hit
    df["Contained"] = (n_layers_hit == 1).astype(float)
    
    return df

def get_feature_sets(df):
    """
    All features are experimentally measurable or derived from measurable quantities.
    """
    
    # Set 1: Track only
    feat_1 = ["TrackLength"]
    
    # Set 2: Track + angle
    feat_2 = ["TrackLength", "theta_p"]
    
    # Set 3: Previous honest (13 features)
    feat_3 = [
        "TrackLength", "theta_p", "Layer",
        "L_NIT1", "L_OPERA1", "L_OPERA2", "L_NIT2",
        "StartX", "StartY", "StartZ",
        "EndX", "EndY", "EndZ",
    ]
    
    # Set 4: Engineered features (all measurable)
    feat_4 = [
        # Direct measurements
        "TrackLength", "theta_p", "Layer",
        "L_NIT1", "L_OPERA1", "L_OPERA2", "L_NIT2",
        "StartZ",
        # Engineered (derived from measurable)
        "GrainDensity",     # grains/μm — count under microscope
        "Displacement",     # straight-line distance start→end
        "Straightness",     # displacement/trackLength ratio
        "cos2theta",        # cos²θ (the kinematic variable)
        "sin2theta",        # sin(2θ) phase space
        "TrackLength2",     # R² (non-linear term)
        "LogTrackLength",   # log(R) — linearizes power law
        "RelZ",             # depth in detector
        "NLayersHit",       # how many layers the track crosses
        "Contained",        # fully contained in one layer?
    ]
    
    feat_3 = [f for f in feat_3 if f in df.columns]
    feat_4 = [f for f in feat_4 if f in df.columns]
    
    sets = {
        "Track Only":           feat_1,
        "Track+Angle":          feat_2,
        "Measurable (prev)":    feat_3,
        "Engineered (new)":     feat_4,
    }
    return sets

# ================================================================
# 2. NEURAL NETWORK WITH RESIDUAL CONNECTIONS
# ================================================================
class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.act = nn.ReLU()
    
    def forward(self, x):
        return self.act(x + self.net(x))  # skip connection

class ImprovedNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.05),
            ResBlock(128),
            ResBlock(128),
            nn.Linear(128, 64),
            nn.ReLU(),
            ResBlock(64),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    
    def forward(self, x):
        return self.net(x)

# ================================================================
# 3. TRAINING
# ================================================================
def train_model(X_train, y_train, X_val, y_val, input_dim,
                epochs=500, lr=0.001, batch_size=256, name="model"):
    
    X_tr = torch.FloatTensor(X_train)
    y_tr = torch.FloatTensor(y_train).unsqueeze(1)
    X_vl = torch.FloatTensor(X_val)
    y_vl = torch.FloatTensor(y_val).unsqueeze(1)
    
    train_ds = TensorDataset(X_tr, y_tr)
    train_dl = DataLoader(train_ds, batch_size=batch_size,
                          shuffle=True, drop_last=True)
    
    model = ImprovedNet(input_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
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
        scheduler.step()
        
        if val_loss < best_val:
            best_val = val_loss
            best_state = model.state_dict().copy()
        
        if (epoch + 1) % 100 == 0:
            print(f"    [{name}] Epoch {epoch+1}/{epochs}  "
                  f"train={train_loss:.4f}  val={val_loss:.4f}")
    
    model.load_state_dict(best_state)
    return model, train_losses, val_losses

# ================================================================
# 4. MAIN
# ================================================================
def main():
    root_file = sys.argv[1] if len(sys.argv) > 1 else "EMULSION_output.root"
    
    df = load_and_engineer(root_file)
    feature_sets = get_feature_sets(df)
    y = df["En_true"].values
    
    # Analytical methods
    En_angle = df["En_reco"].values
    from scipy.optimize import curve_fit
    R_um = df["TrackLength"].values * 1000
    Ep = df["Ep"].values
    mask = R_um > 1
    popt, _ = curve_fit(lambda R, a, b: a * np.power(R, b),
                        R_um[mask], Ep[mask], p0=[0.1, 0.6])
    a_fit, b_fit = popt
    En_track_anal = 2.0 * a_fit * np.power(R_um, b_fit)
    
    # Common test split
    idx = np.arange(len(y))
    idx_temp, idx_test = train_test_split(idx, test_size=0.15, random_state=42)
    y_test_common = y[idx_test]
    En_angle_test = En_angle[idx_test]
    En_track_test = En_track_anal[idx_test]
    
    # Train each
    results = {}
    for name, features in feature_sets.items():
        print(f"\n{'='*60}")
        print(f"  {name}: {len(features)} features")
        print(f"  {features}")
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
        corr = np.corrcoef(y_test, pred)[0, 1]
        
        print(f"\n    RMSE = {rmse:.3f} MeV")
        print(f"    Bias = {np.mean(pred)-np.mean(y_test):+.3f} MeV "
              f"({(np.mean(pred)-np.mean(y_test))/np.mean(y_test)*100:+.1f}%)")
        print(f"    Corr = {corr:.4f}")
        
        results[name] = {
            "pred": pred, "y_test": y_test, "residual": residual,
            "rmse": rmse, "corr": corr,
            "bias": np.mean(pred) - np.mean(y_test),
            "train_loss": t_loss, "val_loss": v_loss,
            "features": features,
        }
    
    # ================================================================
    # PLOT
    # ================================================================
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Improved Honest Reconstruction (Engineered Features + Deeper Network)",
                 fontsize=14, fontweight='bold')
    
    colors_nn = {
        "Track Only": "green",
        "Track+Angle": "orange",
        "Measurable (prev)": "cyan",
        "Engineered (new)": "magenta",
    }
    
    # Plot 1: Training curves
    ax = axes[0, 0]
    for name, r in results.items():
        c = colors_nn.get(name, "gray")
        ax.semilogy(r["train_loss"], color=c, alpha=0.7, label=f"{name} (train)")
        ax.semilogy(r["val_loss"], color=c, linestyle='--', alpha=0.7)
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.set_title("Training Convergence"); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    
    # Plot 2: Spectra
    ax = axes[0, 1]
    bins = np.linspace(0, 12, 80)
    ax.hist(y_test_common, bins=bins, histtype='step', linewidth=2.5,
            color='black', label=f'True <{np.mean(y_test_common):.2f}>')
    ax.hist(En_angle_test, bins=bins, histtype='step', linewidth=1.5,
            color='blue', label=f'Ep/cos²θ <{np.mean(En_angle_test):.2f}>')
    ax.hist(En_track_test, bins=bins, histtype='step', linewidth=1.5,
            color='red', linestyle='--', label=f'2aR^b <{np.mean(En_track_test):.2f}>')
    for name, r in results.items():
        c = colors_nn.get(name, "gray")
        ax.hist(r["pred"], bins=bins, histtype='step', linewidth=1.5,
                color=c, label=f'{name} <{np.mean(r["pred"]):.2f}>')
    ax.set_xlabel("En [MeV]"); ax.set_ylabel("Counts")
    ax.set_title("Energy Spectra"); ax.legend(fontsize=6); ax.grid(True, alpha=0.3)
    
    # Plot 3: Scatter — Engineered
    ax = axes[0, 2]
    r = results["Engineered (new)"]
    ax.scatter(r["y_test"], r["pred"], s=3, alpha=0.3, color='magenta')
    ax.plot([0, 12], [0, 12], 'r--', linewidth=1.5)
    ax.set_xlabel("En,true [MeV]"); ax.set_ylabel("En,pred [MeV]")
    ax.set_title(f"Engineered NN — Corr = {r['corr']:.4f}")
    ax.set_xlim(0, 12); ax.set_ylim(0, 12); ax.grid(True, alpha=0.3)
    
    # Plot 4: Residuals
    ax = axes[1, 0]
    bins_res = np.linspace(-5, 5, 80)
    ax.hist(En_angle_test - y_test_common, bins=bins_res, histtype='step',
            color='blue', linewidth=1.5,
            label=f'Ep/cos²θ (σ={np.std(En_angle_test-y_test_common):.2f})')
    for name, r in results.items():
        c = colors_nn.get(name, "gray")
        ax.hist(r["residual"], bins=bins_res, histtype='step', linewidth=1.5,
                color=c, label=f'{name} (σ={np.std(r["residual"]):.2f})')
    ax.axvline(0, color='gray', alpha=0.5)
    ax.set_xlabel("En,pred - En,true [MeV]"); ax.set_ylabel("Counts")
    ax.set_title("Residuals"); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    
    # Plot 5: Resolution vs energy
    ax = axes[1, 1]
    en_bins = np.linspace(0.5, 10, 20)
    bc = 0.5 * (en_bins[:-1] + en_bins[1:])
    for name in ["Measurable (prev)", "Engineered (new)"]:
        r = results[name]
        c = colors_nn.get(name, "gray")
        rel = []
        for i in range(len(en_bins)-1):
            m = (r["y_test"] >= en_bins[i]) & (r["y_test"] < en_bins[i+1])
            rel.append(np.std(r["residual"][m])/bc[i] if np.sum(m)>5 else np.nan)
        ax.plot(bc, rel, '-o', color=c, markersize=4, label=name)
    ax.set_xlabel("En,true [MeV]"); ax.set_ylabel("σ(En)/En")
    ax.set_title("Energy Resolution"); ax.legend(); ax.set_ylim(0, 1.2)
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Summary bars
    ax = axes[1, 2]
    true_mean = np.mean(y_test_common)
    methods = ['Ep/cos²θ', '2aR^b']
    means = [np.mean(En_angle_test), np.mean(En_track_test)]
    colors_bar = ['blue', 'red']
    for name, r in results.items():
        methods.append(name.replace(" (prev)","").replace(" (new)",""))
        means.append(np.mean(r["pred"]))
        colors_bar.append(colors_nn.get(name, "gray"))
    shifts = [(m-true_mean)/true_mean*100 for m in means]
    bars = ax.bar(methods, shifts, color=colors_bar, alpha=0.7, edgecolor='black')
    ax.axhline(0, color='black', linewidth=2)
    ax.set_ylabel("Shift [%]"); ax.set_title(f"Bias (true={true_mean:.2f} MeV)")
    ax.grid(True, alpha=0.3, axis='y')
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right', fontsize=8)
    for bar, val in zip(bars, shifts):
        y_pos = bar.get_height() + (0.3 if bar.get_height() >= 0 else -1.2)
        ax.text(bar.get_x()+bar.get_width()/2, y_pos,
                f'{val:+.1f}%', ha='center', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig("EMULSION_nn_improved.png", dpi=200, bbox_inches='tight')
    plt.savefig("EMULSION_nn_improved.pdf", bbox_inches='tight')
    print(f"\n  Saved: EMULSION_nn_improved.png/pdf")
    
    # Summary
    print(f"\n{'='*75}")
    print(f"  IMPROVED RECONSTRUCTION SUMMARY")
    print(f"{'='*75}")
    print(f"  {'Method':<25s} {'Feat':>4s} {'Mean':>6s} {'Shift':>7s} "
          f"{'RMSE':>6s} {'Corr':>6s}")
    print(f"  {'-'*25} {'-'*4} {'-'*6} {'-'*7} {'-'*6} {'-'*6}")
    print(f"  {'True (Geant4)':<25s} {'--':>4s} {true_mean:>6.3f} {'--':>7s} "
          f"{'--':>6s} {'--':>6s}")
    print(f"  {'Ep/cos²θ':<25s} {'2':>4s} {np.mean(En_angle_test):>6.3f}"
          f" {(np.mean(En_angle_test)-true_mean)/true_mean*100:>+6.1f}%"
          f" {np.sqrt(np.mean((En_angle_test-y_test_common)**2)):>6.3f} {'--':>6s}")
    print(f"  {'2aR^b':<25s} {'1':>4s} {np.mean(En_track_test):>6.3f}"
          f" {(np.mean(En_track_test)-true_mean)/true_mean*100:>+6.1f}%"
          f" {np.sqrt(np.mean((En_track_test-y_test_common)**2)):>6.3f} {'--':>6s}")
    for name, r in results.items():
        m = np.mean(r["pred"])
        print(f"  {'NN '+name:<25s} {len(r['features']):>4d} {m:>6.3f}"
              f" {(m-true_mean)/true_mean*100:>+6.1f}%"
              f" {r['rmse']:>6.3f} {r['corr']:>6.4f}")
    
    print(f"\n  New engineered features:")
    print(f"    GrainDensity  = Edep/TrackLength  (grains/μm — measurable)")
    print(f"    Displacement  = |End - Start|     (straight-line distance)")
    print(f"    Straightness  = Displacement/TrackLength  (scattering indicator)")
    print(f"    cos²θ, sin2θ  = kinematic variables from measured angle")
    print(f"    LogTrackLength = log(R)  (linearizes power law)")
    print(f"    NLayersHit    = number of layers the track crosses")
    print(f"    Contained     = 1 if track stays in single layer")
    print(f"{'='*75}\n")

if __name__ == "__main__":
    main()