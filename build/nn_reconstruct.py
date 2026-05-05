#!/usr/bin/env python3
"""
nn_reconstruct.py — Neural Network Neutron Energy Reconstruction
Train a DNN to predict parent neutron energy from emulsion observables.

Usage:
    python3 nn_reconstruct.py EMULSION_output.root

Requires: pip install torch uproot pandas matplotlib scikit-learn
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
# 1. LOAD DATA FROM ROOT
# ================================================================
def load_data(root_file):
    f = uproot.open(root_file)
    tree = f["EMULSION"]
    
    # Load all branches into a DataFrame
    df = tree.arrays(library="pd")
    
    # Apply basic quality cut
    df = df[df["Ep"] > 0.05]
    
    print(f"\n{'='*60}")
    print(f"  Loaded {len(df)} events from {root_file}")
    print(f"  Branches: {list(df.columns)}")
    print(f"{'='*60}\n")
    
    return df

# ================================================================
# 2. FEATURE ENGINEERING
# ================================================================
def prepare_features(df):
    """
    Select and engineer features for the neural network.
    
    Available observables (what you can measure in a real experiment):
      - TrackLength: proton track length [mm]
      - theta_p: scattering angle [deg]
      - Ep: proton kinetic energy [MeV] (from range-energy)
      - Edep: energy deposited in emulsion [MeV]
      - MaxdEdx: maximum dE/dx along track [MeV/mm]
      - Layer: which layer (0=NIT1, 1=OPERA1, 2=OPERA2, 3=NIT2)
      - L_NIT1, L_OPERA1, L_OPERA2, L_NIT2: per-layer track lengths
      
    Target:
      - En_true: true parent neutron energy [MeV]
    """
    
    # ── Feature sets to compare ──
    # Set A: Track only (1 feature)
    feat_track = ["TrackLength"]
    
    # Set B: Track + angle (2 features, like the analytical method)
    feat_angle = ["TrackLength", "theta_p"]
    
    # Set C: All observables (full information)
    feat_all = [
        "TrackLength", "theta_p", "Ep", "Edep", "MaxdEdx",
        "Layer", "L_NIT1", "L_OPERA1", "L_OPERA2", "L_NIT2",
        "Edep_NIT", "Edep_OPERA"
    ]
    
    # Filter to only columns that exist in the data
    feat_all = [f for f in feat_all if f in df.columns]
    
    target = "En_true"
    
    return feat_track, feat_angle, feat_all, target

# ================================================================
# 3. NEURAL NETWORK MODEL
# ================================================================
class NeutronNet(nn.Module):
    """
    Simple feedforward DNN for energy regression.
    Architecture: Input → 64 → 128 → 64 → 32 → 1
    """
    def __init__(self, input_dim):
        super(NeutronNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.1),
            
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.1),
            
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            
            nn.Linear(64, 32),
            nn.ReLU(),
            
            nn.Linear(32, 1)
        )
    
    def forward(self, x):
        return self.net(x)

# ================================================================
# 4. TRAINING LOOP
# ================================================================
def train_model(X_train, y_train, X_val, y_val, input_dim, 
                epochs=300, lr=0.001, batch_size=128, name="model"):
    
    # Convert to tensors
    X_tr = torch.FloatTensor(X_train)
    y_tr = torch.FloatTensor(y_train).unsqueeze(1)
    X_vl = torch.FloatTensor(X_val)
    y_vl = torch.FloatTensor(y_val).unsqueeze(1)
    
    train_ds = TensorDataset(X_tr, y_tr)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)    
    model = NeutronNet(input_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)
    
    train_losses = []
    val_losses = []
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
            val_pred = model(X_vl)
            val_loss = criterion(val_pred, y_vl).item()
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)
        
        if val_loss < best_val:
            best_val = val_loss
            best_state = model.state_dict().copy()
        
        if (epoch + 1) % 50 == 0:
            print(f"  [{name}] Epoch {epoch+1}/{epochs}  "
                  f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")
    
    model.load_state_dict(best_state)
    return model, train_losses, val_losses

# ================================================================
# 5. EVALUATION
# ================================================================
def evaluate_model(model, X_test, y_test, scaler_X, label):
    model.eval()
    with torch.no_grad():
        X_t = torch.FloatTensor(X_test)
        pred = model(X_t).numpy().flatten()
    
    # Metrics
    residual = pred - y_test
    mean_shift = np.mean(residual)
    rmse = np.sqrt(np.mean(residual**2))
    rel_error = np.mean(np.abs(residual) / np.maximum(y_test, 0.01))
    corr = np.corrcoef(y_test, pred)[0, 1]
    
    print(f"\n  {label}:")
    print(f"    Mean shift  : {mean_shift:+.3f} MeV")
    print(f"    RMSE        : {rmse:.3f} MeV")
    print(f"    Rel. error  : {rel_error:.1%}")
    print(f"    Correlation : {corr:.4f}")
    print(f"    Mean pred   : {np.mean(pred):.3f} MeV")
    print(f"    Mean true   : {np.mean(y_test):.3f} MeV")
    
    return pred, residual

# ================================================================
# 6. MAIN
# ================================================================
def main():
    if len(sys.argv) < 2:
        root_file = "EMULSION_output.root"
    else:
        root_file = sys.argv[1]
    
    # Load data
    df = load_data(root_file)
    feat_track, feat_angle, feat_all, target = prepare_features(df)
    
    y = df[target].values
    
    print(f"  Feature sets:")
    print(f"    Track only : {feat_track}")
    print(f"    Track+angle: {feat_angle}")
    print(f"    All features: {feat_all}")
    print()
    
    # Also compute analytical methods for comparison
    En_angle = df["En_reco"].values  # Ep/cos²θ (already in tree)
    
    # Track-only analytical: need to fit power law first
    from scipy.optimize import curve_fit
    def power_law(R, a, b):
        return a * np.power(R, b)
    
    R_um = df["TrackLength"].values * 1000  # mm → μm
    Ep = df["Ep"].values
    
    # Fit range-energy
    mask = R_um > 1
    popt, _ = curve_fit(power_law, R_um[mask], Ep[mask], p0=[0.1, 0.6])
    a_fit, b_fit = popt
    En_track_analytical = 2.0 * a_fit * np.power(R_um, b_fit)
    print(f"  Range-energy fit: Ep = {a_fit:.4f} * R^{b_fit:.4f}")
    print(f"  Track-only analytical: En = 2 * {a_fit:.4f} * R^{b_fit:.4f}")
    
    # ── Train 3 models ──
    results = {}
    
    for feat_name, features in [("Track Only", feat_track), 
                                  ("Track+Angle", feat_angle),
                                  ("All Features", feat_all)]:
        print(f"\n{'='*60}")
        print(f"  Training: {feat_name} ({len(features)} features)")
        print(f"{'='*60}")
        
        X = df[features].values
        
        # Split: 70% train, 15% val, 15% test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.15, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.176, random_state=42)  # 0.176 of 0.85 ≈ 0.15
        
        # Scale features
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_test_s = scaler.transform(X_test)
        
        # Train
        model, t_loss, v_loss = train_model(
            X_train_s, y_train, X_val_s, y_val,
            input_dim=len(features), name=feat_name)
        
        # Evaluate on test set
        pred, res = evaluate_model(model, X_test_s, y_test, scaler, feat_name)
        
        results[feat_name] = {
            "model": model, "scaler": scaler, "features": features,
            "pred": pred, "y_test": y_test, "residual": res,
            "train_loss": t_loss, "val_loss": v_loss
        }
    
    # ── Also evaluate analytical methods on the same test set ──
    # Use the same test indices
    X_all = df[feat_all].values
    _, X_test_idx, _, y_test_final = train_test_split(
        np.arange(len(y)), y, test_size=0.15, random_state=42)
    
    En_angle_test = En_angle[X_test_idx]
    En_track_test = En_track_analytical[X_test_idx]
    y_test_common = y_test_final
    
    # ================================================================
    # PLOTTING
    # ================================================================
    
    # Use the "All Features" test set for consistent comparison
    r = results["All Features"]
    y_t = r["y_test"]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Neutron Energy Reconstruction: Analytical vs Neural Network",
                 fontsize=16, fontweight='bold')
    
    # ── Plot 1: Training loss curves ──
    ax = axes[0, 0]
    for name, r in results.items():
        ax.semilogy(r["train_loss"], label=f"{name} (train)", alpha=0.7)
        ax.semilogy(r["val_loss"], label=f"{name} (val)", linestyle='--', alpha=0.7)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Training Convergence")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    
    # ── Plot 2: All methods overlaid (the key comparison) ──
    ax = axes[0, 1]
    bins = np.linspace(0, 12, 80)
    
    ax.hist(y_test_common, bins=bins, histtype='step', linewidth=2.5,
            color='black', label=f'True (Geant4) <{np.mean(y_test_common):.2f}>')
    ax.hist(En_angle_test, bins=bins, histtype='step', linewidth=1.5,
            color='blue', label=f'Ep/cos²θ <{np.mean(En_angle_test):.2f}>')
    ax.hist(En_track_test, bins=bins, histtype='step', linewidth=1.5,
            color='red', linestyle='--', label=f'2aR^b <{np.mean(En_track_test):.2f}>')
    
    # Overlay NN predictions
    for name, color, ls in [("Track Only", "green", ":"),
                             ("Track+Angle", "orange", "-."),
                             ("All Features", "magenta", "-")]:
        r = results[name]
        ax.hist(r["pred"], bins=bins, histtype='step', linewidth=1.5,
                color=color, linestyle=ls,
                label=f'NN {name} <{np.mean(r["pred"]):.2f}>')
    
    ax.set_xlabel("En [MeV]")
    ax.set_ylabel("Counts")
    ax.set_title("Energy Spectra Comparison")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    
    # ── Plot 3: Scatter — NN All Features vs True ──
    ax = axes[0, 2]
    r = results["All Features"]
    ax.scatter(r["y_test"], r["pred"], s=3, alpha=0.3, color='magenta')
    ax.plot([0, 12], [0, 12], 'r--', linewidth=1.5)
    corr = np.corrcoef(r["y_test"], r["pred"])[0, 1]
    ax.set_xlabel("En,true [MeV]")
    ax.set_ylabel("En,pred [MeV]")
    ax.set_title(f"NN (All Features) — Corr = {corr:.4f}")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 12)
    ax.grid(True, alpha=0.3)
    
    # ── Plot 4: Residuals comparison ──
    ax = axes[1, 0]
    bins_res = np.linspace(-5, 5, 80)
    
    res_angle = En_angle_test - y_test_common
    res_track = En_track_test - y_test_common
    
    ax.hist(res_angle, bins=bins_res, histtype='step', linewidth=1.5,
            color='blue', label=f'Ep/cos²θ (σ={np.std(res_angle):.2f})')
    ax.hist(res_track, bins=bins_res, histtype='step', linewidth=1.5,
            color='red', linestyle='--', label=f'2aR^b (σ={np.std(res_track):.2f})')
    
    for name, color, ls in [("Track Only", "green", ":"),
                             ("Track+Angle", "orange", "-."),
                             ("All Features", "magenta", "-")]:
        r = results[name]
        ax.hist(r["residual"], bins=bins_res, histtype='step', linewidth=1.5,
                color=color, linestyle=ls,
                label=f'NN {name} (σ={np.std(r["residual"]):.2f})')
    
    ax.set_xlabel("En,pred - En,true [MeV]")
    ax.set_ylabel("Counts")
    ax.set_title("Residual Distributions")
    ax.legend(fontsize=7)
    ax.axvline(0, color='gray', linestyle='-', alpha=0.5)
    ax.grid(True, alpha=0.3)
    
    # ── Plot 5: Relative error vs true energy ──
    ax = axes[1, 1]
    r = results["All Features"]
    en_bins = np.linspace(0.5, 10, 20)
    bin_centers = 0.5 * (en_bins[:-1] + en_bins[1:])
    
    for name, color, marker in [("Track Only", "green", "s"),
                                  ("Track+Angle", "orange", "^"),
                                  ("All Features", "magenta", "o")]:
        r = results[name]
        rel_err = []
        for i in range(len(en_bins)-1):
            mask = (r["y_test"] >= en_bins[i]) & (r["y_test"] < en_bins[i+1])
            if np.sum(mask) > 5:
                rel_err.append(np.std(r["residual"][mask]) / bin_centers[i])
            else:
                rel_err.append(np.nan)
        ax.plot(bin_centers, rel_err, f'-{marker}', color=color, 
                label=f'NN {name}', markersize=4)
    
    ax.set_xlabel("En,true [MeV]")
    ax.set_ylabel("σ(En) / En")
    ax.set_title("Energy Resolution vs True Energy")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.5)
    ax.grid(True, alpha=0.3)
    
    # ── Plot 6: Summary bar chart ──
    ax = axes[1, 2]
    methods = ['Ep/cos²θ', '2aR^b', 'NN Track', 'NN Trk+Ang', 'NN All']
    means = [
        np.mean(En_angle_test),
        np.mean(En_track_test),
        np.mean(results["Track Only"]["pred"]),
        np.mean(results["Track+Angle"]["pred"]),
        np.mean(results["All Features"]["pred"]),
    ]
    true_mean = np.mean(y_test_common)
    shifts = [(m - true_mean) / true_mean * 100 for m in means]
    colors_bar = ['blue', 'red', 'green', 'orange', 'magenta']
    
    bars = ax.bar(methods, shifts, color=colors_bar, alpha=0.7, edgecolor='black')
    ax.axhline(0, color='black', linewidth=2)
    ax.set_ylabel("Shift from true mean [%]")
    ax.set_title(f"Mean Energy Bias (true = {true_mean:.2f} MeV)")
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, val in zip(bars, shifts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:+.1f}%', ha='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig("EMULSION_nn_reconstruction.png", dpi=200, bbox_inches='tight')
    plt.savefig("EMULSION_nn_reconstruction.pdf", bbox_inches='tight')
    print(f"\n  Saved: EMULSION_nn_reconstruction.png/pdf")
    
    # ── Final summary ──
    print(f"\n{'='*70}")
    print(f"  RECONSTRUCTION COMPARISON SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Method':<25s}  {'Mean [MeV]':>10s}  {'Shift':>8s}  {'RMSE':>8s}")
    print(f"  {'-'*25}  {'-'*10}  {'-'*8}  {'-'*8}")
    print(f"  {'True (Geant4)':<25s}  {true_mean:>10.3f}  {'---':>8s}  {'---':>8s}")
    print(f"  {'Ep/cos²θ':<25s}  {np.mean(En_angle_test):>10.3f}"
          f"  {(np.mean(En_angle_test)-true_mean)/true_mean*100:>+7.1f}%"
          f"  {np.sqrt(np.mean((En_angle_test-y_test_common)**2)):>8.3f}")
    print(f"  {'2aR^b':<25s}  {np.mean(En_track_test):>10.3f}"
          f"  {(np.mean(En_track_test)-true_mean)/true_mean*100:>+7.1f}%"
          f"  {np.sqrt(np.mean((En_track_test-y_test_common)**2)):>8.3f}")
    
    for name in ["Track Only", "Track+Angle", "All Features"]:
        r = results[name]
        m = np.mean(r["pred"])
        rmse = np.sqrt(np.mean(r["residual"]**2))
        print(f"  {'NN '+name:<25s}  {m:>10.3f}"
              f"  {(m-true_mean)/true_mean*100:>+7.1f}%"
              f"  {rmse:>8.3f}")
    
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()