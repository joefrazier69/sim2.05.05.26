#!/usr/bin/env python3
"""
feature_importance.py — Analyze which features matter for neutron energy reconstruction
Run: python feature_importance.py EMULSION_output.root
"""

import sys
import numpy as np
import uproot
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance

def main():
    root_file = sys.argv[1] if len(sys.argv) > 1 else "EMULSION_output.root"
    
    # Load data
    f = uproot.open(root_file)
    df = f["EMULSION"].arrays(library="pd")
    df = df[df["Ep"] > 0.05]
    print(f"Loaded {len(df)} events")
    
    # All candidate features (including vertex positions)
    features = [
        "TrackLength", "theta_p", "Ep", "Edep", "MaxdEdx",
        "Layer", "L_NIT1", "L_OPERA1", "L_OPERA2", "L_NIT2",
        "Edep_NIT", "Edep_OPERA",
        "StartX", "StartY", "StartZ",
        "EndX", "EndY", "EndZ",
    ]
    features = [f for f in features if f in df.columns]
    target = "En_true"
    
    print(f"Testing {len(features)} features: {features}\n")
    
    X = df[features].values
    y = df[target].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # ── Method 1: Gradient Boosting feature importance ──
    # (faster than NN, gives built-in feature importance)
    print("Training Gradient Boosting model...")
    gbr = GradientBoostingRegressor(
        n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)
    gbr.fit(X_train_s, y_train)
    
    score = gbr.score(X_test_s, y_test)
    pred = gbr.predict(X_test_s)
    rmse = np.sqrt(np.mean((pred - y_test)**2))
    print(f"R² score: {score:.4f}")
    print(f"RMSE: {rmse:.3f} MeV\n")
    
    # Built-in importance (based on how much each feature reduces error)
    imp_builtin = gbr.feature_importances_
    
    # ── Method 2: Permutation importance ──
    # (shuffle each feature one at a time, see how much accuracy drops)
    print("Computing permutation importance (this takes a moment)...")
    perm = permutation_importance(
        gbr, X_test_s, y_test, n_repeats=10, random_state=42)
    imp_perm = perm.importances_mean
    
    # ── Sort and display ──
    idx_builtin = np.argsort(imp_builtin)[::-1]
    idx_perm = np.argsort(imp_perm)[::-1]
    
    print(f"\n{'='*60}")
    print(f"  FEATURE IMPORTANCE RANKING")
    print(f"{'='*60}")
    print(f"  {'Rank':<5s} {'Feature':<15s} {'Built-in':>10s} {'Permutation':>12s}")
    print(f"  {'-'*5} {'-'*15} {'-'*10} {'-'*12}")
    
    for rank in range(len(features)):
        i = idx_builtin[rank]
        print(f"  {rank+1:<5d} {features[i]:<15s} {imp_builtin[i]:>10.4f} {imp_perm[i]:>12.4f}")
    
    # ── Categorize ──
    print(f"\n{'='*60}")
    print(f"  FEATURE CATEGORIES")
    print(f"{'='*60}")
    
    essential = []
    useful = []
    redundant = []
    
    threshold_high = np.max(imp_perm) * 0.3
    threshold_low = np.max(imp_perm) * 0.05
    
    for i in range(len(features)):
        if imp_perm[i] > threshold_high:
            essential.append(features[i])
        elif imp_perm[i] > threshold_low:
            useful.append(features[i])
        else:
            redundant.append(features[i])
    
    print(f"  Essential (>30% of max):  {essential}")
    print(f"  Useful (5-30%):           {useful}")
    print(f"  Redundant (<5%):          {redundant}")
    
    # ── Test: minimal feature set vs all features ──
    print(f"\n{'='*60}")
    print(f"  COMPARING FEATURE SETS")
    print(f"{'='*60}")
    
    feature_sets = {
        "TrackLength only": ["TrackLength"],
        "Track + Angle": ["TrackLength", "theta_p"],
        "Essential only": essential,
        "Essential + Useful": essential + useful,
        "All features": features,
    }
    
    for name, feat_list in feature_sets.items():
        feat_idx = [features.index(f) for f in feat_list if f in features]
        if len(feat_idx) == 0:
            continue
        
        X_tr = X_train_s[:, feat_idx]
        X_te = X_test_s[:, feat_idx]
        
        model = GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)
        model.fit(X_tr, y_train)
        
        pred = model.predict(X_te)
        rmse = np.sqrt(np.mean((pred - y_test)**2))
        bias = np.mean(pred) - np.mean(y_test)
        r2 = model.score(X_te, y_test)
        
        print(f"  {name:<25s} ({len(feat_list):2d} feat)  "
              f"RMSE={rmse:.3f}  bias={bias:+.3f}  R²={r2:.4f}")
    
    # ── Plot ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Bar chart — permutation importance
    ax = axes[0]
    sorted_idx = np.argsort(imp_perm)
    ax.barh(range(len(features)), imp_perm[sorted_idx], color='steelblue')
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels([features[i] for i in sorted_idx])
    ax.set_xlabel("Permutation Importance")
    ax.set_title("Feature Importance (higher = more important)")
    ax.grid(True, alpha=0.3, axis='x')
    
    # Bar chart — built-in importance
    ax = axes[1]
    ax.barh(range(len(features)), imp_builtin[sorted_idx], color='coral')
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels([features[i] for i in sorted_idx])
    ax.set_xlabel("Built-in Importance (impurity reduction)")
    ax.set_title("Feature Importance (Gradient Boosting)")
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig("EMULSION_feature_importance.png", dpi=200, bbox_inches='tight')
    print(f"\n  Saved: EMULSION_feature_importance.png")

if __name__ == "__main__":
    main()