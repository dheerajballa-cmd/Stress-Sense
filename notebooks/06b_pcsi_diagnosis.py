"""
06b - P-CSI Diagnosis
=====================
Diagnose why P-CSI is hurting performance instead of helping.
Investigate P-CSI score distributions and threshold calibration.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

# Import our modules
from src.sensing.preprocessing import preprocess
from src.sensing.feature_extraction import build_feature_matrix
from src.sensing.fusion_layer import build_sequences
from src.modeling.lstm_tcn import HybridLSTMTCN
from src.pcsi.trajectory_features import compute_slope, compute_recovery_latency, compute_peak_frequency
from src.pcsi.discordance import compute_discordance
from src.pcsi.pcsi_score import compute_pcsi
from src.intervention.engine import evaluate_state
from src.intervention.tiers import Tier

def analyze_pcsi_distribution():
    """
    Analyze P-CSI score distribution and threshold effectiveness.
    """
    print("=" * 60)
    print("P-CSI DIAGNOSIS")
    print("=" * 60)
    
    # Load data
    print("Loading data...")
    df = preprocess()
    feat_df = build_feature_matrix(df)
    X_seq, y_seq, forecast_seq, subj_ids, feat_names, scaler = build_sequences(feat_df, forecast_lookahead=24)
    
    # Use first 44 samples for quick analysis
    X_sample = X_seq[:44]
    y_sample = y_seq[:44]
    forecast_sample = forecast_seq[:44]
    
    # Load a pre-trained model
    model_path = "results/models/Full LSTM-TCN (Multimodal)_fold1.pth"
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        return
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HybridLSTMTCN(
        input_dim=X_sample.shape[2],
        tcn_channels=[64, 64, 64, 64],
        lstm_hidden=128,
        lstm_layers=2,
        num_classes=4,
        dropout=0.3
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Get forecast probabilities
    X_tensor = torch.FloatTensor(X_sample).to(device)
    with torch.no_grad():
        class_logits, forecast_probs_tensor, _ = model(X_tensor)
        forecast_probs = forecast_probs_tensor.squeeze(1).cpu().numpy()
    
    # Compute P-CSI components
    print("\nComputing P-CSI components...")
    
    # Extract physiological signals from last timestep
    gsr_vals = X_sample[:, -1, 0]  
    hrv_vals = X_sample[:, -1, 1] if X_sample.shape[2] > 1 else np.zeros_like(gsr_vals)
    temp_vals = X_sample[:, -1, 2] if X_sample.shape[2] > 2 else np.zeros_like(gsr_vals)
    
    # Trajectory features
    slopes = compute_slope(forecast_probs)
    latencies = compute_recovery_latency(forecast_probs)
    peak_freqs = compute_peak_frequency(forecast_probs)
    discordance = compute_discordance(gsr_vals, hrv_vals, temp_vals)
    
    # Raw P-CSI scores (before personalization)
    pcsi_scores = compute_pcsi(slopes, latencies, peak_freqs, discordance)
    
    # Analysis DataFrame
    analysis_df = pd.DataFrame({
        'forecast_prob': forecast_probs,
        'slope': slopes,
        'latency': latencies, 
        'peak_freq': peak_freqs,
        'discordance': discordance,
        'pcsi_raw': pcsi_scores,
        'y_actual': y_sample,
        'forecast_label': forecast_sample
    })
    
    print("\nP-CSI Component Statistics:")
    print("-" * 40)
    for col in ['forecast_prob', 'slope', 'latency', 'peak_freq', 'discordance', 'pcsi_raw']:
        vals = analysis_df[col]
        print(f"{col:12}: mean={vals.mean():.3f}, std={vals.std():.3f}, min={vals.min():.3f}, max={vals.max():.3f}")
    
    # Intervention assignments
    baseline_tiers = []
    pcsi_tiers = []
    
    for i, row in analysis_df.iterrows():
        # Baseline (forecast only)
        if row['forecast_prob'] >= 0.85:
            baseline_tiers.append(Tier.TIER3_ALERT.value)
        elif row['forecast_prob'] >= 0.6:
            baseline_tiers.append(Tier.TIER2_ACTIVE.value)
        elif row['forecast_prob'] >= 0.3:
            baseline_tiers.append(Tier.TIER1_NUDGE.value)
        else:
            baseline_tiers.append(Tier.NONE.value)
            
        # P-CSI Enhanced
        pcsi_tier = evaluate_state(row['pcsi_raw'], row['forecast_prob'])
        pcsi_tiers.append(pcsi_tier.value)
    
    analysis_df['baseline_tier'] = baseline_tiers
    analysis_df['pcsi_tier'] = pcsi_tiers
    
    # Ground truth tiers from forecast labels
    gt_tiers = []
    for forecast_label in forecast_sample:
        if forecast_label >= 3:
            gt_tiers.append(Tier.TIER3_ALERT.value)
        elif forecast_label >= 2:
            gt_tiers.append(Tier.TIER2_ACTIVE.value)
        elif forecast_label >= 1:
            gt_tiers.append(Tier.TIER1_NUDGE.value)
        else:
            gt_tiers.append(Tier.NONE.value)
    
    analysis_df['gt_tier'] = gt_tiers
    
    print(f"\nIntervention Tier Distributions:")
    print("-" * 40)
    print(f"Ground Truth: {np.bincount(gt_tiers, minlength=4)}")
    print(f"Baseline:     {np.bincount(baseline_tiers, minlength=4)}")
    print(f"P-CSI:        {np.bincount(pcsi_tiers, minlength=4)}")
    
    tier_names = ['None', 'Nudge', 'Active', 'Alert']
    for i, name in enumerate(tier_names):
        gt_count = np.sum(np.array(gt_tiers) == i)
        base_count = np.sum(np.array(baseline_tiers) == i) 
        pcsi_count = np.sum(np.array(pcsi_tiers) == i)
        print(f"  {name:6}: GT={gt_count:2d}, Base={base_count:2d}, P-CSI={pcsi_count:2d}")
    
    # Check P-CSI threshold effectiveness
    print(f"\nP-CSI Threshold Analysis:")
    print("-" * 40)
    thresholds = [0.5, 1.0, 2.0]
    for thresh in thresholds:
        above_count = np.sum(pcsi_scores >= thresh)
        print(f"P-CSI >= {thresh}: {above_count}/{len(pcsi_scores)} ({100*above_count/len(pcsi_scores):.1f}%)")
    
    # Correlation analysis
    print(f"\nCorrelation Analysis:")
    print("-" * 40)
    corr_matrix = analysis_df[['forecast_prob', 'slope', 'latency', 'peak_freq', 'discordance', 'pcsi_raw', 'y_actual']].corr()
    print("Correlations with actual stress level (y_actual):")
    stress_corrs = corr_matrix['y_actual'].sort_values(key=abs, ascending=False)
    for var, corr in stress_corrs.items():
        if var != 'y_actual':
            print(f"  {var:12}: {corr:+.3f}")
    
    # Save detailed analysis
    analysis_df.to_csv('results/pcsi_diagnosis.csv', index=False)
    print(f"\nDetailed analysis saved to: results/pcsi_diagnosis.csv")
    
    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Distribution plots
    axes[0,0].hist(forecast_probs, bins=20, alpha=0.7, color='skyblue')
    axes[0,0].set_title('Forecast Probabilities')
    axes[0,0].axvline(0.6, color='red', linestyle='--', label='T2 threshold')
    axes[0,0].axvline(0.85, color='darkred', linestyle='--', label='T3 threshold')
    axes[0,0].legend()
    
    axes[0,1].hist(pcsi_scores, bins=20, alpha=0.7, color='orange')
    axes[0,1].set_title('P-CSI Scores')
    axes[0,1].axvline(0.5, color='red', linestyle='--', label='T1 threshold')
    axes[0,1].axvline(1.0, color='red', linestyle='--', label='T2 threshold') 
    axes[0,1].axvline(2.0, color='red', linestyle='--', label='T3 threshold')
    axes[0,1].legend()
    
    # Component analysis
    components = [slopes, latencies, peak_freqs, discordance]
    comp_names = ['Slopes', 'Latencies', 'Peak Freqs', 'Discordance']
    
    for i, (comp, name) in enumerate(zip(components, comp_names)):
        row, col = (i // 2, i % 2)
        if row == 0:
            row = 0
            col = 2
        else:
            row = 1
            col = i - 2
        axes[row, col].hist(comp, bins=15, alpha=0.7)
        axes[row, col].set_title(f'{name}')
    
    plt.tight_layout()
    plt.savefig('results/pcsi_diagnosis_distributions.png', dpi=300, bbox_inches='tight')
    print(f"Visualization saved to: results/pcsi_diagnosis_distributions.png")
    
    # Detailed case analysis
    print(f"\nDetailed Case Analysis (First 10 samples):")
    print("-" * 80)
    print("ID | Forecast | P-CSI | Baseline | P-CSI | GT   | Y_Actual")
    print("   | Prob     | Score | Tier     | Tier  | Tier | Class")
    print("-" * 80)
    
    for i in range(min(10, len(analysis_df))):
        row = analysis_df.iloc[i]
        print(f"{i:2d} | {row['forecast_prob']:.3f}    | {row['pcsi_raw']:.2f}  | {tier_names[int(row['baseline_tier'])]:8s} | {tier_names[int(row['pcsi_tier'])]:5s} | {tier_names[int(row['gt_tier'])]:4s} | {row['y_actual']}")

if __name__ == '__main__':
    analyze_pcsi_distribution()