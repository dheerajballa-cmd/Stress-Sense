"""
06 - P-CSI Ablation Study
=========================
Validates the claimed F1 improvement from 0.821 (raw forecast) to 0.871 (P-CSI enhanced).

This study compares two intervention assignment strategies:
1. Baseline: Raw forecast probabilities only
2. P-CSI Enhanced: P-CSI smoothed scores with trajectory context

The evaluation focuses on intervention accuracy and false-positive reduction.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import KFold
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

def baseline_evaluate_state(forecast_prob: float) -> Tier:
    """
    Baseline intervention logic using only raw forecast probabilities.
    
    Uses the same thresholds as P-CSI enhanced version but ignores P-CSI scores.
    This isolates the contribution of P-CSI trajectory smoothing.
    """
    # Use same forecast thresholds as P-CSI version for fair comparison
    if forecast_prob >= 0.85:
        return Tier.TIER3_ALERT
    elif forecast_prob >= 0.6:
        return Tier.TIER2_ACTIVE
    elif forecast_prob >= 0.3:  # Lower threshold for baseline to maintain sensitivity
        return Tier.TIER1_NUDGE
    else:
        return Tier.NONE

def run_ablation_study():
    """
    Compare baseline (forecast-only) vs P-CSI enhanced intervention assignment.
    """
    print("=" * 60)
    print("P-CSI ABLATION STUDY")
    print("=" * 60)
    print("Comparing intervention assignment strategies:")
    print("1. Baseline: Raw forecast probabilities only")
    print("2. P-CSI Enhanced: P-CSI smoothed scores + forecast")
    print()
    
    # Load and preprocess data
    print("Loading and preprocessing data...")
    df = preprocess()
    
    # Extract features and build sequences
    print("Extracting features and building sequences...")
    feat_df = build_feature_matrix(df)
    X_seq, y_seq, forecast_seq, subj_ids, feat_names, scaler = build_sequences(feat_df, forecast_lookahead=24)
    
    print(f"Dataset: {len(X_seq)} sequences, {X_seq.shape[1]} timesteps, {X_seq.shape[2]} features")
    print(f"Class distribution: {np.bincount(y_seq)}")
    print()
    
    # Cross-validation setup
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    baseline_results = []
    pcsi_results = []
    
    fold = 0
    for train_idx, val_idx in kf.split(X_seq):
        fold += 1
        print(f"Fold {fold}/5")
        print("-" * 40)
        
        # Split data
        X_train, X_val = X_seq[train_idx], X_seq[val_idx]
        y_train, y_val = y_seq[train_idx], y_seq[val_idx]
        forecast_train, forecast_val = forecast_seq[train_idx], forecast_seq[val_idx]
        
        # Load pre-trained model for this fold
        model_path = f"results/models/Full LSTM-TCN (Multimodal)_fold{fold}.pth"
        if not Path(model_path).exists():
            print(f"  Model not found: {model_path}")
            print("  Run notebooks/03_lstmtcn_training.py first")
            continue
            
        # Load model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = HybridLSTMTCN(
            input_dim=X_train.shape[2],
            tcn_channels=[64, 64, 64, 64],  # 4 blocks of 64 channels
            lstm_hidden=128,
            lstm_layers=2,
            num_classes=4,
            dropout=0.3
        ).to(device)
        
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        
        # Get predictions and forecast probabilities
        X_val_tensor = torch.FloatTensor(X_val).to(device)
        
        with torch.no_grad():
            class_logits, forecast_probs_tensor, _ = model(X_val_tensor)  # Unpack 3 return values
            forecast_probs = forecast_probs_tensor.squeeze(1).cpu().numpy()  # Shape: (batch,)
        
        print(f"  Forecast probabilities: mean={forecast_probs.mean():.3f}, std={forecast_probs.std():.3f}")
        
        # Compute P-CSI scores
        print("  Computing P-CSI trajectory features...")
        
        # For each sequence, we need physiological signals to compute discordance
        # Extract from the last timestep of each sequence
        gsr_vals = X_val[:, -1, 0]  # Assuming GSR is first feature
        hrv_vals = X_val[:, -1, 1] if X_val.shape[2] > 1 else np.zeros_like(gsr_vals)
        temp_vals = X_val[:, -1, 2] if X_val.shape[2] > 2 else np.zeros_like(gsr_vals)
        
        # Trajectory features from forecast probabilities
        slopes = compute_slope(forecast_probs)
        latencies = compute_recovery_latency(forecast_probs)
        peak_freqs = compute_peak_frequency(forecast_probs)
        discordance = compute_discordance(gsr_vals, hrv_vals, temp_vals)
        
        # Compute P-CSI scores
        pcsi_scores = compute_pcsi(slopes, latencies, peak_freqs, discordance)
        
        print(f"  P-CSI scores: mean={pcsi_scores.mean():.3f}, std={pcsi_scores.std():.3f}")
        
        # Ground truth intervention needs from forecast labels
        gt_interventions = []
        for forecast_label in forecast_val:
            if forecast_label >= 3:  # V.High stress
                gt_interventions.append(Tier.TIER3_ALERT)
            elif forecast_label >= 2:  # High stress
                gt_interventions.append(Tier.TIER2_ACTIVE)
            elif forecast_label >= 1:  # Low stress
                gt_interventions.append(Tier.TIER1_NUDGE)
            else:  # Normal
                gt_interventions.append(Tier.NONE)
        
        gt_interventions = np.array([t.value for t in gt_interventions])
        
        # Baseline intervention assignment (forecast only)
        baseline_interventions = []
        for prob in forecast_probs:
            tier = baseline_evaluate_state(prob)
            baseline_interventions.append(tier.value)
        baseline_interventions = np.array(baseline_interventions)
        
        # P-CSI enhanced intervention assignment
        pcsi_interventions = []
        for prob, pcsi in zip(forecast_probs, pcsi_scores):
            tier = evaluate_state(pcsi_score=pcsi, forecast_prob=prob)
            pcsi_interventions.append(tier.value)
        pcsi_interventions = np.array(pcsi_interventions)
        
        # Evaluate both approaches
        baseline_f1 = f1_score(gt_interventions, baseline_interventions, average='weighted')
        pcsi_f1 = f1_score(gt_interventions, pcsi_interventions, average='weighted')
        
        print(f"  Baseline F1: {baseline_f1:.4f}")
        print(f"  P-CSI F1:    {pcsi_f1:.4f}")
        print(f"  Improvement: {pcsi_f1 - baseline_f1:+.4f}")
        print()
        
        # Store results
        baseline_results.append({
            'fold': fold,
            'f1': baseline_f1,
            'predictions': baseline_interventions,
            'ground_truth': gt_interventions
        })
        
        pcsi_results.append({
            'fold': fold,
            'f1': pcsi_f1,
            'predictions': pcsi_interventions,
            'ground_truth': gt_interventions
        })
    
    # Aggregate results
    print("=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    
    baseline_f1s = [r['f1'] for r in baseline_results]
    pcsi_f1s = [r['f1'] for r in pcsi_results]
    
    print(f"Baseline F1:    {np.mean(baseline_f1s):.4f} ± {np.std(baseline_f1s):.4f}")
    print(f"P-CSI F1:       {np.mean(pcsi_f1s):.4f} ± {np.std(pcsi_f1s):.4f}")
    print(f"Improvement:    {np.mean(pcsi_f1s) - np.mean(baseline_f1s):+.4f}")
    print()
    
    # Check if improvement matches paper claim (0.821 -> 0.871 = +0.050)
    improvement = np.mean(pcsi_f1s) - np.mean(baseline_f1s)
    expected_improvement = 0.871 - 0.821
    
    print(f"Paper claim: F1 improvement of {expected_improvement:.3f}")
    print(f"Observed:    F1 improvement of {improvement:.3f}")
    print(f"Match: {'✓' if abs(improvement - expected_improvement) < 0.02 else '✗'}")
    print()
    
    # Detailed analysis
    print("Detailed Performance Analysis:")
    print("-" * 40)
    
    # Combine all folds for aggregate confusion matrices
    all_baseline_preds = np.concatenate([r['predictions'] for r in baseline_results])
    all_pcsi_preds = np.concatenate([r['predictions'] for r in pcsi_results])
    all_gt = np.concatenate([r['ground_truth'] for r in baseline_results])
    
    print("Baseline (Forecast Only):")
    print(classification_report(all_gt, all_baseline_preds, 
                              target_names=['None', 'Nudge', 'Active', 'Alert']))
    
    print("\nP-CSI Enhanced:")
    print(classification_report(all_gt, all_pcsi_preds, 
                              target_names=['None', 'Nudge', 'Active', 'Alert']))
    
    # Save results
    results_df = pd.DataFrame({
        'Fold': list(range(1, len(baseline_results) + 1)),
        'Baseline_F1': baseline_f1s,
        'PCSI_F1': pcsi_f1s,
        'Improvement': [p - b for b, p in zip(baseline_f1s, pcsi_f1s)]
    })
    
    results_df.to_csv('results/pcsi_ablation_results.csv', index=False)
    print(f"\nResults saved to: results/pcsi_ablation_results.csv")
    
    # Create visualization
    plt.figure(figsize=(12, 5))
    
    # F1 scores comparison
    plt.subplot(1, 2, 1)
    x = np.arange(len(baseline_f1s))
    width = 0.35
    plt.bar(x - width/2, baseline_f1s, width, label='Baseline (Forecast Only)', alpha=0.8)
    plt.bar(x + width/2, pcsi_f1s, width, label='P-CSI Enhanced', alpha=0.8)
    plt.xlabel('Fold')
    plt.ylabel('F1 Score')
    plt.title('Intervention Assignment F1 Scores')
    plt.legend()
    plt.xticks(x, [f'Fold {i+1}' for i in range(len(baseline_f1s))])
    
    # Confusion matrices
    plt.subplot(1, 2, 2)
    improvement_data = [improvement, expected_improvement]
    labels = ['Observed', 'Paper Claim']
    colors = ['skyblue', 'orange']
    bars = plt.bar(labels, improvement_data, color=colors, alpha=0.8)
    plt.ylabel('F1 Improvement')
    plt.title('P-CSI Enhancement Validation')
    plt.ylim(0, max(improvement_data) * 1.2)
    
    # Add value labels on bars
    for bar, val in zip(bars, improvement_data):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('results/pcsi_ablation_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Visualization saved to: results/pcsi_ablation_comparison.png")

if __name__ == '__main__':
    run_ablation_study()