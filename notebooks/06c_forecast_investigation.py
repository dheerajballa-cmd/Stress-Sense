"""
06c - Forecast Investigation
============================
Investigate why forecast probabilities are extremely low.
Check model training targets and forecast head calibration.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# Import our modules
from src.sensing.preprocessing import preprocess
from src.sensing.feature_extraction import build_feature_matrix
from src.sensing.fusion_layer import build_sequences
from src.modeling.lstm_tcn import HybridLSTMTCN

def investigate_forecast_targets():
    """
    Investigate forecast labels and model predictions to understand the disconnect.
    """
    print("=" * 60)
    print("FORECAST INVESTIGATION")
    print("=" * 60)
    
    # Load data
    print("Loading data...")
    df = preprocess()
    feat_df = build_feature_matrix(df)
    X_seq, y_seq, forecast_seq, subj_ids, feat_names, scaler = build_sequences(feat_df, forecast_lookahead=24)
    
    print(f"Dataset: {len(X_seq)} sequences")
    print(f"Class distribution: {np.bincount(y_seq)}")
    print(f"Forecast distribution: {np.bincount(forecast_seq)}")
    print(f"Forecast positive rate: {np.mean(forecast_seq):.3f}")
    print()
    
    # Analyze forecast targets in detail
    print("Forecast Target Analysis:")
    print("-" * 40)
    
    # Create analysis DataFrame
    analysis_df = pd.DataFrame({
        'subject_id': subj_ids,
        'class_label': y_seq,
        'forecast_label': forecast_seq
    })
    
    print("Forecast labels by current class:")
    forecast_by_class = analysis_df.groupby('class_label')['forecast_label'].agg(['count', 'sum', 'mean'])
    class_names = ['Normal', 'Low', 'High', 'V.High']
    for i, name in enumerate(class_names):
        if i in forecast_by_class.index:
            row = forecast_by_class.loc[i]
            print(f"  {name:8} (class {i}): {row['sum']}/{row['count']} = {row['mean']:.3f} positive")
    
    # Check if any sequences have meaningful forecast targets
    if np.sum(forecast_seq) == 0:
        print("\n⚠️  CRITICAL: All forecast labels are 0!")
        print("This means no sequences are followed by high stress within 24 windows.")
        print("The forecast head has nothing to learn from.")
        return
    
    # Load and test model
    model_path = "results/models/Full LSTM-TCN (Multimodal)_fold1.pth"
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        return
    
    print(f"\nLoading model: {model_path}")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HybridLSTMTCN(
        input_dim=X_seq.shape[2],
        tcn_channels=[64, 64, 64, 64],
        lstm_hidden=128,
        lstm_layers=2,
        num_classes=4,
        dropout=0.3
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Test on full dataset
    X_tensor = torch.FloatTensor(X_seq).to(device)
    
    with torch.no_grad():
        class_logits, forecast_probs_tensor, attention_weights = model(X_tensor)
        
        # Class predictions
        class_probs = torch.softmax(class_logits, dim=1).cpu().numpy()
        class_preds = np.argmax(class_probs, axis=1)
        
        # Forecast predictions
        forecast_probs = forecast_probs_tensor.squeeze(1).cpu().numpy()
    
    print(f"\nModel Predictions:")
    print("-" * 40)
    print(f"Class accuracy: {np.mean(class_preds == y_seq):.4f}")
    print(f"Forecast probability stats:")
    print(f"  Mean: {np.mean(forecast_probs):.6f}")
    print(f"  Std:  {np.std(forecast_probs):.6f}")
    print(f"  Min:  {np.min(forecast_probs):.6f}")
    print(f"  Max:  {np.max(forecast_probs):.6f}")
    print(f"  >0.1: {np.sum(forecast_probs > 0.1)}/{len(forecast_probs)}")
    print(f"  >0.5: {np.sum(forecast_probs > 0.5)}/{len(forecast_probs)}")
    
    # Check forecast prediction accuracy
    forecast_preds = (forecast_probs > 0.5).astype(int)
    forecast_accuracy = np.mean(forecast_preds == forecast_seq)
    
    print(f"\nForecast Performance:")
    print("-" * 40)
    print(f"Forecast accuracy: {forecast_accuracy:.4f}")
    print(f"Predicted positive: {np.sum(forecast_preds)} / {len(forecast_preds)}")
    print(f"Actual positive:    {np.sum(forecast_seq)} / {len(forecast_seq)}")
    
    # Detailed breakdown
    print(f"\nDetailed Breakdown (first 20 samples):")
    print("-" * 60)
    print("ID | Class | Forecast | Class | Forecast | Class")
    print("   | True  | True     | Pred  | Pred     | Prob")
    print("-" * 60)
    
    for i in range(min(20, len(y_seq))):
        class_prob = class_probs[i, class_preds[i]]
        print(f"{i:2d} | {y_seq[i]:5d} | {forecast_seq[i]:8d} | {class_preds[i]:5d} | {forecast_preds[i]:8d} | {class_prob:.3f}")
    
    # Create visualizations
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Forecast probability distribution
    axes[0].hist(forecast_probs, bins=50, alpha=0.7, color='skyblue')
    axes[0].set_title('Forecast Probability Distribution')
    axes[0].set_xlabel('Forecast Probability')
    axes[0].set_ylabel('Count')
    axes[0].axvline(0.5, color='red', linestyle='--', label='Decision threshold')
    axes[0].legend()
    
    # Class probability distribution for predicted classes
    max_probs = np.max(class_probs, axis=1)
    axes[1].hist(max_probs, bins=30, alpha=0.7, color='orange')
    axes[1].set_title('Max Class Probability Distribution')
    axes[1].set_xlabel('Max Class Probability')
    axes[1].set_ylabel('Count')
    
    # Forecast vs Class relationship
    class_names = ['Normal', 'Low', 'High', 'V.High']
    for cls in range(4):
        mask = y_seq == cls
        if np.sum(mask) > 0:
            axes[2].scatter(class_probs[mask, cls], forecast_probs[mask], 
                          alpha=0.6, label=f'Class {cls} ({class_names[cls]})')
    
    axes[2].set_xlabel('Class Probability')
    axes[2].set_ylabel('Forecast Probability') 
    axes[2].set_title('Class vs Forecast Probabilities')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig('results/forecast_investigation.png', dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to: results/forecast_investigation.png")

if __name__ == '__main__':
    investigate_forecast_targets()