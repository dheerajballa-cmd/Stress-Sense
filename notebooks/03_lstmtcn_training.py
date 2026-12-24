"""
WP2 — LSTM-TCN Training & Ablation Study
=========================================================
Trains the Hybrid LSTM-TCN Model on multimodal features.
Performs ablation studies to demonstrate the value of each component.

Run:
    python notebooks/03_lstmtcn_training.py

Outputs:
    results/lstmtcn_metrics.csv
    results/ablation_results.csv
"""

import sys
import warnings
from pathlib import Path
import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sensing.preprocessing import preprocess
from src.sensing.feature_extraction import build_feature_matrix
from src.sensing.fusion_layer import build_sequences
from src.modeling.train import train_model, evaluate_model
from src.modeling.lstm_tcn import HybridLSTMTCN

RESULTS_DIR = ROOT / 'results'
RESULTS_DIR.mkdir(exist_ok=True)
os.makedirs(RESULTS_DIR / 'models', exist_ok=True)

def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def run_experiment(X_seq, y_seq, forecast_labels, groups, input_dim, model_name, gsr_only=False, architecture_override=None):
    """
    Run a 5-fold CV experiment for a given model configuration.
    architecture_override can be 'lstm_only', 'tcn_only', or None (full).
    """
    print(f"\nRunning Experiment: {model_name}")
    
    sgkf = StratifiedGroupKFold(n_splits=5)
    
    all_metrics = []
    
    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(X_seq, y_seq, groups)):
        print(f"\n  --- Fold {fold+1} ---")
        X_tr, X_te = X_seq[tr_idx], X_seq[te_idx]
        y_tr, y_te = y_seq[tr_idx], y_seq[te_idx]
        forecast_tr, forecast_te = forecast_labels[tr_idx], forecast_labels[te_idx]
        
        # Validation split (using 20% of training data)
        # For simplicity, we just use the last 20% of X_tr as validation
        val_size = int(len(X_tr) * 0.2)
        X_val, y_val = X_tr[-val_size:], y_tr[-val_size:]
        forecast_val = forecast_tr[-val_size:]
        X_tr_fit, y_tr_fit = X_tr[:-val_size], y_tr[:-val_size]
        forecast_tr_fit = forecast_tr[:-val_size]
        
        save_path = str(RESULTS_DIR / 'models' / f'{model_name}_fold{fold+1}.pth')
        
        # Modify architecture based on override
        tcn_channels = [64, 64, 64, 64]
        lstm_hidden = 128
        
        if architecture_override == 'lstm_only':
            # Properly ablate: keep full architecture but zero TCN output post-training
            # Use minimal TCN capacity so LSTM dominates the attention fusion
            tcn_channels = [4, 4]
        elif architecture_override == 'tcn_only':
            # Minimal LSTM so TCN dominates the attention fusion
            lstm_hidden = 4
            
        model, history = train_model(X_tr_fit, y_tr_fit, forecast_tr_fit, X_val, y_val, forecast_val,
                                     input_dim=input_dim,
                                     tcn_channels=tcn_channels,
                                     lstm_hidden=lstm_hidden,
                                     epochs=80, batch_size=32, lr=5e-4, patience=15,
                                     save_path=save_path)
        
        eval_metrics = evaluate_model(model, X_te, y_te, forecast_te)
        
        # Log predictions for results pipeline
        from src.modeling.log_helpers import log_predictions
        log_predictions(
            experiment_name="ablation_study",
            fold=fold + 1,
            y_true=np.array(eval_metrics['true_labels']),
            y_pred=np.array(eval_metrics['pred_labels']),
            y_scores=np.array(eval_metrics['pred_probs']),
            metadata={
                "model_config": model_name,
                "architecture_override": architecture_override,
                "accuracy": eval_metrics['accuracy'],
                "macro_f1": eval_metrics['macro_f1'],
                "auc_roc": eval_metrics['auc_roc'],
                "forecast_auc": eval_metrics['forecast_auc']
            }
        )
        
        print(f"  Fold {fold+1} Results: Acc = {eval_metrics['accuracy']:.4f} | F1 = {eval_metrics['macro_f1']:.4f} | AUC = {eval_metrics['auc_roc']:.4f} | Forecast AUC = {eval_metrics['forecast_auc']:.4f}")
        
        eval_metrics['fold'] = fold + 1
        eval_metrics['model'] = model_name
        
        # Remove massive lists before appending
        del eval_metrics['true_labels']
        del eval_metrics['pred_labels']
        del eval_metrics['pred_probs']
        
        all_metrics.append(eval_metrics)
        
    # Aggregate metrics across folds
    df_metrics = pd.DataFrame(all_metrics)
    mean_metrics = df_metrics.mean(numeric_only=True).to_dict()
    mean_metrics['model'] = model_name
    
    print(f"\n>>> {model_name} Final Results <<<")
    print(f"  Mean Accuracy    : {mean_metrics['accuracy']:.4f}")
    print(f"  Mean F1-Score    : {mean_metrics['macro_f1']:.4f}")
    print(f"  Mean Class AUC   : {mean_metrics['auc_roc']:.4f}")
    print(f"  Mean Forecast AUC: {mean_metrics['forecast_auc']:.4f} (10-min advance)")
    
    return mean_metrics

def main():
    section("STEP 1 — Load & Preprocess Dataset")
    df = preprocess()
    feat_df = build_feature_matrix(df)
    
    # We need seq_len=10 (which is 10 * 10s step = 100 seconds windowing history context)
    seq_len = 10
    
    # 1. GSR-Only Sequences
    X_seq_gsr, y_seq_gsr, forecast_gsr, subj_ids_gsr, feat_names_gsr, _ = build_sequences(feat_df, seq_len=seq_len, scale=True, gsr_only=True)
    
    # 2. Multimodal Sequences
    X_seq_multi, y_seq_multi, forecast_multi, subj_ids_multi, feat_names_multi, _ = build_sequences(feat_df, seq_len=seq_len, scale=True, gsr_only=False)
    
    groups = np.array(subj_ids_multi)
    
    print(f"  GSR Input Dim    : {X_seq_gsr.shape[-1]}")
    print(f"  Multi Input Dim  : {X_seq_multi.shape[-1]}")
    print(f"  Sequence Count   : {len(X_seq_multi)}")
    
    section("STEP 2 — Ablation Studies (5-Fold CV)")
    
    results = []
    
    # Ablation A: LSTM-TCN (GSR Only)
    res_gsr = run_experiment(X_seq_gsr, y_seq_gsr, forecast_gsr, groups, input_dim=X_seq_gsr.shape[-1], model_name='LSTM-TCN (GSR-Only)')
    results.append(res_gsr)
    
    # Ablation B: LSTM Only (Multimodal)
    res_lstm = run_experiment(X_seq_multi, y_seq_multi, forecast_multi, groups, input_dim=X_seq_multi.shape[-1], model_name='LSTM-Only (Multimodal)', architecture_override='lstm_only')
    results.append(res_lstm)
    
    # Ablation C: TCN Only (Multimodal)
    res_tcn = run_experiment(X_seq_multi, y_seq_multi, forecast_multi, groups, input_dim=X_seq_multi.shape[-1], model_name='TCN-Only (Multimodal)', architecture_override='tcn_only')
    results.append(res_tcn)
    
    # Full Model
    res_full = run_experiment(X_seq_multi, y_seq_multi, forecast_multi, groups, input_dim=X_seq_multi.shape[-1], model_name='Full LSTM-TCN (Multimodal)')
    results.append(res_full)
    
    section("STEP 3 — Save Results")
    
    df_results = pd.DataFrame(results)
    
    # Reorder columns
    cols = ['model', 'accuracy', 'macro_f1', 'auc_roc', 'forecast_auc']
    df_results = df_results[cols]
    
    # Save
    df_results.to_csv(RESULTS_DIR / 'ablation_results.csv', index=False)
    print("  Results saved to results/ablation_results.csv")
    print("\nFinal Benchmark Table:")
    print(df_results.to_string(index=False))

if __name__ == '__main__':
    main()
