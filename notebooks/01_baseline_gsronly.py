"""
WP1 Baseline — GSR-Only Random Forest Classifier
=========================================================
Reproduces the single-signal baseline (GSR only + Random Forest)
as the benchmark reference point for all multimodal comparisons.

This is the equivalent of the original IEEE NMITCON 2025 classifier
applied to the NeuroSense dataset.

Run:
    python notebooks/01_baseline_gsronly.py

Outputs:
    results/baseline_gsronly_metrics.csv  — numeric metrics
    results/baseline_confusion_matrix.png — confusion matrix plot
    results/baseline_feature_importance.png — RF feature importances
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # non-interactive backend — saves to file, no display needed
import matplotlib.pyplot as plt
matplotlib.rcParams['figure.dpi'] = 120
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)
from sklearn.preprocessing import label_binarize

from src.sensing.preprocessing import preprocess
from src.sensing.feature_extraction import build_feature_matrix
from src.sensing.fusion_layer import build_state_vectors

RESULTS_DIR = ROOT / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

LABEL_NAMES = ['Normal', 'Low', 'High', 'V.High']
LABEL_COLORS = ['#4CAF50', '#FFC107', '#FF5722', '#B71C1C']


# ── Helper: Print Section Header ─────────────────────────────────────────────

def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ── Confusion Matrix Plot ─────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, title='Confusion Matrix', save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
                linewidths=0.5, linecolor='gray', ax=ax)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label', fontsize=11)

    # Raw count annotation
    for i in range(len(LABEL_NAMES)):
        for j in range(len(LABEL_NAMES)):
            ax.text(j + 0.5, i + 0.75, f'n={cm[i,j]}',
                    ha='center', va='center', fontsize=7, color='gray')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.show()
    plt.close()


# ── Feature Importance Plot ───────────────────────────────────────────────────

def plot_feature_importance(clf, feature_names, title='Feature Importances', save_path=None):
    importances = clf.feature_importances_
    indices     = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(range(len(importances)),
                  importances[indices],
                  color='steelblue', alpha=0.85, edgecolor='navy')
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=45, ha='right', fontsize=9)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.set_ylabel('Importance Score')
    ax.set_xlabel('Feature')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.show()
    plt.close()


# ── Majority-Class Baseline ──────────────────────────────────────────────────

def run_majority_class_baseline(y):
    """
    Computes majority-class baseline: always predict the most frequent class.
    
    Args:
        y: array of true labels
        
    Returns:
        dict with baseline metrics
    """
    from collections import Counter
    
    # Count class frequencies
    class_counts = Counter(y)
    majority_class = max(class_counts, key=class_counts.get)
    majority_count = class_counts[majority_class]
    
    # Majority-class predictions (always predict the most frequent class)
    y_majority_pred = np.full_like(y, majority_class)
    
    # Compute accuracy (which equals the proportion of majority class)
    majority_acc = accuracy_score(y, y_majority_pred)
    
    # Compute other metrics for completeness
    majority_f1 = f1_score(y, y_majority_pred, average='macro', zero_division=0)
    
    print(f"  Class distribution:")
    lmap = {0: 'Normal', 1: 'Low', 2: 'High', 3: 'V.High'}
    for class_id in sorted(class_counts.keys()):
        count = class_counts[class_id]
        percentage = (count / len(y)) * 100
        marker = " ← MAJORITY" if class_id == majority_class else ""
        print(f"    {lmap[class_id]:<8}: {count:3d} windows ({percentage:5.1f}%){marker}")
    
    print(f"\n  Majority-class baseline (always predict '{lmap[majority_class]}'):")
    print(f"    Accuracy  : {majority_acc:.4f} ({majority_acc*100:.2f}%)")
    print(f"    Macro F1  : {majority_f1:.4f}")
    print(f"    Rationale : {majority_count}/{len(y)} = {majority_acc:.4f}")
    
    return {
        'model': 'Majority-Class Baseline',
        'strategy': f'Always predict class {majority_class} ({lmap[majority_class]})',
        'accuracy': round(majority_acc, 4),
        'macro_f1': round(majority_f1, 4),
        'majority_class': majority_class,
        'majority_class_name': lmap[majority_class],
        'majority_count': majority_count,
        'total_windows': len(y),
        'class_distribution': dict(class_counts)
    }


# ── Main Baseline Pipeline ────────────────────────────────────────────────────

def run_gsr_baseline():
    section("STEP 1 — Load & Preprocess Dataset")
    df = preprocess()
    print(f"  Rows after cleaning : {len(df)}")
    print(f"  Subjects            : {df['subject_id'].nunique()}")
    print(f"  Label distribution  :")
    lmap = {0: 'Normal', 1: 'Low', 2: 'High', 3: 'V.High'}
    for lbl, cnt in df['label'].value_counts().sort_index().items():
        print(f"    {lmap[lbl]:<8}: {cnt}")

    section("STEP 2 — Extract Features")
    feat_df = build_feature_matrix(df)
    print(f"  Windows extracted   : {len(feat_df)}")

    # GSR-only feature matrix
    X_gsr, y, gsr_cols, _, _ = build_state_vectors(feat_df, scale=True, gsr_only=True)
    groups = feat_df['subject_id'].values
    print(f"  GSR features used   : {gsr_cols}")
    print(f"  Feature matrix      : {X_gsr.shape}")

    section("STEP 2.5 — Majority-Class Baseline")
    majority_metrics = run_majority_class_baseline(y)

    section("STEP 3 — Train GSR-Only Random Forest (5-Fold CV)")
    print("  Using StratifiedGroupKFold — no subject leakage across folds\n")

    clf  = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    sgkf = StratifiedGroupKFold(n_splits=5)

    all_preds, all_true, all_proba = [], [], []
    fold_metrics = []

    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(X_gsr, y, groups)):
        X_tr, X_te = X_gsr[tr_idx], X_gsr[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        proba = clf.predict_proba(X_te)

        fold_acc = accuracy_score(y_te, preds)
        fold_f1  = f1_score(y_te, preds, average='macro', zero_division=0)

        all_preds.extend(preds)
        all_true.extend(y_te)
        all_proba.extend(proba)
        fold_metrics.append({'fold': fold + 1, 'accuracy': fold_acc, 'macro_f1': fold_f1})
        print(f"  Fold {fold+1}: Acc = {fold_acc:.4f} | Macro-F1 = {fold_f1:.4f}")

    all_preds = np.array(all_preds)
    all_true  = np.array(all_true)
    all_proba = np.array(all_proba)

    section("STEP 4 — Evaluation Metrics")

    overall_acc = accuracy_score(all_true, all_preds)
    overall_f1  = f1_score(all_true, all_preds, average='macro', zero_division=0)

    # AUC-ROC (one-vs-rest, macro)
    y_bin = label_binarize(all_true, classes=[0, 1, 2, 3])
    auc   = roc_auc_score(y_bin, all_proba, multi_class='ovr', average='macro')

    print(f"  Overall Accuracy  : {overall_acc:.4f}")
    print(f"  Macro F1-Score    : {overall_f1:.4f}")
    print(f"  Macro AUC-ROC     : {auc:.4f}")
    print(f"  Forecast Lead Time: 0 min  (reactive — no forecasting)")
    print()
    print("  Per-class Report:")
    print(classification_report(all_true, all_preds, target_names=LABEL_NAMES, zero_division=0))

    section("STEP 5 — Baseline Comparison")
    print("  MAJORITY-CLASS vs GSR-ONLY RANDOM FOREST:")
    print(f"    Majority-Class Baseline : {majority_metrics['accuracy']:.4f} ({majority_metrics['accuracy']*100:.2f}%)")
    print(f"    GSR-Only RF            : {overall_acc:.4f} ({overall_acc*100:.2f}%)")
    print(f"    Performance Gain       : +{(overall_acc - majority_metrics['accuracy']):.4f} ({(overall_acc - majority_metrics['accuracy'])*100:.2f}pp)")
    print(f"    Improvement Factor     : {overall_acc / majority_metrics['accuracy']:.2f}x better")

    section("STEP 6 — Save Results & Plots")

    # Save metrics CSV
    gsr_metrics = {
        'model'          : 'GSR-Only Random Forest (Baseline)',
        'strategy'       : 'Random Forest with 7 GSR features',
        'accuracy'       : round(overall_acc, 4),
        'macro_f1'       : round(overall_f1, 4),
        'auc_roc'        : round(auc, 4),
        'input_signals'  : 'GSR only',
        'n_features'     : len(gsr_cols),
        'n_windows'      : len(feat_df),
        'forecast_lead_min': 0,
    }
    
    # Clean up majority-class metrics for consistent CSV output
    majority_metrics_clean = {
        'model': majority_metrics['model'],
        'strategy': majority_metrics['strategy'],
        'accuracy': majority_metrics['accuracy'],
        'macro_f1': majority_metrics['macro_f1'],
        'auc_roc': None,  # Not applicable for majority-class
        'input_signals': 'None (class distribution only)',
        'n_features': 0,
        'n_windows': majority_metrics['total_windows'],
        'forecast_lead_min': 0,
    }
    
    # Save both baselines
    all_baselines = [majority_metrics_clean, gsr_metrics]
    pd.DataFrame(all_baselines).to_csv(RESULTS_DIR / 'baseline_gsronly_metrics.csv', index=False)
    pd.DataFrame(fold_metrics).to_csv(RESULTS_DIR / 'baseline_gsronly_foldwise.csv', index=False)
    print(f"  Metrics saved to : results/baseline_gsronly_metrics.csv")

    # Confusion matrix plot
    plot_confusion_matrix(
        all_true, all_preds,
        title='GSR-Only RF Baseline — Confusion Matrix',
        save_path=RESULTS_DIR / 'baseline_confusion_matrix.png'
    )

    # Feature importance plot (last fold's trained model)
    plot_feature_importance(
        clf, gsr_cols,
        title='GSR-Only RF — Feature Importances',
        save_path=RESULTS_DIR / 'baseline_feature_importance.png'
    )

    section("BASELINE COMPLETE")
    print(f"  Majority-Class : {majority_metrics['accuracy']:.4f} (naive baseline)")
    print(f"  GSR-Only RF    : {overall_acc:.4f} (single-signal baseline)")
    print(f"  F1 Score       : {overall_f1:.4f}")
    print(f"  AUC-ROC        : {auc:.4f}")
    print(f"  [All multimodal models must beat GSR-Only RF performance]\n")

    return gsr_metrics, majority_metrics


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    gsr_results, majority_results = run_gsr_baseline()
