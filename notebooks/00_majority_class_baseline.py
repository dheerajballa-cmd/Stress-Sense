"""
Majority-Class Baseline for Synthetic Dataset
=============================================
Computes the naive majority-class baseline for the 4-class stress classification task.
This provides the absolute minimum performance threshold that any reasonable 
classifier should exceed.

A majority-class classifier always predicts the most frequent class in the dataset.
This serves as the simplest possible baseline for comparison.

Run:
    python notebooks/00_majority_class_baseline.py

Outputs:
    results/majority_class_baseline_metrics.csv — detailed metrics
    Console report with class distribution and baseline accuracy
"""

import sys
import warnings
from pathlib import Path
from collections import Counter

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.sensing.preprocessing import preprocess
from src.sensing.feature_extraction import build_feature_matrix
from src.sensing.fusion_layer import build_state_vectors

RESULTS_DIR = ROOT / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

LABEL_NAMES = ['Normal', 'Low', 'High', 'V.High']


def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def compute_majority_class_baseline():
    """
    Load dataset and compute majority-class baseline metrics.
    """
    section("STEP 1 — Load & Extract Windows")
    
    # Load and preprocess data
    df = preprocess()
    feat_df = build_feature_matrix(df)
    
    # Get labels (we only need labels, not features for this baseline)
    _, y, _, _, _ = build_state_vectors(feat_df, scale=False, gsr_only=True)
    
    print(f"  Total windows extracted: {len(y)}")
    print(f"  Stress classes: 4 (Normal, Low, High, V.High)")
    
    section("STEP 2 — Class Distribution Analysis")
    
    # Count class frequencies
    class_counts = Counter(y)
    majority_class = max(class_counts, key=class_counts.get)
    majority_count = class_counts[majority_class]
    
    print(f"  Class distribution across {len(y)} windows:")
    lmap = {0: 'Normal', 1: 'Low', 2: 'High', 3: 'V.High'}
    
    for class_id in sorted(class_counts.keys()):
        count = class_counts[class_id]
        percentage = (count / len(y)) * 100
        marker = " ← MAJORITY CLASS" if class_id == majority_class else ""
        print(f"    {lmap[class_id]:<8}: {count:3d} windows ({percentage:5.2f}%){marker}")
    
    section("STEP 3 — Majority-Class Baseline Computation")
    
    # Create majority-class predictions (always predict the most frequent class)
    y_majority_pred = np.full_like(y, majority_class)
    
    # Compute metrics
    majority_acc = accuracy_score(y, y_majority_pred)
    majority_f1 = f1_score(y, y_majority_pred, average='macro', zero_division=0)
    
    print(f"  Baseline Strategy: Always predict '{lmap[majority_class]}' (class {majority_class})")
    print(f"  Accuracy: {majority_acc:.4f} ({majority_acc*100:.2f}%)")
    print(f"  Macro F1: {majority_f1:.4f}")
    print(f"  Rationale: {majority_count}/{len(y)} = {majority_acc:.4f}")
    
    print(f"\n  Per-class performance (majority-class predictions):")
    print(classification_report(y, y_majority_pred, target_names=LABEL_NAMES, zero_division=0))
    
    section("STEP 4 — Interpretation")
    
    print("  Key Insights:")
    print(f"    • The dataset is imbalanced with '{lmap[majority_class]}' as the dominant class")
    print(f"    • Any classifier achieving <{majority_acc:.1%} accuracy is worse than random guessing")
    print(f"    • This {majority_acc:.1%} represents the absolute minimum performance threshold")
    print(f"    • The low Macro F1 ({majority_f1:.3f}) shows poor performance on minority classes")
    
    # Compute imbalance ratio
    minority_count = min(class_counts.values())
    imbalance_ratio = majority_count / minority_count
    print(f"    • Imbalance ratio: {imbalance_ratio:.1f}:1 (majority:minority)")
    
    section("STEP 5 — Save Results")
    
    # Prepare detailed metrics
    metrics = {
        'model': 'Majority-Class Baseline',
        'strategy': f'Always predict class {majority_class} ({lmap[majority_class]})',
        'accuracy': round(majority_acc, 4),
        'accuracy_percent': round(majority_acc * 100, 2),
        'macro_f1': round(majority_f1, 4),
        'majority_class': majority_class,
        'majority_class_name': lmap[majority_class],
        'majority_count': majority_count,
        'total_windows': len(y),
        'imbalance_ratio': round(imbalance_ratio, 1),
        'dataset': 'NeuroSense Synthetic (484 windows)',
        'task': '4-class stress classification',
    }
    
    # Add individual class counts
    for class_id, count in class_counts.items():
        metrics[f'class_{class_id}_{lmap[class_id].lower()}_count'] = count
        metrics[f'class_{class_id}_{lmap[class_id].lower()}_percent'] = round((count / len(y)) * 100, 2)
    
    # Save to CSV
    pd.DataFrame([metrics]).to_csv(RESULTS_DIR / 'majority_class_baseline_metrics.csv', index=False)
    print(f"  Results saved to: results/majority_class_baseline_metrics.csv")
    
    section("MAJORITY-CLASS BASELINE COMPLETE")
    print(f"  Baseline Accuracy: {majority_acc:.4f} ({majority_acc*100:.2f}%)")
    print(f"  This represents the minimum performance any classifier should exceed.")
    print(f"  [Use this as the absolute baseline for all model comparisons]\n")
    
    return metrics


if __name__ == '__main__':
    results = compute_majority_class_baseline()