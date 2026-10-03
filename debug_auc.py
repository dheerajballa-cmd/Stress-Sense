"""
Debug AUC-ROC Computation Bug
=============================
This script identifies the exact issue with the AUC-ROC calculation
by examining the data formats being passed to roc_auc_score.
"""

import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

def test_auc_computation():
    """Test different AUC computation scenarios to find the bug"""
    
    print("=== AUC-ROC DEBUG ANALYSIS ===\n")
    
    # Simulate typical data from our model
    # Classes: 0=Normal, 1=Low, 2=High, 3=V.High
    np.random.seed(42)
    
    # Simulate true labels (4-class)
    y_true = np.array([0, 1, 2, 3, 0, 1, 2, 0, 1, 0, 2, 3, 1, 0, 2])
    
    # Simulate softmax probabilities (what our model outputs)
    n_samples = len(y_true)
    n_classes = 4
    
    # Generate realistic probability distributions
    y_probs = np.random.dirichlet([1, 1, 1, 1], n_samples)  # Sum to 1 for each sample
    
    print("1. Data Inspection:")
    print(f"   True labels shape: {y_true.shape}")
    print(f"   True labels: {y_true}")
    print(f"   Unique classes: {np.unique(y_true)}")
    print(f"   Probabilities shape: {y_probs.shape}")
    print(f"   Probabilities (first 3 samples):")
    for i in range(3):
        print(f"      Sample {i}: {y_probs[i]} (sum={y_probs[i].sum():.3f})")
    
    print("\n2. Current Implementation (from train.py):")
    
    # This is what the current code does
    try:
        y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
        print(f"   label_binarize output shape: {y_bin.shape}")
        print(f"   label_binarize first 3 rows:")
        for i in range(3):
            print(f"      Sample {i}: {y_bin[i]} (true class: {y_true[i]})")
        
        auc_current = roc_auc_score(y_bin, y_probs, multi_class='ovr', average='macro')
        print(f"   AUC-ROC (current method): {auc_current:.4f}")
        
    except Exception as e:
        print(f"   ERROR in current method: {e}")
    
    print("\n3. Alternative Methods:")
    
    # Method A: Direct multi-class without binarization
    try:
        auc_direct = roc_auc_score(y_true, y_probs, multi_class='ovr', average='macro')
        print(f"   Method A (direct): {auc_direct:.4f}")
    except Exception as e:
        print(f"   Method A ERROR: {e}")
    
    # Method B: Ensure all classes are present
    try:
        # Force all classes to be present in binarization
        classes_all = [0, 1, 2, 3]
        y_bin_all = label_binarize(y_true, classes=classes_all)
        
        # Handle edge case for single class in label_binarize (returns 1D array)
        if y_bin_all.shape[1] == 1:
            # This happens when only 2 classes present - need to expand
            print("   WARNING: Only 2 unique classes detected, expanding...")
        
        auc_method_b = roc_auc_score(y_bin_all, y_probs, multi_class='ovr', average='macro')
        print(f"   Method B (explicit classes): {auc_method_b:.4f}")
    except Exception as e:
        print(f"   Method B ERROR: {e}")
    
    # Method C: Check if probabilities are in wrong order
    try:
        # Maybe classes are in different order in probabilities?
        auc_method_c = roc_auc_score(y_true, y_probs, 
                                     multi_class='ovr', average='macro', labels=[0, 1, 2, 3])
        print(f"   Method C (explicit labels): {auc_method_c:.4f}")
    except Exception as e:
        print(f"   Method C ERROR: {e}")
    
    print("\n4. Detailed Analysis:")
    
    # Check for potential issues
    print("   Potential Issues:")
    print(f"   - All classes present in y_true: {set(y_true) == {0, 1, 2, 3}}")
    print(f"   - Probabilities sum to 1: {np.allclose(y_probs.sum(axis=1), 1.0)}")
    print(f"   - No NaN in probabilities: {not np.isnan(y_probs).any()}")
    print(f"   - Probabilities in [0,1]: {(y_probs >= 0).all() and (y_probs <= 1).all()}")
    
    return y_true, y_probs

def test_with_actual_data():
    """Test with actual model data to reproduce the bug"""
    
    print("\n=== TESTING WITH ACTUAL MODEL DATA ===")
    
    from src.sensing.preprocessing import preprocess
    from src.sensing.feature_extraction import build_feature_matrix
    from src.sensing.fusion_layer import build_sequences
    
    # Load real data
    df = preprocess()
    feat_df = build_feature_matrix(df)
    X_seq, y_seq, forecast_labels, _, _, _ = build_sequences(feat_df, seq_len=10, scale=True, gsr_only=True)
    
    print(f"Real data shape: X={X_seq.shape}, y={y_seq.shape}")
    print(f"Real classes present: {np.unique(y_seq)}")
    print(f"Class distribution: {np.bincount(y_seq)}")
    
    # Simulate model predictions (realistic probabilities based on class distribution)
    n_samples = len(y_seq)
    y_probs_real = np.zeros((n_samples, 4))
    
    for i, true_class in enumerate(y_seq):
        # Create probability distribution favoring true class but with some noise
        probs = np.random.dirichlet([0.5, 0.5, 0.5, 0.5])  # Base noise
        probs[true_class] += 2.0  # Boost true class
        probs = probs / probs.sum()  # Renormalize
        y_probs_real[i] = probs
    
    print(f"Simulated probabilities shape: {y_probs_real.shape}")
    
    # Test different AUC methods
    print("\nTesting AUC methods on real data:")
    
    # Current method
    try:
        y_bin_real = label_binarize(y_seq, classes=[0, 1, 2, 3])
        auc_real_current = roc_auc_score(y_bin_real, y_probs_real, multi_class='ovr', average='macro')
        print(f"   Current method: {auc_real_current:.4f}")
    except Exception as e:
        print(f"   Current method ERROR: {e}")
    
    # Direct method
    try:
        auc_real_direct = roc_auc_score(y_seq, y_probs_real, multi_class='ovr', average='macro')
        print(f"   Direct method: {auc_real_direct:.4f}")
    except Exception as e:
        print(f"   Direct method ERROR: {e}")

if __name__ == "__main__":
    y_true, y_probs = test_auc_computation()
    test_with_actual_data()