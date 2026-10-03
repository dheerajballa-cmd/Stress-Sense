"""
Test AUC Fix
============
Test the fixed AUC computation with various scenarios.
"""

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize

def test_auc_scenarios():
    """Test different class presence scenarios"""
    
    print("=== TESTING AUC FIX ===\n")
    
    # Scenario 1: All 4 classes present
    y_true_all = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    probs_all = np.array([
        [0.8, 0.1, 0.05, 0.05],  # Class 0
        [0.1, 0.8, 0.05, 0.05],  # Class 1
        [0.05, 0.1, 0.8, 0.05],  # Class 2
        [0.05, 0.05, 0.1, 0.8],  # Class 3
        [0.7, 0.2, 0.05, 0.05],  # Class 0
        [0.2, 0.7, 0.05, 0.05],  # Class 1
        [0.05, 0.2, 0.7, 0.05],  # Class 2
        [0.05, 0.05, 0.2, 0.7],  # Class 3
    ])
    
    print("Scenario 1: All 4 classes present")
    test_single_scenario(y_true_all, probs_all)
    
    # Scenario 2: Only 2 classes present (0, 1)
    y_true_binary = np.array([0, 1, 0, 1, 0, 1])
    probs_binary = np.array([
        [0.8, 0.1, 0.05, 0.05],  # Class 0
        [0.1, 0.8, 0.05, 0.05],  # Class 1
        [0.7, 0.2, 0.05, 0.05],  # Class 0
        [0.2, 0.7, 0.05, 0.05],  # Class 1
        [0.9, 0.05, 0.025, 0.025],  # Class 0
        [0.05, 0.9, 0.025, 0.025],  # Class 1
    ])
    
    print("\nScenario 2: Only classes 0,1 present")
    test_single_scenario(y_true_binary, probs_binary)
    
    # Scenario 3: 3 classes present (0, 1, 2)
    y_true_three = np.array([0, 1, 2, 0, 1, 2, 0])
    probs_three = np.array([
        [0.8, 0.1, 0.05, 0.05],  # Class 0
        [0.1, 0.8, 0.05, 0.05],  # Class 1
        [0.05, 0.1, 0.8, 0.05],  # Class 2
        [0.7, 0.2, 0.05, 0.05],  # Class 0
        [0.2, 0.7, 0.05, 0.05],  # Class 1
        [0.05, 0.2, 0.7, 0.05],  # Class 2
        [0.85, 0.1, 0.025, 0.025],  # Class 0
    ])
    
    print("\nScenario 3: Classes 0,1,2 present")
    test_single_scenario(y_true_three, probs_three)
    
    # Scenario 4: Only 1 class present
    y_true_single = np.array([0, 0, 0, 0])
    probs_single = np.array([
        [0.8, 0.1, 0.05, 0.05],
        [0.7, 0.2, 0.05, 0.05],
        [0.9, 0.05, 0.025, 0.025],
        [0.85, 0.1, 0.025, 0.025],
    ])
    
    print("\nScenario 4: Only class 0 present")
    test_single_scenario(y_true_single, probs_single)

def test_single_scenario(y_true, y_probs):
    """Test AUC computation for a single scenario"""
    
    present_classes = np.unique(y_true)
    print(f"   Present classes: {present_classes}")
    print(f"   Data shape: y_true={y_true.shape}, y_probs={y_probs.shape}")
    
    # Old method (what was failing)
    try:
        y_bin_old = label_binarize(y_true, classes=[0, 1, 2, 3])
        auc_old = roc_auc_score(y_bin_old, y_probs, multi_class='ovr', average='macro')
        print(f"   Old method: {auc_old:.4f}")
    except Exception as e:
        print(f"   Old method: ERROR - {e}")
    
    # New method (fixed)
    try:
        if len(present_classes) < 2:
            auc_new = 0.5  # Random performance for single class
        elif len(present_classes) == 2:
            # Binary classification case
            auc_new = roc_auc_score(y_true, y_probs[:, present_classes[1]])
        else:
            # Multi-class case
            if len(present_classes) == 4:
                # All classes present, use original method
                y_bin_new = label_binarize(y_true, classes=[0, 1, 2, 3])
                auc_new = roc_auc_score(y_bin_new, y_probs, multi_class='ovr', average='macro')
            else:
                # Some classes missing, use only present classes
                y_bin_present = label_binarize(y_true, classes=present_classes)
                probs_present = y_probs[:, present_classes]
                auc_new = roc_auc_score(y_bin_present, probs_present, multi_class='ovr', average='macro')
        
        print(f"   New method: {auc_new:.4f}")
        
    except Exception as e:
        print(f"   New method: ERROR - {e}")

if __name__ == "__main__":
    test_auc_scenarios()