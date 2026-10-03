"""
Inspect Model Predictions
========================
Load a trained model and inspect its actual probability outputs
to understand why AUC-ROC is so low.
"""

import sys
from pathlib import Path
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.sensing.preprocessing import preprocess
from src.sensing.feature_extraction import build_feature_matrix
from src.sensing.fusion_layer import build_sequences
from src.modeling.lstm_tcn import HybridLSTMTCN

def inspect_model_predictions():
    """Load a trained model and inspect its predictions"""
    
    print("=== MODEL PREDICTION INSPECTION ===\n")
    
    # Load data
    df = preprocess()
    feat_df = build_feature_matrix(df)
    X_seq, y_seq, forecast_labels, _, _, _ = build_sequences(feat_df, seq_len=10, scale=True, gsr_only=True)
    
    # Use a small subset for inspection
    X_test = X_seq[:50]  # First 50 samples
    y_test = y_seq[:50]
    
    print(f"Test data: {X_test.shape}, labels: {y_test.shape}")
    print(f"True label distribution: {np.bincount(y_test)}")
    
    # Try to load a trained model
    model_path = ROOT / 'results' / 'models' / 'LSTM-TCN (GSR-Only)_fold1.pth'
    
    if not model_path.exists():
        print(f"Model not found at {model_path}")
        print("Available model files:")
        model_dir = ROOT / 'results' / 'models'
        if model_dir.exists():
            for f in model_dir.glob("*.pth"):
                print(f"  {f.name}")
        return
    
    # Load model
    input_dim = X_test.shape[-1]
    model = HybridLSTMTCN(input_dim=input_dim, tcn_channels=[64, 64, 64, 64], lstm_hidden=128)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        print(f"✓ Loaded model from {model_path}")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # Get predictions
    model.eval()
    device = torch.device('cpu')
    
    with torch.no_grad():
        X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        class_logits, forecast_prob, attention_weights = model(X_tensor)
        
        # Convert to probabilities
        class_probs = torch.softmax(class_logits, dim=1).numpy()
        class_preds = torch.argmax(class_logits, dim=1).numpy()
    
    print(f"\n1. Model Output Analysis:")
    print(f"   Logits shape: {class_logits.shape}")
    print(f"   Probabilities shape: {class_probs.shape}")
    print(f"   Predictions shape: {class_preds.shape}")
    
    # Check accuracy
    accuracy = accuracy_score(y_test, class_preds)
    print(f"   Accuracy: {accuracy:.4f}")
    
    print(f"\n2. Sample Predictions (first 10):")
    for i in range(min(10, len(y_test))):
        true_class = y_test[i]
        pred_class = class_preds[i]
        probs = class_probs[i]
        max_prob = probs.max()
        
        print(f"   Sample {i:2d}: True={true_class}, Pred={pred_class}, "
              f"MaxProb={max_prob:.3f}, Probs={probs}")
    
    print(f"\n3. Probability Distribution Analysis:")
    
    # Check if probabilities are well-calibrated
    max_probs = class_probs.max(axis=1)
    mean_max_prob = max_probs.mean()
    
    print(f"   Mean max probability: {mean_max_prob:.4f}")
    print(f"   Max prob std: {max_probs.std():.4f}")
    print(f"   Max prob range: [{max_probs.min():.3f}, {max_probs.max():.3f}]")
    
    # Check class-wise probability distributions
    print(f"\n4. Class-wise Analysis:")
    for class_id in range(4):
        mask = (y_test == class_id)
        if mask.any():
            class_probs_for_class = class_probs[mask, class_id]  # Prob of correct class
            mean_prob = class_probs_for_class.mean()
            print(f"   Class {class_id}: n={mask.sum()}, mean_prob={mean_prob:.3f}")
    
    print(f"\n5. AUC Computation:")
    
    # Test different AUC methods
    try:
        # Method 1: Current implementation
        y_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
        auc_current = roc_auc_score(y_bin, class_probs, multi_class='ovr', average='macro')
        print(f"   Current method: {auc_current:.4f}")
        
        # Method 2: Direct
        auc_direct = roc_auc_score(y_test, class_probs, multi_class='ovr', average='macro')
        print(f"   Direct method: {auc_direct:.4f}")
        
        # Method 3: Check individual class AUCs
        print(f"   Individual class AUCs:")
        for class_id in range(4):
            if class_id in y_test:  # Only compute if class is present
                y_binary = (y_test == class_id).astype(int)
                class_prob = class_probs[:, class_id]
                try:
                    class_auc = roc_auc_score(y_binary, class_prob)
                    print(f"     Class {class_id}: {class_auc:.4f}")
                except:
                    print(f"     Class {class_id}: Cannot compute (only one class)")
        
    except Exception as e:
        print(f"   AUC computation error: {e}")
    
    print(f"\n6. Potential Issues:")
    
    # Check for common issues
    issues = []
    
    if mean_max_prob < 0.5:
        issues.append(f"Low confidence predictions (mean max prob: {mean_max_prob:.3f})")
    
    if accuracy < 0.6:
        issues.append(f"Low accuracy ({accuracy:.3f})")
    
    # Check if probabilities are too uniform
    prob_entropy = -np.sum(class_probs * np.log(class_probs + 1e-8), axis=1).mean()
    max_entropy = np.log(4)  # log(n_classes)
    if prob_entropy > 0.8 * max_entropy:
        issues.append(f"Probabilities too uniform (entropy: {prob_entropy:.3f}/{max_entropy:.3f})")
    
    if len(issues) == 0:
        print("   No obvious issues detected")
    else:
        print("   Detected issues:")
        for issue in issues:
            print(f"     - {issue}")
    
    return class_probs, y_test

if __name__ == "__main__":
    inspect_model_predictions()