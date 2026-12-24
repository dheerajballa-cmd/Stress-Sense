import sys
import warnings
from pathlib import Path
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from collections import Counter
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modeling.lstm_tcn import HybridLSTMTCN

RESULTS_DIR = ROOT / 'results'
RESULTS_DIR.mkdir(exist_ok=True)
os.makedirs(RESULTS_DIR / 'models', exist_ok=True)

def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def build_wesad_sequences(df, seq_len=10):
    """
    Build temporal sequences for WESAD.
    """
    feature_cols = [c for c in df.columns if c not in ['subject', 'start_time', 'wesad_label', 'stress_binary']]
    
    # Scale features
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    
    X_sequences = []
    y_sequences = []
    subj_ids = []
    
    for subj, grp in df.groupby('subject'):
        grp = grp.reset_index(drop=True)
        feat_vals = grp[feature_cols].values.astype(np.float32)
        labels = grp['stress_binary'].values.astype(np.int64)
        
        n = len(grp)
        if n < seq_len:
            continue
            
        for i in range(n - seq_len + 1):
            X_sequences.append(feat_vals[i : i + seq_len])
            y_sequences.append(labels[i + seq_len - 1])
            subj_ids.append(subj)
            
    X_seq = np.array(X_sequences, dtype=np.float32)
    y_seq = np.array(y_sequences, dtype=np.int64)
    return X_seq, y_seq, np.array(subj_ids), feature_cols

def train_wesad_binary(X_train, y_train, X_val, y_val, input_dim):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_dataset = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    model = HybridLSTMTCN(input_dim=input_dim, tcn_channels=[64, 64, 64, 64], lstm_hidden=128, num_classes=2).to(device)
    
    # Class weights
    counts = Counter(y_train)
    total = sum(counts.values())
    weights = torch.tensor([total / (2 * counts.get(i, 1)) for i in range(2)], dtype=torch.float32).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    best_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    patience = 10
    
    for epoch in range(50):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            class_logits, _, _ = model(batch_X) # forecast is ignored for binary
            loss = criterion(class_logits, batch_y)
            loss.backward()
            optimizer.step()
            
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                logits, _, _ = model(batch_X)
                val_loss += criterion(logits, batch_y).item() * batch_X.size(0)
                
        val_loss /= len(val_loader.dataset)
        
        if val_loss < best_loss:
            best_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
                
    model.load_state_dict(best_model_state)
    return model

def evaluate_wesad(model, X_test, y_test):
    device = next(model.parameters()).device
    model.eval()
    
    loader = DataLoader(TensorDataset(torch.tensor(X_test), torch.tensor(y_test)), batch_size=32, shuffle=False)
    
    all_preds, all_true, all_probs = [], [], []
    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            logits, _, _ = model(batch_X)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(batch_y.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            
    acc = accuracy_score(all_true, all_preds)
    f1 = f1_score(all_true, all_preds, average='macro', zero_division=0)
    try:
        auc = roc_auc_score(all_true, all_probs)
    except:
        auc = 0.5
        
    return acc, f1, auc, all_true, all_preds, all_probs

def main():
    section("WESAD Majority-Class Baseline")
    df = pd.read_csv(ROOT / "stresssense_wesad" / "wesad_stresssense_features.csv")
    
    class_dist = df['stress_binary'].value_counts(normalize=True)
    majority_class_acc = class_dist.max()
    print(f"Class Distribution:\n{class_dist}")
    print(f"Baseline Accuracy (always predicting majority class): {majority_class_acc:.4f}")
    
    section("LSTM-TCN WESAD Cross-Validation (Leave-One-Subject-Out)")
    
    X_seq, y_seq, groups, feat_names = build_wesad_sequences(df, seq_len=10)
    input_dim = X_seq.shape[-1]
    print(f"Sequences: {len(X_seq)}, Features: {input_dim}")
    
    gkf = GroupKFold(n_splits=5)
    
    metrics = []
    
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_seq, y_seq, groups)):
        print(f"\n--- Fold {fold+1} ---")
        X_tr, X_te = X_seq[tr_idx], X_seq[te_idx]
        y_tr, y_te = y_seq[tr_idx], y_seq[te_idx]
        
        val_size = int(len(X_tr) * 0.2)
        X_val, y_val = X_tr[-val_size:], y_tr[-val_size:]
        X_tr_fit, y_tr_fit = X_tr[:-val_size], y_tr[:-val_size]
        
        model = train_wesad_binary(X_tr_fit, y_tr_fit, X_val, y_val, input_dim)
        acc, f1, auc, y_true, y_pred, y_probs = evaluate_wesad(model, X_te, y_te)
        
        # Log predictions for results pipeline
        from src.modeling.log_helpers import log_predictions
        import numpy as np
        log_predictions(
            experiment_name="wesad_evaluation",
            fold=fold + 1,
            y_true=np.array(y_true),
            y_pred=np.array(y_pred),
            y_scores=np.array(y_probs),
            metadata={
                "model_config": "LSTM-TCN Binary",
                "dataset": "WESAD",
                "accuracy": acc,
                "f1_score": f1,
                "auc_roc": auc
            }
        )
        
        print(f"Fold {fold+1}: Acc={acc:.4f}, F1={f1:.4f}, AUC={auc:.4f}")
        metrics.append({'accuracy': acc, 'f1': f1, 'auc': auc})
        
    metrics_df = pd.DataFrame(metrics)
    mean_metrics = metrics_df.mean()
    
    section("Final WESAD Results")
    print(f"Mean Accuracy : {mean_metrics['accuracy']:.4f}")
    print(f"Mean F1       : {mean_metrics['f1']:.4f}")
    print(f"Mean AUC      : {mean_metrics['auc']:.4f}")
    
if __name__ == '__main__':
    main()
