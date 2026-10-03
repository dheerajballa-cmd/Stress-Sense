"""
Module B — Training Loop
=========================================================
Training loop for the Hybrid LSTM-TCN Model, complete with
validation, early stopping, and checkpointing.
"""

import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset
from collections import Counter
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize

# Assuming src/ is in python path
from src.modeling.lstm_tcn import HybridLSTMTCN

def train_model(X_train, y_train, forecast_train, X_val, y_val, forecast_val,
                input_dim: int,
                tcn_channels: list = [64, 64, 64, 64],
                lstm_hidden: int = 128,
                epochs: int = 50,
                batch_size: int = 32,
                lr: float = 1e-3,
                patience: int = 10,
                save_path: str = "results/best_model.pth"):
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on {device}")
    
    # Create datasets and dataloaders
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), 
                                  torch.tensor(y_train, dtype=torch.long),
                                  torch.tensor(forecast_train, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), 
                                torch.tensor(y_val, dtype=torch.long),
                                torch.tensor(forecast_val, dtype=torch.float32))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize Model
    model = HybridLSTMTCN(input_dim=input_dim, 
                          tcn_channels=tcn_channels, 
                          lstm_hidden=lstm_hidden).to(device)
    
    # Loss functions and optimizer
    # Head 1 (Class): CrossEntropy with class weights to handle label imbalance
    class_counts = Counter(y_train.tolist())
    total = sum(class_counts.values())
    
    # Get all present classes and create weights only for them
    present_classes = sorted(class_counts.keys())
    num_present_classes = len(present_classes)
    
    if num_present_classes > 1:
        # Create weights only for present classes
        class_weights = torch.tensor(
            [total / (num_present_classes * class_counts[i]) for i in present_classes],
            dtype=torch.float32
        ).to(device)
        
        # Map class weights to full 4-class space
        full_class_weights = torch.ones(4, dtype=torch.float32).to(device)
        for i, class_id in enumerate(present_classes):
            full_class_weights[class_id] = class_weights[i]
        class_weights = full_class_weights
    else:
        # Only one class present, use equal weights
        class_weights = torch.ones(4, dtype=torch.float32).to(device)
    
    # Head 2 (Forecast): We derive binary target from label (e.g. 2,3 -> 1 (Escalating/High), 0,1 -> 0 (Normal/Low))
    criterion_class = nn.CrossEntropyLoss(weight=class_weights)
    criterion_forecast = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    best_val_loss = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_auc': []}
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y, batch_forecast in train_loader:
            batch_X, batch_y, batch_forecast = batch_X.to(device), batch_y.to(device), batch_forecast.to(device)
            
            # Use proper forecast labels (not derived from current labels)
            batch_y_forecast = batch_forecast.unsqueeze(1)
            
            optimizer.zero_grad()
            class_logits, forecast_prob, _ = model(batch_X)
            
            loss_class = criterion_class(class_logits, batch_y)
            loss_forecast = criterion_forecast(forecast_prob, batch_y_forecast)
            
            # Total loss (weighted sum could be used, here equal weights)
            loss = loss_class + 0.5 * loss_forecast
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item() * batch_X.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_true = []
        all_probs = []
        all_forecasts = []
        all_forecast_true = []
        
        with torch.no_grad():
            for batch_X, batch_y, batch_forecast in val_loader:
                batch_X, batch_y, batch_forecast = batch_X.to(device), batch_y.to(device), batch_forecast.to(device)
                batch_y_forecast = batch_forecast.unsqueeze(1)
                
                class_logits, forecast_prob, _ = model(batch_X)
                
                loss_class = criterion_class(class_logits, batch_y)
                loss_forecast = criterion_forecast(forecast_prob, batch_y_forecast)
                loss = loss_class + 0.5 * loss_forecast
                
                val_loss += loss.item() * batch_X.size(0)
                
                probs = torch.softmax(class_logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_true.extend(batch_y.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                
                all_forecasts.extend(forecast_prob.cpu().numpy())
                all_forecast_true.extend(batch_y_forecast.cpu().numpy())
                
        val_loss /= len(val_loader.dataset)
        val_acc = accuracy_score(all_true, all_preds)
        
        # Calculate AUC (One-vs-Rest) - handle missing classes gracefully
        try:
            # Convert to numpy array if it's a list
            all_probs_arr = np.array(all_probs)
            
            # Only include classes that are actually present in the test set
            present_classes = np.unique(all_true)
            
            if len(present_classes) < 2:
                # Cannot compute AUC with less than 2 classes
                val_auc = 0.5  # Random performance
            else:
                # Use only present classes for binarization
                y_bin = label_binarize(all_true, classes=present_classes)
                
                # If only 2 classes present, label_binarize returns 1D array
                if len(present_classes) == 2:
                    # For binary case, just use the probability of the positive class
                    val_auc = roc_auc_score(all_true, all_probs_arr[:, present_classes[1]])
                else:
                    # Multi-class case: use only probabilities for present classes
                    probs_present = all_probs_arr[:, present_classes]
                    val_auc = roc_auc_score(y_bin, probs_present, multi_class='ovr', average='macro')
                    
        except (ValueError, IndexError) as e:
            print(f"      Warning: AUC computation failed ({e}), using 0.5")
            val_auc = 0.5  # Default to random performance
            
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_auc'].append(val_auc)
        
        print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val AUC: {val_auc:.4f}")
        
        # Step the LR scheduler based on validation loss
        scheduler.step(val_loss)
        
        # Early stopping & Model checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
            # print(f"  --> Saved new best model to {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
                
    # Load best model before returning
    model.load_state_dict(torch.load(save_path))
    return model, history

def evaluate_model(model, X_test, y_test, forecast_test):
    device = next(model.parameters()).device
    model.eval()
    
    test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), 
                                 torch.tensor(y_test, dtype=torch.long),
                                 torch.tensor(forecast_test, dtype=torch.float32))
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    all_preds = []
    all_true = []
    all_probs = []
    all_forecast_probs = []
    all_forecast_true = []
    
    with torch.no_grad():
        for batch_X, batch_y, batch_forecast in test_loader:
            batch_X, batch_y, batch_forecast = batch_X.to(device), batch_y.to(device), batch_forecast.to(device)
            batch_y_forecast = batch_forecast.unsqueeze(1)
            
            class_logits, forecast_prob, _ = model(batch_X)
            
            probs = torch.softmax(class_logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(batch_y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            all_forecast_probs.extend(forecast_prob.cpu().numpy())
            all_forecast_true.extend(batch_y_forecast.cpu().numpy())
            
    acc = accuracy_score(all_true, all_preds)
    f1 = f1_score(all_true, all_preds, average='macro', zero_division=0)
    
    y_bin = label_binarize(all_true, classes=[0,1,2,3])
    try:
        # Convert probabilities to numpy array if it's a list
        all_probs_arr = np.array(all_probs)
        
        # Handle case where not all classes are present in test set
        present_classes = np.unique(all_true)
        
        if len(present_classes) < 2:
            auc = 0.5  # Random performance for single class
        elif len(present_classes) == 2:
            # Binary classification case
            auc = roc_auc_score(all_true, all_probs_arr[:, present_classes[1]])
        else:
            # Multi-class case: ensure we have the right number of classes
            if len(present_classes) == 4:
                # All classes present, use original method
                auc = roc_auc_score(y_bin, all_probs_arr, multi_class='ovr', average='macro')
            else:
                # Some classes missing, use only present classes
                y_bin_present = label_binarize(all_true, classes=present_classes)
                probs_present = all_probs_arr[:, present_classes]
                auc = roc_auc_score(y_bin_present, probs_present, multi_class='ovr', average='macro')
                
    except (ValueError, IndexError) as e:
        print(f"Warning: AUC computation failed ({e}), using 0.5")
        auc = 0.5
        
    try:
        forecast_auc = roc_auc_score(all_forecast_true, all_forecast_probs)
    except ValueError:
        forecast_auc = 0.0
        
    return {
        'accuracy': acc,
        'macro_f1': f1,
        'auc_roc': auc,
        'forecast_auc': forecast_auc,
        'true_labels': all_true,
        'pred_labels': all_preds,
        'pred_probs': all_probs
    }


# ------------------------- Hyperparameter search helpers -------------------------
# Provides Optuna-based and grid-search wrappers that call train_model.
# Optuna is optional; if not installed, the optuna wrapper raises an informative error.


def train_with_optuna(X_train, y_train, forecast_train, X_val, y_val, forecast_val, input_dim: int, n_trials: int = 20, direction: str = 'min', study_name: str = 'stress_hpo', save_path: str = 'results/best_model_optuna.pth', **fixed_kwargs):
    """Run Optuna hyperparameter search. Returns best model and study object.

    fixed_kwargs are forwarded to train_model (e.g., epochs, patience).
    direction: 'min' to minimize val_loss (default) or 'max' to maximize metric if changed.
    """
    try:
        import optuna
    except Exception:
        raise ImportError("optuna is required for Optuna-based hyperparameter search. Install with `pip install optuna`.")

    def objective(trial):
        # Search space
        lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
        batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
        lstm_hidden = trial.suggest_int('lstm_hidden', 64, 256, step=32)
        tcn_choice = trial.suggest_categorical('tcn_preset', ['small', 'medium', 'large'])
        if tcn_choice == 'small':
            tcn_channels = [32, 32, 32]
        elif tcn_choice == 'medium':
            tcn_channels = [64, 64, 64]
        else:
            tcn_channels = [128, 128, 64]

        # Merge params
        params = dict(lr=lr, batch_size=batch_size, lstm_hidden=lstm_hidden, tcn_channels=tcn_channels, save_path=save_path)
        params.update(fixed_kwargs)

        # Train for a short number of epochs to evaluate
        model, history = train_model(X_train, y_train, forecast_train, X_val, y_val, forecast_val, input_dim=input_dim, **params)
        # Use validation loss as objective
        val_loss = history['val_loss'][-1] if len(history['val_loss']) > 0 else float('inf')
        return val_loss

    study = optuna.create_study(direction=direction, study_name=study_name)
    study.optimize(objective, n_trials=n_trials)

    # Re-train best model with full specified epochs (if different) using best params
    best = study.best_params
    best_params = {
        'lr': best['lr'],
        'batch_size': best['batch_size'],
        'lstm_hidden': best['lstm_hidden'],
    }
    # Map tcn_preset back to channels
    preset = best.get('tcn_preset', 'medium')
    if preset == 'small':
        best_params['tcn_channels'] = [32, 32, 32]
    elif preset == 'large':
        best_params['tcn_channels'] = [128, 128, 64]
    else:
        best_params['tcn_channels'] = [64, 64, 64]

    best_params.update(fixed_kwargs)
    best_params['save_path'] = save_path

    best_model, best_history = train_model(X_train, y_train, forecast_train, X_val, y_val, forecast_val, input_dim=input_dim, **best_params)
    return best_model, best_history, study


def train_with_grid_search(X_train, y_train, forecast_train, X_val, y_val, forecast_val, input_dim: int, grid: dict, save_path_prefix: str = 'results/best_model_grid', **fixed_kwargs):
    """Simple grid search over provided grid dict. Grid values should be lists.
    Returns best model, history, and best params.
    """
    from itertools import product

    keys = list(grid.keys())
    best_loss = float('inf')
    best_model = None
    best_history = None
    best_params = None

    for combo in product(*[grid[k] for k in keys]):
        params = dict(zip(keys, combo))
        # Map any tcn preset if string
        if 'tcn_preset' in params:
            preset = params.pop('tcn_preset')
            if preset == 'small':
                params['tcn_channels'] = [32, 32, 32]
            elif preset == 'large':
                params['tcn_channels'] = [128, 128, 64]
            else:
                params['tcn_channels'] = [64, 64, 64]

        params.update(fixed_kwargs)
        save_path = f"{save_path_prefix}_{len(space := '_'.join([str(x) for x in combo]))}.pth"
        params['save_path'] = save_path

        model, history = train_model(X_train, y_train, forecast_train, X_val, y_val, forecast_val, input_dim=input_dim, **params)
        val_loss = history['val_loss'][-1] if len(history['val_loss']) > 0 else float('inf')
        if val_loss < best_loss:
            best_loss = val_loss
            best_model = model
            best_history = history
            best_params = params

    return best_model, best_history, best_params


# End of file
