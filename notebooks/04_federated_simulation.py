"""
WP3 — Federated Learning Simulation
=========================================================
Simulates a Federated Learning environment using Flower.
Each subject in the dataset acts as an independent local client.

Run:
    python notebooks/04_federated_simulation.py

Outputs:
    results/federated_metrics.csv
"""

import sys
import warnings
from pathlib import Path
import os
import torch
import numpy as np
import pandas as pd
import flwr as fl

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sensing.preprocessing import preprocess
from src.sensing.feature_extraction import build_feature_matrix
from src.sensing.fusion_layer import build_sequences
from src.modeling.lstm_tcn import HybridLSTMTCN
from src.federated.client import StressClient
from src.federated.server import get_strategy

RESULTS_DIR = ROOT / 'results'
RESULTS_DIR.mkdir(exist_ok=True)
os.makedirs(RESULTS_DIR / 'models', exist_ok=True)

def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def main():
    section("STEP 1 — Load & Partition Dataset")
    df = preprocess()
    feat_df = build_feature_matrix(df)
    
    seq_len = 10
    X_seq_multi, y_seq_multi, forecast_multi, subj_ids_multi, feat_names_multi, _ = build_sequences(
        feat_df, seq_len=seq_len, scale=True, gsr_only=False
    )
    
    # Partition data by subject ID
    # In synthetic dataset, we have subjects 1 to 8.
    unique_subjects = np.unique(subj_ids_multi)
    num_clients = len(unique_subjects)
    
    print(f"  Total sequences : {len(X_seq_multi)}")
    print(f"  Total clients   : {num_clients} (One per subject)")
    
    partitions = {}
    for i, subj_id in enumerate(unique_subjects):
        idx = np.where(np.array(subj_ids_multi) == subj_id)[0]
        X_local = X_seq_multi[idx]
        y_local = y_seq_multi[idx]
        
        # Split local data into train/val (80/20)
        split = int(0.8 * len(X_local))
        X_train, y_train = X_local[:split], y_local[:split]
        X_val, y_val = X_local[split:], y_local[split:]
        
        partitions[i] = (X_train, y_train, X_val, y_val)
        print(f"    Client {i} (Subj {subj_id}) -> Train: {len(X_train)} | Val: {len(X_val)}")
        
    input_dim = X_seq_multi.shape[-1]
    
    def client_fn(cid: str) -> fl.client.Client:
        # Load the base global model architecture
        model = HybridLSTMTCN(input_dim=input_dim, tcn_channels=[64, 64, 64, 64], lstm_hidden=128)
        
        # Get data partition for this client
        X_train, y_train, X_val, y_val = partitions[int(cid)]
        
        # Initialize StressClient (dp=True applies Differential Privacy)
        return StressClient(model, X_train, y_train, X_val, y_val, batch_size=8, lr=1e-3, dp=True)

    section("STEP 2 — Start Federated Simulation (Flower + Opacus DP)")
    
    # Strategy setup
    strategy = get_strategy(num_clients=num_clients, fraction_fit=1.0, fraction_evaluate=1.0)
    
    # Start simulation
    num_rounds = 15
    print(f"  Running FL Simulation for {num_rounds} rounds across {num_clients} clients...")
    
    # We use CPU for simulation to avoid VRAM OOM when running multiple virtual clients
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        ray_init_args={"num_cpus": 4, "include_dashboard": False},
    )
    
    section("STEP 3 — Save FL Results")
    
    metrics = history.metrics_distributed
    if 'accuracy' in metrics:
        acc_rounds = metrics['accuracy']
        df_fl = pd.DataFrame(acc_rounds, columns=['round', 'accuracy'])
        
        if 'epsilon' in metrics:
            df_fl['epsilon'] = [m[1] for m in metrics['epsilon']]
            
        df_fl.to_csv(RESULTS_DIR / 'federated_metrics.csv', index=False)
        print("  FL Metrics saved to results/federated_metrics.csv")
        
        print("\nFinal FL Round Results:")
        print(df_fl.tail())
    else:
        print("Simulation finished but no metrics returned. Check log.")

if __name__ == '__main__':
    main()
