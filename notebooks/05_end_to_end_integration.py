"""
05 - End to End Integration
===========================
Simulates the entire system pipeline from raw physiological signals
down to personalized intervention dispatch.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

# Mocking WP1-WP4 for the integration script
from src.pcsi.trajectory_features import compute_slope, compute_recovery_latency, compute_peak_frequency
from src.pcsi.discordance import compute_discordance
from src.pcsi.pcsi_score import compute_pcsi
from src.intervention.engine import evaluate_state
from src.intervention.adaptive_selector import AdaptiveSelector

def run_pipeline():
    print("==================================================")
    print("End-to-End System Simulation")
    print("==================================================")
    
    # 1. WP1: Feature Extraction (Simulated)
    print("[WP1] Extracting physiological features from 30s windows...")
    n_windows = 20
    t = np.linspace(0, 10, n_windows)
    
    # Simulate a stressful event at t=5
    gsr = 1.5 * np.exp(-((t - 5)**2) / 1.0) + np.random.normal(0, 0.2, n_windows)
    hrv = -1.0 * np.exp(-((t - 5)**2) / 1.0) + np.random.normal(0, 0.2, n_windows)
    temp = 0.5 * np.exp(-((t - 5)**2) / 1.0) + np.random.normal(0, 0.1, n_windows)
    
    # 2. WP2: Trajectory Forecast (Simulated model output)
    print("[WP2] Forecasting trajectory probabilities using LSTM-TCN...")
    forecast_probs = np.clip(0.1 + 0.8 * np.exp(-((t - 5)**2) / 2.0), 0, 1)
    
    # 3. WP4: P-CSI Formulation
    print("[WP4] Computing Personalized Composite Stress Index (P-CSI)...")
    slopes = compute_slope(forecast_probs)
    latencies = compute_recovery_latency(forecast_probs)
    freqs = compute_peak_frequency(forecast_probs)
    discordance = compute_discordance(gsr, hrv, temp)
    
    pcsi_scores = compute_pcsi(slopes, latencies, freqs, discordance)
    
    # 4. WP5: Intervention Engine
    print("[WP5] Dispatching Interventions...")
    selector = AdaptiveSelector()
    user_id = "user_alpha"
    
    for i in range(n_windows):
        prob = forecast_probs[i]
        pcsi = pcsi_scores[i]
        
        # Trigger logic
        tier = evaluate_state(pcsi_score=pcsi, forecast_prob=prob)
        
        # Adaptive Selection
        msg = selector.select_intervention(user_id, tier)
        
        if msg:
            print(f"  [Window {i:02d}] Prob: {prob:.2f} | PCSI: {pcsi:.2f} | Action: {tier.name}")
            print(f"      -> {msg}")
            
if __name__ == '__main__':
    run_pipeline()
