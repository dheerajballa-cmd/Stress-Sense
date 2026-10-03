"""
Validation Script: P-CSI Formulation
====================================
Simulates multi-modal stress trajectories and validates the P-CSI scoring
system against simulated clinician ratings.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from src.pcsi.trajectory_features import compute_slope, compute_recovery_latency, compute_peak_frequency
from src.pcsi.discordance import compute_discordance
from src.pcsi.pcsi_score import compute_pcsi

def generate_synthetic_trajectory(n_steps=100, stress_type='normal'):
    """
    Generates synthetic probabilities and physiological features based on stress type.
    """
    np.random.seed(np.random.randint(0, 10000))
    t = np.linspace(0, 10, n_steps)
    
    if stress_type == 'normal':
        # Low flat stress
        prob = np.clip(np.random.normal(0.2, 0.05, n_steps), 0, 1)
        gsr = np.random.normal(0, 0.5, n_steps)
        hrv = np.random.normal(0, 0.5, n_steps)
        temp = np.random.normal(0, 0.2, n_steps)
        clinician_score = 1 # Low
    elif stress_type == 'acute':
        # Single spike and recovery
        prob = np.clip(0.1 + 0.8 * np.exp(-((t - 5)**2) / 1.0) + np.random.normal(0, 0.05, n_steps), 0, 1)
        gsr = 1.0 * np.exp(-((t - 5)**2) / 1.0) + np.random.normal(0, 0.5, n_steps)
        hrv = -1.0 * np.exp(-((t - 5)**2) / 1.0) + np.random.normal(0, 0.5, n_steps)
        temp = 0.5 * np.exp(-((t - 5)**2) / 1.0) + np.random.normal(0, 0.2, n_steps)
        clinician_score = 2 # Medium/High acute
    elif stress_type == 'chronic':
        # Slowly rising, sustained high stress
        prob = np.clip(0.3 + 0.5 * (t / 10) + np.random.normal(0, 0.05, n_steps), 0, 1)
        gsr = 0.5 + 1.0 * (t / 10) + np.random.normal(0, 0.5, n_steps)
        hrv = -0.5 - 1.0 * (t / 10) + np.random.normal(0, 0.5, n_steps)
        temp = 0.2 + 0.5 * (t / 10) + np.random.normal(0, 0.2, n_steps)
        clinician_score = 3 # High chronic
    elif stress_type == 'discordant':
        # GSR high, but HRV and temp normal
        prob = np.clip(0.4 + 0.4 * np.exp(-((t - 5)**2) / 2.0) + np.random.normal(0, 0.05, n_steps), 0, 1)
        gsr = 2.0 * np.exp(-((t - 5)**2) / 2.0) + np.random.normal(0, 0.5, n_steps)
        hrv = np.random.normal(0, 0.5, n_steps) # Normal
        temp = np.random.normal(0, 0.2, n_steps) # Normal
        clinician_score = 2 # Borderline
    else:
        raise ValueError("Unknown stress_type")
        
    return prob, gsr, hrv, temp, clinician_score

def run_validation():
    print("==================================================")
    print("P-CSI Validation Simulation")
    print("==================================================")
    
    n_trajectories = 200
    types = ['normal', 'acute', 'chronic', 'discordant']
    
    all_pcsi_means = []
    all_clinician_scores = []
    all_pcsi_cats = []
    
    print(f"Generating {n_trajectories} synthetic trajectories...")
    
    for i in range(n_trajectories):
        s_type = np.random.choice(types)
        prob, gsr, hrv, temp, clin_score = generate_synthetic_trajectory(n_steps=60, stress_type=s_type)
        
        # Calculate features
        slopes = compute_slope(prob, window_size=5)
        latencies = compute_recovery_latency(prob, baseline=0.2, threshold=0.6)
        freqs = compute_peak_frequency(prob, threshold=0.5, window_size=10)
        discordance = compute_discordance(gsr, hrv, temp, window_size=10)
        
        # Calculate P-CSI (raw)
        pcsi = compute_pcsi(slopes, latencies, freqs, discordance)
        
        # We aggregate the score over the trajectory for evaluation
        # (e.g. taking the max or mean of the upper quartile)
        agg_pcsi = np.percentile(pcsi, 75)
        
        all_pcsi_means.append(agg_pcsi)
        all_clinician_scores.append(clin_score)
        
    # Convert P-CSI to categories (1, 2, 3) for Cohen's Kappa
    # We use simple percentiles to map continuous P-CSI to categories for the test
    p33 = np.percentile(all_pcsi_means, 33)
    p66 = np.percentile(all_pcsi_means, 66)
    
    for score in all_pcsi_means:
        if score < p33:
            all_pcsi_cats.append(1)
        elif score < p66:
            all_pcsi_cats.append(2)
        else:
            all_pcsi_cats.append(3)
            
    # Calculate Metrics
    spearman_rho, spearman_p = spearmanr(all_pcsi_means, all_clinician_scores)
    kappa = cohen_kappa_score(all_pcsi_cats, all_clinician_scores)
    
    print("\n[Results]")
    print(f"Spearman rho (Correlation): {spearman_rho:.3f} (p-val: {spearman_p:.3e})")
    print(f"Cohen's kappa (Agreement):  {kappa:.3f}")
    
    print("\n[Robustness Test: Missing HRV]")
    # Simulate HRV missing (array of zeros)
    prob, gsr, hrv, temp, clin_score = generate_synthetic_trajectory(n_steps=60, stress_type='acute')
    hrv_missing = np.zeros_like(hrv)
    discordance_missing = compute_discordance(gsr, hrv_missing, temp, window_size=10)
    slopes = compute_slope(prob)
    latencies = compute_recovery_latency(prob)
    freqs = compute_peak_frequency(prob)
    pcsi_missing = compute_pcsi(slopes, latencies, freqs, discordance_missing)
    print(f"P-CSI computed with missing HRV data successfully. Max Score: {np.max(pcsi_missing):.3f}")

if __name__ == '__main__':
    run_validation()
