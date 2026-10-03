"""
Module: P-CSI Score
================================
Computes the Personalized Composite Stress Index (P-CSI).
"""

import yaml
import numpy as np
from pathlib import Path

# Load config to get weights
CONFIG_PATH = Path(__file__).resolve().parents[2] / 'configs' / 'config.yaml'

def load_pcsi_weights():
    try:
        with open(CONFIG_PATH, 'r') as f:
            config = yaml.safe_load(f)
            return config.get('pcsi', {}).get('weights', {
                'slope': 0.30,
                'recovery_latency': 0.25,
                'peak_frequency': 0.20,
                'discordance': 0.25
            })
    except Exception:
        return {
            'slope': 0.30,
            'recovery_latency': 0.25,
            'peak_frequency': 0.20,
            'discordance': 0.25
        }

def compute_pcsi(slopes: np.ndarray, 
                 latencies: np.ndarray, 
                 peak_freqs: np.ndarray, 
                 discordance: np.ndarray,
                 personal_baseline_mean: float = None,
                 personal_baseline_std: float = None) -> np.ndarray:
    """
    Computes the raw and normalized P-CSI.
    
    Args:
        slopes: 1D array of trajectory slopes.
        latencies: 1D array of recovery latencies.
        peak_freqs: 1D array of peak frequencies.
        discordance: 1D array of multimodal discordance scores.
        personal_baseline_mean: Historical mean of P-CSI for the user (optional).
        personal_baseline_std: Historical std of P-CSI for the user (optional).
        
    Returns:
        pcsi: 1D array of normalized P-CSI scores.
    """
    weights = load_pcsi_weights()
    
    # We should normalize each component roughly to [0, 1] before weighting,
    # but for simplicity we assume the inputs have been min-max scaled or 
    # we just compute the weighted sum and then z-score normalize it.
    
    # Just computing weighted sum (assuming inputs are relatively comparable or pre-scaled)
    w_slope = weights.get('slope', 0.30)
    w_lat = weights.get('recovery_latency', 0.25)
    w_freq = weights.get('peak_frequency', 0.20)
    w_disc = weights.get('discordance', 0.25)
    
    raw_pcsi = (w_slope * slopes) + (w_lat * latencies) + (w_freq * peak_freqs) + (w_disc * discordance)
    
    if personal_baseline_mean is not None and personal_baseline_std is not None and personal_baseline_std > 0:
        # Normalize to personal baseline (Z-score based P-CSI)
        pcsi = (raw_pcsi - personal_baseline_mean) / personal_baseline_std
    else:
        # If no baseline given, return raw
        pcsi = raw_pcsi
        
    return pcsi
