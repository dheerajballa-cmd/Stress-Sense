"""
Module: Multimodal Discordance
================================
Calculates the Multimodal Discordance Score to capture diverging activation
across different physiological signals (GSR, HRV, Temp).
"""

import numpy as np
import pandas as pd

def compute_discordance(gsr: np.ndarray, hrv: np.ndarray, temp: np.ndarray, window_size: int = 10) -> np.ndarray:
    """
    Computes the Multimodal Discordance Score using rolling variance of z-scores.
    High variance = high discordance (e.g., GSR spikes but HRV stays flat).
    
    Args:
        gsr: 1D array of GSR feature values (e.g., phasic mean).
        hrv: 1D array of HRV feature values (e.g., inverse of RMSSD, or RMSSD trend inverted).
        temp: 1D array of Temp feature values (e.g., delta from baseline).
        window_size: Number of steps for rolling z-score.
        
    Returns:
        1D array of discordance scores.
    """
    # Create DataFrame for rolling operations
    df = pd.DataFrame({'gsr': gsr, 'hrv': hrv, 'temp': temp})
    
    # Compute rolling mean and std
    rolling_mean = df.rolling(window=window_size, min_periods=1).mean()
    rolling_std = df.rolling(window=window_size, min_periods=1).std()
    
    # Fill tiny std with 1e-6 to avoid div/0
    rolling_std = rolling_std.replace(0, 1e-6).fillna(1e-6)
    
    # Compute z-scores
    z_scores = (df - rolling_mean) / rolling_std
    
    # The discordance is the variance of the 3 z-scores at each timestep
    # We use ddof=0 for population variance across the 3 modalities
    discordance = z_scores.var(axis=1, ddof=0).values
    
    return discordance
