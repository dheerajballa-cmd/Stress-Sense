"""
Module: Trajectory Features
================================
Extracts temporal features from stress prediction trajectories for P-CSI calculation.
"""

import numpy as np
from scipy import stats

def compute_slope(trajectory: np.ndarray, window_size: int = 5) -> np.ndarray:
    """
    Computes the rolling slope of a trajectory using linear regression.
    
    Args:
        trajectory: 1D array of stress levels or probabilities.
        window_size: Number of recent timesteps to calculate the slope over.
        
    Returns:
        1D array of slopes (same length as trajectory). Early steps pad with 0.
    """
    n = len(trajectory)
    slopes = np.zeros(n)
    
    if n < 2:
        return slopes

    for i in range(1, n):
        # Determine start of the window
        start_idx = max(0, i - window_size + 1)
        window = trajectory[start_idx:i+1]
        
        if len(window) > 1:
            t = np.arange(len(window))
            slope, _, _, _, _ = stats.linregress(t, window)
            slopes[i] = slope
            
    return slopes

def compute_recovery_latency(trajectory: np.ndarray, baseline: float = 0.0, threshold: float = 0.5) -> np.ndarray:
    """
    Measures the recovery latency: time steps taken since the last peak above threshold
    until it returns below baseline.
    
    Args:
        trajectory: 1D array of stress levels.
        baseline: The personal baseline level of stress.
        threshold: The level considered a "spike" or "peak".
        
    Returns:
        1D array of recovery latencies. At each timestep, it is the number of steps 
        it has remained above baseline since dropping from a peak. Returns 0 if 
        currently below baseline or if no peak was hit yet.
    """
    n = len(trajectory)
    latencies = np.zeros(n)
    
    in_spike = False
    time_above_baseline = 0
    
    for i in range(n):
        val = trajectory[i]
        
        if val > threshold:
            in_spike = True
            
        if val > baseline:
            if in_spike:
                time_above_baseline += 1
                latencies[i] = time_above_baseline
        else:
            in_spike = False
            time_above_baseline = 0
            
    return latencies

def compute_peak_frequency(trajectory: np.ndarray, threshold: float = 0.5, window_size: int = 10) -> np.ndarray:
    """
    Computes the rolling frequency of stress peaks over a window.
    A peak is counted when the trajectory crosses the threshold from below.
    
    Args:
        trajectory: 1D array of stress levels.
        threshold: The level to cross to count as a peak.
        window_size: The window over which to count peaks.
        
    Returns:
        1D array of peak counts in the trailing window_size.
    """
    n = len(trajectory)
    peak_counts = np.zeros(n)
    
    # Identify threshold crossings
    crossings = np.zeros(n)
    for i in range(1, n):
        if trajectory[i-1] < threshold and trajectory[i] >= threshold:
            crossings[i] = 1
            
    # Rolling sum of crossings
    for i in range(n):
        start_idx = max(0, i - window_size + 1)
        peak_counts[i] = np.sum(crossings[start_idx:i+1])
        
    return peak_counts
