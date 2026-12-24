"""
Feature Extraction Module
==========================
Extracts 22-dimensional feature vector from a 5-record window.

Feature groups:
- GSR features (7): Statistical and signal processing features
- HRV features (8): Heart rate variability and autonomic balance
- Temperature features (5): Thermal response indicators
- Discordance score (1): Signal stability metric
- Stress-type code (1): Categorical stress indicator

Usage:
    from pipeline.feature_extractor import FeatureExtractor
    
    extractor = FeatureExtractor()
    features = extractor.extract(window)
    
    # Returns 22-element dictionary with feature names as keys
"""

import numpy as np
from typing import Dict, List, Any, Optional
from scipy import signal as scipy_signal


class FeatureExtractor:
    """Extracts 22-dimensional feature vector from sensor windows."""
    
    # Feature indices for structured output
    FEATURE_NAMES = [
        # GSR features (7)
        'gsr_mean', 'gsr_std', 'gsr_slope', 'gsr_range',
        'gsr_filtered_mean', 'gsr_residual_mean', 'gsr_peak_count',
        
        # HRV features (8)
        'bpm_mean', 'bpm_slope', 'rmssd_mean', 'rmssd_std', 'rmssd_trend',
        'sdnn_mean', 'pnn50_mean', 'autonomic_index',
        
        # Temperature features (5)
        'temp_mean', 'temp_std', 'temp_slope', 'temp_range',
        'temp_deviation',
        
        # Discordance score (1)
        'discordance',
        
        # Stress-type code (1)
        'stress_type'
    ]
    
    def __init__(self, subject_baseline_temp: float = 32.5):
        """
        Initialize feature extractor.
        
        Args:
            subject_baseline_temp: Subject's baseline skin temperature (°C)
                                  Used for deviation calculation
        """
        self.subject_baseline_temp = subject_baseline_temp
        self.feature_count = len(self.FEATURE_NAMES)
    
    def extract(self, window: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Extract complete 22-dimensional feature vector from window.
        
        Args:
            window: List of 5 records with keys:
                   timestamp_ms, GSR, BPM, RR_interval, skin_temp,
                   SDNN, RMSSD, pNN50 (from HRV calculator)
        
        Returns:
            Dictionary with 22 features (all float values)
        """
        if len(window) != 5:
            raise ValueError(f"Window must contain exactly 5 records, got {len(window)}")
        
        # Extract sensor arrays
        gsr = np.array([r['GSR'] for r in window])
        bpm = np.array([r['BPM'] for r in window])
        temp = np.array([r['skin_temp'] for r in window])
        
        # Extract HRV metrics (may be None if incomplete)
        rmssd = np.array([r.get('RMSSD') if r.get('RMSSD') is not None else np.nan for r in window], dtype=float)
        sdnn = np.array([r.get('SDNN') if r.get('SDNN') is not None else np.nan for r in window], dtype=float)
        pnn50 = np.array([r.get('pNN50') if r.get('pNN50') is not None else np.nan for r in window], dtype=float)
        
        # Extract features by group
        gsr_features = self._extract_gsr_features(gsr)
        hrv_features = self._extract_hrv_features(bpm, rmssd, sdnn, pnn50)
        temp_features = self._extract_temp_features(temp)
        discordance = self._compute_discordance(bpm, gsr, temp)
        stress_type = self._compute_stress_type(bpm, gsr, temp)
        
        # Combine into single dictionary
        features = {}
        features.update(gsr_features)
        features.update(hrv_features)
        features.update(temp_features)
        features['discordance'] = discordance
        features['stress_type'] = stress_type
        
        return features
    
    def _extract_gsr_features(self, gsr: np.ndarray) -> Dict[str, float]:
        """
        Extract 7 GSR features.
        
        Features:
        1. Mean GSR
        2. Standard deviation
        3. Linear slope (trend)
        4. Range (max - min)
        5. Filtered mean (after smoothing)
        6. Residual mean (noise level)
        7. Peak count
        
        Args:
            gsr: Array of 5 GSR values (μS)
            
        Returns:
            Dictionary with 7 GSR features
        """
        # Basic statistics
        gsr_mean = float(np.mean(gsr))
        gsr_std = float(np.std(gsr))
        gsr_range = float(np.max(gsr) - np.min(gsr))
        
        # Linear trend (slope)
        time_points = np.arange(len(gsr))
        slope, _ = np.polyfit(time_points, gsr, deg=1)
        gsr_slope = float(slope)
        
        # Filtered signal (simple moving average smoothing)
        # For 5 points, use window=3
        gsr_filtered = self._smooth_signal(gsr, window=3)
        gsr_filtered_mean = float(np.mean(gsr_filtered))
        
        # Residual (original - filtered = noise level)
        residual = gsr - gsr_filtered
        gsr_residual_mean = float(np.mean(np.abs(residual)))
        
        # Peak count (local maxima)
        # For short window, count points higher than both neighbors
        peak_count = 0
        for i in range(1, len(gsr) - 1):
            if gsr[i] > gsr[i-1] and gsr[i] > gsr[i+1]:
                peak_count += 1
        gsr_peak_count = float(peak_count)
        
        return {
            'gsr_mean': gsr_mean,
            'gsr_std': gsr_std,
            'gsr_slope': gsr_slope,
            'gsr_range': gsr_range,
            'gsr_filtered_mean': gsr_filtered_mean,
            'gsr_residual_mean': gsr_residual_mean,
            'gsr_peak_count': gsr_peak_count
        }
    
    def _extract_hrv_features(self, bpm: np.ndarray, rmssd: np.ndarray,
                             sdnn: np.ndarray, pnn50: np.ndarray) -> Dict[str, float]:
        """
        Extract 8 HRV features.
        
        Features:
        1. Mean BPM
        2. BPM slope (trend)
        3. RMSSD mean
        4. RMSSD std
        5. RMSSD trend (slope)
        6. SDNN mean
        7. pNN50 mean
        8. Autonomic index (pNN50 / BPM ratio)
        
        Args:
            bpm: Array of 5 BPM values
            rmssd: Array of 5 RMSSD values (may contain NaN)
            sdnn: Array of 5 SDNN values (may contain NaN)
            pnn50: Array of 5 pNN50 values (may contain NaN)
            
        Returns:
            Dictionary with 8 HRV features
        """
        # BPM features
        bpm_mean = float(np.mean(bpm))
        time_points = np.arange(len(bpm))
        bpm_slope, _ = np.polyfit(time_points, bpm, deg=1)
        bpm_slope = float(bpm_slope)
        
        # RMSSD features (handle NaN gracefully)
        rmssd_valid = rmssd[~np.isnan(rmssd)]
        if len(rmssd_valid) > 0:
            rmssd_mean = float(np.mean(rmssd_valid))
            rmssd_std = float(np.std(rmssd_valid)) if len(rmssd_valid) > 1 else 0.0
            
            if len(rmssd_valid) >= 2:
                time_valid = np.arange(len(rmssd_valid))
                rmssd_trend, _ = np.polyfit(time_valid, rmssd_valid, deg=1)
                rmssd_trend = float(rmssd_trend)
            else:
                rmssd_trend = 0.0
        else:
            rmssd_mean = 0.0
            rmssd_std = 0.0
            rmssd_trend = 0.0
        
        # SDNN mean
        sdnn_valid = sdnn[~np.isnan(sdnn)]
        sdnn_mean = float(np.mean(sdnn_valid)) if len(sdnn_valid) > 0 else 0.0
        
        # pNN50 mean
        pnn50_valid = pnn50[~np.isnan(pnn50)]
        pnn50_mean = float(np.mean(pnn50_valid)) if len(pnn50_valid) > 0 else 0.0
        
        # Autonomic index (parasympathetic vs sympathetic balance)
        # pNN50 / BPM: higher = more parasympathetic activity
        autonomic_index = pnn50_mean / max(bpm_mean, 1.0)  # Avoid division by zero
        autonomic_index = float(autonomic_index)
        
        return {
            'bpm_mean': bpm_mean,
            'bpm_slope': bpm_slope,
            'rmssd_mean': rmssd_mean,
            'rmssd_std': rmssd_std,
            'rmssd_trend': rmssd_trend,
            'sdnn_mean': sdnn_mean,
            'pnn50_mean': pnn50_mean,
            'autonomic_index': autonomic_index
        }
    
    def _extract_temp_features(self, temp: np.ndarray) -> Dict[str, float]:
        """
        Extract 5 temperature features.
        
        Features:
        1. Mean temperature
        2. Standard deviation
        3. Linear slope (trend)
        4. Range (max - min)
        5. Deviation from subject baseline
        
        Args:
            temp: Array of 5 skin temperature values (°C)
            
        Returns:
            Dictionary with 5 temperature features
        """
        # Basic statistics
        temp_mean = float(np.mean(temp))
        temp_std = float(np.std(temp))
        temp_range = float(np.max(temp) - np.min(temp))
        
        # Linear trend
        time_points = np.arange(len(temp))
        temp_slope, _ = np.polyfit(time_points, temp, deg=1)
        temp_slope = float(temp_slope)
        
        # Deviation from baseline
        temp_deviation = temp_mean - self.subject_baseline_temp
        temp_deviation = float(temp_deviation)
        
        return {
            'temp_mean': temp_mean,
            'temp_std': temp_std,
            'temp_slope': temp_slope,
            'temp_range': temp_range,
            'temp_deviation': temp_deviation
        }
    
    def _compute_discordance(self, bpm: np.ndarray, gsr: np.ndarray,
                            temp: np.ndarray) -> float:
        """
        Compute discordance score D_t (Equation 4.1).
        
        D_t = 1 - max(n+, n-) / 3
        
        Where:
        - n+ = count of signals increasing
        - n- = count of signals decreasing
        - Flat signals (abs change < threshold) contribute 0.5 to both
        
        Args:
            bpm: Array of 5 BPM values
            gsr: Array of 5 GSR values
            temp: Array of 5 temperature values
            
        Returns:
            Discordance score in [0, 1]
            - 0.5: All signals flat (maximum discordance)
            - 0.0: All signals moving in same direction (no discordance)
            - 1.0: Signals moving in opposite directions (theoretical max)
        """
        # Compute trends for each signal
        def get_trend(signal: np.ndarray, threshold: float = 0.01) -> float:
            """Return +1 for increasing, -1 for decreasing, 0 for flat."""
            slope, _ = np.polyfit(np.arange(len(signal)), signal, deg=1)
            if abs(slope) < threshold:
                return 0.0
            return 1.0 if slope > 0 else -1.0
        
        bpm_trend = get_trend(bpm)
        gsr_trend = get_trend(gsr)
        temp_trend = get_trend(temp)
        
        # Count increasing and decreasing signals
        trends = [bpm_trend, gsr_trend, temp_trend]
        n_plus = sum(1 for t in trends if t > 0)
        n_minus = sum(1 for t in trends if t < 0)
        n_flat = sum(1 for t in trends if t == 0)
        
        # Flat signals contribute 0.5 to both counts
        n_plus += 0.5 * n_flat
        n_minus += 0.5 * n_flat
        
        # Compute discordance
        discordance = 1.0 - max(n_plus, n_minus) / 3.0
        
        return float(discordance)
    
    def _compute_stress_type(self, bpm: np.ndarray, gsr: np.ndarray,
                            temp: np.ndarray) -> int:
        """
        Compute stress-type code c_t ∈ {0, 1, 2}.
        
        Categories:
        - 0: No stress / baseline
        - 1: Cognitive stress (high GSR, moderate BPM increase)
        - 2: Physical stress (high BPM, high temp)
        
        Simple heuristic (can be refined):
        - If BPM and temp both high: physical (2)
        - Else if GSR high: cognitive (1)
        - Else: baseline (0)
        
        Args:
            bpm: Array of 5 BPM values
            gsr: Array of 5 GSR values
            temp: Array of 5 temperature values
            
        Returns:
            Stress type code: 0, 1, or 2
        """
        # Compute mean values
        bpm_mean = np.mean(bpm)
        gsr_mean = np.mean(gsr)
        temp_mean = np.mean(temp)
        
        # Simple thresholds (can be calibrated per subject)
        BPM_HIGH = 85
        GSR_HIGH = 7.0
        TEMP_HIGH = 33.5
        
        # Classification logic
        if bpm_mean > BPM_HIGH and temp_mean > TEMP_HIGH:
            return 2  # Physical stress
        elif gsr_mean > GSR_HIGH:
            return 1  # Cognitive stress
        else:
            return 0  # Baseline
    
    def _smooth_signal(self, signal: np.ndarray, window: int = 3) -> np.ndarray:
        """
        Apply simple moving average smoothing.
        
        Args:
            signal: Input signal
            window: Smoothing window size
            
        Returns:
            Smoothed signal (same length as input)
        """
        if window > len(signal):
            window = len(signal)
        
        # Pad signal for edge handling
        pad_width = window // 2
        signal_padded = np.pad(signal, pad_width, mode='edge')
        
        # Convolve with uniform kernel
        kernel = np.ones(window) / window
        smoothed = np.convolve(signal_padded, kernel, mode='same')
        
        # Remove padding
        return smoothed[pad_width:pad_width + len(signal)]
    
    def to_array(self, features: Dict[str, float]) -> np.ndarray:
        """
        Convert feature dictionary to ordered array.
        
        Args:
            features: Dictionary with 22 features
            
        Returns:
            Array of shape (22,) with features in fixed order
        """
        return np.array([features[name] for name in self.FEATURE_NAMES])
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names in order."""
        return self.FEATURE_NAMES.copy()


if __name__ == '__main__':
    # Demo usage
    print("Feature Extractor Demo")
    print("=" * 60)
    
    # Create sample window (5 records)
    window = [
        {'timestamp_ms': 0, 'GSR': 5.2, 'BPM': 72, 'RR_interval': 833, 'skin_temp': 32.5,
         'SDNN': 45.0, 'RMSSD': 38.0, 'pNN50': 15.0},
        {'timestamp_ms': 15000, 'GSR': 5.5, 'BPM': 74, 'RR_interval': 810, 'skin_temp': 32.6,
         'SDNN': 46.0, 'RMSSD': 39.0, 'pNN50': 16.0},
        {'timestamp_ms': 30000, 'GSR': 5.8, 'BPM': 76, 'RR_interval': 789, 'skin_temp': 32.7,
         'SDNN': 47.0, 'RMSSD': 40.0, 'pNN50': 17.0},
        {'timestamp_ms': 45000, 'GSR': 6.2, 'BPM': 78, 'RR_interval': 769, 'skin_temp': 32.8,
         'SDNN': 48.0, 'RMSSD': 41.0, 'pNN50': 18.0},
        {'timestamp_ms': 60000, 'GSR': 6.5, 'BPM': 80, 'RR_interval': 750, 'skin_temp': 32.9,
         'SDNN': 49.0, 'RMSSD': 42.0, 'pNN50': 19.0},
    ]
    
    # Extract features
    extractor = FeatureExtractor(subject_baseline_temp=32.5)
    features = extractor.extract(window)
    
    print(f"\nExtracted {len(features)} features:")
    print()
    
    # Print by group
    print("GSR Features (7):")
    for name in extractor.FEATURE_NAMES[:7]:
        print(f"  {name:20s}: {features[name]:8.4f}")
    
    print("\nHRV Features (8):")
    for name in extractor.FEATURE_NAMES[7:15]:
        print(f"  {name:20s}: {features[name]:8.4f}")
    
    print("\nTemperature Features (5):")
    for name in extractor.FEATURE_NAMES[15:20]:
        print(f"  {name:20s}: {features[name]:8.4f}")
    
    print("\nMeta Features (2):")
    for name in extractor.FEATURE_NAMES[20:22]:
        print(f"  {name:20s}: {features[name]:8.4f}")
    
    # Convert to array
    feature_array = extractor.to_array(features)
    print(f"\nFeature array shape: {feature_array.shape}")
    print(f"All finite: {np.all(np.isfinite(feature_array))}")
