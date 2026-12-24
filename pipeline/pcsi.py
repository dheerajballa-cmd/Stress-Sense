"""
P-CSI (Predictive Cognitive Stress Index) Module
=================================================
Computes P-CSI from forecast probability trajectory.

P-CSI components (from paper):
- S_t: Slope of forecast trajectory (last 5 values)
- R_t: Consecutive steps above threshold (p̂ > 0.5)
- N_t: Upward crossings of threshold (last 10 steps)
- D_t: Discordance score (from feature extraction)

P-CSI_raw = 0.30·S_t + 0.25·R_t + 0.20·N_t + 0.25·D_t

P-CSI (standardized) = (P-CSI_raw - μ_u) / σ_u

Usage:
    from pipeline.pcsi import PCSICalculator
    
    calculator = PCSICalculator()
    
    # Add forecast probabilities over time
    for forecast_prob in probabilities:
        pcsi_raw, pcsi_std = calculator.add_forecast(
            forecast_prob=forecast_prob,
            discordance=discordance_score
        )
    
    print(f"P-CSI raw: {pcsi_raw:.2f}")
    print(f"P-CSI standardized: {pcsi_std:.2f}")
"""

import numpy as np
from typing import Optional, Tuple, Dict, List
from collections import deque


class PCSICalculator:
    """
    Computes Predictive Cognitive Stress Index from forecast trajectory.
    
    Maintains rolling buffers for slope, run length, and crossing detection.
    """
    
    def __init__(self, 
                 buffer_size: int = 10,
                 slope_window: int = 5,
                 threshold: float = 0.5,
                 weights: Optional[Dict[str, float]] = None):
        """
        Initialize P-CSI calculator.
        
        Args:
            buffer_size: Number of forecast values to retain (default: 10)
            slope_window: Window for slope calculation (default: 5)
            threshold: Threshold for run detection (default: 0.5)
            weights: Component weights {S_t, R_t, N_t, D_t}
                    Default: {0.30, 0.25, 0.20, 0.25}
        """
        self.buffer_size = buffer_size
        self.slope_window = min(slope_window, buffer_size)
        self.threshold = threshold
        
        # Component weights (must sum to 1.0)
        if weights is None:
            self.weights = {
                'S_t': 0.30,  # Slope
                'R_t': 0.25,  # Run length
                'N_t': 0.20,  # Crossings
                'D_t': 0.25   # Discordance
            }
        else:
            self.weights = weights
        
        # Validate weights
        weight_sum = sum(self.weights.values())
        if not np.isclose(weight_sum, 1.0):
            raise ValueError(f"Weights must sum to 1.0, got {weight_sum}")
        
        # Rolling buffers
        self.forecast_buffer: deque = deque(maxlen=buffer_size)
        
        # Per-subject standardization statistics
        self.pcsi_raw_history: List[float] = []
        self.mean_raw: Optional[float] = None
        self.std_raw: Optional[float] = None
        
        # State tracking
        self.consecutive_above_threshold = 0
        self.total_forecasts = 0
    
    def add_forecast(self, forecast_prob: float, 
                    discordance: float = 0.5) -> Tuple[float, Optional[float]]:
        """
        Add a new forecast probability and compute updated P-CSI.
        
        Args:
            forecast_prob: Forecast probability p̂_t ∈ [0, 1]
            discordance: Discordance score D_t ∈ [0, 1]
            
        Returns:
            Tuple of (P-CSI_raw, P-CSI_standardized)
            - P-CSI_raw: Raw P-CSI score (unnormalized)
            - P-CSI_standardized: Standardized P-CSI (None until history exists)
        """
        # Add to buffer
        self.forecast_buffer.append(forecast_prob)
        self.total_forecasts += 1
        
        # Update consecutive run length
        if forecast_prob > self.threshold:
            self.consecutive_above_threshold += 1
        else:
            self.consecutive_above_threshold = 0
        
        # Compute components
        S_t = self._compute_slope()
        R_t = self._compute_run_length()
        N_t = self._compute_crossings()
        D_t = discordance
        
        # Compute raw P-CSI
        pcsi_raw = (self.weights['S_t'] * S_t +
                   self.weights['R_t'] * R_t +
                   self.weights['N_t'] * N_t +
                   self.weights['D_t'] * D_t)
        
        # Store for standardization
        self.pcsi_raw_history.append(pcsi_raw)
        
        # Compute standardized P-CSI if we have enough history
        pcsi_std = self._standardize(pcsi_raw)
        
        return pcsi_raw, pcsi_std
    
    def _compute_slope(self) -> float:
        """
        Compute S_t: Slope of linear regression over last N forecast values.
        
        Returns:
            Normalized slope in [0, 1]
        """
        if len(self.forecast_buffer) < 2:
            return 0.0
        
        # Use last slope_window values or all if fewer
        window = min(self.slope_window, len(self.forecast_buffer))
        values = np.array(list(self.forecast_buffer)[-window:])
        
        # Linear regression
        time_points = np.arange(len(values))
        slope, _ = np.polyfit(time_points, values, deg=1)
        
        # Normalize to [0, 1]
        # Slope range: [-1, 1] (steepest decline to steepest increase)
        # Map to [0, 1]: (slope + 1) / 2
        normalized_slope = (slope + 1.0) / 2.0
        normalized_slope = np.clip(normalized_slope, 0.0, 1.0)
        
        return float(normalized_slope)
    
    def _compute_run_length(self) -> float:
        """
        Compute R_t: Consecutive steps forecast has stayed above threshold.
        
        Returns:
            Normalized run length in [0, 1]
        """
        # Normalize by buffer size (max possible run length)
        normalized_run = self.consecutive_above_threshold / self.buffer_size
        normalized_run = min(normalized_run, 1.0)
        
        return float(normalized_run)
    
    def _compute_crossings(self) -> float:
        """
        Compute N_t: Number of upward crossings of threshold in buffer.
        
        An upward crossing occurs when p̂_t-1 <= threshold and p̂_t > threshold.
        
        Returns:
            Normalized crossing count in [0, 1]
        """
        if len(self.forecast_buffer) < 2:
            return 0.0
        
        # Detect upward crossings
        values = np.array(self.forecast_buffer)
        crossings = 0
        
        for i in range(1, len(values)):
            if values[i-1] <= self.threshold and values[i] > self.threshold:
                crossings += 1
        
        # Normalize by max possible crossings (buffer_size - 1)
        max_crossings = max(len(values) - 1, 1)
        normalized_crossings = crossings / max_crossings
        
        return float(normalized_crossings)
    
    def _standardize(self, pcsi_raw: float) -> Optional[float]:
        """
        Standardize P-CSI using per-subject statistics.
        
        P-CSI_std = (P-CSI_raw - μ) / σ
        
        Args:
            pcsi_raw: Raw P-CSI score
            
        Returns:
            Standardized P-CSI or None if insufficient history
        """
        # Need at least 10 samples for meaningful statistics
        if len(self.pcsi_raw_history) < 10:
            return None
        
        # Update statistics
        self.mean_raw = np.mean(self.pcsi_raw_history)
        self.std_raw = np.std(self.pcsi_raw_history)
        
        # Avoid division by zero
        if self.std_raw < 1e-6:
            return 0.0
        
        # Standardize
        pcsi_std = (pcsi_raw - self.mean_raw) / self.std_raw
        
        return float(pcsi_std)
    
    def get_current_pcsi(self) -> Tuple[Optional[float], Optional[float]]:
        """
        Get most recent P-CSI values.
        
        Returns:
            Tuple of (P-CSI_raw, P-CSI_standardized)
        """
        if not self.pcsi_raw_history:
            return None, None
        
        pcsi_raw = self.pcsi_raw_history[-1]
        pcsi_std = self._standardize(pcsi_raw)
        
        return pcsi_raw, pcsi_std
    
    def get_components(self) -> Dict[str, float]:
        """
        Get current P-CSI component values.
        
        Returns:
            Dictionary with S_t, R_t, N_t values
        """
        return {
            'S_t': self._compute_slope(),
            'R_t': self._compute_run_length(),
            'N_t': self._compute_crossings(),
            'consecutive_steps': self.consecutive_above_threshold,
            'buffer_size': len(self.forecast_buffer)
        }
    
    def get_stats(self) -> Dict[str, any]:
        """Get calculator statistics."""
        return {
            'total_forecasts': self.total_forecasts,
            'buffer_size': len(self.forecast_buffer),
            'history_size': len(self.pcsi_raw_history),
            'mean_raw': self.mean_raw,
            'std_raw': self.std_raw,
            'has_standardized': self.mean_raw is not None,
            'weights': self.weights
        }
    
    def reset(self):
        """Reset calculator state."""
        self.forecast_buffer.clear()
        self.pcsi_raw_history.clear()
        self.mean_raw = None
        self.std_raw = None
        self.consecutive_above_threshold = 0
        self.total_forecasts = 0


class PerSubjectPCSI:
    """
    Maintains separate P-CSI calculators for multiple subjects.
    
    Each subject has independent forecast history and standardization.
    """
    
    def __init__(self, **kwargs):
        """
        Initialize per-subject P-CSI calculator.
        
        Args:
            **kwargs: Arguments passed to PCSICalculator constructor
        """
        self.kwargs = kwargs
        self.calculators: Dict[str, PCSICalculator] = {}
    
    def add_forecast(self, subject_id: str, forecast_prob: float,
                    discordance: float = 0.5) -> Tuple[float, Optional[float]]:
        """
        Add forecast for specific subject.
        
        Args:
            subject_id: Subject identifier
            forecast_prob: Forecast probability
            discordance: Discordance score
            
        Returns:
            Tuple of (P-CSI_raw, P-CSI_standardized) for this subject
        """
        # Create calculator for this subject if needed
        if subject_id not in self.calculators:
            self.calculators[subject_id] = PCSICalculator(**self.kwargs)
        
        return self.calculators[subject_id].add_forecast(forecast_prob, discordance)
    
    def get_calculator(self, subject_id: str) -> Optional[PCSICalculator]:
        """Get calculator for specific subject."""
        return self.calculators.get(subject_id)
    
    def get_all_stats(self) -> Dict[str, Dict[str, any]]:
        """Get statistics for all subjects."""
        return {
            subject_id: calc.get_stats()
            for subject_id, calc in self.calculators.items()
        }
    
    def reset(self, subject_id: Optional[str] = None):
        """
        Reset calculator(s).
        
        Args:
            subject_id: If provided, reset only this subject's calculator.
                       If None, reset all calculators.
        """
        if subject_id is not None:
            if subject_id in self.calculators:
                self.calculators[subject_id].reset()
        else:
            for calc in self.calculators.values():
                calc.reset()


if __name__ == '__main__':
    # Demo usage
    print("P-CSI Calculator Demo")
    print("=" * 60)
    
    # Create calculator
    calculator = PCSICalculator(
        buffer_size=10,
        slope_window=5,
        threshold=0.5
    )
    
    print(f"Configuration:")
    print(f"  Buffer size: {calculator.buffer_size}")
    print(f"  Slope window: {calculator.slope_window}")
    print(f"  Threshold: {calculator.threshold}")
    print(f"  Weights: {calculator.weights}")
    print()
    
    # Simulate forecast trajectory with increasing stress
    print("Simulating forecast trajectory (increasing stress):")
    
    # Phase 1: Baseline (low forecast)
    baseline_probs = [0.2, 0.25, 0.22, 0.28, 0.24]
    
    # Phase 2: Rising stress (upward trend, crossing threshold)
    rising_probs = [0.35, 0.48, 0.55, 0.62, 0.68]
    
    # Phase 3: High stress (sustained above threshold)
    high_probs = [0.72, 0.75, 0.78, 0.74, 0.76]
    
    all_probs = baseline_probs + rising_probs + high_probs
    discordance_scores = [0.3] * 5 + [0.5] * 5 + [0.6] * 5  # Increasing discordance
    
    for i, (forecast_prob, discordance) in enumerate(zip(all_probs, discordance_scores)):
        pcsi_raw, pcsi_std = calculator.add_forecast(forecast_prob, discordance)
        
        components = calculator.get_components()
        
        if i in [0, 4, 9, 14]:  # Print at phase transitions
            print(f"\nStep {i+1}:")
            print(f"  Forecast prob: {forecast_prob:.3f}")
            print(f"  Discordance: {discordance:.3f}")
            print(f"  Components: S_t={components['S_t']:.3f}, " +
                  f"R_t={components['R_t']:.3f}, N_t={components['N_t']:.3f}")
            print(f"  P-CSI raw: {pcsi_raw:.3f}")
            if pcsi_std is not None:
                print(f"  P-CSI std: {pcsi_std:.3f}")
            else:
                print(f"  P-CSI std: (waiting for history)")
    
    # Final stats
    print(f"\n" + "=" * 60)
    print("Final Statistics:")
    stats = calculator.get_stats()
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    # Demo per-subject calculator
    print(f"\n" + "=" * 60)
    print("Per-Subject P-CSI Demo")
    print("=" * 60)
    
    multi_pcsi = PerSubjectPCSI(buffer_size=10)
    
    # Simulate two subjects with different stress patterns
    for i in range(15):
        # Subject 1: Increasing stress
        prob_s1 = 0.2 + i * 0.04
        _, pcsi_s1 = multi_pcsi.add_forecast('S01', prob_s1, 0.3)
        
        # Subject 2: Stable baseline
        prob_s2 = 0.3 + np.random.normal(0, 0.05)
        _, pcsi_s2 = multi_pcsi.add_forecast('S02', prob_s2, 0.2)
    
    print(f"\nFinal stats per subject:")
    for subject_id, stats in multi_pcsi.get_all_stats().items():
        print(f"\n{subject_id}:")
        print(f"  Forecasts: {stats['total_forecasts']}")
        print(f"  Mean raw: {stats['mean_raw']:.3f}" if stats['mean_raw'] else "  Mean raw: None")
        print(f"  Std raw: {stats['std_raw']:.3f}" if stats['std_raw'] else "  Std raw: None")
