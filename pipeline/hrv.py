"""
HRV (Heart Rate Variability) Computation Module
================================================
Computes HRV metrics from RR intervals with outlier rejection.

Metrics computed:
- SDNN: Standard deviation of NN intervals
- RMSSD: Root mean square of successive differences
- pNN50: Percentage of successive differences > 50ms
- NN50: Count of successive differences > 50ms
- beat_count: Number of valid beats in the window

References:
- Task Force of European Society of Cardiology (1996)
- Shaffer & Ginsberg (2017) - HRV fundamentals

Usage:
    from pipeline.hrv import HRVCalculator
    
    calculator = HRVCalculator(window_duration=60)  # 60 second window
    rr_intervals = [833, 810, 789, 769, 750, ...]
    
    metrics = calculator.compute(rr_intervals)
    print(f"SDNN: {metrics['SDNN']:.2f} ms")
    print(f"RMSSD: {metrics['RMSSD']:.2f} ms")
    print(f"pNN50: {metrics['pNN50']:.2f} %")
"""

import numpy as np
from typing import Dict, List, Optional, Tuple


class HRVCalculator:
    """Computes HRV metrics from RR intervals with outlier rejection."""
    
    # Outlier rejection thresholds
    RR_MIN = 300  # ms (200 BPM - physiological maximum)
    RR_MAX = 2000  # ms (30 BPM - physiological minimum)
    
    # Minimum samples for valid computation
    MIN_BEATS = 5  # Minimum beats for any HRV metric
    MIN_PAIRS = 4  # Minimum consecutive pairs for RMSSD
    
    def __init__(self, window_duration: int = 60, max_beats: int = 30):
        """
        Initialize HRV calculator.
        
        Args:
            window_duration: Window duration in seconds (default: 60s)
            max_beats: Maximum number of beats to retain (default: 30)
                      If more beats, use last N beats OR last window_duration seconds
        """
        self.window_duration = window_duration
        self.max_beats = max_beats
    
    def reject_outliers(self, rr_intervals: List[float]) -> Tuple[np.ndarray, int]:
        """
        Reject RR intervals outside physiological range.
        
        Removes ectopic beats and sensor noise:
        - RR < 300 ms (unrealistic fast beat)
        - RR > 2000 ms (unrealistic slow beat)
        
        Args:
            rr_intervals: List of RR intervals in milliseconds
            
        Returns:
            Tuple of (valid_intervals, rejected_count)
        """
        rr_array = np.array(rr_intervals, dtype=float)
        
        # Apply range filter
        valid_mask = (rr_array >= self.RR_MIN) & (rr_array <= self.RR_MAX)
        valid_intervals = rr_array[valid_mask]
        rejected_count = len(rr_array) - len(valid_intervals)
        
        return valid_intervals, rejected_count
    
    def compute_sdnn(self, nn_intervals: np.ndarray) -> Optional[float]:
        """
        Compute SDNN (Standard Deviation of NN intervals).
        
        SDNN reflects all cyclic components responsible for variability
        in the period of recording. Higher SDNN = greater variability.
        
        Args:
            nn_intervals: Array of normal-to-normal (NN) intervals in ms
            
        Returns:
            SDNN in milliseconds, or None if insufficient data
        """
        if len(nn_intervals) < self.MIN_BEATS:
            return None
        
        return float(np.std(nn_intervals, ddof=1))  # Sample standard deviation
    
    def compute_rmssd(self, nn_intervals: np.ndarray) -> Optional[float]:
        """
        Compute RMSSD (Root Mean Square of Successive Differences).
        
        RMSSD reflects parasympathetic (vagal) activity.
        Calculated as: sqrt(mean(diff^2))
        
        Args:
            nn_intervals: Array of NN intervals in ms
            
        Returns:
            RMSSD in milliseconds, or None if insufficient data
        """
        if len(nn_intervals) < self.MIN_BEATS:
            return None
        
        # Compute successive differences
        successive_diffs = np.diff(nn_intervals)
        
        if len(successive_diffs) < self.MIN_PAIRS:
            return None
        
        # Root mean square
        rmssd = np.sqrt(np.mean(successive_diffs ** 2))
        
        return float(rmssd)
    
    def compute_pnn50(self, nn_intervals: np.ndarray) -> Tuple[Optional[float], Optional[int]]:
        """
        Compute pNN50 and NN50.
        
        pNN50: Percentage of successive differences > 50ms
        NN50: Count of successive differences > 50ms
        
        Both reflect parasympathetic activity. Higher values indicate
        greater heart rate variability.
        
        Args:
            nn_intervals: Array of NN intervals in ms
            
        Returns:
            Tuple of (pNN50 as percentage, NN50 count), or (None, None) if insufficient data
        """
        if len(nn_intervals) < self.MIN_BEATS:
            return None, None
        
        # Compute successive differences (absolute value)
        successive_diffs = np.abs(np.diff(nn_intervals))
        
        if len(successive_diffs) < self.MIN_PAIRS:
            return None, None
        
        # Count differences > 50ms
        nn50 = int(np.sum(successive_diffs > 50))
        
        # Compute percentage
        pnn50 = 100.0 * nn50 / len(successive_diffs)
        
        return float(pnn50), nn50
    
    def compute(self, rr_intervals: List[float]) -> Dict[str, Optional[float]]:
        """
        Compute all HRV metrics from RR intervals.
        
        Pipeline:
        1. Reject outliers (< 300 ms or > 2000 ms)
        2. Apply window constraints (last N beats or last duration)
        3. Compute SDNN, RMSSD, pNN50, NN50
        4. Flag as incomplete if insufficient data
        
        Args:
            rr_intervals: List of RR intervals in milliseconds
            
        Returns:
            Dictionary with HRV metrics:
            {
                'SDNN': float or None,
                'RMSSD': float or None,
                'pNN50': float or None,
                'NN50': int or None,
                'beat_count': int,
                'rejected_beats': int,
                'is_complete': bool
            }
        """
        # Handle empty input
        if not rr_intervals or len(rr_intervals) == 0:
            return self._empty_result()
        
        # Reject outliers
        nn_intervals, rejected_count = self.reject_outliers(rr_intervals)
        
        # Check if we have enough valid beats
        if len(nn_intervals) < self.MIN_BEATS:
            return {
                'SDNN': None,
                'RMSSD': None,
                'pNN50': None,
                'NN50': None,
                'beat_count': len(nn_intervals),
                'rejected_beats': rejected_count,
                'is_complete': False,
                'reason': f'Insufficient beats after outlier rejection (need {self.MIN_BEATS}, got {len(nn_intervals)})'
            }
        
        # Apply window constraints
        # Use last N beats OR beats within last window_duration seconds
        nn_intervals = self._apply_window(nn_intervals)
        
        # Compute metrics
        sdnn = self.compute_sdnn(nn_intervals)
        rmssd = self.compute_rmssd(nn_intervals)
        pnn50, nn50 = self.compute_pnn50(nn_intervals)
        
        # Check completeness
        is_complete = all(metric is not None for metric in [sdnn, rmssd, pnn50, nn50])
        
        return {
            'SDNN': sdnn,
            'RMSSD': rmssd,
            'pNN50': pnn50,
            'NN50': nn50,
            'beat_count': len(nn_intervals),
            'rejected_beats': rejected_count,
            'is_complete': is_complete
        }
    
    def _apply_window(self, nn_intervals: np.ndarray) -> np.ndarray:
        """
        Apply window constraints to NN intervals.
        
        Uses last N beats OR last window_duration seconds, whichever is shorter.
        
        Args:
            nn_intervals: Array of NN intervals
            
        Returns:
            Windowed NN intervals
        """
        # Limit to max_beats
        if len(nn_intervals) > self.max_beats:
            nn_intervals = nn_intervals[-self.max_beats:]
        
        # Limit to window_duration (convert to ms)
        window_ms = self.window_duration * 1000
        cumsum = np.cumsum(nn_intervals)
        
        # Find where cumsum exceeds window_ms (from the end)
        total_duration = cumsum[-1]
        if total_duration > window_ms:
            # Keep only intervals within window_duration
            cutoff_idx = np.searchsorted(cumsum, total_duration - window_ms, side='left')
            nn_intervals = nn_intervals[cutoff_idx:]
        
        return nn_intervals
    
    def _empty_result(self) -> Dict[str, Optional[float]]:
        """Return empty result for cold start."""
        return {
            'SDNN': None,
            'RMSSD': None,
            'pNN50': None,
            'NN50': None,
            'beat_count': 0,
            'rejected_beats': 0,
            'is_complete': False,
            'reason': 'No RR intervals provided'
        }


class RollingHRVCalculator:
    """
    Rolling HRV calculator that maintains a buffer of recent RR intervals.
    
    This is useful for real-time streaming applications where RR intervals
    arrive one at a time.
    """
    
    def __init__(self, window_duration: int = 60, max_beats: int = 30):
        """
        Initialize rolling HRV calculator.
        
        Args:
            window_duration: Window duration in seconds
            max_beats: Maximum beats to retain in buffer
        """
        self.calculator = HRVCalculator(window_duration, max_beats)
        self.buffer: List[float] = []
    
    def add_interval(self, rr_interval: float) -> Dict[str, Optional[float]]:
        """
        Add a new RR interval and compute updated HRV metrics.
        
        Args:
            rr_interval: RR interval in milliseconds
            
        Returns:
            Updated HRV metrics dictionary
        """
        # Add to buffer
        self.buffer.append(rr_interval)
        
        # Limit buffer size (keep last max_beats)
        if len(self.buffer) > self.calculator.max_beats:
            self.buffer = self.buffer[-self.calculator.max_beats:]
        
        # Compute metrics on current buffer
        return self.calculator.compute(self.buffer)
    
    def reset(self):
        """Clear the RR interval buffer."""
        self.buffer.clear()
    
    def get_buffer_size(self) -> int:
        """Get current buffer size."""
        return len(self.buffer)


def validate_against_dataset(dataset_rr: List[float], dataset_metrics: Dict[str, float],
                              tolerance: float = 0.05) -> Dict[str, bool]:
    """
    Validate computed HRV metrics against known dataset values.
    
    Helper function for testing against NeuroSense or other datasets.
    
    Args:
        dataset_rr: RR intervals from dataset
        dataset_metrics: Expected metrics {'SDNN': X, 'RMSSD': Y, 'pNN50': Z}
        tolerance: Relative tolerance (default: 5%)
        
    Returns:
        Dictionary of validation results {metric_name: passed}
    """
    calculator = HRVCalculator()
    computed = calculator.compute(dataset_rr)
    
    results = {}
    for metric in ['SDNN', 'RMSSD', 'pNN50']:
        if metric not in dataset_metrics:
            results[metric] = None  # No ground truth
            continue
        
        expected = dataset_metrics[metric]
        actual = computed[metric]
        
        if actual is None:
            results[metric] = False
            continue
        
        # Check relative error
        rel_error = abs(actual - expected) / max(abs(expected), 1e-6)
        results[metric] = rel_error <= tolerance
    
    return results


if __name__ == '__main__':
    # Example usage
    print("HRV Calculator Demo")
    print("=" * 60)
    
    # Example RR intervals (in ms)
    rr_intervals = [
        833, 810, 789, 769, 750, 731, 705, 681, 666, 652,
        631, 618, 612, 625, 638, 659, 681, 705, 731, 759
    ]
    
    print(f"\nInput: {len(rr_intervals)} RR intervals")
    print(f"Range: {min(rr_intervals):.0f} - {max(rr_intervals):.0f} ms")
    print(f"Mean: {np.mean(rr_intervals):.1f} ms")
    
    # Compute HRV metrics
    calculator = HRVCalculator(window_duration=60)
    metrics = calculator.compute(rr_intervals)
    
    print(f"\nHRV Metrics:")
    print(f"  SDNN:   {metrics['SDNN']:.2f} ms" if metrics['SDNN'] else "  SDNN:   None")
    print(f"  RMSSD:  {metrics['RMSSD']:.2f} ms" if metrics['RMSSD'] else "  RMSSD:  None")
    print(f"  pNN50:  {metrics['pNN50']:.2f} %" if metrics['pNN50'] else "  pNN50:  None")
    print(f"  NN50:   {metrics['NN50']}" if metrics['NN50'] is not None else "  NN50:   None")
    print(f"  Beats:  {metrics['beat_count']}")
    print(f"  Complete: {'✓' if metrics['is_complete'] else '✗'}")
    
    if not metrics['is_complete']:
        print(f"  Reason: {metrics.get('reason', 'Unknown')}")
    
    # Demo rolling calculator
    print(f"\n" + "=" * 60)
    print("Rolling HRV Calculator Demo")
    print("=" * 60)
    
    rolling = RollingHRVCalculator(window_duration=30, max_beats=15)
    
    for i, rr in enumerate(rr_intervals[:10]):
        metrics = rolling.add_interval(rr)
        print(f"\nAfter {i+1} intervals:")
        print(f"  Buffer size: {rolling.get_buffer_size()}")
        if metrics['SDNN']:
            print(f"  SDNN: {metrics['SDNN']:.2f} ms")
        else:
            print(f"  SDNN: Incomplete ({metrics.get('reason', 'waiting for more data')})")
