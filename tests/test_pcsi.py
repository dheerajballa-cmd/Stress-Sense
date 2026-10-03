import pytest
import numpy as np
from src.pcsi.trajectory_features import compute_slope, compute_recovery_latency, compute_peak_frequency
from src.pcsi.discordance import compute_discordance
from src.pcsi.pcsi_score import compute_pcsi

def test_compute_slope():
    # Constant trajectory
    traj = np.array([1, 1, 1, 1, 1])
    slopes = compute_slope(traj, window_size=3)
    assert np.allclose(slopes[2:], 0.0)
    
    # Increasing trajectory
    traj2 = np.array([1, 2, 3, 4, 5])
    slopes2 = compute_slope(traj2, window_size=3)
    assert np.allclose(slopes2[2:], 1.0)

def test_compute_recovery_latency():
    # Trajectory crossing baseline and threshold
    traj = np.array([0.0, 0.2, 0.6, 0.4, 0.1, 0.0])
    # Baseline=0.1, threshold=0.5
    # i=0: 0.0 (no spike, below baseline) -> lat=0
    # i=1: 0.2 (no spike yet, above baseline) -> lat=0
    # i=2: 0.6 (spike! above baseline) -> lat=1
    # i=3: 0.4 (in spike, above baseline) -> lat=2
    # i=4: 0.1 (not above baseline) -> lat=0
    # i=5: 0.0 (not above baseline) -> lat=0
    latencies = compute_recovery_latency(traj, baseline=0.1, threshold=0.5)
    expected = np.array([0, 0, 1, 2, 0, 0])
    np.testing.assert_array_equal(latencies, expected)

def test_compute_peak_frequency():
    traj = np.array([0.1, 0.6, 0.2, 0.7, 0.1])
    freq = compute_peak_frequency(traj, threshold=0.5, window_size=3)
    # i=0: [0.1] -> 0
    # i=1: [0.1, 0.6] -> 1
    # i=2: [0.1, 0.6, 0.2] -> 1
    # i=3: [0.6, 0.2, 0.7] -> 1 (0.1 -> 0.6 falls off, 0.2 -> 0.7 enters)
    # wait, window is trailing.
    # crossings at i=1 (0.6) and i=3 (0.7).
    expected = np.array([0, 1, 1, 2, 1])
    np.testing.assert_array_equal(freq, expected)

def test_compute_discordance():
    gsr = np.array([1, 2, 3, 4, 5])
    hrv = np.array([1, 1, 1, 1, 1])
    temp = np.array([1, 2, 3, 4, 5])
    # Very high variance expected since HRV is constant but GSR/Temp are changing
    disc = compute_discordance(gsr, hrv, temp, window_size=3)
    assert len(disc) == 5
    assert np.all(disc >= 0)

def test_compute_pcsi():
    slopes = np.array([1.0, 1.0])
    latencies = np.array([2.0, 2.0])
    freqs = np.array([1.0, 1.0])
    disc = np.array([0.5, 0.5])
    
    pcsi = compute_pcsi(slopes, latencies, freqs, disc)
    assert len(pcsi) == 2
    # Weight defaults sum to 1.0 (0.3+0.25+0.2+0.25)
    # Weighted sum: 0.3*1 + 0.25*2 + 0.2*1 + 0.25*0.5 = 0.3 + 0.5 + 0.2 + 0.125 = 1.125
    assert np.allclose(pcsi, 1.125)
