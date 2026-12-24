"""
Test Script for Epic 2: HRV Computation from RR Intervals
==========================================================
Unit tests and validation for HRV calculation module.

Tests:
1. Known RR sequences with hand-computed values
2. Outlier rejection
3. Cold-start handling (< 5 intervals)
4. Edge cases (empty, single interval, all outliers)
5. Rolling calculator functionality
"""

import sys
from pathlib import Path
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.hrv import HRVCalculator, RollingHRVCalculator


def test_known_sequence():
    """Test 1: Verify metrics against hand-computed values."""
    print("=" * 60)
    print("TEST 1: Known RR Sequence")
    print("=" * 60)
    
    # Known RR intervals (ms) with hand-computed expected values
    rr_intervals = [800, 820, 810, 830, 815, 825, 805, 835, 810, 820]
    
    print(f"\nInput: {len(rr_intervals)} RR intervals")
    print(f"Values: {rr_intervals}")
    
    # Hand-computed expected values:
    # Mean: 817.0
    # SDNN = std([800, 820, 810, 830, 815, 825, 805, 835, 810, 820])
    expected_mean = 817.0
    expected_sdnn = np.std(rr_intervals, ddof=1)  # 11.738...
    
    # RMSSD: successive diffs = [20, -10, 20, -15, 10, -20, 30, -25, 10]
    # squared: [400, 100, 400, 225, 100, 400, 900, 625, 100]
    # mean: 361.111...
    # sqrt: 19.003...
    successive_diffs = np.diff(rr_intervals)
    expected_rmssd = np.sqrt(np.mean(successive_diffs ** 2))  # 19.003...
    
    # pNN50: abs diffs = [20, 10, 20, 15, 10, 20, 30, 25, 10]
    # count > 50: 0
    # pNN50: 0%
    expected_pnn50 = 0.0
    expected_nn50 = 0
    
    print(f"\nExpected metrics:")
    print(f"  Mean: {expected_mean:.1f} ms")
    print(f"  SDNN: {expected_sdnn:.2f} ms")
    print(f"  RMSSD: {expected_rmssd:.2f} ms")
    print(f"  pNN50: {expected_pnn50:.2f} %")
    print(f"  NN50: {expected_nn50}")
    
    # Compute using HRV calculator
    calculator = HRVCalculator()
    metrics = calculator.compute(rr_intervals)
    
    print(f"\nComputed metrics:")
    print(f"  SDNN: {metrics['SDNN']:.2f} ms")
    print(f"  RMSSD: {metrics['RMSSD']:.2f} ms")
    print(f"  pNN50: {metrics['pNN50']:.2f} %")
    print(f"  NN50: {metrics['NN50']}")
    print(f"  Complete: {metrics['is_complete']}")
    
    # Validate (tolerance: 0.01 for precise match)
    tolerance = 0.01
    
    sdnn_match = abs(metrics['SDNN'] - expected_sdnn) < tolerance
    rmssd_match = abs(metrics['RMSSD'] - expected_rmssd) < tolerance
    pnn50_match = abs(metrics['pNN50'] - expected_pnn50) < tolerance
    nn50_match = metrics['NN50'] == expected_nn50
    complete_match = metrics['is_complete'] == True
    
    print(f"\nValidation (tolerance={tolerance}):")
    print(f"  SDNN:  {'✓' if sdnn_match else '✗'} (error: {abs(metrics['SDNN'] - expected_sdnn):.6f})")
    print(f"  RMSSD: {'✓' if rmssd_match else '✗'} (error: {abs(metrics['RMSSD'] - expected_rmssd):.6f})")
    print(f"  pNN50: {'✓' if pnn50_match else '✗'} (error: {abs(metrics['pNN50'] - expected_pnn50):.6f})")
    print(f"  NN50:  {'✓' if nn50_match else '✗'}")
    print(f"  Complete: {'✓' if complete_match else '✗'}")
    
    all_pass = all([sdnn_match, rmssd_match, pnn50_match, nn50_match, complete_match])
    
    if all_pass:
        print(f"\n✅ PASS: All metrics match expected values")
    else:
        print(f"\n❌ FAIL: Some metrics don't match")
    
    return all_pass


def test_pnn50_positive():
    """Test 1b: Verify pNN50 > 0 with large successive differences."""
    print("\n\n" + "=" * 60)
    print("TEST 1b: pNN50 Positive Case")
    print("=" * 60)
    
    # RR intervals with large successive differences (> 50ms)
    rr_intervals = [800, 900, 750, 850, 700, 850, 750, 900, 700, 850]
    
    print(f"\nInput: {rr_intervals}")
    
    successive_diffs = np.abs(np.diff(rr_intervals))
    print(f"Successive diffs (abs): {successive_diffs.tolist()}")
    
    expected_nn50 = int(np.sum(successive_diffs > 50))
    expected_pnn50 = 100.0 * expected_nn50 / len(successive_diffs)
    
    print(f"\nExpected:")
    print(f"  NN50: {expected_nn50} (out of {len(successive_diffs)} pairs)")
    print(f"  pNN50: {expected_pnn50:.2f} %")
    
    calculator = HRVCalculator()
    metrics = calculator.compute(rr_intervals)
    
    print(f"\nComputed:")
    print(f"  NN50: {metrics['NN50']}")
    print(f"  pNN50: {metrics['pNN50']:.2f} %")
    
    nn50_match = metrics['NN50'] == expected_nn50
    pnn50_match = abs(metrics['pNN50'] - expected_pnn50) < 0.01
    
    print(f"\nValidation:")
    print(f"  NN50:  {'✓' if nn50_match else '✗'}")
    print(f"  pNN50: {'✓' if pnn50_match else '✗'}")
    
    all_pass = nn50_match and pnn50_match and expected_nn50 > 0
    
    if all_pass:
        print(f"\n✅ PASS: pNN50 correctly computed for large differences")
    else:
        print(f"\n❌ FAIL: pNN50 computation error")
    
    return all_pass


def test_outlier_rejection():
    """Test 2: Verify outlier rejection."""
    print("\n\n" + "=" * 60)
    print("TEST 2: Outlier Rejection")
    print("=" * 60)
    
    # Mix of valid and invalid RR intervals
    rr_intervals = [
        250,   # Too fast (< 300) - REJECT
        800,   # Valid
        820,   # Valid
        2500,  # Too slow (> 2000) - REJECT
        810,   # Valid
        100,   # Way too fast - REJECT
        830,   # Valid
        815,   # Valid
        3000,  # Way too slow - REJECT
        825,   # Valid
    ]
    
    print(f"\nInput: {len(rr_intervals)} RR intervals")
    print(f"Values: {rr_intervals}")
    
    expected_valid = [800, 820, 810, 830, 815, 825]
    expected_rejected = 4
    
    print(f"\nExpected after outlier rejection:")
    print(f"  Valid intervals: {expected_valid}")
    print(f"  Rejected: {expected_rejected}")
    
    calculator = HRVCalculator()
    metrics = calculator.compute(rr_intervals)
    
    print(f"\nComputed:")
    print(f"  Beat count: {metrics['beat_count']}")
    print(f"  Rejected: {metrics['rejected_beats']}")
    print(f"  Complete: {metrics['is_complete']}")
    
    count_match = metrics['beat_count'] == len(expected_valid)
    rejected_match = metrics['rejected_beats'] == expected_rejected
    
    print(f"\nValidation:")
    print(f"  Beat count: {'✓' if count_match else '✗'} (expected {len(expected_valid)}, got {metrics['beat_count']})")
    print(f"  Rejected: {'✓' if rejected_match else '✗'} (expected {expected_rejected}, got {metrics['rejected_beats']})")
    
    all_pass = count_match and rejected_match
    
    if all_pass:
        print(f"\n✅ PASS: Outliers correctly rejected")
    else:
        print(f"\n❌ FAIL: Outlier rejection error")
    
    return all_pass


def test_cold_start():
    """Test 3: Verify cold-start handling (< 5 intervals)."""
    print("\n\n" + "=" * 60)
    print("TEST 3: Cold-Start Handling")
    print("=" * 60)
    
    test_cases = [
        ([], "Empty"),
        ([800], "Single interval"),
        ([800, 820], "Two intervals"),
        ([800, 820, 810], "Three intervals"),
        ([800, 820, 810, 830], "Four intervals"),
    ]
    
    calculator = HRVCalculator()
    all_pass = True
    
    for rr_intervals, description in test_cases:
        print(f"\n{description}: {len(rr_intervals)} intervals")
        metrics = calculator.compute(rr_intervals)
        
        # All metrics should be None
        expected_none = metrics['SDNN'] is None and metrics['RMSSD'] is None and \
                       metrics['pNN50'] is None and metrics['NN50'] is None
        expected_incomplete = metrics['is_complete'] == False
        
        print(f"  Complete: {metrics['is_complete']}")
        print(f"  SDNN: {metrics['SDNN']}")
        print(f"  Reason: {metrics.get('reason', 'N/A')}")
        
        if expected_none and expected_incomplete:
            print(f"  ✓ Correctly flagged as incomplete")
        else:
            print(f"  ✗ Should be incomplete with None metrics")
            all_pass = False
    
    # Test exactly 5 intervals (should be complete)
    print(f"\nFive intervals (minimum): 5 intervals")
    rr_intervals = [800, 820, 810, 830, 815]
    metrics = calculator.compute(rr_intervals)
    
    has_metrics = metrics['SDNN'] is not None and metrics['RMSSD'] is not None
    is_complete = metrics['is_complete'] == True
    
    print(f"  Complete: {metrics['is_complete']}")
    print(f"  SDNN: {metrics['SDNN']:.2f}" if metrics['SDNN'] else "  SDNN: None")
    
    if has_metrics and is_complete:
        print(f"  ✓ Correctly computed with minimum beats")
    else:
        print(f"  ✗ Should be complete with 5 intervals")
        all_pass = False
    
    if all_pass:
        print(f"\n✅ PASS: Cold-start correctly handled")
    else:
        print(f"\n❌ FAIL: Cold-start handling error")
    
    return all_pass


def test_edge_cases():
    """Test 4: Edge cases."""
    print("\n\n" + "=" * 60)
    print("TEST 4: Edge Cases")
    print("=" * 60)
    
    calculator = HRVCalculator()
    all_pass = True
    
    # Case 1: All outliers
    print(f"\nCase 1: All outliers")
    rr_intervals = [100, 150, 200, 250, 3000, 3500]
    metrics = calculator.compute(rr_intervals)
    
    if metrics['beat_count'] == 0 and not metrics['is_complete']:
        print(f"  ✓ Correctly rejected all outliers")
    else:
        print(f"  ✗ Should have 0 valid beats")
        all_pass = False
    
    # Case 2: Identical RR intervals (zero variability)
    print(f"\nCase 2: Identical RR intervals (zero variability)")
    rr_intervals = [800, 800, 800, 800, 800, 800]
    metrics = calculator.compute(rr_intervals)
    
    zero_variability = (metrics['SDNN'] == 0.0 and metrics['RMSSD'] == 0.0 and 
                       metrics['pNN50'] == 0.0 and metrics['NN50'] == 0)
    
    if zero_variability and metrics['is_complete']:
        print(f"  ✓ Correctly computed zero variability")
        print(f"    SDNN: {metrics['SDNN']}, RMSSD: {metrics['RMSSD']}, pNN50: {metrics['pNN50']}%")
    else:
        print(f"  ✗ Should have zero variability metrics")
        all_pass = False
    
    # Case 3: Extreme variability
    print(f"\nCase 3: Extreme variability")
    rr_intervals = [300, 2000, 300, 2000, 300, 2000]  # Alternating extremes
    metrics = calculator.compute(rr_intervals)
    
    high_variability = metrics['SDNN'] > 500  # Very high SDNN
    high_pnn50 = metrics['pNN50'] == 100.0  # All diffs > 50ms
    
    if high_variability and high_pnn50 and metrics['is_complete']:
        print(f"  ✓ Correctly computed high variability")
        print(f"    SDNN: {metrics['SDNN']:.2f}, pNN50: {metrics['pNN50']:.2f}%")
    else:
        print(f"  ✗ Should have very high variability")
        all_pass = False
    
    if all_pass:
        print(f"\n✅ PASS: Edge cases handled correctly")
    else:
        print(f"\n❌ FAIL: Edge case handling error")
    
    return all_pass


def test_rolling_calculator():
    """Test 5: Rolling HRV calculator."""
    print("\n\n" + "=" * 60)
    print("TEST 5: Rolling HRV Calculator")
    print("=" * 60)
    
    rr_intervals = [800, 820, 810, 830, 815, 825, 805, 835, 810, 820]
    
    rolling = RollingHRVCalculator(window_duration=60, max_beats=10)
    
    print(f"\nAdding {len(rr_intervals)} intervals one by one:")
    
    all_pass = True
    
    for i, rr in enumerate(rr_intervals):
        metrics = rolling.add_interval(rr)
        buffer_size = rolling.get_buffer_size()
        
        # Verify buffer size increases
        if buffer_size != i + 1:
            print(f"  ✗ Interval {i+1}: Buffer size mismatch (expected {i+1}, got {buffer_size})")
            all_pass = False
            continue
        
        # Check completeness based on count
        if i < 4:  # < 5 intervals
            if metrics['is_complete']:
                print(f"  ✗ Interval {i+1}: Should be incomplete")
                all_pass = False
        else:  # >= 5 intervals
            if not metrics['is_complete']:
                print(f"  ✗ Interval {i+1}: Should be complete")
                all_pass = False
        
        if i == 0 or i == 4 or i == 9:  # Print key milestones
            print(f"  Interval {i+1}: Buffer={buffer_size}, Complete={metrics['is_complete']}, " +
                  (f"SDNN={metrics['SDNN']:.2f}" if metrics['SDNN'] else "SDNN=None"))
    
    # Test buffer limit
    print(f"\nTesting buffer limit (max_beats=10):")
    for i in range(5):
        rolling.add_interval(800)
    
    final_size = rolling.get_buffer_size()
    if final_size == 10:
        print(f"  ✓ Buffer correctly limited to 10 beats")
    else:
        print(f"  ✗ Buffer size incorrect (expected 10, got {final_size})")
        all_pass = False
    
    # Test reset
    rolling.reset()
    if rolling.get_buffer_size() == 0:
        print(f"  ✓ Buffer correctly reset")
    else:
        print(f"  ✗ Buffer not cleared after reset")
        all_pass = False
    
    if all_pass:
        print(f"\n✅ PASS: Rolling calculator works correctly")
    else:
        print(f"\n❌ FAIL: Rolling calculator error")
    
    return all_pass


def main():
    """Run all Epic 2 tests."""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 12 + "EPIC 2: HRV COMPUTATION TEST SUITE" + " " * 12 + "║")
    print("╚" + "=" * 58 + "╝")
    print()
    
    tests = [
        test_known_sequence,
        test_pnn50_positive,
        test_outlier_rejection,
        test_cold_start,
        test_edge_cases,
        test_rolling_calculator
    ]
    
    results = []
    for test_func in tests:
        try:
            result = test_func()
            results.append((test_func.__name__, result))
        except Exception as e:
            print(f"\n❌ EXCEPTION in {test_func.__name__}: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_func.__name__, False))
    
    # Summary
    print("\n\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {name}")
    
    total = len(results)
    passed = sum(1 for _, p in results if p)
    
    print()
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Epic 2 is ready.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please fix before proceeding.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
