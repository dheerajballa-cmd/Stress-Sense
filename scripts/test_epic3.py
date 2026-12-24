"""
Test Script for Epic 3: Windowing and Feature Extraction
=========================================================
Integration tests for the complete data processing pipeline.

Tests:
1. Window buffer accumulation and stepping
2. Feature extraction from windows (22 features)
3. Sequence buffer creation (1, 10, 22)
4. End-to-end integration: raw records → model-ready tensor
5. Multi-subject handling
"""

import sys
from pathlib import Path
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.window_buffer import WindowBuffer
from pipeline.feature_extractor import FeatureExtractor
from pipeline.sequence_buffer import SequenceBuffer
from pipeline.hrv import HRVCalculator


def create_test_records(count: int = 30, subject_id: str = 'S01') -> list:
    """Create synthetic test records with realistic values."""
    records = []
    
    for i in range(count):
        record = {
            'timestamp_ms': i * 15000,  # 15 second intervals
            'subject_id': subject_id,
            'GSR': 5.0 + i * 0.3 + np.random.normal(0, 0.1),
            'BPM': 70 + i * 2 + np.random.normal(0, 1),
            'RR_interval': 850 - i * 10 + np.random.normal(0, 5),
            'skin_temp': 32.5 + i * 0.1 + np.random.normal(0, 0.05),
        }
        records.append(record)
    
    return records


def add_hrv_to_records(records: list) -> list:
    """Add HRV metrics to records using rolling calculator."""
    from pipeline.hrv import RollingHRVCalculator
    
    rolling_hrv = RollingHRVCalculator(window_duration=60, max_beats=30)
    
    enhanced_records = []
    for record in records:
        # Add RR interval to HRV calculator
        hrv_metrics = rolling_hrv.add_interval(record['RR_interval'])
        
        # Merge HRV metrics into record
        enhanced = record.copy()
        enhanced['SDNN'] = hrv_metrics['SDNN']
        enhanced['RMSSD'] = hrv_metrics['RMSSD']
        enhanced['pNN50'] = hrv_metrics['pNN50']
        enhanced['NN50'] = hrv_metrics['NN50']
        enhanced['beat_count'] = hrv_metrics['beat_count']
        
        enhanced_records.append(enhanced)
    
    return enhanced_records


def test_window_buffer():
    """Test 1: Window buffer accumulation."""
    print("=" * 60)
    print("TEST 1: Window Buffer")
    print("=" * 60)
    
    # Create buffer with window_size=5, step=2
    buffer = WindowBuffer(window_size=5, step=2)
    
    print(f"\nConfiguration:")
    print(f"  Window size: {buffer.window_size}")
    print(f"  Step size: {buffer.step}")
    print(f"  Overlap: {buffer.window_size - buffer.step} records")
    
    # Create test records
    records = create_test_records(count=15)
    
    print(f"\nProcessing {len(records)} records:")
    
    total_windows = 0
    for i, record in enumerate(records):
        windows = buffer.add_record(record)
        total_windows += len(windows)
        
        if windows:
            print(f"  Record {i+1:2d}: {len(windows)} window(s) emitted")
    
    stats = buffer.get_stats()
    expected_windows = (len(records) - 5) // 2 + 1  # First at record 5, then every 2
    
    print(f"\nResults:")
    print(f"  Total windows: {total_windows}")
    print(f"  Expected: {expected_windows}")
    print(f"  Match: {'✓' if total_windows == expected_windows else '✗'}")
    
    if total_windows == expected_windows:
        print(f"\n✅ PASS: Window buffer working correctly")
        return True
    else:
        print(f"\n❌ FAIL: Window count mismatch")
        return False


def test_feature_extraction():
    """Test 2: Feature extraction from windows."""
    print("\n\n" + "=" * 60)
    print("TEST 2: Feature Extraction")
    print("=" * 60)
    
    # Create window with HRV metrics
    window = [
        {'timestamp_ms': 0, 'GSR': 5.2, 'BPM': 72, 'RR_interval': 833, 'skin_temp': 32.5,
         'SDNN': 45.0, 'RMSSD': 38.0, 'pNN50': 15.0, 'NN50': 10, 'beat_count': 25},
        {'timestamp_ms': 15000, 'GSR': 5.5, 'BPM': 74, 'RR_interval': 810, 'skin_temp': 32.6,
         'SDNN': 46.0, 'RMSSD': 39.0, 'pNN50': 16.0, 'NN50': 11, 'beat_count': 26},
        {'timestamp_ms': 30000, 'GSR': 5.8, 'BPM': 76, 'RR_interval': 789, 'skin_temp': 32.7,
         'SDNN': 47.0, 'RMSSD': 40.0, 'pNN50': 17.0, 'NN50': 12, 'beat_count': 27},
        {'timestamp_ms': 45000, 'GSR': 6.2, 'BPM': 78, 'RR_interval': 769, 'skin_temp': 32.8,
         'SDNN': 48.0, 'RMSSD': 41.0, 'pNN50': 18.0, 'NN50': 13, 'beat_count': 28},
        {'timestamp_ms': 60000, 'GSR': 6.5, 'BPM': 80, 'RR_interval': 750, 'skin_temp': 32.9,
         'SDNN': 49.0, 'RMSSD': 42.0, 'pNN50': 19.0, 'NN50': 14, 'beat_count': 29},
    ]
    
    # Extract features
    extractor = FeatureExtractor(subject_baseline_temp=32.5)
    features = extractor.extract(window)
    
    print(f"\nExtracted features:")
    print(f"  Feature count: {len(features)}")
    print(f"  Expected: 22")
    
    # Check feature groups
    expected_groups = {
        'GSR features': 7,
        'HRV features': 8,
        'Temp features': 5,
        'Meta features': 2
    }
    
    gsr_count = sum(1 for name in features if name.startswith('gsr_'))
    hrv_count = sum(1 for name in features if name.startswith(('bpm_', 'rmssd_', 'sdnn_', 'pnn50_', 'autonomic_')))
    temp_count = sum(1 for name in features if name.startswith('temp_'))
    meta_count = sum(1 for name in features if name in ['discordance', 'stress_type'])
    
    print(f"\nFeature groups:")
    print(f"  GSR features: {gsr_count}/7 {'✓' if gsr_count == 7 else '✗'}")
    print(f"  HRV features: {hrv_count}/8 {'✓' if hrv_count == 8 else '✗'}")
    print(f"  Temp features: {temp_count}/5 {'✓' if temp_count == 5 else '✗'}")
    print(f"  Meta features: {meta_count}/2 {'✓' if meta_count == 2 else '✗'}")
    
    # Check all values are finite
    feature_array = extractor.to_array(features)
    all_finite = np.all(np.isfinite(feature_array))
    
    print(f"\nValidation:")
    print(f"  All finite: {'✓' if all_finite else '✗'}")
    print(f"  Shape: {feature_array.shape}")
    print(f"  Expected: (22,)")
    
    # Sample some features
    print(f"\nSample features:")
    print(f"  gsr_mean: {features['gsr_mean']:.4f}")
    print(f"  bpm_mean: {features['bpm_mean']:.4f}")
    print(f"  temp_mean: {features['temp_mean']:.4f}")
    print(f"  discordance: {features['discordance']:.4f}")
    print(f"  stress_type: {features['stress_type']}")
    
    success = (len(features) == 22 and gsr_count == 7 and hrv_count == 8 and 
               temp_count == 5 and meta_count == 2 and all_finite and 
               feature_array.shape == (22,))
    
    if success:
        print(f"\n✅ PASS: Feature extraction working correctly")
    else:
        print(f"\n❌ FAIL: Feature extraction issues")
    
    return success


def test_sequence_buffer():
    """Test 3: Sequence buffer creation."""
    print("\n\n" + "=" * 60)
    print("TEST 3: Sequence Buffer")
    print("=" * 60)
    
    buffer = SequenceBuffer(sequence_length=10, num_features=22)
    
    print(f"\nConfiguration:")
    print(f"  Sequence length: {buffer.sequence_length}")
    print(f"  Feature count: {buffer.num_features}")
    print(f"  Expected shape: (1, 10, 22)")
    
    # Add feature vectors
    print(f"\nAdding feature vectors:")
    
    ready_at = None
    for i in range(15):
        features = {f'feature_{j}': float(i + j * 0.1) for j in range(22)}
        sequence, is_ready = buffer.add_features(features)
        
        if is_ready and ready_at is None:
            ready_at = i + 1
            print(f"  Vector {i+1:2d}: Sequence became ready!")
            print(f"    Shape: {sequence.shape}")
        
        if i in [0, 4, 9, 14]:
            status = "ready" if is_ready else "buffering"
            print(f"  Vector {i+1:2d}: {status}")
    
    print(f"\nResults:")
    print(f"  Sequence ready at vector: {ready_at}")
    print(f"  Expected: 10")
    print(f"  Match: {'✓' if ready_at == 10 else '✗'}")
    
    # Validate final sequence
    final_sequence, is_ready = buffer.add_features(
        {f'feature_{j}': 0.0 for j in range(22)}
    )
    
    print(f"\nFinal sequence:")
    print(f"  Shape: {final_sequence.shape}")
    print(f"  Expected: (1, 10, 22)")
    print(f"  Match: {'✓' if final_sequence.shape == (1, 10, 22) else '✗'}")
    print(f"  All finite: {'✓' if np.all(np.isfinite(final_sequence)) else '✗'}")
    
    success = (ready_at == 10 and final_sequence.shape == (1, 10, 22) and 
               np.all(np.isfinite(final_sequence)))
    
    if success:
        print(f"\n✅ PASS: Sequence buffer working correctly")
    else:
        print(f"\n❌ FAIL: Sequence buffer issues")
    
    return success


def test_end_to_end_integration():
    """Test 4: Complete pipeline integration."""
    print("\n\n" + "=" * 60)
    print("TEST 4: End-to-End Integration")
    print("=" * 60)
    
    # Create components
    window_buffer = WindowBuffer(window_size=5, step=2)
    extractor = FeatureExtractor(subject_baseline_temp=32.5)
    sequence_buffer = SequenceBuffer(sequence_length=10, num_features=22)
    
    # Create test records with HRV
    print(f"\nCreating 30 test records...")
    records = create_test_records(count=30)
    records = add_hrv_to_records(records)
    
    print(f"✓ Records created with HRV metrics")
    
    # Process records through pipeline
    print(f"\nProcessing through pipeline:")
    print(f"  Records → Windows → Features → Sequences")
    
    windows_created = 0
    features_extracted = 0
    sequences_ready = 0
    
    for i, record in enumerate(records):
        # Step 1: Add to window buffer
        windows = window_buffer.add_record(record)
        windows_created += len(windows)
        
        # Step 2: Extract features from each window
        for window in windows:
            try:
                features = extractor.extract(window)
                features_extracted += 1
                
                # Step 3: Add features to sequence buffer
                sequence, is_ready = sequence_buffer.add_features(features)
                
                if is_ready:
                    sequences_ready += 1
                    
                    if sequences_ready == 1:
                        print(f"\n  First sequence ready at record {i+1}:")
                        print(f"    Windows: {windows_created}")
                        print(f"    Features: {features_extracted}")
                        print(f"    Sequence shape: {sequence.shape}")
            
            except Exception as e:
                print(f"\n  ❌ Error at record {i+1}: {e}")
                return False
    
    print(f"\nPipeline results:")
    print(f"  Input records: {len(records)}")
    print(f"  Windows created: {windows_created}")
    print(f"  Features extracted: {features_extracted}")
    print(f"  Sequences ready: {sequences_ready}")
    
    # Validate final sequence
    final_sequence = sequence_buffer.get_current_sequence()
    
    print(f"\nFinal validation:")
    print(f"  Sequence shape: {final_sequence.shape}")
    print(f"  Expected: (1, 10, 22)")
    print(f"  Shape match: {'✓' if final_sequence.shape == (1, 10, 22) else '✗'}")
    print(f"  All finite: {'✓' if np.all(np.isfinite(final_sequence)) else '✗'}")
    print(f"  Dtype: {final_sequence.dtype}")
    
    # Check pipeline produced reasonable output
    success = (windows_created > 0 and features_extracted > 0 and 
               sequences_ready > 0 and final_sequence.shape == (1, 10, 22) and 
               np.all(np.isfinite(final_sequence)))
    
    if success:
        print(f"\n✅ PASS: End-to-end integration working")
    else:
        print(f"\n❌ FAIL: Integration issues")
    
    return success


def test_multi_subject():
    """Test 5: Multi-subject handling."""
    print("\n\n" + "=" * 60)
    print("TEST 5: Multi-Subject Handling")
    print("=" * 60)
    
    from pipeline.window_buffer import MultiSubjectWindowBuffer
    from pipeline.sequence_buffer import PerSubjectSequenceBuffer
    
    # Create components
    window_buffer = MultiSubjectWindowBuffer(window_size=5, step=2)
    sequence_buffer = PerSubjectSequenceBuffer(sequence_length=10, num_features=22)
    extractor = FeatureExtractor()
    
    # Create records for two subjects
    records_s1 = create_test_records(count=30, subject_id='S01')
    records_s2 = create_test_records(count=30, subject_id='S02')
    records_s1 = add_hrv_to_records(records_s1)
    records_s2 = add_hrv_to_records(records_s2)
    
    print(f"\nProcessing {len(records_s1)} records per subject:")
    
    sequences_s1 = 0
    sequences_s2 = 0
    
    # Interleave records from both subjects
    for i in range(len(records_s1)):
        # Process S01
        windows = window_buffer.add_record(records_s1[i], 'S01')
        for window in windows:
            features = extractor.extract(window)
            sequence, is_ready = sequence_buffer.add_features(features, 'S01')
            if is_ready:
                sequences_s1 += 1
        
        # Process S02
        windows = window_buffer.add_record(records_s2[i], 'S02')
        for window in windows:
            features = extractor.extract(window)
            sequence, is_ready = sequence_buffer.add_features(features, 'S02')
            if is_ready:
                sequences_s2 += 1
    
    print(f"\nResults:")
    print(f"  S01 sequences: {sequences_s1}")
    print(f"  S02 sequences: {sequences_s2}")
    print(f"  Both have sequences: {'✓' if sequences_s1 > 0 and sequences_s2 > 0 else '✗'}")
    
    # Check buffers are independent
    stats = sequence_buffer.get_all_stats()
    print(f"\nBuffer independence:")
    for subject_id, subject_stats in stats.items():
        print(f"  {subject_id}: {subject_stats['sequences_created']} sequences, " +
              f"buffer={subject_stats['buffer_size']}/10")
    
    success = sequences_s1 > 0 and sequences_s2 > 0 and len(stats) == 2
    
    if success:
        print(f"\n✅ PASS: Multi-subject handling working")
    else:
        print(f"\n❌ FAIL: Multi-subject issues")
    
    return success


def main():
    """Run all Epic 3 tests."""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 8 + "EPIC 3: WINDOWING & FEATURE EXTRACTION TEST" + " " * 7 + "║")
    print("╚" + "=" * 58 + "╝")
    print()
    
    tests = [
        test_window_buffer,
        test_feature_extraction,
        test_sequence_buffer,
        test_end_to_end_integration,
        test_multi_subject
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
        print("\n🎉 All tests passed! Epic 3 is ready.")
        print("\nThe complete pipeline is working:")
        print("  Raw records → Windows → Features → Sequences → Model input")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please fix before proceeding.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
