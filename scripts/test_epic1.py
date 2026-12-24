"""
Test Script for Epic 1: Glove-to-Laptop Serial Logger
======================================================
Validates all components of Epic 1 without requiring actual hardware.

Tests:
1. CSV format validation
2. Replay functionality
3. Value range validation
4. Session metadata parsing
"""

import sys
from pathlib import Path
import csv

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def test_demo_csv_format():
    """Test 1: Verify demo CSV has correct format."""
    print("=" * 60)
    print("TEST 1: Demo CSV Format Validation")
    print("=" * 60)
    
    demo_file = PROJECT_ROOT / "output" / "sessions" / "demo_S01_20241002_120000.csv"
    
    if not demo_file.exists():
        print(f"❌ FAIL: Demo file not found: {demo_file}")
        return False
    
    print(f"✓ Found demo file: {demo_file}")
    
    # Parse metadata
    metadata = {}
    with open(demo_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('#'):
                if ':' in line:
                    key, value = line[1:].split(':', 1)
                    metadata[key.strip()] = value.strip()
            else:
                break
    
    print(f"\n📋 Metadata:")
    for key, value in metadata.items():
        print(f"   {key}: {value}")
    
    # Required metadata fields
    required_meta = ['subject_id', 'session_start', 'firmware_version', 
                     'serial_port', 'baud_rate']
    missing = [k for k in required_meta if k not in metadata]
    if missing:
        print(f"\n❌ FAIL: Missing metadata fields: {missing}")
        return False
    
    print(f"\n✓ All required metadata present")
    
    # Parse CSV
    with open(demo_file, 'r', encoding='utf-8') as f:
        # Skip metadata lines and read data
        lines = []
        for line in f:
            if not line.startswith('#'):
                lines.append(line)
    
    # Parse records from non-comment lines
    from io import StringIO
    csv_data = StringIO(''.join(lines))
    reader = csv.DictReader(csv_data)
    records = list(reader)
    
    print(f"\n📊 Records: {len(records)}")
    
    # Verify columns
    expected_cols = ['timestamp_ms', 'subject_id', 'GSR', 'BPM', 
                     'RR_interval', 'skin_temp']
    actual_cols = list(records[0].keys()) if records else []
    
    if actual_cols != expected_cols:
        print(f"\n❌ FAIL: Column mismatch")
        print(f"   Expected: {expected_cols}")
        print(f"   Got: {actual_cols}")
        return False
    
    print(f"✓ Columns correct: {expected_cols}")
    
    # Verify at least 20 records
    if len(records) < 20:
        print(f"\n❌ FAIL: Expected at least 20 records, got {len(records)}")
        return False
    
    print(f"✓ Record count sufficient (≥20)")
    
    # Verify no NaNs
    for i, record in enumerate(records):
        for col in expected_cols:
            if col == 'subject_id':
                continue
            try:
                float(record[col])
            except ValueError:
                print(f"\n❌ FAIL: Invalid value in record {i}, column {col}: {record[col]}")
                return False
    
    print(f"✓ All numeric values valid (no NaNs)")
    
    # Verify timestamps increase
    timestamps = [int(r['timestamp_ms']) for r in records]
    if timestamps != sorted(timestamps):
        print(f"\n❌ FAIL: Timestamps not monotonically increasing")
        return False
    
    print(f"✓ Timestamps monotonically increasing")
    
    # Verify spacing is roughly 15 seconds
    intervals = [timestamps[i+1] - timestamps[i] for i in range(len(timestamps)-1)]
    avg_interval = sum(intervals) / len(intervals)
    
    print(f"\n⏱️  Timing Analysis:")
    print(f"   Average interval: {avg_interval/1000:.1f} seconds")
    print(f"   Min interval: {min(intervals)/1000:.1f} seconds")
    print(f"   Max interval: {max(intervals)/1000:.1f} seconds")
    
    if not (10000 <= avg_interval <= 20000):  # 10-20 seconds
        print(f"\n⚠️  WARNING: Average interval outside expected range (10-20s)")
    else:
        print(f"✓ Average interval reasonable (~15s)")
    
    # Verify value ranges
    validation_ranges = {
        'GSR': (0.0, 100.0),
        'BPM': (30, 220),
        'RR_interval': (300, 2000),
        'skin_temp': (20.0, 42.0)
    }
    
    print(f"\n🔍 Value Range Validation:")
    all_valid = True
    for col, (min_val, max_val) in validation_ranges.items():
        values = [float(r[col]) for r in records]
        actual_min = min(values)
        actual_max = max(values)
        
        if not (min_val <= actual_min and actual_max <= max_val):
            print(f"   ❌ {col}: [{actual_min}, {actual_max}] outside [{min_val}, {max_val}]")
            all_valid = False
        else:
            print(f"   ✓ {col}: [{actual_min:.1f}, {actual_max:.1f}] within [{min_val}, {max_val}]")
    
    if not all_valid:
        print(f"\n❌ FAIL: Some values outside acceptable ranges")
        return False
    
    print(f"\n✅ PASS: Demo CSV format validation complete")
    return True


def test_replay_simulation():
    """Test 2: Verify replay script can be imported and run."""
    print("\n\n" + "=" * 60)
    print("TEST 2: Replay Script Import")
    print("=" * 60)
    
    try:
        sys.path.insert(0, str(PROJECT_ROOT / "capture"))
        import replay_csv
        print("✓ Successfully imported replay_csv module")
        
        # Check CSVReplayer class exists
        if not hasattr(replay_csv, 'CSVReplayer'):
            print("❌ FAIL: CSVReplayer class not found")
            return False
        
        print("✓ CSVReplayer class found")
        
        # Instantiate with demo file
        demo_file = PROJECT_ROOT / "output" / "sessions" / "demo_S01_20241002_120000.csv"
        
        replayer = replay_csv.CSVReplayer(
            input_file=str(demo_file),
            speed=10.0  # Fast speed for testing
        )
        
        print("✓ CSVReplayer instantiated successfully")
        print(f"   Input: {demo_file.name}")
        print(f"   Speed: 10x")
        
        print("\n✅ PASS: Replay script import successful")
        return True
        
    except Exception as e:
        print(f"\n❌ FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_serial_logger_import():
    """Test 3: Verify serial logger can be imported."""
    print("\n\n" + "=" * 60)
    print("TEST 3: Serial Logger Import")
    print("=" * 60)
    
    try:
        sys.path.insert(0, str(PROJECT_ROOT / "capture"))
        import serial_logger
        print("✓ Successfully imported serial_logger module")
        
        # Check SerialLogger class exists
        if not hasattr(serial_logger, 'SerialLogger'):
            print("❌ FAIL: SerialLogger class not found")
            return False
        
        print("✓ SerialLogger class found")
        
        # Check validation ranges
        logger_class = serial_logger.SerialLogger
        required_attrs = ['GSR_MIN', 'GSR_MAX', 'BPM_MIN', 'BPM_MAX', 
                         'RR_MIN', 'RR_MAX', 'TEMP_MIN', 'TEMP_MAX']
        
        for attr in required_attrs:
            if not hasattr(logger_class, attr):
                print(f"❌ FAIL: Missing attribute: {attr}")
                return False
        
        print(f"✓ All validation range constants defined")
        
        print(f"\n📏 Validation Ranges:")
        print(f"   GSR: {logger_class.GSR_MIN} - {logger_class.GSR_MAX} μS")
        print(f"   BPM: {logger_class.BPM_MIN} - {logger_class.BPM_MAX}")
        print(f"   RR: {logger_class.RR_MIN} - {logger_class.RR_MAX} ms")
        print(f"   Temp: {logger_class.TEMP_MIN} - {logger_class.TEMP_MAX} °C")
        
        print("\n✅ PASS: Serial logger import successful")
        return True
        
    except Exception as e:
        print(f"\n❌ FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_validation_logic():
    """Test 4: Test record validation logic."""
    print("\n\n" + "=" * 60)
    print("TEST 4: Validation Logic")
    print("=" * 60)
    
    try:
        sys.path.insert(0, str(PROJECT_ROOT / "capture"))
        from serial_logger import SerialLogger
        
        # Create dummy logger instance
        logger = SerialLogger(port='dummy', subject_id='TEST')
        
        # Test valid record
        valid_record = {
            'GSR': '5.5',
            'BPM': '75',
            'RR_interval': '800',
            'skin_temp': '32.5'
        }
        
        if not logger.validate_record(valid_record):
            print(f"❌ FAIL: Valid record rejected")
            return False
        
        print(f"✓ Valid record accepted: {valid_record}")
        
        # Test invalid GSR (too high)
        invalid_gsr = valid_record.copy()
        invalid_gsr['GSR'] = '150.0'
        
        if logger.validate_record(invalid_gsr):
            print(f"❌ FAIL: Invalid GSR not rejected: {invalid_gsr['GSR']}")
            return False
        
        print(f"✓ Invalid GSR rejected: {invalid_gsr['GSR']}")
        
        # Test invalid BPM (too low)
        invalid_bpm = valid_record.copy()
        invalid_bpm['BPM'] = '20'
        
        if logger.validate_record(invalid_bpm):
            print(f"❌ FAIL: Invalid BPM not rejected: {invalid_bpm['BPM']}")
            return False
        
        print(f"✓ Invalid BPM rejected: {invalid_bpm['BPM']}")
        
        # Test invalid temperature (too high)
        invalid_temp = valid_record.copy()
        invalid_temp['skin_temp'] = '50.0'
        
        if logger.validate_record(invalid_temp):
            print(f"❌ FAIL: Invalid temp not rejected: {invalid_temp['skin_temp']}")
            return False
        
        print(f"✓ Invalid temp rejected: {invalid_temp['skin_temp']}")
        
        print("\n✅ PASS: Validation logic working correctly")
        return True
        
    except Exception as e:
        print(f"\n❌ FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all Epic 1 tests."""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "EPIC 1: SERIAL LOGGER TEST SUITE" + " " * 15 + "║")
    print("╚" + "=" * 58 + "╝")
    print()
    
    tests = [
        test_demo_csv_format,
        test_replay_simulation,
        test_serial_logger_import,
        test_validation_logic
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
        print("\n🎉 All tests passed! Epic 1 is ready.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please fix before proceeding.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
