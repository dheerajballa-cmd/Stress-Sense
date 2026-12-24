"""
Epic 6 Test Suite: Live Mode & Field Validation
==============================================

Tests:
1. Session Manager functionality
2. Field Validator metrics
3. Export utilities
4. Dashboard v2 imports
5. Integration test

Author: StressSense-360 Team
Date: 2024-11-26
"""

import sys
import time
from pathlib import Path
from datetime import datetime, timedelta

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def test_1_session_manager():
    """Test 1: Session Manager functionality."""
    print("\n" + "=" * 70)
    print("TEST 1: Session Manager")
    print("=" * 70)
    
    try:
        from dashboard.session_manager import SessionManager
        
        # Initialize
        manager = SessionManager(output_dir="output/test_sessions")
        print("✓ SessionManager initialized")
        
        # Start session
        success, msg = manager.start_session("TEST_S01")
        assert success, "Failed to start session"
        print(f"✓ Session started: {msg}")
        
        # Get session info
        info = manager.get_session_info()
        assert info["active"], "Session should be active"
        assert info["subject_id"] == "TEST_S01"
        print(f"✓ Session info retrieved: {info['session_id']}")
        
        # Add phase markers
        time.sleep(0.5)
        success = manager.add_phase_marker("baseline", "Test baseline")
        assert success, "Failed to add phase marker"
        
        time.sleep(0.5)
        success = manager.add_phase_marker("stress", "Test stress")
        assert success, "Failed to add phase marker"
        
        print(f"✓ Added {len(manager.phase_markers)} phase markers")
        
        # Stop session
        session_id_before_stop = manager.session_id  # Save before stopping
        success, msg = manager.stop_session()
        assert success, "Failed to stop session"
        print(f"✓ Session stopped: {msg}")
        
        # Verify files created
        session_dir = Path("output/test_sessions/sessions") / session_id_before_stop
        assert (session_dir / "phase_markers.json").exists(), "Phase markers file not created"
        print("✓ Session files created")
        
        print("\n✅ TEST 1 PASSED: Session Manager working")
        return True
        
    except Exception as e:
        print(f"\n❌ TEST 1 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_2_field_validator():
    """Test 2: Field Validator metrics."""
    print("\n" + "=" * 70)
    print("TEST 2: Field Validator")
    print("=" * 70)
    
    try:
        from dashboard.field_validation import FieldValidator
        import pandas as pd
        import numpy as np
        
        # Initialize
        validator = FieldValidator()
        print("✓ FieldValidator initialized")
        
        # Create test data
        timestamps = [datetime.now() + timedelta(seconds=i*15) for i in range(60)]
        df = pd.DataFrame({
            "timestamp": timestamps,
            "GSR": np.random.uniform(2, 10, 60),
            "BPM": np.random.uniform(60, 100, 60),
            "RR_interval": np.random.uniform(600, 1000, 60),
            "skin_temp": np.random.uniform(31, 34, 60)
        })
        
        print(f"✓ Created test data: {len(df)} records")
        
        # Test signal quality
        quality = validator.compute_signal_quality(df)
        assert quality["total_records"] == 60
        assert quality["valid_percentage"] == 100.0
        print(f"✓ Signal quality computed: {quality['valid_percentage']:.1f}% valid")
        
        # Test phase statistics
        phase_markers = [
            {"timestamp": timestamps[0].isoformat(), "phase": "baseline"},
            {"timestamp": timestamps[20].isoformat(), "phase": "stress"},
            {"timestamp": timestamps[40].isoformat(), "phase": "recovery"}
        ]
        
        phase_stats = validator.compute_phase_statistics(df, phase_markers)
        assert len(phase_stats) > 0
        assert "baseline" in phase_stats
        print(f"✓ Phase statistics computed: {len(phase_stats)} phases")
        
        # Test phase comparison plot
        fig = validator.plot_phase_comparison(df, phase_markers)
        assert fig is not None
        print("✓ Phase comparison plot created")
        
        print("\n✅ TEST 2 PASSED: Field Validator working")
        return True
        
    except Exception as e:
        print(f"\n❌ TEST 2 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_3_export_utilities():
    """Test 3: Export utilities."""
    print("\n" + "=" * 70)
    print("TEST 3: Export Utilities")
    print("=" * 70)
    
    try:
        from dashboard.export_utils import DashboardExporter
        import plotly.graph_objects as go
        import pandas as pd
        
        # Initialize
        exporter = DashboardExporter(output_dir="output/test_export")
        print("✓ DashboardExporter initialized")
        
        # Test figure export (HTML only, PNG requires kaleido)
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=[1, 2, 3, 4], mode='lines', name='test'))
        fig.update_layout(title="Test Plot")
        
        exported_fig = exporter.export_figure(fig, "test_plot", formats=["html", "json"])
        assert "html" in exported_fig
        assert exported_fig["html"].exists()
        print(f"✓ Figure exported: {len(exported_fig)} formats")
        
        # Test metrics export
        metrics = {"accuracy": 0.85, "f1": 0.82, "precision": 0.88}
        metrics_path = exporter.export_metrics(metrics, "test_metrics")
        assert metrics_path.exists()
        print(f"✓ Metrics exported: {metrics_path.name}")
        
        # Test DataFrame export
        df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
        exported_df = exporter.export_dataframe(df, "test_data", formats=["csv", "json"])
        assert "csv" in exported_df
        assert exported_df["csv"].exists()
        print(f"✓ DataFrame exported: {len(exported_df)} formats")
        
        print("\n✅ TEST 3 PASSED: Export utilities working")
        return True
        
    except Exception as e:
        print(f"\n❌ TEST 3 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_4_dashboard_v2_imports():
    """Test 4: Dashboard v2 imports successfully."""
    print("\n" + "=" * 70)
    print("TEST 4: Dashboard v2 Imports")
    print("=" * 70)
    
    try:
        import streamlit as st
        print("✓ Streamlit imported")
        
        sys.path.insert(0, str(PROJECT_ROOT / "dashboard"))
        
        from session_manager import SessionManager
        print("✓ SessionManager imported")
        
        from field_validation import FieldValidator
        print("✓ FieldValidator imported")
        
        from export_utils import DashboardExporter
        print("✓ DashboardExporter imported")
        
        # Import app_v2 (may show Streamlit warnings)
        import app_v2
        print("✓ Dashboard v2 app imported")
        
        print("\n✅ TEST 4 PASSED: All dashboard v2 imports successful")
        return True
        
    except Exception as e:
        print(f"\n❌ TEST 4 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_5_integration():
    """Test 5: Integration - full workflow."""
    print("\n" + "=" * 70)
    print("TEST 5: Integration Test")
    print("=" * 70)
    
    try:
        from dashboard.session_manager import SessionManager
        from dashboard.field_validation import FieldValidator
        from dashboard.export_utils import DashboardExporter
        import pandas as pd
        import numpy as np
        from datetime import datetime, timedelta
        
        # Create a mock session
        manager = SessionManager(output_dir="output/test_integration")
        manager.start_session("INTEGRATION_TEST")
        
        # Add phase markers
        time.sleep(0.3)
        manager.add_phase_marker("baseline")
        time.sleep(0.3)
        manager.add_phase_marker("stress")
        time.sleep(0.3)
        manager.add_phase_marker("recovery")
        
        # Stop session
        manager.stop_session()
        
        print(f"✓ Mock session created with {len(manager.phase_markers)} phases")
        
        # Create mock data
        timestamps = [datetime.now() + timedelta(seconds=i*15) for i in range(60)]
        df = pd.DataFrame({
            "timestamp": timestamps,
            "GSR": np.random.uniform(2, 10, 60),
            "BPM": np.random.uniform(60, 100, 60),
            "RR_interval": np.random.uniform(600, 1000, 60),
            "skin_temp": np.random.uniform(31, 34, 60)
        })
        
        # Analyze with validator
        validator = FieldValidator()
        quality = validator.compute_signal_quality(df)
        phase_stats = validator.compute_phase_statistics(df, manager.phase_markers)
        
        print(f"✓ Quality analysis: {quality['valid_percentage']:.1f}% valid")
        print(f"✓ Phase stats computed for {len(phase_stats)} phases")
        
        # Export results
        exporter = DashboardExporter(output_dir="output/test_integration/export")
        
        session_data = {
            "session_id": manager.session_id,
            "subject_id": "INTEGRATION_TEST"
        }
        
        metrics = {
            "signal_quality": quality,
            "phase_statistics": phase_stats
        }
        
        metrics_path = exporter.export_metrics(metrics, "integration_metrics")
        assert metrics_path.exists()
        
        print(f"✓ Results exported: {metrics_path}")
        
        print("\n✅ TEST 5 PASSED: Integration test successful")
        return True
        
    except Exception as e:
        print(f"\n❌ TEST 5 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all Epic 6 tests."""
    print("\n" + "=" * 70)
    print("EPIC 6 TEST SUITE: Live Mode & Field Validation")
    print("=" * 70)
    
    tests = [
        ("Session Manager", test_1_session_manager),
        ("Field Validator", test_2_field_validator),
        ("Export Utilities", test_3_export_utilities),
        ("Dashboard v2 Imports", test_4_dashboard_v2_imports),
        ("Integration", test_5_integration)
    ]
    
    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n❌ {name} crashed: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {name}")
    
    passed_count = sum(1 for _, p in results if p)
    total_count = len(results)
    
    print(f"\nTotal: {passed_count}/{total_count} tests passed")
    
    if passed_count == total_count:
        print("\n🎉 ALL TESTS PASSED! Epic 6 complete.")
        print("\nTo launch enhanced dashboard:")
        print("  streamlit run dashboard/app_v2.py")
        return 0
    else:
        print(f"\n⚠️  {total_count - passed_count} test(s) failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
