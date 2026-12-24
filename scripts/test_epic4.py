"""
Epic 4 Test Suite: Model Inference, P-CSI, and Interventions
=============================================================

Tests:
1. Model loading and inference
2. P-CSI calculation with all components
3. Intervention tier assignment
4. Full end-to-end pipeline
5. Multi-subject engine

Author: StressSense-360 Team
Date: 2024-10-02
"""

import sys
from pathlib import Path
import logging
from datetime import datetime, timedelta

import numpy as np
import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from pipeline.inference import StressPredictor
from pipeline.pcsi import PCSICalculator
from pipeline.intervention import InterventionSelector
from pipeline.engine import StressSenseEngine, MultiSubjectEngine

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def test_1_model_inference():
    """Test 1: Model loading and inference."""
    print("\n" + "=" * 70)
    print("TEST 1: Model Inference")
    print("=" * 70)
    
    model_path = "results/models/Full LSTM-TCN (Multimodal)_fold1.pth"
    if not Path(model_path).exists():
        print(f"❌ FAIL: Model not found at {model_path}")
        return False
    
    try:
        # Initialize predictor
        predictor = StressPredictor(model_path=model_path, device="cpu")
        print(f"✓ Model loaded from {model_path}")
        
        # Create dummy sequence (1, 10, 22)
        sequence = torch.randn(1, 10, 22)
        print(f"✓ Created dummy sequence: shape {sequence.shape}")
        
        # Single prediction
        pred = predictor.predict(sequence)
        print(f"✓ Single prediction: stress_prob={pred['stress_prob']:.4f}, class={pred['stress_class']}")
        
        assert 0.0 <= pred["stress_prob"] <= 1.0, "Stress probability out of bounds"
        assert pred["stress_class"] in [0, 1, 2, 3], "Invalid stress class (expected 0-3)"
        
        # Batch prediction
        batch = torch.randn(5, 10, 22)
        batch_preds = predictor.predict_batch(batch)
        print(f"✓ Batch prediction: {len(batch_preds)} predictions")
        
        assert len(batch_preds) == 5, "Batch size mismatch"
        for bp in batch_preds:
            assert 0.0 <= bp["stress_prob"] <= 1.0
            assert bp["stress_class"] in [0, 1, 2, 3]
        
        print("\n✅ TEST 1 PASSED: Model inference working correctly")
        return True
        
    except Exception as e:
        print(f"\n❌ TEST 1 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_2_pcsi_calculation():
    """Test 2: P-CSI calculation with all components."""
    print("\n" + "=" * 70)
    print("TEST 2: P-CSI Calculation")
    print("=" * 70)
    
    try:
        calculator = PCSICalculator()
        print("✓ PCSICalculator initialized")
        
        # Test case 1: Constant low stress (should have low P-CSI)
        low_stress = [0.2] * 20
        for prob in low_stress:
            pcsi_raw, pcsi_std = calculator.add_forecast(prob, discordance=0.3)
        
        result_low = calculator.get_components()
        result_low['P_CSI'] = pcsi_raw  # Use raw P-CSI for comparison
        
        print(f"✓ Low stress: P-CSI={pcsi_raw:.2f}")
        print(f"  Components: S_t={result_low['S_t']:.2f}, R_t={result_low['R_t']:.2f}, "
              f"N_t={result_low['N_t']:.2f}")
        
        # Reset for next test
        calculator.reset()
        
        # Test case 2: Constant high stress (should have high P-CSI with high R_t)
        high_stress = [0.9] * 20
        for prob in high_stress:
            pcsi_raw, pcsi_std = calculator.add_forecast(prob, discordance=0.3)
        
        result_high = calculator.get_components()
        result_high['P_CSI'] = pcsi_raw
        
        print(f"✓ High stress: P-CSI={pcsi_raw:.2f}")
        print(f"  Components: S_t={result_high['S_t']:.2f}, R_t={result_high['R_t']:.2f}, "
              f"N_t={result_high['N_t']:.2f}")
        
        assert result_high["R_t"] > result_low["R_t"], "High stress should have higher R_t"
        
        # Reset for next test
        calculator.reset()
        
        # Test case 3: Increasing stress (should have positive S_t)
        increasing = list(np.linspace(0.3, 0.9, 20))
        for prob in increasing:
            pcsi_raw, pcsi_std = calculator.add_forecast(prob, discordance=0.3)
        
        result_inc = calculator.get_components()
        result_inc['P_CSI'] = pcsi_raw
        
        print(f"✓ Increasing stress: P-CSI={pcsi_raw:.2f}")
        print(f"  Components: S_t={result_inc['S_t']:.2f}, R_t={result_inc['R_t']:.2f}, "
              f"N_t={result_inc['N_t']:.2f}")
        
        assert result_inc["S_t"] > 0.5, "Increasing trend should have S_t > 0.5"
        
        # Reset for next test
        calculator.reset()
        
        # Test case 4: Oscillating stress (should have high N_t)
        oscillating = [0.3 if i % 2 == 0 else 0.7 for i in range(20)]
        for prob in oscillating:
            pcsi_raw, pcsi_std = calculator.add_forecast(prob, discordance=0.3)
        
        result_osc = calculator.get_components()
        result_osc['P_CSI'] = pcsi_raw
        
        print(f"✓ Oscillating stress: P-CSI={pcsi_raw:.2f}")
        print(f"  Components: S_t={result_osc['S_t']:.2f}, R_t={result_osc['R_t']:.2f}, "
              f"N_t={result_osc['N_t']:.2f}")
        
        assert result_osc["N_t"] > result_inc["N_t"], "Oscillating should have more crossings"
        
        print("\n✅ TEST 2 PASSED: P-CSI calculation working correctly")
        return True
        
    except Exception as e:
        print(f"\n❌ TEST 2 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_3_intervention_selection():
    """Test 3: Intervention tier assignment."""
    print("\n" + "=" * 70)
    print("TEST 3: Intervention Selection")
    print("=" * 70)
    
    try:
        from pipeline.intervention import InterventionSelector, InterventionTier
        
        # Use data-driven thresholds
        selector = InterventionSelector()
        print(f"✓ InterventionSelector initialized with default thresholds")
        
        # Test Tier 0 (no intervention)
        tier0, msg0 = selector.select_intervention(pcsi_raw=10.0, forecast_prob=0.3)
        print(f"✓ P-CSI=10.0, forecast=0.3 → Tier {tier0.value} (triggered={tier0 != InterventionTier.NONE})")
        assert tier0 == InterventionTier.NONE, "Should be Tier 0"
        assert msg0 is None, "Should not have message"
        
        # Test Tier 1 (low)
        tier1, msg1 = selector.select_intervention(pcsi_raw=20.0, forecast_prob=0.5)
        print(f"✓ P-CSI=20.0, forecast=0.5 → Tier {tier1.value} (triggered={tier1 != InterventionTier.NONE})")
        print(f"  Message: {msg1[:60] if msg1 else 'None'}...")
        assert tier1 == InterventionTier.TIER1_NUDGE, "Should be Tier 1"
        assert msg1 is not None, "Should have message"
        
        # Test Tier 2 (medium)
        tier2, msg2 = selector.select_intervention(pcsi_raw=30.0, forecast_prob=0.7)
        print(f"✓ P-CSI=30.0, forecast=0.7 → Tier {tier2.value} (triggered={tier2 != InterventionTier.NONE})")
        print(f"  Message: {msg2[:60] if msg2 else 'None'}...")
        assert tier2 == InterventionTier.TIER2_ACTIVE, "Should be Tier 2"
        assert msg2 is not None, "Should have message"
        
        # Test Tier 3 (high)
        tier3, msg3 = selector.select_intervention(pcsi_raw=40.0, forecast_prob=0.85)
        print(f"✓ P-CSI=40.0, forecast=0.85 → Tier {tier3.value} (triggered={tier3 != InterventionTier.NONE})")
        print(f"  Message: {msg3[:60] if msg3 else 'None'}...")
        assert tier3 == InterventionTier.TIER3_ALERT, "Should be Tier 3"
        assert msg3 is not None, "Should have message"
        
        # Test Tier 2/3 trigger by forecast_prob >= 0.98
        tier_forecast, msg_forecast = selector.select_intervention(pcsi_raw=10.0, forecast_prob=0.99)
        print(f"✓ P-CSI=10.0, forecast=0.99 → Tier {tier_forecast.value} (forecast trigger)")
        assert tier_forecast.value >= 2, "High forecast should trigger Tier 2 or 3"
        
        print("\n✅ TEST 3 PASSED: Intervention selection working correctly")
        return True
        
    except Exception as e:
        print(f"\n❌ TEST 3 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_4_end_to_end_pipeline():
    """Test 4: Full end-to-end pipeline."""
    print("\n" + "=" * 70)
    print("TEST 4: End-to-End Pipeline")
    print("=" * 70)
    
    model_path = "results/models/Full LSTM-TCN (Multimodal)_fold1.pth"
    if not Path(model_path).exists():
        print(f"❌ FAIL: Model not found at {model_path}")
        return False
    
    try:
        # Initialize engine
        engine = StressSenseEngine(
            model_path=model_path,
            subject_id="TEST_S01",
            window_size=5,
            window_step=2,
            sequence_length=10,
            device="cpu"
        )
        print("✓ StressSenseEngine initialized")
        
        # Generate test records (60 records to ensure predictions)
        base_time = datetime.now()
        records = []
        
        for i in range(60):
            # Simulate gradual stress increase
            stress_factor = min(i / 30.0, 1.0)
            
            record = {
                "timestamp": base_time + timedelta(seconds=i * 15),
                "GSR": 2.0 + stress_factor * 8.0 + np.random.randn() * 0.5,
                "BPM": 65 + stress_factor * 25 + np.random.randn() * 3,
                "RR_interval": 920 - stress_factor * 200 + np.random.randn() * 30,
                "skin_temp": 32.0 + stress_factor * 2.0 + np.random.randn() * 0.3,
                "SDNN": None,  # Will be computed by HRV calculator in real pipeline
                "RMSSD": None,
                "pNN50": None
            }
            records.append(record)
        
        print(f"✓ Generated {len(records)} test records")
        
        # Process records
        results = []
        for i, record in enumerate(records):
            result = engine.process_record(record)
            if result:
                results.append(result)
                print(f"  Record {i+1}: Intervention Tier {result['intervention']['tier']} "
                      f"(P-CSI={result['pcsi_score']:.2f})")
        
        # Get statistics
        stats = engine.get_statistics()
        print(f"\n✓ Processing complete:")
        print(f"  Records processed: {stats['records_processed']}")
        print(f"  Windows created: {stats['windows_created']}")
        print(f"  Sequences created: {stats['sequences_created']}")
        print(f"  Predictions made: {stats['predictions_made']}")
        print(f"  Interventions triggered: {stats['interventions_triggered']}")
        
        # Verify pipeline progression
        assert stats["records_processed"] == 60, "Should process all records"
        assert stats["windows_created"] > 0, "Should create windows"
        assert stats["sequences_created"] > 0, "Should create sequences"
        assert stats["predictions_made"] > 0, "Should make predictions"
        
        # Verify results structure
        for result in results:
            assert "stress_prob" in result
            assert "stress_class" in result
            assert "pcsi_score" in result
            assert "pcsi_components" in result
            assert "intervention" in result
            assert "record_idx" in result
            assert "timestamp" in result
        
        print(f"\n✓ All {len(results)} intervention results have correct structure")
        print("\n✅ TEST 4 PASSED: End-to-end pipeline working correctly")
        return True
        
    except Exception as e:
        print(f"\n❌ TEST 4 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_5_multi_subject_engine():
    """Test 5: Multi-subject engine."""
    print("\n" + "=" * 70)
    print("TEST 5: Multi-Subject Engine")
    print("=" * 70)
    
    model_path = "results/models/Full LSTM-TCN (Multimodal)_fold1.pth"
    if not Path(model_path).exists():
        print(f"❌ FAIL: Model not found at {model_path}")
        return False
    
    try:
        # Initialize multi-subject engine
        subjects = ["S01", "S02", "S03"]
        multi_engine = MultiSubjectEngine(
            model_path=model_path,
            subject_ids=subjects,
            device="cpu"
        )
        print(f"✓ MultiSubjectEngine initialized for {len(subjects)} subjects")
        
        # Generate records for each subject
        base_time = datetime.now()
        
        for subject_id in subjects:
            print(f"\n  Processing {subject_id}...")
            
            # 50 records per subject (enough for predictions)
            for i in range(50):
                # Different stress patterns per subject
                if subject_id == "S01":
                    stress_factor = 0.3  # Low stress
                elif subject_id == "S02":
                    stress_factor = 0.6  # Medium stress
                else:
                    stress_factor = 0.9  # High stress
                
                record = {
                    "timestamp": base_time + timedelta(seconds=i * 15),
                    "GSR": 2.0 + stress_factor * 8.0 + np.random.randn() * 0.5,
                    "BPM": 65 + stress_factor * 25 + np.random.randn() * 3,
                    "RR_interval": 920 - stress_factor * 200 + np.random.randn() * 30,
                    "skin_temp": 32.0 + stress_factor * 2.0 + np.random.randn() * 0.3,
                    "SDNN": None,
                    "RMSSD": None,
                    "pNN50": None
                }
                
                result = multi_engine.process_record(subject_id, record)
                if result and i == 49:  # Print last result
                    print(f"    Final P-CSI: {result['pcsi_score']:.2f}")
        
        # Get individual statistics
        all_stats = multi_engine.get_all_statistics()
        print(f"\n✓ Individual statistics:")
        for subject_id, stats in all_stats.items():
            pcsi_str = f"{stats['current_pcsi']:.2f}" if stats['current_pcsi'] else "N/A"
            print(f"  {subject_id}: {stats['predictions_made']} predictions, "
                  f"{stats['interventions_triggered']} interventions, "
                  f"P-CSI={pcsi_str}")
        
        # Get aggregate statistics
        agg_stats = multi_engine.get_aggregate_statistics()
        print(f"\n✓ Aggregate statistics:")
        print(f"  Total records: {agg_stats['total_records']}")
        print(f"  Total predictions: {agg_stats['total_predictions']}")
        print(f"  Total interventions: {agg_stats['total_interventions']}")
        avg_pcsi_str = f"{agg_stats['avg_pcsi']:.2f}" if agg_stats['avg_pcsi'] else "N/A"
        print(f"  Avg P-CSI: {avg_pcsi_str}")
        
        # Verify all subjects processed
        assert len(all_stats) == len(subjects), "Should have stats for all subjects"
        for subject_id in subjects:
            assert all_stats[subject_id]["records_processed"] == 50
            assert all_stats[subject_id]["predictions_made"] > 0
        
        assert agg_stats["total_records"] == 150, "Should process 150 total records"
        assert agg_stats["subjects"] == 3, "Should track 3 subjects"
        
        print("\n✅ TEST 5 PASSED: Multi-subject engine working correctly")
        return True
        
    except Exception as e:
        print(f"\n❌ TEST 5 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all Epic 4 tests."""
    print("\n" + "=" * 70)
    print("EPIC 4 TEST SUITE: Model Inference, P-CSI, and Interventions")
    print("=" * 70)
    
    tests = [
        ("Model Inference", test_1_model_inference),
        ("P-CSI Calculation", test_2_pcsi_calculation),
        ("Intervention Selection", test_3_intervention_selection),
        ("End-to-End Pipeline", test_4_end_to_end_pipeline),
        ("Multi-Subject Engine", test_5_multi_subject_engine)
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
        print("\n🎉 ALL TESTS PASSED! Epic 4 complete.")
        return 0
    else:
        print(f"\n⚠️  {total_count - passed_count} test(s) failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
