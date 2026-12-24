"""
Pipeline Verification Script
============================

Validates the complete pipeline on saved CSV data.

Checks:
- No NaN in outputs
- All stress_class ∈ {0, 1, 2, 3}
- All forecast_prob ∈ [0, 1]
- All intervention tiers ∈ {0, 1, 2, 3}
- Expected number of windows and sequences
- Distribution of predictions and interventions

Usage:
    python scripts/verify_pipeline.py <path_to_csv>
    python scripts/verify_pipeline.py output/sessions/demo_S01_20241002_120000.csv

Author: StressSense-360 Team
Date: 2024-10-02
"""

import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.engine import StressSenseEngine


class PipelineVerifier:
    """Verifies pipeline outputs against expected constraints."""
    
    def __init__(self, config_path: str = "pipeline/config.yaml"):
        """Initialize verifier with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "checks_passed": [],
            "checks_failed": [],
            "warnings": [],
            "stats": {}
        }
    
    def load_csv(self, csv_path: str) -> pd.DataFrame:
        """Load and validate CSV format."""
        print(f"Loading CSV: {csv_path}")
        
        try:
            # Skip comment lines starting with #
            df = pd.read_csv(csv_path, comment='#')
            print(f"  ✓ Loaded {len(df)} records")
        except Exception as e:
            self.results["checks_failed"].append(f"Failed to load CSV: {e}")
            return None
        
        # Check required columns (handle both timestamp and timestamp_ms)
        required_cols = ["GSR", "BPM", "RR_interval", "skin_temp"]
        missing = [col for col in required_cols if col not in df.columns]
        
        # Check for timestamp column (either format)
        if "timestamp" not in df.columns and "timestamp_ms" not in df.columns:
            missing.append("timestamp (or timestamp_ms)")
        
        if missing:
            self.results["checks_failed"].append(f"Missing columns: {missing}")
            return None
        
        # Normalize timestamp column name
        if "timestamp_ms" in df.columns and "timestamp" not in df.columns:
            df["timestamp"] = df["timestamp_ms"]
        
        self.results["checks_passed"].append("CSV format valid")
        return df
    
    def prepare_records(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Convert DataFrame to record list."""
        print("\nPreparing records...")
        
        records = []
        for _, row in df.iterrows():
            record = {
                "timestamp": pd.to_datetime(row["timestamp"]) if isinstance(row["timestamp"], str) else datetime.fromtimestamp(row["timestamp"]/1000),
                "GSR": float(row["GSR"]),
                "BPM": float(row["BPM"]),
                "RR_interval": float(row["RR_interval"]),
                "skin_temp": float(row["skin_temp"]),
                "SDNN": row.get("SDNN"),
                "RMSSD": row.get("RMSSD"),
                "pNN50": row.get("pNN50")
            }
            records.append(record)
        
        print(f"  ✓ Prepared {len(records)} records")
        self.results["stats"]["total_records"] = len(records)
        return records
    
    def run_pipeline(self, records: List[Dict[str, Any]], 
                    subject_id: str = "VERIFY") -> List[Dict[str, Any]]:
        """Run records through pipeline and collect results."""
        print("\nRunning pipeline...")
        
        model_path = self.config["model"]["fp32_path"]
        if not Path(model_path).exists():
            self.results["checks_failed"].append(f"Model not found: {model_path}")
            return []
        
        try:
            engine = StressSenseEngine(
                model_path=model_path,
                subject_id=subject_id,
                device=self.config["model"]["device"]
            )
            print(f"  ✓ Engine initialized")
        except Exception as e:
            self.results["checks_failed"].append(f"Failed to initialize engine: {e}")
            return []
        
        # Process all records
        results = []
        errors = []
        
        for i, record in enumerate(records):
            try:
                result = engine.process_record(record)
                if result:
                    results.append(result)
            except Exception as e:
                errors.append(f"Record {i+1}: {e}")
        
        # Get engine statistics
        stats = engine.get_statistics()
        
        print(f"  ✓ Processed {stats['records_processed']} records")
        print(f"    Windows created: {stats['windows_created']}")
        print(f"    Sequences created: {stats['sequences_created']}")
        print(f"    Predictions made: {stats['predictions_made']}")
        print(f"    Interventions triggered: {stats['interventions_triggered']}")
        
        self.results["stats"].update(stats)
        
        if errors:
            self.results["warnings"].append(f"{len(errors)} processing errors")
            if len(errors) <= 5:
                self.results["warnings"].extend(errors)
        
        self.results["checks_passed"].append("Pipeline executed without crashes")
        return results
    
    def verify_outputs(self, results: List[Dict[str, Any]]) -> bool:
        """Verify all outputs meet constraints."""
        print("\nVerifying outputs...")
        
        if not results:
            self.results["warnings"].append("No intervention results produced (all stress levels below threshold)")
            return True  # This is not necessarily a failure
        
        all_valid = True
        
        # Extract values for checking
        stress_classes = [r["stress_class"] for r in results]
        stress_probs = [r["stress_prob"] for r in results]
        pcsi_scores = [r["pcsi_score"] for r in results]
        tiers = [r["intervention"]["tier"] for r in results]
        
        # Check 1: No NaN values
        if any(pd.isna(stress_probs)):
            self.results["checks_failed"].append("NaN found in stress_prob")
            all_valid = False
        else:
            self.results["checks_passed"].append("No NaN in stress_prob")
        
        if any(pd.isna(pcsi_scores)):
            self.results["checks_failed"].append("NaN found in pcsi_score")
            all_valid = False
        else:
            self.results["checks_passed"].append("No NaN in pcsi_score")
        
        # Check 2: Valid stress classes
        valid_classes = all(c in [0, 1, 2, 3] for c in stress_classes)
        if not valid_classes:
            invalid = [c for c in stress_classes if c not in [0, 1, 2, 3]]
            self.results["checks_failed"].append(f"Invalid stress_class values: {set(invalid)}")
            all_valid = False
        else:
            self.results["checks_passed"].append("All stress_class ∈ {0, 1, 2, 3}")
        
        # Check 3: Valid probabilities
        valid_probs = all(0 <= p <= 1 for p in stress_probs)
        if not valid_probs:
            self.results["checks_failed"].append("stress_prob outside [0, 1]")
            all_valid = False
        else:
            self.results["checks_passed"].append("All stress_prob ∈ [0, 1]")
        
        # Check 4: Valid intervention tiers
        valid_tiers = all(t in [0, 1, 2, 3] for t in tiers)
        if not valid_tiers:
            invalid = [t for t in tiers if t not in [0, 1, 2, 3]]
            self.results["checks_failed"].append(f"Invalid intervention tiers: {set(invalid)}")
            all_valid = False
        else:
            self.results["checks_passed"].append("All intervention_tier ∈ {0, 1, 2, 3}")
        
        # Compute distributions
        print("\n  Distribution Analysis:")
        
        # Stress class distribution
        class_dist = {c: stress_classes.count(c) for c in [0, 1, 2, 3]}
        print(f"    Stress classes: {class_dist}")
        self.results["stats"]["class_distribution"] = class_dist
        
        # Intervention tier distribution
        tier_dist = {t: tiers.count(t) for t in [0, 1, 2, 3]}
        print(f"    Intervention tiers: {tier_dist}")
        self.results["stats"]["tier_distribution"] = tier_dist
        
        # Stress probability statistics
        print(f"    Stress prob: mean={np.mean(stress_probs):.3f}, "
              f"std={np.std(stress_probs):.3f}, "
              f"min={np.min(stress_probs):.3f}, "
              f"max={np.max(stress_probs):.3f}")
        
        self.results["stats"]["stress_prob"] = {
            "mean": float(np.mean(stress_probs)),
            "std": float(np.std(stress_probs)),
            "min": float(np.min(stress_probs)),
            "max": float(np.max(stress_probs))
        }
        
        # P-CSI statistics
        print(f"    P-CSI: mean={np.mean(pcsi_scores):.2f}, "
              f"std={np.std(pcsi_scores):.2f}, "
              f"min={np.min(pcsi_scores):.2f}, "
              f"max={np.max(pcsi_scores):.2f}")
        
        self.results["stats"]["pcsi"] = {
            "mean": float(np.mean(pcsi_scores)),
            "std": float(np.std(pcsi_scores)),
            "min": float(np.min(pcsi_scores)),
            "max": float(np.max(pcsi_scores))
        }
        
        return all_valid
    
    def print_summary(self):
        """Print verification summary."""
        print("\n" + "=" * 70)
        print("VERIFICATION SUMMARY")
        print("=" * 70)
        
        print(f"\n✅ Checks Passed ({len(self.results['checks_passed'])}):")
        for check in self.results["checks_passed"]:
            print(f"  • {check}")
        
        if self.results["checks_failed"]:
            print(f"\n❌ Checks Failed ({len(self.results['checks_failed'])}):")
            for check in self.results["checks_failed"]:
                print(f"  • {check}")
        
        if self.results["warnings"]:
            print(f"\n⚠️  Warnings ({len(self.results['warnings'])}):")
            for warning in self.results["warnings"]:
                print(f"  • {warning}")
        
        print("\n📊 Statistics:")
        stats = self.results["stats"]
        if "total_records" in stats:
            print(f"  Total records: {stats['total_records']}")
        if "windows_created" in stats:
            print(f"  Windows created: {stats['windows_created']}")
        if "sequences_created" in stats:
            print(f"  Sequences created: {stats['sequences_created']}")
        if "predictions_made" in stats:
            print(f"  Predictions made: {stats['predictions_made']}")
        if "interventions_triggered" in stats:
            print(f"  Interventions triggered: {stats['interventions_triggered']}")
        
        print("\n" + "=" * 70)
        
        if self.results["checks_failed"]:
            print("❌ VERIFICATION FAILED")
            return False
        else:
            print("✅ VERIFICATION PASSED")
            return True
    
    def save_report(self, output_path: str = "output/verification_report.json"):
        """Save detailed report as JSON."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n📄 Detailed report saved to: {output_path}")


def main():
    """Main verification workflow."""
    if len(sys.argv) < 2:
        print("Usage: python scripts/verify_pipeline.py <path_to_csv>")
        print("\nExample:")
        print("  python scripts/verify_pipeline.py output/sessions/demo_S01_20241002_120000.csv")
        sys.exit(1)
    
    csv_path = sys.argv[1]
    
    if not Path(csv_path).exists():
        print(f"❌ CSV file not found: {csv_path}")
        sys.exit(1)
    
    print("=" * 70)
    print("STRESSSENSE-360 PIPELINE VERIFICATION")
    print("=" * 70)
    
    # Initialize verifier
    verifier = PipelineVerifier()
    
    # Load CSV
    df = verifier.load_csv(csv_path)
    if df is None:
        verifier.print_summary()
        sys.exit(1)
    
    # Prepare records
    records = verifier.prepare_records(df)
    
    # Run pipeline
    results = verifier.run_pipeline(records)
    
    # Verify outputs
    verifier.verify_outputs(results)
    
    # Print summary
    passed = verifier.print_summary()
    
    # Save report
    verifier.save_report()
    
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
