"""
Simple Pipeline Runner
======================

Easy-to-use script to run the StressSense-360 pipeline on CSV data.

Usage:
    # Run on demo data
    python scripts/run_pipeline.py

    # Run on your own CSV
    python scripts/run_pipeline.py --input path/to/your/data.csv
    
    # Save predictions to file
    python scripts/run_pipeline.py --output results.csv
    
    # Verbose mode (show each prediction)
    python scripts/run_pipeline.py --verbose

Author: StressSense-360 Team
Date: 2024-10-02
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import argparse
import pandas as pd
import numpy as np
from datetime import datetime
from pipeline.engine import StressSenseEngine


def main():
    parser = argparse.ArgumentParser(
        description="Run StressSense-360 pipeline on CSV data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run on demo data
  python scripts/run_pipeline.py
  
  # Run on your CSV
  python scripts/run_pipeline.py --input data/my_session.csv
  
  # Save predictions
  python scripts/run_pipeline.py --input data.csv --output predictions.csv
  
  # Verbose mode
  python scripts/run_pipeline.py --verbose
        """
    )
    
    parser.add_argument(
        '--input', '-i',
        default='output/sessions/demo_long_S01_20241002.csv',
        help='Input CSV file path (default: demo data)'
    )
    
    parser.add_argument(
        '--output', '-o',
        help='Output CSV file to save predictions (optional)'
    )
    
    parser.add_argument(
        '--model', '-m',
        default='results/models/Full LSTM-TCN (Multimodal)_fold1.pth',
        help='Model checkpoint path'
    )
    
    parser.add_argument(
        '--subject', '-s',
        default='S01',
        help='Subject ID'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Show detailed output for each prediction'
    )
    
    args = parser.parse_args()
    
    # Check if input file exists
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Error: Input file not found: {args.input}")
        print(f"\nAvailable demo files:")
        demo_dir = Path("output/sessions")
        if demo_dir.exists():
            for f in demo_dir.glob("*.csv"):
                print(f"  • {f}")
        return 1
    
    # Check if model exists
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ Error: Model not found: {args.model}")
        print(f"\nAvailable models:")
        model_dir = Path("results/models")
        if model_dir.exists():
            for f in model_dir.glob("*.pth"):
                print(f"  • {f}")
        return 1
    
    print("=" * 70)
    print("🧠 StressSense-360 Pipeline Runner")
    print("=" * 70)
    print(f"Input:   {args.input}")
    print(f"Model:   {args.model}")
    print(f"Subject: {args.subject}")
    print("=" * 70)
    
    # Load data
    print("\n📊 Loading data...")
    try:
        df = pd.read_csv(args.input, comment='#')
        print(f"  ✓ Loaded {len(df)} records")
    except Exception as e:
        print(f"  ❌ Failed to load CSV: {e}")
        return 1
    
    # Required columns
    required_cols = ["GSR", "BPM", "RR_interval", "skin_temp"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        print(f"  ❌ Missing columns: {missing}")
        print(f"  Available columns: {list(df.columns)}")
        return 1
    
    # Initialize engine
    print("\n🚀 Initializing pipeline...")
    try:
        engine = StressSenseEngine(
            model_path=str(model_path),
            subject_id=args.subject
        )
        print("  ✓ Engine initialized")
    except Exception as e:
        print(f"  ❌ Failed to initialize engine: {e}")
        return 1
    
    # Process records
    print("\n⚙️  Processing records...")
    predictions = []
    prediction_count = 0
    record_count = 0
    
    # Prepare records with proper timestamp handling
    for idx, row in df.iterrows():
        record_count += 1
        
        # Convert row to dict and ensure proper types
        record = {
            "GSR": float(row["GSR"]),
            "BPM": float(row["BPM"]),
            "RR_interval": float(row["RR_interval"]),
            "skin_temp": float(row["skin_temp"]),
            "SDNN": row.get("SDNN"),
            "RMSSD": row.get("RMSSD"),
            "pNN50": row.get("pNN50")
        }
        
        # Handle timestamp properly
        if 'timestamp' in df.columns:
            ts_val = row["timestamp"]
            if isinstance(ts_val, str):
                record["timestamp"] = pd.to_datetime(ts_val)
            else:
                # Assume it's milliseconds if it's a number
                record["timestamp"] = datetime.fromtimestamp(float(ts_val) / 1000)
        elif 'timestamp_ms' in df.columns:
            record["timestamp"] = datetime.fromtimestamp(float(row["timestamp_ms"]) / 1000)
        else:
            record["timestamp"] = datetime.now()
        
        # Debug first record
        if record_count == 1 and args.verbose:
            print(f"\n  First record: {record}")
        
        # Process through pipeline
        result = engine.process_record(record)
        
        if result:
            prediction_count += 1
            predictions.append({
                'record_index': idx,
                'timestamp': record.get('timestamp', idx),
                'stress_class': result['stress_class'],
                'stress_prob': result['stress_prob'],
                'forecast_prob': result['forecast_prob'],
                'pcsi_score': result['pcsi_score'],
                'pcsi_raw': result['pcsi_raw'],
                'intervention_tier': result['intervention']['tier'],
                'intervention_message': result['intervention']['message']
            })
            
            if args.verbose:
                print(f"\n  Prediction #{prediction_count} (record {idx}):")
                print(f"    Stress Class:  {result['stress_class']} (prob: {result['stress_prob']:.3f})")
                print(f"    Forecast Prob: {result['forecast_prob']:.3f}")
                print(f"    P-CSI Score:   {result['pcsi_score']:.2f} (raw: {result['pcsi_raw']:.2f})")
                print(f"    Intervention:  Tier {result['intervention']['tier']} - {result['intervention']['message']}")
    
    # Summary statistics
    print("\n" + "=" * 70)
    print("📈 Pipeline Summary")
    print("=" * 70)
    
    # Get engine statistics
    stats = engine.get_statistics()
    
    print(f"Total records processed:  {record_count}")
    print(f"Windows created:          {stats.get('windows_created', 0)}")
    print(f"Sequences created:        {stats.get('sequences_created', 0)}")
    print(f"Predictions made:         {stats.get('predictions_made', 0)}")
    print(f"Interventions triggered:  {len(predictions)}")
    
    if len(predictions) == 0 and stats.get('predictions_made', 0) > 0:
        print(f"\n📌 Note: {stats.get('predictions_made', 0)} predictions were made,")
        print(f"   but no interventions were triggered (all stress levels below threshold).")
        print(f"   This is NORMAL for low-stress data.")
        print(f"\n   To see ALL predictions (not just interventions), check:")
        print(f"   • Engine prediction history: {len(engine.prediction_history)} values")
        print(f"   • Engine P-CSI history: {len(engine.pcsi_history)} values")
    
    elif prediction_count == 0:
        print(f"\n⚠️  No predictions generated.")
        print(f"   The pipeline needs:")
        print(f"   • At least 5 records to form a window")
        print(f"   • At least 10 windows to form a sequence")
        print(f"   • Therefore minimum ~50 records for first prediction")
        print(f"\n   Your data has {record_count} records, windows={stats.get('windows_created', 0)}, sequences={stats.get('sequences_created', 0)}")
    
    # Show prediction statistics even if no interventions
    if stats.get('predictions_made', 0) > 0 and len(engine.prediction_history) > 0:
        pred_array = np.array(engine.prediction_history)
        pcsi_array = np.array(engine.pcsi_history)
        
        print(f"\n📊 Prediction Statistics (from engine history):")
        print(f"  Stress Probability:")
        print(f"    Mean:   {pred_array.mean():.3f}")
        print(f"    Std:    {pred_array.std():.3f}")
        print(f"    Min:    {pred_array.min():.3f}")
        print(f"    Max:    {pred_array.max():.3f}")
        
        print(f"\n  P-CSI Scores:")
        print(f"    Mean:   {pcsi_array.mean():.2f}")
        print(f"    Std:    {pcsi_array.std():.2f}")
        print(f"    Min:    {pcsi_array.min():.2f}")
        print(f"    Max:    {pcsi_array.max():.2f}")
    
    if predictions:
        pred_df = pd.DataFrame(predictions)
        
        print(f"\nStress Distribution:")
        stress_counts = pred_df['stress_class'].value_counts().sort_index()
        stress_labels = {0: 'Baseline', 1: 'Low', 2: 'Medium', 3: 'High'}
        for cls, count in stress_counts.items():
            pct = count / len(pred_df) * 100
            print(f"  Class {cls} ({stress_labels[cls]:8s}): {count:3d} ({pct:5.1f}%)")
        
        print(f"\nP-CSI Statistics:")
        print(f"  Mean:   {pred_df['pcsi_score'].mean():6.2f}")
        print(f"  Std:    {pred_df['pcsi_score'].std():6.2f}")
        print(f"  Min:    {pred_df['pcsi_score'].min():6.2f}")
        print(f"  Max:    {pred_df['pcsi_score'].max():6.2f}")
        
        print(f"\nIntervention Distribution:")
        tier_counts = pred_df['intervention_tier'].value_counts().sort_index()
        tier_labels = {0: 'None', 1: 'Nudge', 2: 'Active', 3: 'Alert'}
        for tier, count in tier_counts.items():
            pct = count / len(pred_df) * 100
            print(f"  Tier {tier} ({tier_labels[tier]:6s}): {count:3d} ({pct:5.1f}%)")
        
        # Save output if requested
        if args.output:
            output_path = Path(args.output)
            pred_df.to_csv(output_path, index=False)
            print(f"\n💾 Predictions saved to: {output_path}")
    
    print("\n" + "=" * 70)
    print("✅ Pipeline execution complete!")
    print("=" * 70)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
