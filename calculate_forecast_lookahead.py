"""
Calculate Forecast Look-Ahead Parameters
=======================================
Determines the correct window look-ahead for 10-15 minute advance prediction
based on the actual sampling rate and windowing structure.
"""

import numpy as np

def calculate_lookahead_parameters():
    """Calculate proper look-ahead parameters for forecast labels"""
    
    print("=== FORECAST LOOK-AHEAD CALCULATION ===\n")
    
    # Current system parameters (from config.yaml and feature_extraction.py)
    SAMPLING_RATE_HZ = 0.083  # ~1 sample per 12 seconds
    WINDOW_SIZE = 5           # rows per window
    STEP_SIZE = 2             # step between windows
    SEQ_LEN = 10              # windows per LSTM sequence
    
    # Time calculations
    seconds_per_sample = 1.0 / SAMPLING_RATE_HZ
    seconds_per_window = WINDOW_SIZE * seconds_per_sample
    seconds_per_step = STEP_SIZE * seconds_per_sample
    
    print("1. Current System Timing:")
    print(f"   Sampling rate: {SAMPLING_RATE_HZ} Hz")
    print(f"   Seconds per sample: {seconds_per_sample:.1f}s")
    print(f"   Window size: {WINDOW_SIZE} rows = {seconds_per_window:.1f}s")
    print(f"   Step size: {STEP_SIZE} rows = {seconds_per_step:.1f}s")
    print(f"   Sequence length: {SEQ_LEN} windows = {SEQ_LEN * seconds_per_step:.1f}s")
    
    # Target forecast horizons
    target_minutes_min = 10
    target_minutes_max = 15
    target_seconds_min = target_minutes_min * 60
    target_seconds_max = target_minutes_max * 60
    
    print(f"\n2. Target Forecast Horizon:")
    print(f"   Target: {target_minutes_min}-{target_minutes_max} minutes")
    print(f"   Target: {target_seconds_min}-{target_seconds_max} seconds")
    
    # Calculate look-ahead in different units
    print(f"\n3. Look-Ahead Calculations:")
    
    # Option A: Look-ahead in raw samples
    lookahead_samples_min = int(target_seconds_min * SAMPLING_RATE_HZ)
    lookahead_samples_max = int(target_seconds_max * SAMPLING_RATE_HZ)
    print(f"   Raw samples: {lookahead_samples_min}-{lookahead_samples_max} samples")
    
    # Option B: Look-ahead in windows (more practical)
    lookahead_windows_min = int(target_seconds_min / seconds_per_step)
    lookahead_windows_max = int(target_seconds_max / seconds_per_step)
    print(f"   Windows: {lookahead_windows_min}-{lookahead_windows_max} windows")
    
    # Option C: Look-ahead accounting for window overlap
    # Each window represents a ~60s period, but steps are ~24s apart
    effective_window_advance = seconds_per_step  # Time advance per window step
    lookahead_steps_min = int(target_seconds_min / effective_window_advance)
    lookahead_steps_max = int(target_seconds_max / effective_window_advance)
    print(f"   Window steps: {lookahead_steps_min}-{lookahead_steps_max} steps")
    
    # Verification: what time horizons do these actually represent?
    print(f"\n4. Verification - Actual Time Horizons:")
    actual_time_min = lookahead_steps_min * effective_window_advance
    actual_time_max = lookahead_steps_max * effective_window_advance
    print(f"   {lookahead_steps_min} steps = {actual_time_min:.1f}s = {actual_time_min/60:.1f} min")
    print(f"   {lookahead_steps_max} steps = {actual_time_max:.1f}s = {actual_time_max/60:.1f} min")
    
    # Recommended parameters
    recommended_lookahead = lookahead_steps_min  # Use 10-minute target
    recommended_range = lookahead_steps_max - lookahead_steps_min
    
    print(f"\n5. Recommended Implementation:")
    print(f"   Primary look-ahead: {recommended_lookahead} windows (≈{actual_time_min/60:.1f} min)")
    print(f"   Range for sensitivity: {lookahead_steps_min}-{lookahead_steps_max} windows")
    print(f"   Implementation: forecast_label = 1 if ANY window in next {recommended_lookahead} windows has stress ≥ 2")
    
    # Current vs. Fixed comparison
    print(f"\n6. Current vs. Fixed:")
    print(f"   Current: 0 look-ahead (immediate prediction)")
    print(f"   Fixed: {recommended_lookahead} windows = {actual_time_min/60:.1f} minutes ahead")
    print(f"   Improvement: +{actual_time_min/60:.1f} minutes of advance warning")
    
    return {
        'lookahead_windows': recommended_lookahead,
        'lookahead_range': (lookahead_steps_min, lookahead_steps_max),
        'actual_minutes': actual_time_min / 60,
        'seconds_per_step': effective_window_advance,
        'window_size': WINDOW_SIZE,
        'step_size': STEP_SIZE
    }

def validate_sequence_availability():
    """Check if we have enough data to implement the forecast look-ahead"""
    
    print("\n=== DATA AVAILABILITY VALIDATION ===\n")
    
    # Load actual data to check sequence lengths
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parent
    sys.path.insert(0, str(ROOT))
    
    from src.sensing.preprocessing import preprocess
    from src.sensing.feature_extraction import build_feature_matrix
    
    df = preprocess()
    feat_df = build_feature_matrix(df)
    
    print("7. Dataset Analysis:")
    print(f"   Total windows: {len(feat_df)}")
    print(f"   Subjects: {feat_df['subject_id'].nunique()}")
    
    # Check per-subject sequence availability
    lookahead_needed = 25  # From calculation above
    seq_len = 10
    min_windows_needed = seq_len + lookahead_needed
    
    print(f"\n8. Sequence Requirements:")
    print(f"   Sequence length: {seq_len} windows")
    print(f"   Look-ahead needed: {lookahead_needed} windows")
    print(f"   Total windows needed per sequence: {min_windows_needed}")
    
    valid_subjects = 0
    total_valid_sequences = 0
    
    for subj, grp in feat_df.groupby('subject_id'):
        subj_windows = len(grp)
        if subj_windows >= min_windows_needed:
            valid_sequences = subj_windows - min_windows_needed + 1
            valid_subjects += 1
            total_valid_sequences += valid_sequences
            print(f"   Subject {subj}: {subj_windows} windows → {valid_sequences} valid sequences")
        else:
            print(f"   Subject {subj}: {subj_windows} windows → INSUFFICIENT (need {min_windows_needed})")
    
    print(f"\n9. Availability Summary:")
    print(f"   Valid subjects: {valid_subjects}/{feat_df['subject_id'].nunique()}")
    print(f"   Total valid sequences: {total_valid_sequences}")
    print(f"   Original sequences (no lookahead): {len(feat_df) - seq_len + 1}")
    print(f"   Sequence reduction: {((len(feat_df) - seq_len + 1) - total_valid_sequences)}")
    
    return total_valid_sequences >= 100  # Need at least 100 sequences for training

if __name__ == "__main__":
    params = calculate_lookahead_parameters()
    is_feasible = validate_sequence_availability()
    
    print(f"\n=== FINAL RECOMMENDATION ===")
    if is_feasible:
        print("✅ Implementation is FEASIBLE with current data")
        print(f"✅ Use look-ahead of {params['lookahead_windows']} windows")
        print(f"✅ This provides {params['actual_minutes']:.1f} minutes advance warning")
    else:
        print("❌ Implementation may be LIMITED by data availability")
        print("❌ Consider reducing look-ahead or using more data")