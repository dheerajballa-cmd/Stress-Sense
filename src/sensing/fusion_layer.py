"""
Module A — Fusion Layer
=========================================================
Combines GSR, HRV, and Temperature features into a unified
physiological state vector φ(t) for downstream modeling.

Key functions:
  build_state_vectors()  — flat feature matrix (N, F) for RF baseline
  build_sequences()      — 3-D tensor (N, seq_len, F) for LSTM-TCN
  compute_discordance()  — Novel P-CSI component: inter-signal disagreement
  classify_stress_type() — Mental vs. physical exertion disambiguation

The stress-type disambiguation is the core contribution of Module A:
  Mental stress  : GSR rises + RMSSD falls + temperature stable
  Physical exertion: BPM high + temperature rises + GSR moderate
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ── Discordance Score ─────────────────────────────────────────────────────────

def compute_discordance_score(row: pd.Series) -> float:
    """
    Multimodal Discordance Score — Novel P-CSI Component.

    Quantifies directional disagreement between the three signal channels.
    Uses slope (trend direction) as the directional indicator for each signal:
      - GSR slope       → sympathetic arousal direction
      - RMSSD trend     → parasympathetic / HRV direction (stress = declining)
      - Temp slope      → thermoregulatory direction

    D(t) = fraction of signals pointing in opposite directions

    Returns:
      0.0 = all signals aligned (high-confidence state)
      0.5 = mixed agreement
      1.0 = maximum disagreement (ambiguous/transitional state)
    """
    gsr_dir  = np.sign(row.get('gsr_slope', 0))
    hrv_dir  = np.sign(row.get('hrv_rmssd_trend', 0))
    temp_dir = np.sign(row.get('temp_slope', 0))

    directions = np.array([gsr_dir, hrv_dir, temp_dir])
    nonzero    = directions[directions != 0]

    if len(nonzero) == 0:
        return 0.5  # flat signals — neutral discordance

    dominant = np.sign(np.sum(nonzero))
    agreement = np.sum(nonzero == dominant) / len(nonzero)
    return float(1.0 - agreement)


# ── Stress-Type Disambiguation ────────────────────────────────────────────────

def classify_stress_type(row: pd.Series) -> str:
    """
    Distinguish mental stress from physical exertion — key novel claim.

    Uses relative signal directions rather than hardcoded thresholds,
    since upstream preprocessing applies per-subject normalization.
    After normalization, absolute values (e.g. BPM > 100) are meaningless.

    Decision rules (direction-based):
      Mental stress signature:
        - GSR rising          (gsr_slope > 0)
        - RMSSD declining     (hrv_rmssd_trend < 0) — cognitive load suppresses HRV
        - Temperature stable  (|temp_slope| near zero relative to GSR magnitude)

      Physical exertion signature:
        - BPM elevated above personal mean (hrv_bpm_mean > 0.5 after norm)
        - Temperature rising  (temp_slope > 0) — metabolic heat production
        - GSR moderate        (not the dominant rising signal)

    Returns: 'mental' | 'physical' | 'mixed'
    """
    gsr_slope     = row.get('gsr_slope', 0.0)
    rmssd_trend   = row.get('hrv_rmssd_trend', 0.0)
    temp_slope    = row.get('temp_slope', 0.0)
    bpm_mean      = row.get('hrv_bpm_mean', 0.5)
    auto_index    = row.get('hrv_autonomic_index', 0.5)

    # Use the magnitude of GSR slope as a relative scale reference
    scale_ref = max(abs(gsr_slope), 1e-6)

    mental_score   = 0
    physical_score = 0

    # Mental stress indicators (direction-based, no hardcoded thresholds)
    if gsr_slope > 0:
        mental_score += 1
    if rmssd_trend < 0:
        mental_score += 1
    if abs(temp_slope) < 0.5 * scale_ref:
        # Temperature is stable relative to GSR activity — not physical exertion
        mental_score += 1
    if auto_index < 0.5:
        mental_score += 1

    # Physical exertion indicators (direction-based)
    if bpm_mean > 0.5:
        # Above personal midpoint after normalization
        physical_score += 1
    if temp_slope > 0:
        physical_score += 1
    if gsr_slope > 0 and abs(gsr_slope) < abs(temp_slope):
        # GSR is not the dominant rising signal — physical activity likely
        physical_score += 1

    if mental_score > physical_score:
        return 'mental'
    elif physical_score > mental_score:
        return 'physical'
    else:
        return 'mixed'


# ── Clinically Relevant HRV Features ──────────────────────────────────────────
# Full HRV extraction produces 26 features (mean/std/slope for 8 sensor metrics).
# Many are sensor metadata (Beat_Count, Accuracy, NN50) or mathematically
# redundant (BPM ≈ 60/RR). With only ~412 training sequences, 40 total features
# causes severe overfitting. We curate down to the 8 most clinically informative.

CURATED_HRV_FEATURES = [
    'hrv_bpm_mean',        # Heart rate level — physical vs mental baseline
    'hrv_bpm_slope',       # Heart rate trend — escalation direction
    'hrv_rmssd_mean',      # Primary HRV stress marker (vagal tone)
    'hrv_rmssd_std',       # HRV variability within window
    'hrv_rmssd_trend',     # RMSSD slope — declining = stress escalation
    'hrv_sdnn_mean',       # Overall autonomic variability
    'hrv_pnn50_mean',      # Parasympathetic activity indicator
    'hrv_autonomic_index', # pNN50/BPM balance ratio
]


# ── Feature Group Detection ───────────────────────────────────────────────────

def get_feature_groups(feat_df: pd.DataFrame):
    """
    Detect and return column groups from the feature DataFrame.
    HRV features are filtered to only clinically relevant ones to prevent
    overfitting from redundant sensor metadata (Beat_Count, Accuracy, NN50, etc.).

    Returns:
        gsr_cols  : list of GSR feature column names
        hrv_cols  : list of curated HRV feature column names
        temp_cols : list of temperature feature column names
    """
    gsr_cols  = [c for c in feat_df.columns if c.startswith('gsr_')]
    # Use only clinically relevant HRV features instead of all 26
    hrv_cols  = [c for c in CURATED_HRV_FEATURES if c in feat_df.columns]
    temp_cols = [c for c in feat_df.columns if c.startswith('temp_')]
    return gsr_cols, hrv_cols, temp_cols


# ── State Vector Builder ──────────────────────────────────────────────────────

def build_state_vectors(feat_df: pd.DataFrame,
                         scale: bool = True,
                         gsr_only: bool = False):
    """
    Build unified physiological state vectors φ(t) = [GSR | HRV | Temp].
    Also appends the Discordance Score and Stress-Type encoding.

    Args:
        feat_df  : Feature DataFrame from feature_extraction.build_feature_matrix()
        scale    : Apply StandardScaler if True
        gsr_only : Use only GSR features (for baseline ablation)

    Returns:
        X           : np.ndarray (N, F) — feature matrix
        y           : np.ndarray (N,)   — integer stress labels
        feat_names  : list of feature column names
        scaler      : fitted StandardScaler or None
        feat_df_aug : augmented DataFrame with discordance + stress_type columns
    """
    feat_df = feat_df.copy()

    # Augment with discordance score and stress type
    feat_df['discordance_score']    = feat_df.apply(compute_discordance_score, axis=1)
    feat_df['stress_type']          = feat_df.apply(classify_stress_type, axis=1)
    feat_df['stress_type_encoded']  = feat_df['stress_type'].map(
        {'mental': 0, 'physical': 1, 'mixed': 2}
    ).fillna(2).astype(int)

    gsr_cols, hrv_cols, temp_cols = get_feature_groups(feat_df)

    if gsr_only:
        feature_cols = gsr_cols
    else:
        feature_cols = gsr_cols + hrv_cols + temp_cols + ['discordance_score', 'stress_type_encoded']

    X = feat_df[feature_cols].fillna(0.0).values.astype(np.float32)
    y = feat_df['label'].values.astype(np.int64)

    scaler = None
    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X).astype(np.float32)

    return X, y, feature_cols, scaler, feat_df


# ── Sequence Builder (for LSTM-TCN) ──────────────────────────────────────────

def build_sequences(feat_df: pd.DataFrame,
                     seq_len:  int  = 10,
                     scale:    bool = True,
                     gsr_only: bool = False,
                     forecast_lookahead: int = 24):
    """
    Build temporal sequences for LSTM-TCN input with proper forecast labels.

    Each sequence contains seq_len consecutive windows from one subject.
    The class label is the stress class of the LAST window in the sequence.
    The forecast label indicates if high stress (≥2) occurs within the next 
    forecast_lookahead windows (10-minute advance prediction).

    Args:
        feat_df          : Feature DataFrame from feature_extraction.build_feature_matrix()
        seq_len          : Number of windows per sequence
        scale            : Apply StandardScaler if True
        gsr_only         : Use only GSR features
        forecast_lookahead : Number of windows to look ahead for forecast (default: 24 ≈ 10 min)

    Returns:
        X_seq           : np.ndarray (N, seq_len, F) — 3-D input tensor
        y_seq           : np.ndarray (N,)            — label of last window
        forecast_labels : np.ndarray (N,)            — binary forecast labels (1 if high stress in next 24 windows)
        subj_ids        : list of subject IDs per sequence
        feat_names      : list of feature column names
        scaler          : fitted StandardScaler or None
    """
    _, _, feature_cols, scaler, feat_df_aug = build_state_vectors(
        feat_df, scale=scale, gsr_only=gsr_only
    )

    X_sequences = []
    y_sequences = []
    forecast_sequences = []
    subj_ids    = []

    for subj, grp in feat_df_aug.groupby('subject_id'):
        grp       = grp.reset_index(drop=True)
        feat_vals = grp[feature_cols].fillna(0.0).values.astype(np.float32)
        labels    = grp['label'].values.astype(np.int64)

        n = len(grp)
        
        # Need enough windows for sequence + forecast lookahead
        min_windows_needed = seq_len + forecast_lookahead
        if n < min_windows_needed:
            continue

        for i in range(n - min_windows_needed + 1):
            # Input sequence: windows i to i+seq_len-1
            X_sequences.append(feat_vals[i: i + seq_len])
            
            # Class label: stress class of last window in sequence
            y_sequences.append(labels[i + seq_len - 1])
            
            # Forecast label: 1 if ANY window in next forecast_lookahead windows has high stress (≥2)
            future_start = i + seq_len
            future_end = future_start + forecast_lookahead
            future_labels = labels[future_start:future_end]
            
            # Check if any future window contains high stress (class 2 or 3)
            has_future_stress = int(np.any(future_labels >= 2))
            forecast_sequences.append(has_future_stress)
            
            subj_ids.append(subj)

    X_seq = np.array(X_sequences, dtype=np.float32)   # (N, seq_len, F)
    y_seq = np.array(y_sequences, dtype=np.int64)      # (N,)
    forecast_labels = np.array(forecast_sequences, dtype=np.int64)  # (N,)

    return X_seq, y_seq, forecast_labels, subj_ids, feature_cols, scaler


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.sensing.preprocessing import preprocess
    from src.sensing.feature_extraction import build_feature_matrix

    df      = preprocess()
    feat_df = build_feature_matrix(df)

    # --- Flat state vectors ---
    X, y, feat_names, scaler, feat_df_aug = build_state_vectors(feat_df)
    print(f"State vector shape    : {X.shape}")
    print(f"Total features        : {len(feat_names)}")
    print(f"Stress type dist      : {feat_df_aug['stress_type'].value_counts().to_dict()}")
    print(f"Discordance stats     : mean={feat_df_aug['discordance_score'].mean():.3f}  "
          f"std={feat_df_aug['discordance_score'].std():.3f}")

    # --- Sequences for LSTM-TCN ---
    X_seq, y_seq, forecast_labels, subj_ids, feat_names, _ = build_sequences(feat_df, seq_len=10)
    print(f"\nSequence tensor shape : {X_seq.shape}  (N x seq_len x features)")
    print(f"Sequence label shape  : {y_seq.shape}")
    print(f"Unique subjects       : {len(set(subj_ids))}")
