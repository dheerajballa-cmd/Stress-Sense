"""
Module A — Feature Extraction
=========================================================
Extracts window-level statistical and physiological features
from GSR, HRV, and skin temperature signals.

Each window = WINDOW_SIZE consecutive rows (~50-60 seconds).
Windows slide by STEP_SIZE rows with overlap.

Feature groups produced:
  gsr_*  : 7 GSR/EDA features (tonic, phasic, peaks, slope...)
  hrv_*  : 17 HRV features (mean, std, slope of each HRV metric)
  temp_* : 5 temperature features (mean, slope, delta from baseline)

Total: ~29 features per window → input to fusion layer.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats

# ── Window parameters ─────────────────────────────────────────────────────────
WINDOW_SIZE = 5   # rows per window  (~50-60 s at ~12 s/sample)
STEP_SIZE   = 2   # step between windows

# ── Column references ─────────────────────────────────────────────────────────
GSR_RAW    = 'GSR'
GSR_SMOOTH = 'GSR_smooth'
TEMP_COL   = 'Body_Temp_C'
HRV_METRICS = ['BPM', 'SDNN', 'RMSSD', 'pNN50', 'RR', 'NN50', 'Beat_Count', 'Accuracy']


# ── GSR Feature Extractor ─────────────────────────────────────────────────────

def extract_gsr_features(window: pd.DataFrame) -> dict:
    """
    Extract EDA/GSR features from one window.

    Features:
      gsr_mean        - Mean raw GSR (overall activation level)
      gsr_std         - Std of GSR (variability within window)
      gsr_slope       - Linear trend (rising = increasing arousal)
      gsr_range       - Peak-to-trough range
      gsr_tonic       - Tonic SCL level (slow-moving baseline)
      gsr_phasic_mean - Mean absolute phasic component (event-driven)
      gsr_peaks       - Number of phasic response peaks in window
    """
    raw    = window[GSR_RAW].values.astype(float)
    smooth = window[GSR_SMOOTH].values.astype(float) if GSR_SMOOTH in window.columns else raw.copy()

    t = np.arange(len(raw))

    gsr_slope = stats.linregress(t, raw).slope if len(raw) > 1 else 0.0

    # Tonic = smoothed signal; phasic = deviation from tonic
    tonic       = float(np.mean(smooth))
    phasic      = raw - smooth
    phasic_mean = float(np.mean(np.abs(phasic)))

    # Simple peak count: zero-crossings of (raw - mean) derivative
    above_mean = (raw > np.mean(raw)).astype(int)
    peaks      = int(np.sum(np.diff(above_mean) == 1))

    return {
        'gsr_mean'       : float(np.mean(raw)),
        'gsr_std'        : float(np.std(raw)),
        'gsr_slope'      : float(gsr_slope),
        'gsr_range'      : float(np.max(raw) - np.min(raw)),
        'gsr_tonic'      : tonic,
        'gsr_phasic_mean': phasic_mean,
        'gsr_peaks'      : float(peaks),
    }


# ── HRV Feature Extractor ─────────────────────────────────────────────────────

def extract_hrv_features(window: pd.DataFrame) -> dict:
    """
    Extract HRV features from one window.
    HRV metrics are pre-computed in the dataset (RMSSD, SDNN, pNN50, etc.)
    We extract mean, std, and slope over the window for each metric.

    Special derived features:
      hrv_rmssd_trend     - RMSSD slope (declining = sympathetic dominance = stress)
      hrv_autonomic_index - pNN50 / BPM ratio (balance indicator)
    """
    feats = {}
    t = np.arange(len(window))

    for col in HRV_METRICS:
        if col not in window.columns:
            continue
        vals = window[col].values.astype(float)
        feats[f'hrv_{col.lower()}_mean']  = float(np.mean(vals))
        feats[f'hrv_{col.lower()}_std']   = float(np.std(vals))
        feats[f'hrv_{col.lower()}_slope'] = float(stats.linregress(t, vals).slope) if len(vals) > 1 else 0.0

    # Derived: RMSSD trend (most important HRV stress marker)
    if 'RMSSD' in window.columns:
        rmssd = window['RMSSD'].values.astype(float)
        feats['hrv_rmssd_trend'] = float(stats.linregress(t, rmssd).slope) if len(rmssd) > 1 else 0.0

    # Derived: autonomic balance proxy
    if 'pNN50' in window.columns and 'BPM' in window.columns:
        pnn50 = window['pNN50'].values.astype(float)
        bpm   = window['BPM'].values.astype(float)
        feats['hrv_autonomic_index'] = float(np.mean(pnn50) / (np.mean(bpm) + 1e-6))

    return feats


# ── Temperature Feature Extractor ─────────────────────────────────────────────

def extract_temp_features(window: pd.DataFrame,
                           subject_baseline_temp: float = None) -> dict:
    """
    Extract skin temperature features from one window.

    Features:
      temp_mean            - Mean temperature in window
      temp_std             - Variability within window
      temp_slope           - Trend direction (rising = physical activity)
      temp_range           - Within-window range
      temp_delta_baseline  - Deviation from personal baseline (key stress indicator)
    """
    temp = window[TEMP_COL].values.astype(float)
    t    = np.arange(len(temp))

    temp_slope = float(stats.linregress(t, temp).slope) if len(temp) > 1 else 0.0
    baseline   = subject_baseline_temp if subject_baseline_temp is not None else float(np.mean(temp))

    return {
        'temp_mean'           : float(np.mean(temp)),
        'temp_std'            : float(np.std(temp)),
        'temp_slope'          : temp_slope,
        'temp_range'          : float(np.max(temp) - np.min(temp)),
        'temp_delta_baseline' : float(np.mean(temp) - baseline),
    }


# ── Window Feature Aggregator ─────────────────────────────────────────────────

def extract_window_features(window: pd.DataFrame,
                             subject_baseline_temp: float = None) -> dict:
    """
    Extract all features (GSR + HRV + Temp) from a single window.
    Also records metadata: label, subject_id, seq_pos_start.

    Returns a flat dict of features.
    """
    feats = {}
    feats.update(extract_gsr_features(window))
    feats.update(extract_hrv_features(window))
    feats.update(extract_temp_features(window, subject_baseline_temp))

    # Metadata
    feats['label']         = int(window['label'].mode()[0])
    feats['subject_id']    = window['subject_id'].iloc[0]
    feats['seq_pos_start'] = int(window['seq_pos'].iloc[0])

    return feats


# ── Full Feature Matrix Builder ───────────────────────────────────────────────

def build_feature_matrix(df: pd.DataFrame,
                          window_size: int = WINDOW_SIZE,
                          step_size:   int = STEP_SIZE) -> pd.DataFrame:
    """
    Slide a window over each subject's time series and extract features.

    Args:
        df          : Clean DataFrame from preprocessing.preprocess()
        window_size : Number of rows per window
        step_size   : Sliding step size

    Returns:
        feat_df : DataFrame where each row = one window's feature vector.
                  Columns: gsr_*, hrv_*, temp_*, label, subject_id, seq_pos_start
    """
    all_feats = []

    for subj, grp in df.groupby('subject_id'):
        grp = grp.sort_values('seq_pos').reset_index(drop=True)

        # Personal baseline temperature = 25th percentile of subject's readings
        baseline_temp = float(grp[TEMP_COL].quantile(0.25))

        n = len(grp)
        if n < window_size:
            continue  # skip subjects with too few readings

        for start in range(0, n - window_size + 1, step_size):
            window = grp.iloc[start: start + window_size]
            feats  = extract_window_features(window, baseline_temp)
            all_feats.append(feats)

    feat_df = pd.DataFrame(all_feats).reset_index(drop=True)
    return feat_df


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.sensing.preprocessing import preprocess

    df      = preprocess()
    feat_df = build_feature_matrix(df)

    feature_cols = [c for c in feat_df.columns
                    if c not in ('label', 'subject_id', 'seq_pos_start')]

    print(f"Feature matrix shape : {feat_df.shape}")
    print(f"Total features       : {len(feature_cols)}")
    print(f"GSR features  : {[c for c in feature_cols if c.startswith('gsr_')]}")
    print(f"HRV features  : {[c for c in feature_cols if c.startswith('hrv_')]}")
    print(f"Temp features : {[c for c in feature_cols if c.startswith('temp_')]}")
    print(f"Label dist    : {feat_df['label'].value_counts().sort_index().to_dict()}")
    print(f"Subjects      : {feat_df['subject_id'].nunique()}")
