"""
Module A — Preprocessing
=========================================================
Handles data loading, cleaning, normalization, and signal
smoothing for the NeuroSense_Synthetic dataset.

Signals handled:
  - GSR  : Galvanic Skin Response (electrodermal activity)
  - HRV  : Pre-computed metrics (RMSSD, SDNN, pNN50, etc.)
  - Temp : Skin temperature (degrees Celsius)

Output: A clean, per-subject normalized DataFrame ready
        for feature extraction.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import signal as scipy_signal

# ── Column definitions ──────────────────────────────────────────────────────
GSR_COLS  = ['GSR']
HRV_COLS  = ['BPM', 'Avg_BPM', 'Min_BPM', 'Max_BPM',
             'SDNN', 'RMSSD', 'NN50', 'pNN50', 'RR', 'Beat_Count', 'Accuracy']
TEMP_COLS = ['Body_Temp_C']
META_COLS = ['subject_id', 'seq_pos', 'timestamp', 'Age', 'Gender']
TARGET    = 'Stress'

LABEL_MAP = {'Normal': 0, 'Low': 1, 'High': 2, 'V.High': 3}
INVALID_LABELS = {'No input'}

ALL_SIGNAL_COLS = GSR_COLS + HRV_COLS + TEMP_COLS

# Default dataset path (relative to project root)
DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "NeuroSense_Synthetic_1000_clean.xlsx"


# ── Loading ─────────────────────────────────────────────────────────────────

def load_raw(filepath: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the Excel dataset and return a raw DataFrame."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {filepath}\n"
            "Please copy 'NeuroSense_Synthetic_1000_clean.xlsx' into data/raw/"
        )
    df = pd.read_excel(filepath)
    return df


# ── Cleaning ────────────────────────────────────────────────────────────────

def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw DataFrame:
      1. Drop rows with invalid labels ('No input')
      2. Parse timestamps
      3. Sort by subject then sequence position
      4. Fill missing Age/Gender per subject via mode
      5. Encode Stress labels to integers (0-3)
    """
    # Drop invalid label rows
    df = df[~df[TARGET].isin(INVALID_LABELS)].copy()
    df = df.reset_index(drop=True)

    # Parse timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

    # Sort by subject and sequence
    df = df.sort_values(['subject_id', 'seq_pos']).reset_index(drop=True)

    # Fill Age/Gender per subject using mode
    def fill_mode(series):
        m = series.mode()
        return series.fillna(m[0] if not m.empty else np.nan)

    df['Age']    = df.groupby('subject_id')['Age'].transform(fill_mode)
    df['Gender'] = df.groupby('subject_id')['Gender'].transform(fill_mode)

    # Encode labels
    df['label'] = df[TARGET].map(LABEL_MAP).astype(int)

    return df


# ── Outlier Removal ─────────────────────────────────────────────────────────

def remove_outliers(df: pd.DataFrame,
                    cols: list = None,
                    z_thresh: float = 3.0) -> pd.DataFrame:
    """
    Clip signal values beyond z_thresh standard deviations,
    computed per subject to preserve inter-subject variability.
    """
    cols = cols or ALL_SIGNAL_COLS
    df = df.copy()
    for col in cols:
        if col not in df.columns:
            continue
        grp  = df.groupby('subject_id')[col]
        mean = grp.transform('mean')
        std  = grp.transform('std').replace(0, 1e-6)
        df[col] = df[col].clip(lower=mean - z_thresh * std,
                               upper=mean + z_thresh * std)
    return df


# ── Normalization ────────────────────────────────────────────────────────────

def normalize_per_subject(df: pd.DataFrame,
                           cols: list = None) -> pd.DataFrame:
    """
    Min-max normalize each signal column to [0, 1] per subject.
    Adds new columns with suffix '_norm'.
    Preserves raw columns for feature extraction.
    """
    cols = cols or ALL_SIGNAL_COLS
    df = df.copy()
    for col in cols:
        if col not in df.columns:
            continue
        grp     = df.groupby('subject_id')[col]
        min_val = grp.transform('min')
        max_val = grp.transform('max')
        denom   = (max_val - min_val).replace(0, 1e-6)
        df[f'{col}_norm'] = (df[col] - min_val) / denom
    return df


# ── GSR Signal Smoothing ─────────────────────────────────────────────────────

def smooth_gsr(series: pd.Series,
               cutoff_hz: float = 0.05,
               fs: float = 0.083,
               order: int = 2) -> np.ndarray:
    """
    Apply Butterworth low-pass filter to raw GSR signal to separate
    the slow tonic component from phasic responses.

    Args:
        series     : Raw GSR values for one subject
        cutoff_hz  : Low-pass cutoff frequency (Hz)
        fs         : Sampling frequency of the dataset (~0.083 Hz = 1/12s)
        order      : Filter order
    Returns:
        Smoothed GSR array (tonic level)
    """
    nyq    = 0.5 * fs
    normal_cutoff = min(cutoff_hz / nyq, 0.99)
    b, a   = scipy_signal.butter(order, normal_cutoff, btype='low', analog=False)
    padlen = min(3 * max(len(a), len(b)), len(series) - 1)
    if len(series) <= 3:
        return series.values.copy()
    return scipy_signal.filtfilt(b, a, series.values, padlen=padlen)


def apply_gsr_smoothing(df: pd.DataFrame) -> pd.DataFrame:
    """Apply GSR smoothing per subject and store as 'GSR_smooth'."""
    df = df.copy()
    smoothed = []
    for _, grp in df.groupby('subject_id', sort=False):
        s = smooth_gsr(grp['GSR'])
        smoothed.extend(s.tolist())
    df = df.sort_values(['subject_id', 'seq_pos']).reset_index(drop=True)
    smoothed_aligned = []
    for _, grp in df.groupby('subject_id'):
        s = smooth_gsr(grp['GSR'])
        smoothed_aligned.extend(s.tolist())
    df['GSR_smooth'] = smoothed_aligned
    return df


# ── Full Pipeline ─────────────────────────────────────────────────────────────

def preprocess(filepath: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """
    Full preprocessing pipeline.

    Steps:
      1. Load raw Excel
      2. Clean (drop invalids, parse timestamps, encode labels)
      3. Remove per-subject outliers (z > 3)
      4. Normalize per subject to [0, 1]
      5. Apply GSR low-pass smoothing

    Returns:
        Clean, normalized DataFrame ready for feature extraction.
    """
    df = load_raw(filepath)
    df = clean(df)
    df = remove_outliers(df, ALL_SIGNAL_COLS)
    df = normalize_per_subject(df, ALL_SIGNAL_COLS)
    df = apply_gsr_smoothing(df)
    return df


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    df = preprocess()
    print(f"Preprocessed shape : {df.shape}")
    print(f"Subjects           : {df['subject_id'].nunique()}")
    print(f"Label distribution :")
    label_counts = df['label'].value_counts().sort_index()
    label_names  = {0: 'Normal', 1: 'Low', 2: 'High', 3: 'V.High'}
    for lbl, cnt in label_counts.items():
        print(f"  {label_names[lbl]:<8} ({lbl}): {cnt}")
    print(f"Columns            : {list(df.columns)}")
