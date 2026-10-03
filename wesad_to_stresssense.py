import os
import pickle
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from sklearn.preprocessing import StandardScaler
import neurokit2 as nk

# ============================================================
# CONFIGURATION
# ============================================================
WESAD_DIR = "./WESAD/WESAD"
OUTPUT_DIR = "./stresssense_wesad"

WINDOW_SECONDS = 60
STEP_SECONDS = 30
ECG_FS = 700
EDA_FS = 4
TEMP_FS = 4

# HRV Sub-windowing configuration (for trend/std features)
HRV_SUBWINDOW_SEC = 20
HRV_SUBSTEP_SEC = 10

# WESAD labels
BASELINE = 1
STRESS = 2
AMUSEMENT = 3
MEDITATION = 4

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD WESAD SUBJECT
# ============================================================
def load_subject(subject_id):
    path = os.path.join(WESAD_DIR, subject_id, f"{subject_id}.pkl")
    with open(path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    
    ecg = np.asarray(data["signal"]["chest"]["ECG"]).flatten()
    eda = np.asarray(data["signal"]["wrist"]["EDA"]).flatten()
    temp = np.asarray(data["signal"]["wrist"]["TEMP"]).flatten()
    labels = np.asarray(data["label"]).flatten()
    
    return ecg, eda, temp, labels

# ============================================================
# EDA / GSR FEATURES
# ============================================================
def extract_gsr_features(eda):
    eda = np.asarray(eda, dtype=float)
    eda = np.nan_to_num(eda, nan=np.nanmedian(eda), posinf=np.nanmedian(eda), neginf=np.nanmedian(eda))
    
    mean = np.mean(eda)
    std = np.std(eda)
    value_range = np.max(eda) - np.min(eda)
    
    x = np.arange(len(eda))
    slope = np.polyfit(x, eda, 1)[0] if len(eda) > 1 else 0.0

    try:
        nyquist = EDA_FS / 2
        cutoff = 0.05
        b, a = butter(2, cutoff / nyquist, btype="low")
        tonic = filtfilt(b, a, eda)
        phasic = eda - tonic
        tonic_mean = np.mean(tonic)
        phasic_mean = np.mean(phasic)
    except Exception:
        tonic_mean = mean
        phasic_mean = 0.0

    try:
        _, info = nk.eda_peaks(eda, sampling_rate=EDA_FS)
        peak_count = len(info.get("SCR_Peaks", []))
    except Exception:
        peak_count = 0

    return {
        "gsr_mean": mean,
        "gsr_std": std,
        "gsr_slope": slope,
        "gsr_range": value_range,
        "gsr_tonic": tonic_mean,
        "gsr_phasic_mean": phasic_mean,
        "gsr_peaks": peak_count
    }

# ============================================================
# ECG → HRV FEATURES
# ============================================================
def _calc_basic_hrv(rr_ms):
    """Calculate basic HRV metrics for a given array of RR intervals in ms."""
    if len(rr_ms) < 2:
        return np.nan, np.nan, np.nan, np.nan
    
    successive_diff = np.diff(rr_ms)
    
    rmssd = np.sqrt(np.mean(successive_diff ** 2)) if len(successive_diff) > 0 else np.nan
    sdnn = np.std(rr_ms, ddof=1)
    
    if len(successive_diff) > 0:
        pnn50 = (np.sum(np.abs(successive_diff) > 50) / len(successive_diff)) * 100
    else:
        pnn50 = np.nan
        
    bpm = np.mean(60000.0 / rr_ms)
    return rmssd, sdnn, pnn50, bpm

def extract_hrv_features(ecg):
    ecg = np.asarray(ecg, dtype=float)
    ecg = np.nan_to_num(ecg, nan=np.nanmedian(ecg), posinf=np.nanmedian(ecg), neginf=np.nanmedian(ecg))

    try:
        _, info = nk.ecg_process(ecg, sampling_rate=ECG_FS)
        rpeaks = info["ECG_R_Peaks"]
    except Exception:
        rpeaks = []

    if len(rpeaks) < 3:
        return {
            "bpm_mean": np.nan, "bpm_slope": np.nan,
            "rmssd_mean": np.nan, "rmssd_std": np.nan, "rmssd_trend": np.nan,
            "sdnn_mean": np.nan, "pnn50_mean": np.nan, "autonomic_index": np.nan
        }

    # Global HRV (over the full 60s window)
    rr = np.diff(rpeaks) / ECG_FS
    rr_ms = rr * 1000.0
    bpm_inst = 60.0 / rr
    
    bpm_slope = np.polyfit(np.arange(len(bpm_inst)), bpm_inst, 1)[0] if len(bpm_inst) > 1 else 0.0
    global_rmssd, global_sdnn, global_pnn50, global_bpm = _calc_basic_hrv(rr_ms)

    # Sub-window HRV (for trend and std)
    sub_rmssds = []
    
    sub_samples = HRV_SUBWINDOW_SEC * ECG_FS
    step_samples = HRV_SUBSTEP_SEC * ECG_FS
    
    for start in range(0, len(ecg) - sub_samples + 1, step_samples):
        end = start + sub_samples
        # Find r-peaks that fall within this sub-window
        sub_rpeaks = [p for p in rpeaks if start <= p < end]
        if len(sub_rpeaks) >= 3:
            sub_rr = np.diff(sub_rpeaks) / ECG_FS * 1000.0
            sub_rmssd, _, _, _ = _calc_basic_hrv(sub_rr)
            if not np.isnan(sub_rmssd):
                sub_rmssds.append(sub_rmssd)
                
    if len(sub_rmssds) > 1:
        rmssd_std = np.std(sub_rmssds, ddof=1)
        rmssd_trend = np.polyfit(np.arange(len(sub_rmssds)), sub_rmssds, 1)[0]
    else:
        rmssd_std = 0.0
        rmssd_trend = 0.0

    autonomic_index = (global_rmssd / global_sdnn) if (global_sdnn is not None and global_sdnn > 0) else np.nan

    return {
        "bpm_mean": global_bpm,
        "bpm_slope": bpm_slope,
        "rmssd_mean": global_rmssd,
        "rmssd_std": rmssd_std,
        "rmssd_trend": rmssd_trend,
        "sdnn_mean": global_sdnn,
        "pnn50_mean": global_pnn50,
        "autonomic_index": autonomic_index
    }

# ============================================================
# TEMPERATURE FEATURES
# ============================================================
def extract_temp_features(temp):
    temp = np.asarray(temp, dtype=float)
    temp = np.nan_to_num(temp, nan=np.nanmedian(temp), posinf=np.nanmedian(temp), neginf=np.nanmedian(temp))
    
    mean = np.mean(temp)
    std = np.std(temp)
    value_range = np.max(temp) - np.min(temp)
    slope = np.polyfit(np.arange(len(temp)), temp, 1)[0] if len(temp) > 1 else 0.0

    baseline_length = max(1, int(len(temp) * 0.10))
    baseline = np.mean(temp[:baseline_length])
    delta_baseline = mean - baseline

    return {
        "temp_mean": mean,
        "temp_std": std,
        "temp_slope": slope,
        "temp_range": value_range,
        "temp_delta_baseline": delta_baseline
    }

# ============================================================
# LABEL CONVERSION
# ============================================================
def convert_label(window_labels):
    valid = window_labels[np.isin(window_labels, [BASELINE, STRESS, AMUSEMENT])]
    if len(valid) == 0:
        return None
        
    values, counts = np.unique(valid, return_counts=True)
    label = values[np.argmax(counts)]

    stress_binary = 1 if label == STRESS else 0

    return {
        "wesad_label": int(label),
        "stress_binary": stress_binary
    }

# ============================================================
# EXTRACT ONE WINDOW
# ============================================================
def process_window(ecg_window, eda_window, temp_window, label_window):
    label_info = convert_label(label_window)
    if label_info is None:
        return None

    gsr = extract_gsr_features(eda_window)
    hrv = extract_hrv_features(ecg_window)
    temperature = extract_temp_features(temp_window)

    features = {}
    features.update(gsr)
    features.update(hrv)
    features.update(temperature)
    
    return features, label_info

# ============================================================
# PROCESS ONE SUBJECT
# ============================================================
def process_subject(subject_id):
    print(f"Processing {subject_id}...")
    ecg, eda, temp, labels = load_subject(subject_id)

    window_ecg = WINDOW_SECONDS * ECG_FS
    window_eda = WINDOW_SECONDS * EDA_FS
    window_temp = WINDOW_SECONDS * TEMP_FS

    step_ecg = STEP_SECONDS * ECG_FS
    step_eda = STEP_SECONDS * EDA_FS
    step_temp = STEP_SECONDS * TEMP_FS

    rows = []
    max_start = len(ecg) - window_ecg

    for start_ecg in range(0, max_start + 1, step_ecg):
        start_time = start_ecg / ECG_FS
        start_eda = int(start_time * EDA_FS)
        start_temp = int(start_time * TEMP_FS)
        
        end_eda = start_eda + window_eda
        end_temp = start_temp + window_temp
        
        if end_eda > len(eda) or end_temp > len(temp):
            break
            
        end_ecg = start_ecg + window_ecg

        ecg_window = ecg[start_ecg:end_ecg]
        eda_window = eda[start_eda:end_eda]
        temp_window = temp[start_temp:end_temp]
        label_window = labels[start_ecg:end_ecg]

        result = process_window(ecg_window, eda_window, temp_window, label_window)
        if result is None:
            continue
            
        features, label_info = result
        row = {"subject": subject_id, "start_time": start_time}
        row.update(features)
        row.update(label_info)
        rows.append(row)

    return pd.DataFrame(rows)

# ============================================================
# PROCESS ALL SUBJECTS
# ============================================================
def main():
    subject_ids = [f"S{i}" for i in range(2, 18) if i != 12]
    all_subjects = []
    
    for subject_id in subject_ids:
        subject_path = os.path.join(WESAD_DIR, subject_id, f"{subject_id}.pkl")
        if not os.path.exists(subject_path):
            print(f"Skipping {subject_id}: file not found.")
            continue
            
        try:
            df = process_subject(subject_id)
            if len(df) > 0:
                all_subjects.append(df)
                print(f"{subject_id}: {len(df)} windows")
        except Exception as e:
            print(f"ERROR {subject_id}: {e}")

    if not all_subjects:
        raise RuntimeError("No WESAD subjects were processed.")
        
    final_df = pd.concat(all_subjects, ignore_index=True)

    # ========================================================
    # DISCORDANCE
    # ========================================================
    discordance_features = ["gsr_mean", "rmssd_mean", "temp_mean"]
    scaler = StandardScaler()
    valid_mask = final_df[discordance_features].notna().all(axis=1)
    
    final_df.loc[valid_mask, discordance_features] = scaler.fit_transform(
        final_df.loc[valid_mask, discordance_features]
    )
    final_df["discordance"] = final_df[discordance_features].std(axis=1)

    # ========================================================
    # ORDER FEATURES (21 features, excluding stress_type_encoded)
    # ========================================================
    feature_columns = [
        # GSR: 7
        "gsr_mean", "gsr_std", "gsr_slope", "gsr_range", "gsr_tonic", "gsr_phasic_mean", "gsr_peaks",
        # HRV: 8
        "bpm_mean", "bpm_slope", "rmssd_mean", "rmssd_std", "rmssd_trend", "sdnn_mean", "pnn50_mean", "autonomic_index",
        # TEMP: 5
        "temp_mean", "temp_std", "temp_slope", "temp_range", "temp_delta_baseline",
        # EXTRA: 1 (Discordance)
        "discordance"
    ]
    
    final_columns = ["subject", "start_time"] + feature_columns + ["wesad_label", "stress_binary"]
    final_df = final_df[final_columns]

    # ========================================================
    # SAVE
    # ========================================================
    output_file = os.path.join(OUTPUT_DIR, "wesad_stresssense_features.csv")
    final_df.to_csv(output_file, index=False)

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"Total windows: {len(final_df)}")
    print(f"Subjects: {final_df['subject'].nunique()}")
    print(f"Feature count: {len(feature_columns)}")
    print(f"Saved to: {output_file}\n")
    print(final_df[["subject", "wesad_label", "stress_binary"]].head())

if __name__ == "__main__":
    main()
