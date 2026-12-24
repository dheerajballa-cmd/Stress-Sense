# Implementation Plan: StressSense-360 Dashboard & Real-Time Pipeline

## Overview

This plan builds two missing components of the StressSense-360 project: a real-time inference pipeline that receives live data from the NeuroSense Glove and a dashboard that visualizes signals, predictions, and intervention decisions. Everything is built on top of the existing trained model and feature extraction code.

**Timeline**: ~4 weeks (part-time, alongside coursework)
**Implementation Language**: Python 3.12
**Hardware**: NeuroSense Glove (ESP32-C3 + GSR + HRM2511E + DS18B20) → USB serial → Laptop
**Philosophy**: The pipeline runs first without the dashboard; the dashboard runs first without the glove (on saved CSVs). Neither blocks the other. Field validation uses both together.

---

## Week 1: Data Capture & Serial Interface

### Epic 1: Glove-to-Laptop Serial Logger

- [ ] 1.1 Confirm glove firmware outputs CSV-formatted lines over USB serial — if not, write minimal Arduino/PlatformIO sketch that prints `timestamp,GSR,BPM,RR_interval,skin_temp` per record at the existing ~15 s cadence
- [ ] 1.2 Build `capture/serial_logger.py` — connects to the glove's COM port (auto-detect or CLI arg), parses each CSV line, validates value ranges (GSR > 0, 30 < BPM < 220, temp 20–42°C), writes to a per-session CSV with columns: `timestamp_ms, subject_id, GSR, BPM, RR_interval, skin_temp`
- [ ] 1.3 Add session metadata header to each CSV: subject_id, session_start_iso, firmware_version (if available), serial port, baud rate
- [ ] 1.4 Implement graceful disconnect handling — if the glove drops mid-session (USB unplugged, power loss), flush the buffer, close the file cleanly, and print how many records were saved
- [ ] 1.5 Build `capture/replay_csv.py` — reads a saved CSV and re-emits lines at the original timestamps, simulating a live glove for testing the pipeline without hardware
- [ ] 1.6 Checkpoint — Run `serial_logger.py` with the glove for 5 minutes; confirm the CSV has ~20 records (at ~15 s spacing), all columns populated, no NaNs. Then run `replay_csv.py` on that CSV and confirm it emits the same lines at the same pace.

### Epic 2: HRV Computation from RR Intervals

- [ ] 2.1 Build `pipeline/hrv.py` — computes SDNN, RMSSD, pNN50, NN50, beat_count from a rolling buffer of RR intervals (last 30 beats or last 60 s, whichever is shorter)
- [ ] 2.2 Add outlier rejection for RR intervals: drop intervals < 300 ms or > 2000 ms (ectopic beats / sensor noise) before computing HRV metrics
- [ ] 2.3 Handle cold-start: when fewer than 5 RR intervals are available, output NaN for HRV metrics and flag the window as incomplete
- [ ] 2.4 Write unit tests: feed known RR sequences, assert SDNN/RMSSD/pNN50 match hand-computed values within 0.01
- [ ] 2.5 Validate against the existing NeuroSense dataset: for subjects where raw RR intervals are available, compute HRV from them and compare to the dataset's pre-computed SDNN/RMSSD/pNN50 columns
- [ ] 2.6 Checkpoint — Unit tests pass. If NeuroSense validation is possible, computed HRV values match within 5% of the dataset values.

---

## Week 2: Real-Time Inference Pipeline

### Epic 3: Windowing and Feature Extraction

- [ ] 3.1 Build `pipeline/window_buffer.py` — accumulates incoming records into windows of 5 records with a step of 2 records (matching the training configuration). Each new record triggers a check: if a new window is complete, emit it.
- [ ] 3.2 Build `pipeline/feature_extractor.py` — takes one window (5 records with columns: GSR, BPM, SDNN, RMSSD, pNN50, RR_interval, NN50, beat_count, skin_temp) and outputs the 22-dimensional feature vector:
  - 7 GSR features: mean, std, slope, range, filtered mean, residual mean, peak count
  - 8 HRV features: mean BPM, BPM slope, RMSSD mean/std/trend, SDNN mean, pNN50 mean, autonomic index (pNN50/BPM)
  - 5 temperature features: mean, std, slope, range, deviation from subject baseline
  - 1 discordance score D_t (Eq 4.1: D_t = 1 − max(n+, n−)/3, 0.5 when all flat)
  - 1 stress-type code c_t ∈ {0, 1, 2}
- [ ] 3.3 Implement per-subject running statistics for z-score normalization — maintain running mean and std per feature, updated with each new window (exponential moving average with α = 0.05, seeded from the first 10 windows)
- [ ] 3.4 Build `pipeline/sequence_buffer.py` — collects the last 10 feature vectors (windows) into a sequence of shape 1 × 10 × 22, the model's expected input. Until 10 windows are available, pad with zeros and flag as incomplete.
- [ ] 3.5 Write integration test: feed 30 raw records through window_buffer → hrv → feature_extractor → sequence_buffer; confirm output tensor shape is (1, 10, 22) and all values are finite
- [ ] 3.6 Checkpoint — Integration test passes. The chain from raw record to model-ready tensor works end-to-end.

### Epic 4: Model Inference and P-CSI

- [ ] 4.1 Build `pipeline/inference.py` — loads the trained PyTorch model (or the INT8 quantized version), runs a forward pass on the (1, 10, 22) tensor, and returns:
  - `stress_class`: argmax of the classification head (0 = not stressed, 1 = stressed)
  - `stress_prob`: softmax probability of the stress class
  - `forecast_prob` (p̂_t): sigmoid output of the forecast head
- [ ] 4.2 Build `pipeline/pcsi.py` — computes P-CSI from the forecast trajectory:
  - Maintains a rolling buffer of the last 10 p̂_t values
  - S_t: slope of linear regression over last 5 values
  - R_t: consecutive steps p̂ has stayed above 0.5
  - N_t: upward crossings of 0.5 in last 10 steps
  - D_t: discordance score (passed through from feature extraction)
  - P-CSI_raw = 0.30·S_t + 0.25·R_t + 0.20·N_t + 0.25·D_t
  - P-CSI = (P-CSI_raw − μ_u) / σ_u (per-subject standardization, raw score used until history exists)
- [ ] 4.3 Build `pipeline/intervention.py` — maps P-CSI_raw and p̂_t to intervention tiers:
  - No intervention: below all thresholds
  - Tier 1 (nudge): P-CSI_raw ≥ 16.53
  - Tier 2 (active): P-CSI_raw ≥ 27.60 OR p̂_t ≥ 0.98
  - Tier 3 (alert): P-CSI_raw ≥ 35.79 OR p̂_t ≥ 0.98
  - Message selection: random from bank (3 Tier 1, 3 Tier 2, 2 Tier 3), no immediate repeat
- [ ] 4.4 Build `pipeline/engine.py` — the main loop that ties everything together:
  - Input: a stream of raw records (from serial_logger or replay_csv)
  - For each new record: push to window_buffer → if new window, extract features → push to sequence_buffer → if sequence ready, run inference → compute P-CSI → determine intervention tier
  - Output: a timestamped event stream (JSON lines) with fields: `timestamp, window_id, stress_class, stress_prob, forecast_prob, pcsi_raw, pcsi_standardized, intervention_tier, message`
  - Write events to `output/inference_log.jsonl`
- [ ] 4.5 Checkpoint — Run engine.py with replay_csv on a saved session CSV. Confirm it produces one inference event per window step, all fields populated, intervention tiers are one of {0, 1, 2, 3}, and the JSONL is valid.

### Epic 4b: Outputs & Verification (Pipeline)

- [ ] 4b.1 Save pipeline artifacts to `pipeline/`:
  - `hrv.py`, `window_buffer.py`, `feature_extractor.py`, `sequence_buffer.py`, `inference.py`, `pcsi.py`, `intervention.py`, `engine.py`
  - `config.yaml` — all constants in one place: window_size=5, window_step=2, sequence_length=10, num_features=22, pcsi_weights=[0.30, 0.25, 0.20, 0.25], thresholds=[16.53, 27.60, 35.79], forecast_cutoff=0.98, message_banks
- [ ] 4b.2 Create `scripts/verify_pipeline.py` that:
  - Loads a saved CSV (field test or NeuroSense format)
  - Runs it through the full pipeline
  - Checks: no NaN in output, all stress_class ∈ {0, 1}, all forecast_prob ∈ [0, 1], all tiers ∈ {0, 1, 2, 3}
  - Prints summary: total windows, total sequences, class distribution, tier distribution
- [ ] 4b.3 Run `python scripts/verify_pipeline.py` on saved data; if any check fails, STOP and debug
- [ ] 4b.4 Checkpoint — Pipeline runs end-to-end on saved data, all outputs valid. Proceed to dashboard.

---

## Week 3: Dashboard

### Epic 5: Dashboard Core

- [ ] 5.1 Build `dashboard/app.py` using Streamlit — single-page layout with four panels:
  - **Panel 1 — Raw Signals**: time-series plots of GSR, BPM, skin temperature, with phase/session markers if available
  - **Panel 2 — Features & Model**: heatmap of the 22 features over time; stress classification per window (color-coded bar); forecast probability line
  - **Panel 3 — P-CSI & Interventions**: P-CSI trajectory with threshold lines (16.53 / 27.60 / 35.79); intervention tier history; current message if any
  - **Panel 4 — Metrics**: confusion matrix, accuracy, macro-F1, AUC-ROC (computed against ground-truth labels if provided; otherwise shows predictions only)
- [ ] 5.2 Add a **data source selector** at the top:
  - "Load CSV" — upload or select a saved session CSV for offline analysis
  - "Live" — connect to the pipeline engine's event stream (reads inference_log.jsonl and auto-refreshes)
  - "Demo" — loads a bundled sample session for demonstration
- [ ] 5.3 Add a **subject selector** dropdown — when multiple subjects are in the data, switch between them
- [ ] 5.4 Add a **ground-truth toggle** — if the user provides phase labels (baseline / stress / recovery columns in the CSV), overlay them on the signal plots and compute the confusion matrix; if not, show predictions only and hide the metrics panel
- [ ] 5.5 Checkpoint — Dashboard renders all four panels on the demo data without errors.

### Epic 6: Dashboard — Live Mode & Field Validation View

- [ ] 6.1 Implement auto-refresh in live mode — poll `inference_log.jsonl` every 2 seconds, append new events to the plots
- [ ] 6.2 Add a **session control bar**: Start Session (clears state, begins logging), Stop Session (saves final CSV and JSONL), Add Phase Marker (dropdown: baseline / cognitive stress / physical stress / recovery — timestamps the current moment for ground-truth labeling during field tests)
- [ ] 6.3 Build a **field validation summary** tab:
  - Per-subject signal quality report (% valid records, dropout count, mean sampling interval)
  - Per-phase signal comparison (box plots of GSR/BPM/temp grouped by phase label)
  - Model prediction accuracy per phase (if ground-truth labels provided)
  - Overall confusion matrix and metrics
- [ ] 6.4 Add an **export** button — saves the current session's plots as PNG and metrics as JSON to `output/field_report/`
- [ ] 6.5 Checkpoint — Run a full simulated field test using replay_csv in one terminal and the dashboard in live mode in another. Confirm: signals update in real time, phase markers appear on the plots, metrics compute correctly against the phase labels, export produces valid files.

### Epic 6b: Outputs & Verification (Dashboard)

- [ ] 6b.1 Save dashboard artifacts to `dashboard/`:
  - `app.py` (Streamlit code)
  - `demo_session.csv` (bundled sample data for demo mode)
  - `demo_inference_log.jsonl` (pre-computed pipeline output for the demo session)
  - `requirements.txt` (streamlit, plotly, pandas, numpy)
- [ ] 6b.2 Create `scripts/verify_dashboard.py` — a manual checklist script that walks through:
  - Load demo data → all four panels render
  - Switch to live mode → auto-refresh works with replay_csv running
  - Add phase markers → markers appear on signal plots
  - Export → PNG and JSON files created in output/field_report/
  - Ground-truth toggle → confusion matrix appears/disappears correctly
- [ ] 6b.3 Capture `dashboard_screenshots/` — one screenshot per panel, one of live mode, one of the field validation summary
- [ ] 6b.4 Checkpoint — Full demo walkthrough without errors, screenshots captured.

---

## Week 4: Field Validation & Integration

### Epic 7: Field Data Collection

- [ ] 7.1 Prepare consent forms (informal, for classmates — state that data is used only for a B.Tech project demo and will not be published)
- [ ] 7.2 Recruit 3–5 subjects (yourselves + classmates)
- [ ] 7.3 Run the 15-minute stress protocol per subject:
  - Baseline (3 min) → Cognitive stress (5 min, serial subtraction) → Recovery (3 min) → Physical stress (2 min, brisk walk or hand grip) → Final rest (2 min)
  - Use the serial_logger to capture data, use the dashboard's phase marker button to label each transition
- [ ] 7.4 For each subject, save: raw CSV, inference JSONL, and the dashboard's exported field report
- [ ] 7.5 Checkpoint — At least 3 complete sessions collected, each with ~60 records and all phases labeled.

### Epic 8: Field Validation Analysis

- [ ] 8.1 Run `scripts/verify_pipeline.py` on each field CSV — confirm pipeline processes real glove data without errors
- [ ] 8.2 Generate per-subject signal quality reports from the dashboard
- [ ] 8.3 Compute confusion matrices: model predictions vs. phase labels, per subject and pooled
- [ ] 8.4 Compare field-data signal distributions (GSR, BPM, temp per phase) against NeuroSense training data distributions — document any domain shift
- [ ] 8.5 Write `field_validation/FIELD_REPORT.md` documenting:
  - Number of subjects, session durations, record counts
  - Signal quality (dropout rate, sampling interval consistency)
  - Per-phase signal plots showing whether stress phases produce visibly different signals
  - Model accuracy on field data (expected to be lower than on training data — report honestly)
  - Domain shift analysis (if the glove's signal ranges differ from NeuroSense, say so)
- [ ] 8.6 Checkpoint — Field report complete with honest results. This is what you show your guide.

### Epic 8b: Final Integration & Demo

- [ ] 8b.1 Prepare a 10-minute demo script for the guide:
  1. Show the dashboard loading a completed field session (offline mode) — walk through all four panels
  2. Show the live mode — connect the glove, run a 2-minute live capture, show signals and predictions updating in real time
  3. Show the field validation summary — confusion matrix, per-phase comparisons, signal quality
  4. Show the pipeline config — point to the thresholds, P-CSI weights, message banks
- [ ] 8b.2 Rehearse the demo end-to-end at least once — confirm no crashes, no missing dependencies, plots render correctly
- [ ] 8b.3 Prepare one-slide summary of field results for the guide (can be a screenshot of the dashboard's field validation tab)
- [ ] 8b.4 Checkpoint — Demo runs without errors. You can walk through it in under 10 minutes.

---

## File Structure

```
stresssense-360/
├── capture/
│   ├── serial_logger.py          # Glove → CSV over USB serial
│   └── replay_csv.py             # Replay saved CSV as simulated live stream
├── pipeline/
│   ├── config.yaml               # All constants: window sizes, thresholds, weights
│   ├── hrv.py                    # RR intervals → SDNN, RMSSD, pNN50, NN50, beat_count
│   ├── window_buffer.py          # Raw records → windows of 5
│   ├── feature_extractor.py      # Window → 22-dim feature vector
│   ├── sequence_buffer.py        # Last 10 windows → (1, 10, 22) tensor
│   ├── inference.py              # Model forward pass → class, probs
│   ├── pcsi.py                   # Forecast trajectory → P-CSI score
│   ├── intervention.py           # P-CSI + forecast → tier + message
│   └── engine.py                 # Main loop tying it all together
├── dashboard/
│   ├── app.py                    # Streamlit dashboard
│   ├── demo_session.csv          # Bundled demo data
│   ├── demo_inference_log.jsonl  # Pre-computed pipeline output for demo
│   └── requirements.txt
├── field_validation/
│   ├── sessions/                 # Raw CSVs and JSONLs per subject
│   └── FIELD_REPORT.md
├── scripts/
│   ├── verify_pipeline.py
│   └── verify_dashboard.py
├── output/
│   ├── inference_log.jsonl       # Pipeline event stream
│   └── field_report/             # Exported plots and metrics
└── models/
    ├── lstm_tcn_fp32.pt          # Trained model
    └── lstm_tcn_int8.pt          # Quantized model
```

## What "Done" Looks Like

The dashboard and pipeline are complete and demoable if:
- [ ] The serial logger captures real data from the glove into clean CSVs
- [ ] The pipeline processes raw records into predictions without manual steps
- [ ] The dashboard shows raw signals, features, predictions, P-CSI, and intervention tiers
- [ ] Live mode updates as the glove streams data
- [ ] Field data from at least 3 subjects is collected with phase labels
- [ ] A field validation report documents honest results, including any accuracy drop from training data
- [ ] The full demo (offline + live + field summary) runs in under 10 minutes without errors
