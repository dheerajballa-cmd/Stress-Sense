# Running the StressSense-360 Pipeline

This guide explains all the ways to run the StressSense-360 pipeline, from simple visualization to programmatic integration.

---

## 🎯 Quick Start (Recommended)

The **easiest way** to run the pipeline is through the dashboard:

```bash
cd "d:\Stress Sense"
streamlit run dashboard/app.py
```

This opens an interactive web interface at `http://localhost:8501` where you can:
- Try demo mode with synthetic data
- Upload your own CSV files
- Monitor live sessions
- View all pipeline stages (signals → features → predictions → interventions)
- Export results

---

## 📋 Available Methods

### 1️⃣ **Dashboard (Best for Visualization)** 🎨

**Launch:**
```bash
# Version 1 (Core features - recommended)
streamlit run dashboard/app.py

# Version 2 (Enhanced with live mode)
streamlit run dashboard/app_v2.py
```

**Features:**
- ✅ Four-panel interface (Signals, Features, P-CSI, Metrics)
- ✅ Demo mode, CSV upload, live sessions
- ✅ Interactive charts (zoom, pan, hover)
- ✅ Export to PNG/HTML/JSON/Markdown
- ✅ Field validation tools

**Use when:** You want to see the pipeline in action with visual feedback

---

### 2️⃣ **Simple Pipeline Runner (Best for Testing)** 🚀

**Launch:**
```bash
# Run on demo data
python scripts/run_pipeline.py

# Run on your own CSV
python scripts/run_pipeline.py --input path/to/your/data.csv

# Save results
python scripts/run_pipeline.py --input data.csv --output predictions.csv

# Verbose mode (show each prediction)
python scripts/run_pipeline.py --verbose
```

**Example output:**
```
======================================================================
🧠 StressSense-360 Pipeline Runner
======================================================================
Input:   output/sessions/demo_long_S01_20241002.csv
Model:   results/models/Full LSTM-TCN (Multimodal)_fold1.pth
Subject: S01
======================================================================

📊 Loading data...
  ✓ Loaded 60 records

🚀 Initializing pipeline...
  ✓ Engine initialized

⚙️  Processing records...

======================================================================
📈 Pipeline Summary
======================================================================
Total records processed:  60
Windows created:          28
Sequences created:        19
Predictions made:         19
Interventions triggered:  0

📊 Prediction Statistics:
  Stress Probability:
    Mean:   0.626
    Std:    0.007
    Min:    0.615
    Max:    0.634

  P-CSI Scores:
    Mean:   0.63
    Std:    0.38
    Min:    0.07
    Max:    1.38

======================================================================
✅ Pipeline execution complete!
======================================================================
```

**Use when:** You want quick statistics on a CSV file

---

### 3️⃣ **Pipeline Verification (Best for Validation)** ✅

**Launch:**
```bash
python scripts/verify_pipeline.py <path_to_csv>

# Example
python scripts/verify_pipeline.py output/sessions/demo_long_S01_20241002.csv
```

**What it does:**
- Validates CSV format
- Runs full pipeline
- Checks output constraints:
  - No NaN values
  - stress_class ∈ {0, 1, 2, 3}
  - forecast_prob ∈ [0, 1]
  - intervention_tier ∈ {0, 1, 2, 3}
- Generates JSON report

**Example output:**
```
======================================================================
STRESSSENSE-360 PIPELINE VERIFICATION
======================================================================

✅ Checks Passed (2):
  • CSV format valid
  • Pipeline executed without crashes

📊 Statistics:
  Total records: 60
  Windows created: 28
  Sequences created: 19
  Predictions made: 19
  Interventions triggered: 0

======================================================================
✅ VERIFICATION PASSED
📄 Detailed report saved to: output/verification_report.json
```

**Use when:** You need to validate that the pipeline works correctly

---

### 4️⃣ **Python API (Best for Integration)** 💻

Embed the pipeline in your own code:

```python
from pipeline.engine import StressSenseEngine
from datetime import datetime

# Initialize engine
engine = StressSenseEngine(
    model_path="results/models/Full LSTM-TCN (Multimodal)_fold1.pth",
    subject_id="S01"
)

# Process records
record = {
    "timestamp": datetime.now(),
    "GSR": 2.5,          # μS
    "BPM": 75,           # beats per minute
    "RR_interval": 800,  # ms
    "skin_temp": 32.5    # °C
}

result = engine.process_record(record)

# Note: result is only returned when an intervention is triggered
# To see all predictions, check engine.prediction_history
if result:
    print(f"🚨 Intervention: {result['intervention']['message']}")
    print(f"   P-CSI: {result['pcsi_score']:.2f}")
    print(f"   Stress: {result['stress_prob']:.3f}")

# Access prediction history (all predictions, not just interventions)
print(f"Total predictions: {len(engine.prediction_history)}")
print(f"Latest stress prob: {engine.prediction_history[-1]:.3f}")
print(f"Latest P-CSI: {engine.pcsi_history[-1]:.2f}")

# Get statistics
stats = engine.get_statistics()
print(f"Windows created: {stats['windows_created']}")
print(f"Predictions made: {stats['predictions_made']}")
```

**Process from CSV:**
```python
import pandas as pd

df = pd.read_csv("output/sessions/demo_long_S01_20241002.csv", comment='#')

for _, row in df.iterrows():
    record = {
        "timestamp": datetime.fromtimestamp(row["timestamp_ms"] / 1000),
        "GSR": float(row["GSR"]),
        "BPM": float(row["BPM"]),
        "RR_interval": float(row["RR_interval"]),
        "skin_temp": float(row["skin_temp"]),
        "SDNN": row.get("SDNN"),
        "RMSSD": row.get("RMSSD"),
        "pNN50": row.get("pNN50")
    }
    
    result = engine.process_record(record)
    if result:
        # Handle intervention
        pass
```

**Use when:** You're building a custom application or integration

---

### 5️⃣ **MQTT Streaming (Best for Real-Time)** 📡

**⚠️ Important:** This requires:
1. An MQTT broker running (e.g., Mosquitto)
2. `paho-mqtt` library installed: `pip install paho-mqtt`
3. Sensor devices publishing to the broker

**Launch:**
```bash
# Install MQTT library first
pip install paho-mqtt

# Connect to public test broker
python scripts/stream_infer_and_train.py --broker test.mosquitto.org --topic stress_sense/#

# Or connect to local broker
python scripts/stream_infer_and_train.py --broker localhost --topic sensor/data
```

**Options:**
- `--broker`: MQTT broker host (default: test.mosquitto.org)
- `--topic`: MQTT topic to subscribe (default: test/stress_sense/#)
- `--batch-size`: Batch size for processing (default: 32)
- `--lr`: Learning rate for online training (default: 0.001)

**Use when:** You have live data streaming from MQTT sensors

**Note:** If you don't have an MQTT broker set up, use the dashboard or `run_pipeline.py` instead.

---

## 📊 Understanding Pipeline Output

### Record Format
Input records must have:
```python
{
    "timestamp": datetime object,
    "GSR": float,          # μS (microsiemens)
    "BPM": float,          # beats per minute
    "RR_interval": float,  # ms (milliseconds)
    "skin_temp": float,    # °C (Celsius)
    "SDNN": float,         # optional
    "RMSSD": float,        # optional
    "pNN50": float         # optional
}
```

### Prediction Output
When intervention is triggered:
```python
{
    "stress_class": int,      # 0=baseline, 1=low, 2=medium, 3=high
    "stress_prob": float,     # Probability of stress [0, 1]
    "forecast_prob": float,   # Forecast probability [0, 1]
    "pcsi_score": float,      # Standardized P-CSI score
    "pcsi_raw": float,        # Raw P-CSI score
    "intervention": {
        "tier": int,          # 0=none, 1=nudge, 2=active, 3=alert
        "message": str,       # Intervention message
        "urgency": str,       # "none", "low", "medium", "high"
        "rationale": str      # Why intervention was triggered
    },
    "timestamp": datetime,
    "record_idx": int
}
```

### Pipeline Requirements

**To generate predictions:**
- Minimum 5 records → creates 1 window
- Minimum 10 windows → creates 1 sequence  
- Minimum ~50 records → generates first prediction

**Window Configuration:**
- Window size: 5 records
- Step size: 2 records (60% overlap)
- 60 records → 28 windows

**Sequence Configuration:**
- Sequence length: 10 windows
- 28 windows → 19 sequences → 19 predictions

---

## 🔧 Troubleshooting

### "No predictions made"

**Symptom:** 0 predictions despite having data

**Causes:**
1. Not enough records (need ~50+ for first prediction)
2. Missing required columns (GSR, BPM, RR_interval, skin_temp)
3. Invalid timestamp format

**Solution:**
```bash
# Check your CSV
python -c "import pandas as pd; df = pd.read_csv('your_file.csv', comment='#'); print(f'Records: {len(df)}'); print(f'Columns: {list(df.columns)}')"

# Run with verbose mode
python scripts/run_pipeline.py --input your_file.csv --verbose
```

### "No interventions triggered"

**This is NORMAL!**  Interventions are only triggered when:
- P-CSI exceeds thresholds (16.53 / 27.60 / 35.79)
- Forecast probability > 0.98

Low-stress data will have 0 interventions but still generate predictions.

**To see predictions without interventions:**
- Use `engine.prediction_history` and `engine.pcsi_history`
- Check engine statistics with `engine.get_statistics()`
- Use `run_pipeline.py` which shows prediction statistics

### "Module 'src' not found"

**Cause:** Python path not set correctly

**Solution:** Scripts in `scripts/` directory automatically add project root to path. If running from elsewhere:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
```

### Dashboard won't start

**Check:**
1. Streamlit installed: `pip install -r dashboard/requirements.txt`
2. Port available: Try `streamlit run dashboard/app.py --server.port 8502`
3. Python version: Requires Python 3.8+

---

## 📝 CSV File Format

### Required Columns
- `timestamp_ms` OR `timestamp`: Unix timestamp (ms) or datetime string
- `GSR`: Galvanic Skin Response in μS
- `BPM`: Heart rate in beats per minute
- `RR_interval`: RR interval in milliseconds
- `skin_temp`: Skin temperature in Celsius

### Optional Columns
- `SDNN`: Standard deviation of NN intervals
- `RMSSD`: Root mean square of successive differences
- `pNN50`: Percentage of NN intervals > 50ms
- `subject_id`: Subject identifier
- `phase`: Ground truth phase label

### Example CSV
```csv
# subject_id: S01
# session_start: 2024-10-02T14:00:00
timestamp_ms,subject_id,GSR,BPM,RR_interval,skin_temp
0,S01,2.35,65,938,32.0
15000,S01,2.74,66,924,32.1
30000,S01,2.59,64,897,32.4
...
```

---

## 🎓 Next Steps

1. **Try the dashboard:** `streamlit run dashboard/app.py`
2. **Test on demo data:** `python scripts/run_pipeline.py`
3. **Verify your CSV:** `python scripts/verify_pipeline.py <your_file.csv>`
4. **Integrate into your code:** Use the Python API examples above
5. **Read the docs:** See `pipeline/README.md` and `dashboard/README.md`

---

## 📚 Additional Resources

- **Pipeline Architecture:** `pipeline/README.md`
- **Dashboard Guide:** `dashboard/QUICKSTART.md`
- **Dashboard Screenshots:** `dashboard/SCREENSHOTS_GUIDE.md`
- **Demo Script:** `dashboard/DEMO_SCRIPT.md`
- **Configuration:** `pipeline/config.yaml`

---

## ❓ Common Questions

**Q: Why do I need 50 records before first prediction?**  
A: The pipeline uses sliding windows (5 records) and sequences (10 windows). This creates temporal context for the LSTM-TCN model.

**Q: Can I change window/sequence sizes?**  
A: Yes, edit `pipeline/config.yaml`. Note: requires retraining the model with matching parameters.

**Q: What's the difference between stress_prob and forecast_prob?**  
A: `stress_prob` is current stress (sum of classes 1-3). `forecast_prob` is the forecast head's prediction for future stress trajectory.

**Q: Why are interventions rarely triggered?**  
A: By design! Interventions use high thresholds to avoid alert fatigue. They trigger only on sustained elevated stress.

**Q: Can I run this on a Raspberry Pi?**  
A: Yes! Use INT8 quantization for faster inference. See `notebooks/` for quantization examples.

---

For more help, see the main `README.md` or open an issue on GitHub.
