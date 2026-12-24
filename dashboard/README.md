# StressSense-360 Dashboard

Interactive web-based dashboard for real-time stress detection visualization and monitoring.

## Features

### 📊 Panel 1: Raw Signals
Time-series visualization of physiological signals:
- **GSR (Galvanic Skin Response)** - μS
- **Heart Rate (BPM)** - beats per minute  
- **Skin Temperature** - °C
- Phase markers (when ground truth available)

### 🧠 Panel 2: Features & Model Predictions
Model output visualization:
- **Stress Classification Bar** - Color-coded stress levels (Baseline, Low, Medium, High)
- **Stress Probability Line** - Continuous stress likelihood (0-1)
- **Forecast Trajectory** - p̂_t forecast probability over time
- **Signal Statistics** - GSR, BPM, temperature summary statistics

### 🚨 Panel 3: P-CSI & Interventions
Stress tracking and intervention management:
- **P-CSI Trajectory** - Predictive Cognitive Stress Index over time
- **Threshold Lines** - Data-driven intervention thresholds (16.53 / 27.60 / 35.79)
- **Intervention Distribution** - Count by tier (Nudge / Active / Alert)
- **Recent Interventions** - Last 5 interventions with messages and timestamps

### 📈 Panel 4: Performance Metrics
Model performance evaluation (when ground truth available):
- **Prediction Statistics** - Average stress probability, P-CSI
- **Stress Probability Distribution** - Histogram of predictions
- **Confusion Matrix** - (Coming in field validation)
- **Accuracy, F1, AUC-ROC** - (Coming in field validation)

## Data Sources

### 📁 Load CSV
Upload or select CSV files from `output/sessions/`:
- Supports standard StressSense CSV format
- Columns: `timestamp, GSR, BPM, RR_interval, skin_temp`
- Metadata comments (lines starting with `#`) are automatically skipped

### 🎬 Demo Mode
Pre-loaded demo data for exploration:
- 60-record sample session with gradual stress increase
- Demonstrates full pipeline functionality
- No hardware required

### 🔴 Live Mode (Coming Soon - Epic 6)
Real-time streaming from NeuroSense Glove:
- Auto-refresh every 2 seconds
- Session controls (Start/Stop/Phase markers)
- Continuous monitoring

## Installation

Install dashboard dependencies:

```bash
pip install -r dashboard/requirements.txt
```

Or individually:
```bash
pip install streamlit plotly pandas numpy pyyaml torch scikit-learn scipy
```

## Usage

### Launch Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your default browser at `http://localhost:8501`

### Demo Walkthrough

1. **Select Demo Mode** (default)
   - Demo data automatically loads
   - Shows 60 records spanning ~15 minutes

2. **Run Pipeline**
   - Click "🚀 Run Pipeline" in sidebar
   - Watch as the model processes windows and generates predictions
   - Pipeline statistics update in real-time

3. **Explore Panels**
   - **Raw Signals**: Observe GSR, BPM, temperature patterns
   - **Model Predictions**: See stress classification and forecast
   - **P-CSI & Interventions**: Track stress index and intervention tiers
   - **Metrics**: View prediction statistics

### Load Custom Data

1. Select "📁 Load CSV" from sidebar
2. Choose file from dropdown or upload new CSV
3. Click "Load Selected File"
4. Click "🚀 Run Pipeline" to process

### CSV Format

Required columns:
```
timestamp_ms,subject_id,GSR,BPM,RR_interval,skin_temp
0,S01,5.2,72,833,32.5
15000,S01,5.5,74,810,32.6
...
```

Optional metadata (comment lines):
```
# subject_id: S01
# session_start: 2024-10-02T12:00:00
# firmware_version: v1.0
```

## Architecture

```
Dashboard (app.py)
    ↓
DashboardData
    ↓
├── load_csv()         → Pandas DataFrame
├── prepare_records()  → Record dictionaries
└── run_pipeline()     → StressSenseEngine
        ↓
    Inference Results
        ↓
├── plot_raw_signals()
├── plot_features_and_model()
├── plot_pcsi_and_interventions()
└── plot_metrics()
```

## Components

### DashboardData Class
Manages data loading, pipeline execution, and state:
- `load_csv(path)` - Load CSV into DataFrame
- `prepare_records(df)` - Convert to pipeline format
- `run_pipeline(model_path)` - Execute full pipeline
- `get_stats()` - Retrieve engine statistics

### Plotting Functions
Generate Plotly visualizations:
- `plot_raw_signals()` - Multi-panel time series
- `plot_features_and_model()` - Tabs for classification, forecast, stats
- `plot_pcsi_and_interventions()` - P-CSI line + intervention cards
- `plot_metrics()` - Performance metrics (when ground truth available)

## Configuration

Dashboard uses pipeline configuration from `pipeline/config.yaml`:
- Window size/step
- Sequence length
- P-CSI weights and thresholds
- Intervention message banks

## Testing

Run Epic 5 test suite:

```bash
python scripts/test_epic5.py
```

Tests:
1. ✓ Dashboard imports (Streamlit, Plotly)
2. ✓ Demo data loads correctly
3. ✓ DashboardData class functionality
4. ✓ Pipeline integration
5. ✓ Plotting functions callable

All 5/5 tests passing ✅

## Screenshots

(Coming soon - capture during field validation in Epic 6)

## Keyboard Shortcuts

Streamlit provides built-in shortcuts:
- `R` - Rerun app
- `C` - Clear cache
- `?` - Show keyboard shortcuts

## Performance

- **Initial Load**: ~2-3 seconds
- **Pipeline Execution**: ~50-100ms per record
- **Chart Rendering**: Interactive Plotly charts with zoom/pan
- **Memory Usage**: ~200MB (Streamlit + model + data)

## Troubleshooting

### Dashboard won't start
```bash
# Check Streamlit installation
python -c "import streamlit"

# Reinstall if needed
pip install --upgrade streamlit
```

### Model not found error
Ensure model exists at:
```
results/models/Full LSTM-TCN (Multimodal)_fold1.pth
```

### Demo data not found
Generate demo data:
```bash
python scripts/verify_pipeline.py
```

### Port already in use
Change port:
```bash
streamlit run dashboard/app.py --server.port 8502
```

## Future Enhancements (Epic 6)

- ✅ Demo mode and CSV loading
- 🔄 Live mode with auto-refresh
- 🔄 Session controls (Start/Stop/Phase markers)
- 🔄 Ground truth labeling interface
- 🔄 Field validation summary tab
- 🔄 Export functionality (PNG, JSON)
- 🔄 Multi-subject comparison view

## Files

```
dashboard/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Dashboard dependencies
├── README.md              # This file
└── demo_session.csv       # (Coming soon - bundled demo)
```

## Related Documentation

- [Pipeline README](../pipeline/README.md) - Backend pipeline details
- [Task Specification](../stresssense_tasks.md) - Full implementation plan
- [Configuration](../pipeline/config.yaml) - Pipeline constants

## Status

✅ **Epic 5 Complete** - Dashboard Core
- All 4 panels implemented
- Demo mode functional
- CSV loading working
- Pipeline integration verified

→ Next: **Epic 6** - Live mode and field validation features
