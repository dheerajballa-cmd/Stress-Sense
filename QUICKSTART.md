# StressSense-360 Quick Start Guide

Get the dashboard running in 3 steps.

## Prerequisites

- Python 3.12
- pip package manager
- ~500MB free disk space

## Installation

```bash
# Navigate to project directory
cd "d:\Stress Sense"

# Install dependencies (if not already installed)
pip install -r requirements.txt
pip install streamlit plotly
```

## Launch Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open automatically in your browser at `http://localhost:8501`

## Quick Demo

1. **Dashboard opens** - You'll see the welcome screen
2. **Demo mode is selected** by default in the sidebar
3. **Click "🚀 Run Pipeline"** button in the sidebar
4. **Wait 2-3 seconds** for processing
5. **Explore the 4 panels**:
   - Raw Signals (top left)
   - Model Predictions (below signals)
   - P-CSI & Interventions (bottom left)
   - Performance Metrics (bottom right)

## Load Your Own Data

1. **Select "📁 Load CSV"** in sidebar
2. **Upload CSV** with columns: `timestamp, GSR, BPM, RR_interval, skin_temp`
3. **Click "Load Selected File"**
4. **Click "🚀 Run Pipeline"**
5. **View results** in all panels

## Verify Pipeline

Test the pipeline on saved data:

```bash
python scripts/verify_pipeline.py output/sessions/demo_long_S01_20241002.csv
```

Expected output:
```
✅ VERIFICATION PASSED
📊 Statistics:
  Total records: 60
  Windows created: 28
  Sequences created: 19
  Predictions made: 19
```

## Run Tests

```bash
# Test pipeline (Epics 1-4)
python scripts/test_epic4.py

# Test dashboard (Epic 5)
python scripts/test_epic5.py
```

All tests should pass: 5/5 (Epic 4) and 5/5 (Epic 5)

## Troubleshooting

### "Module not found" errors
```bash
pip install streamlit plotly pandas numpy pyyaml torch scikit-learn scipy
```

### "Model not found" error
Ensure the trained model exists:
```
results/models/Full LSTM-TCN (Multimodal)_fold1.pth
```

### Port already in use
```bash
streamlit run dashboard/app.py --server.port 8502
```

### Demo data not found
The long demo CSV should exist at:
```
output/sessions/demo_long_S01_20241002.csv
```

If missing, it was generated during Epic 4b testing.

## Next Steps

- **Explore Demo**: Interact with the charts, zoom, pan, hover
- **Load Real Data**: Try your own CSV files
- **Review Documentation**: 
  - [Dashboard README](dashboard/README.md)
  - [Pipeline README](pipeline/README.md)
  - [Task Specification](stresssense_tasks.md)

## Project Status

✅ Epic 1: Glove-to-Laptop Serial Logger  
✅ Epic 2: HRV Computation  
✅ Epic 3: Windowing and Feature Extraction  
✅ Epic 4: Model Inference and P-CSI  
✅ Epic 4b: Pipeline Verification  
✅ Epic 5: Dashboard Core  
🔄 Epic 6: Live Mode & Field Validation (Next)  
📋 Epic 7: Field Data Collection  
📋 Epic 8: Field Validation Analysis  

## Contact

For issues or questions, refer to the project documentation or task specification.

Happy stress detecting! 🧠✨
