# StressSense-360 Demo Script

**Duration**: 10 minutes  
**Audience**: Project guide, faculty, peers  
**Goal**: Demonstrate complete dashboard and pipeline functionality

---

## Pre-Demo Checklist

- [ ] Dashboard tested and working (run `python scripts/test_epic5.py`)
- [ ] Dashboard v2 tested (run `python scripts/test_epic6.py`)
- [ ] Demo data present (`output/sessions/demo_long_S01_20241002.csv`)
- [ ] Model checkpoint exists (`results/models/Full LSTM-TCN (Multimodal)_fold1.pth`)
- [ ] Browser ready (Chrome/Firefox, full screen)
- [ ] No other applications visible
- [ ] Network not required (all runs locally)

---

## Demo Script

### Part 1: Introduction (1 minute)

**Say**:
> "Welcome! I'm going to demonstrate StressSense-360, our real-time stress detection and intervention system. The demo has three parts: offline analysis with the dashboard, live session management, and field validation reporting."

**Show**:
- Project folder structure briefly
- Mention: pipeline, dashboard, field validation components

---

### Part 2: Dashboard - Demo Mode (3 minutes)

**Action**: Launch dashboard
```bash
streamlit run dashboard/app.py
```

**Say**:
> "The dashboard opens in demo mode by default, with 60 pre-loaded sensor records spanning about 15 minutes of data simulating gradual stress increase."

**Point out**:
- Sidebar showing "Demo" selected
- 60 records loaded
- Subject: S01

**Action**: Click "🚀 Run Pipeline"

**Say**:
> "When we run the pipeline, it processes raw sensor data through multiple stages: windowing, feature extraction, sequence buffering, model inference, P-CSI calculation, and intervention selection."

**Wait for completion** (2-3 seconds)

**Walk through panels**:

1. **Raw Signals** (top left):
   - "These are the physiological signals we monitor: GSR for sympathetic nervous system activation, heart rate, and skin temperature."
   - Point to: GSR increasing over time, BPM elevation
   - Hover over chart to show interactivity

2. **Data Overview** (top right):
   - "Quick statistics: 60 records, 15 minutes duration"

3. **Features & Model Predictions** (middle):
   - Click "Stress Classification" tab
   - "The model classifies stress into 4 levels: baseline, low, medium, and high"
   - Point to: Color-coded bars, stress probability line
   - "Here we see predictions increasing as the simulated stress builds"

4. **P-CSI & Interventions** (bottom left):
   - "P-CSI is our Predictive Cognitive Stress Index, combining four components: slope, run length, crossings, and discordance"
   - Point to: Threshold lines (16.53, 27.60, 35.79)
   - "These are data-driven thresholds from our threshold optimization analysis"
   - If interventions triggered: "Here are the interventions that would be delivered"

5. **Performance Metrics** (bottom right):
   - "Without ground truth labels, we show prediction statistics"
   - Point to: Average stress probability, histogram

**Say**:
> "All charts are interactive - you can zoom, pan, and hover for details. This gives researchers full exploratory capability."

---

### Part 3: Live Mode (3 minutes)

**Action**: Stop current dashboard (Ctrl+C)

**Action**: Launch dashboard v2
```bash
streamlit run dashboard/app_v2.py
```

**Say**:
> "Dashboard v2 adds live mode capabilities for real-time monitoring during field experiments."

**Action**: Select "🔴 Live Mode" in sidebar

**Point out**:
- Session Controls section appears
- Subject ID input
- Phase marker dropdown

**Action**: Enter subject ID "DEMO_LIVE"

**Action**: Click "▶️ Start Session"

**Say**:
> "Starting a session creates a directory structure for the session, initializes logging, and begins tracking time and phases."

**Point out**:
- Green pulse indicator (live session active)
- Session ID and details
- Current phase: baseline
- Elapsed time

**Action**: Select "cognitive_stress" from dropdown

**Action**: Click "📍 Add Marker"

**Say**:
> "During field experiments, researchers use these phase markers to timestamp when they transition between protocol phases - baseline, cognitive stress tasks, physical stress, and recovery periods."

**Point out**:
- Phase marker added
- Current phase updated

**Action**: Wait 2-3 seconds

**Action**: Select "recovery" and add another marker

**Say**:
> "These markers enable per-phase analysis later in field validation."

**Action**: Click "⏹️ Stop Session"

**Say**:
> "Stopping the session saves all data, phase markers, and closes the files cleanly."

**Point out**:
- Session stopped message
- Files created in output/sessions/

---

### Part 4: Field Validation (2 minutes)

**Action**: Go to "🔬 Field Validation" tab

**Say**:
> "The field validation tab is where we analyze completed field sessions with ground truth labels."

**Action**: Select the session you just created (or a pre-existing one)

**Point out**:
1. **Signal Quality Report**:
   - "Total records, validity percentage, dropout count, sampling consistency"
   - "This helps identify data quality issues in field recordings"

2. **Per-Phase Signal Comparison**:
   - "Box plots showing GSR, BPM, and temperature distributions by phase"
   - "Visual inspection: do we see physiological differences between baseline and stress?"

3. **Phase Statistics Table**:
   - "Quantitative comparison: mean and standard deviation per phase"

**Say**:
> "If we have model predictions and ground truth labels, we also compute performance metrics."

**Point out** (if available):
- Accuracy, Precision, Recall, F1-Score
- Confusion matrix
- Per-phase accuracy breakdown

**Action**: Click "📥 Export Field Report"

**Say**:
> "The export function creates a complete package: plots in PNG and HTML, metrics in JSON, and a markdown summary report."

**Point out**:
- Success message
- Output path
- Files included (plots, metrics, report)

---

### Part 5: Wrap-Up (1 minute)

**Say**:
> "To summarize what we've demonstrated:
> 
> 1. **Offline Analysis**: The dashboard loads saved data, runs the full pipeline, and visualizes all outputs - signals, predictions, P-CSI, and interventions.
> 
> 2. **Live Session Management**: For field experiments, we can start sessions, add phase markers in real-time, and stop cleanly with all data organized.
> 
> 3. **Field Validation**: After collecting field data with ground truth labels, we analyze signal quality, compute model performance metrics, and export comprehensive reports.
> 
> The entire system runs locally without network requirements, processes data in real-time at the 15-second sampling interval, and provides researchers with both interactive exploration and automated reporting."

**Optional**: Show project structure
```
stresssense-360/
├── pipeline/      # Backend (HRV, features, model, P-CSI)
├── dashboard/     # Frontend (Streamlit app)
├── capture/       # Serial logger for glove
├── results/       # Trained models
└── output/        # Session data and reports
```

**Say**:
> "All code is documented, tested, and ready for field deployment. Questions?"

---

## Troubleshooting

### Dashboard won't start
- Check: `python -c "import streamlit"`
- Reinstall: `pip install streamlit plotly`

### Model not found
- Verify: `results/models/Full LSTM-TCN (Multimodal)_fold1.pth` exists
- If missing: Model was trained in earlier work phases

### Demo data not found
- Run: `python scripts/verify_pipeline.py`
- This regenerates demo data if missing

### Port already in use
- Change port: `streamlit run dashboard/app.py --server.port 8502`

---

## Timing Guide

Adjust timing based on audience:
- **5-minute version**: Skip live mode, focus on demo + field validation
- **10-minute version**: Full script as written
- **15-minute version**: Add explanation of P-CSI components, threshold analysis, model architecture

---

## Presentation Tips

- **Speak clearly and pace yourself**
- **Pause after each section** for questions
- **Don't apologize for work in progress** - this is a B.Tech project demo
- **Highlight honest results** - mention expected accuracy drop from training to field data
- **Show confidence** - you built this!
- **Have backup screenshots** in case live demo fails

---

## Post-Demo Q&A

**Common Questions**:

**Q**: "What's the accuracy in real field conditions?"
**A**: "We expect lower accuracy than training (66.7% cross-subject) due to domain shift. Field validation in Epic 7-8 will quantify this honestly."

**Q**: "How does P-CSI differ from just using model probability?"
**A**: "P-CSI adds temporal dynamics: slope shows trend, run length captures persistence, crossings detect instability, and discordance flags physiological-subjective mismatches. It's more robust than a single snapshot."

**Q**: "Can this run on a phone?"
**A**: "The pipeline is designed for edge deployment. We have INT8 quantized models ready. Next step would be mobile app integration."

**Q**: "What about privacy?"
**A**: "All processing is local. For federated learning deployment, we use differential privacy. No raw data leaves the device."

**Q**: "How long did this take to build?"
**A**: "Following the 4-week plan: Week 1 (capture), Week 2 (pipeline), Week 3 (dashboard), Week 4 (field validation). Builds on 8 weeks of prior model development."

---

## Success Criteria

Demo is successful if:
- ✅ All three parts complete without errors
- ✅ Dashboard renders all panels correctly
- ✅ Live mode session lifecycle works
- ✅ Field validation shows meaningful metrics
- ✅ Export creates complete report
- ✅ Completes in under 10 minutes
- ✅ Audience understands the system capabilities

---

## Notes

- **Practice beforehand** - run through 2-3 times
- **Have terminal ready** with commands typed
- **Close unnecessary applications**
- **Silence notifications**
- **Prepare for "What if the glove isn't connected?"** - explain demo/replay modes
- **Know your numbers**: 66.7% accuracy, 22.6% GSR reduction, 9.6-min forecast horizon

Good luck! 🚀
