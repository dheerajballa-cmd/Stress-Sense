# Dashboard Screenshots Guide

This guide explains what screenshots to capture for documentation and demos.

## Required Screenshots

### 1. Demo Mode - Initial View
**File**: `demo_mode_initial.png`

**What to capture**:
- Full dashboard with demo data loaded
- All 4 panels visible
- Sidebar showing "Demo" selected
- Pipeline statistics in sidebar

**How to capture**:
1. Launch: `streamlit run dashboard/app.py`
2. Wait for demo data to load
3. Click "🚀 Run Pipeline"
4. Wait for completion
5. Take full-screen screenshot

**Key elements to show**:
- ✓ Raw Signals panel with GSR, BPM, temperature plots
- ✓ Data Overview metrics
- ✓ Pipeline statistics in sidebar

---

### 2. Features & Model Predictions
**File**: `features_model_predictions.png`

**What to capture**:
- Features & Model panel
- Stress Classification tab with color-coded bars
- Stress probability line overlay
- Class distribution metrics

**How to capture**:
1. Scroll to Features & Model section
2. Ensure "Stress Classification" tab is selected
3. Take screenshot of this panel

**Key elements to show**:
- ✓ Color-coded stress classes (green/orange/red bars)
- ✓ Stress probability line (purple)
- ✓ Class distribution counts

---

### 3. P-CSI & Interventions
**File**: `pcsi_interventions.png`

**What to capture**:
- P-CSI trajectory with threshold lines
- Intervention summary metrics
- Recent intervention cards (if any triggered)

**How to capture**:
1. Scroll to P-CSI & Interventions panel
2. Take screenshot showing full panel

**Key elements to show**:
- ✓ P-CSI line chart with threshold markers
- ✓ Intervention tier counts
- ✓ Intervention cards with color coding

---

### 4. Live Mode - Session Controls
**File**: `live_mode_session_controls.png`

**What to capture**:
- Dashboard v2 with Live Mode selected
- Session Controls in sidebar
- Start Session button or Active Session indicator

**How to capture**:
1. Launch: `streamlit run dashboard/app_v2.py`
2. Select "🔴 Live Mode"
3. Take screenshot of sidebar

**Key elements to show**:
- ✓ Subject ID input
- ✓ Start Session button
- ✓ Phase marker dropdown
- ✓ Session Controls section

---

### 5. Live Mode - Active Session
**File**: `live_mode_active_session.png`

**What to capture**:
- Session Active indicator with live pulse animation
- Current session info (ID, Subject, Duration, Phase)
- Phase marker controls

**How to capture**:
1. Start a session
2. Take screenshot of sidebar showing active session

**Key elements to show**:
- ✓ Green pulse indicator
- ✓ Session ID and details
- ✓ Add Marker button
- ✓ Stop Session button

---

### 6. Field Validation Summary
**File**: `field_validation_summary.png`

**What to capture**:
- Field Validation tab
- Signal Quality Report metrics
- Per-Phase Signal Comparison box plots

**How to capture**:
1. Go to "🔬 Field Validation" tab
2. Select a completed session
3. Take screenshot showing metrics and plots

**Key elements to show**:
- ✓ Signal quality metrics (Total Records, Valid %, Dropouts, Sampling)
- ✓ Phase comparison box plots
- ✓ Phase statistics table

---

### 7. Model Performance Metrics
**File**: `model_performance_metrics.png`

**What to capture**:
- Model Performance section
- Accuracy, Precision, Recall, F1 metrics
- Confusion matrix heatmap

**How to capture**:
1. In Field Validation tab, scroll to Model Performance
2. Take screenshot showing metrics and confusion matrix

**Key elements to show**:
- ✓ Performance metrics (4 columns)
- ✓ Confusion matrix visualization
- ✓ Per-phase accuracy table

---

### 8. Export Functionality
**File**: `export_field_report.png`

**What to capture**:
- Export Report section
- Success message after export
- File path shown

**How to capture**:
1. Click "📥 Export Field Report"
2. Take screenshot showing success message

**Key elements to show**:
- ✓ Export button
- ✓ Success message
- ✓ Report path
- ✓ File list (PNG/HTML/JSON/MD)

---

## Screenshot Specifications

### Technical Requirements
- **Format**: PNG (lossless)
- **Resolution**: Minimum 1920x1080 (Full HD)
- **DPI**: 96 DPI or higher
- **Color Space**: sRGB

### Capture Settings
- **Browser**: Chrome or Firefox (latest version)
- **Zoom Level**: 100% (default)
- **Window Size**: Maximized
- **Dashboard Layout**: Wide mode (default)

### Tools
Recommended screenshot tools:
- **Windows**: Snipping Tool, Snip & Sketch, or ShareX
- **Built-in**: Windows Key + Shift + S
- **Browser**: Built-in screenshot (Ctrl+Shift+S in Firefox)

## Screenshot Organization

Recommended folder structure:
```
dashboard_screenshots/
├── 01_demo_mode_initial.png
├── 02_features_model_predictions.png
├── 03_pcsi_interventions.png
├── 04_live_mode_session_controls.png
├── 05_live_mode_active_session.png
├── 06_field_validation_summary.png
├── 07_model_performance_metrics.png
├── 08_export_field_report.png
├── README.md (this file)
└── manifest.json
```

## Annotation Guide

For presentation screenshots, consider adding:
- **Arrows**: Point to key features
- **Boxes**: Highlight important sections
- **Labels**: Add text callouts for clarity
- **Numbers**: Show step-by-step sequences

Recommended annotation tools:
- Microsoft PowerPoint
- Paint.NET
- Greenshot (with built-in annotations)

## Demo Video (Optional)

For a complete walkthrough:
1. Record 5-10 minute screen capture
2. Show: Demo mode → Live mode → Field validation → Export
3. Narrate key features
4. Use OBS Studio or Windows Game Bar for recording

## Screenshot Checklist

Before finalizing screenshots:
- [ ] All panels visible and properly rendered
- [ ] No personal/sensitive data visible
- [ ] Charts display meaningful data
- [ ] Text is readable at full size
- [ ] Colors are accurate
- [ ] No browser UI elements (unless intentional)
- [ ] Proper lighting/contrast
- [ ] Consistent styling across screenshots

## Usage

Screenshots are used for:
- Project documentation
- README.md illustrations
- Presentation slides
- Demo videos
- Research paper figures
- User guide illustrations

## Notes

- Capture screenshots during normal dashboard operation
- Avoid capturing error states unless documenting error handling
- Use demo data for consistency
- Take multiple shots and choose the best
- Keep originals unedited for archival

## Questions?

Refer to:
- [Dashboard README](README.md)
- [Task Specification](../stresssense_tasks.md)
- [Quick Start Guide](../QUICKSTART.md)
