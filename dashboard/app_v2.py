"""
StressSense-360 Dashboard v2
============================

Enhanced dashboard with Live Mode and Field Validation features.

New Features:
- Live mode with auto-refresh
- Session controls (Start/Stop/Phase markers)
- Field validation summary tab
- Export functionality

Usage:
    streamlit run dashboard/app_v2.py

Author: StressSense-360 Team
Date: 2024-11-26
"""

import sys
import time
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.engine import StressSenseEngine
from dashboard.session_manager import SessionManager, InferenceLogReader, CSVMonitor
from dashboard.field_validation import FieldValidator
from dashboard.export_utils import DashboardExporter

# Import original plotting functions
sys.path.insert(0, str(Path(__file__).parent))
from app import plot_raw_signals, plot_features_and_model, plot_pcsi_and_interventions, plot_metrics, DashboardData


# Page config
st.set_page_config(
    page_title="StressSense-360 Dashboard v2",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS (same as v1 plus new styles)
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .intervention-tier-1 {
        background-color: #fff3cd;
        padding: 0.5rem;
        border-radius: 0.3rem;
        border-left: 4px solid #ffc107;
    }
    .intervention-tier-2 {
        background-color: #ffe5cc;
        padding: 0.5rem;
        border-radius: 0.3rem;
        border-left: 4px solid #ff8800;
    }
    .intervention-tier-3 {
        background-color: #f8d7da;
        padding: 0.5rem;
        border-radius: 0.3rem;
        border-left: 4px solid #dc3545;
    }
    .live-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        background-color: #2ecc71;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    .session-active {
        background-color: #d4edda;
        padding: 0.75rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if 'dashboard_data' not in st.session_state:
        st.session_state.dashboard_data = DashboardData()
    
    if 'session_manager' not in st.session_state:
        st.session_state.session_manager = SessionManager()
    
    if 'live_mode_active' not in st.session_state:
        st.session_state.live_mode_active = False
    
    if 'last_update' not in st.session_state:
        st.session_state.last_update = time.time()
    
    if 'phase_markers' not in st.session_state:
        st.session_state.phase_markers = []


def render_session_controls():
    """Render session control UI."""
    st.sidebar.markdown("### 📋 Session Controls")
    
    session_info = st.session_state.session_manager.get_session_info()
    
    if not session_info["active"]:
        # Start session UI
        subject_id = st.sidebar.text_input("Subject ID", value="S01")
        
        if st.sidebar.button("▶️ Start Session", type="primary"):
            success, msg = st.session_state.session_manager.start_session(subject_id)
            if success:
                st.sidebar.success(msg)
                st.session_state.live_mode_active = True
                st.rerun()
            else:
                st.sidebar.error(msg)
    
    else:
        # Active session UI
        st.sidebar.markdown(
            f'<div class="session-active">'
            f'<span class="live-indicator"></span> '
            f'<strong>Session Active</strong><br>'
            f'ID: {session_info["session_id"]}<br>'
            f'Subject: {session_info["subject_id"]}<br>'
            f'Duration: {session_info["elapsed_seconds"] / 60:.1f} min<br>'
            f'Phase: {session_info["current_phase"]}'
            f'</div>',
            unsafe_allow_html=True
        )
        
        # Phase marker controls
        phase = st.sidebar.selectbox(
            "Add Phase Marker",
            ["baseline", "cognitive_stress", "physical_stress", "recovery"],
            key="phase_selector"
        )
        
        notes = st.sidebar.text_input("Notes (optional)", key="phase_notes")
        
        col1, col2 = st.sidebar.columns(2)
        
        with col1:
            if st.button("📍 Add Marker"):
                st.session_state.session_manager.add_phase_marker(phase, notes)
                st.session_state.phase_markers = st.session_state.session_manager.phase_markers
                st.sidebar.success(f"Added {phase} marker")
        
        with col2:
            if st.button("⏹️ Stop Session"):
                success, msg = st.session_state.session_manager.stop_session()
                if success:
                    st.sidebar.info(msg)
                    st.session_state.live_mode_active = False
                    st.rerun()


def render_field_validation_tab():
    """Render field validation summary tab."""
    st.subheader("📊 Field Validation Summary")
    
    # Select session to analyze
    sessions_dir = Path("output/sessions")
    if not sessions_dir.exists():
        st.info("No field sessions found. Complete a session first.")
        return
    
    # List available sessions
    session_dirs = [d for d in sessions_dir.iterdir() if d.is_dir()]
    
    if not session_dirs:
        st.info("No completed sessions found.")
        return
    
    selected_session = st.selectbox(
        "Select Session",
        session_dirs,
        format_func=lambda x: x.name
    )
    
    if selected_session:
        validator = FieldValidator()
        
        # Load session data
        csv_path = selected_session / "raw_data.csv"
        markers_path = selected_session / "phase_markers.json"
        
        if not csv_path.exists():
            st.warning(f"Session data not found: {csv_path}")
            return
        
        # Load data
        df = pd.read_csv(csv_path, comment='#')
        
        # Normalize timestamps
        if "timestamp_ms" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit='ms')
        elif "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        
        # Load phase markers
        phase_markers = []
        if markers_path.exists():
            import json
            with open(markers_path, 'r') as f:
                data = json.load(f)
                phase_markers = data.get("markers", [])
        
        # Compute metrics
        st.markdown("### Signal Quality Report")
        
        quality = validator.compute_signal_quality(df)
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records", quality.get("total_records", 0))
        col2.metric("Valid %", f"{quality.get('valid_percentage', 0):.1f}%")
        col3.metric("Dropouts", quality.get("dropout_count", 0))
        col4.metric("Sampling", f"{quality.get('mean_sampling_interval', 15):.1f}s")
        
        # Phase-wise comparison
        if phase_markers:
            st.markdown("### Per-Phase Signal Comparison")
            
            phase_fig = validator.plot_phase_comparison(df, phase_markers)
            st.plotly_chart(phase_fig, use_container_width=True)
            
            # Phase statistics table
            phase_stats = validator.compute_phase_statistics(df, phase_markers)
            
            if phase_stats:
                st.markdown("### Phase Statistics")
                
                stats_data = []
                for phase, stats in phase_stats.items():
                    stats_data.append({
                        "Phase": phase,
                        "Count": stats["count"],
                        "GSR (μS)": f"{stats['GSR']['mean']:.2f} ± {stats['GSR']['std']:.2f}",
                        "BPM": f"{stats['BPM']['mean']:.1f} ± {stats['BPM']['std']:.1f}",
                        "Temp (°C)": f"{stats['skin_temp']['mean']:.2f} ± {stats['skin_temp']['std']:.2f}"
                    })
                
                st.table(pd.DataFrame(stats_data))
        
        # Model performance (if inference log exists)
        inference_path = selected_session / "inference_log.jsonl"
        
        if inference_path.exists() and phase_markers:
            st.markdown("### Model Performance")
            
            # Load predictions
            import json
            predictions = []
            with open(inference_path, 'r') as f:
                for line in f:
                    if line.strip():
                        predictions.append(json.loads(line))
            
            if predictions:
                metrics = validator.compute_model_metrics(predictions, phase_markers)
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
                col2.metric("Precision", f"{metrics.get('precision', 0):.3f}")
                col3.metric("Recall", f"{metrics.get('recall', 0):.3f}")
                col4.metric("F1-Score", f"{metrics.get('f1_score', 0):.3f}")
                
                # Confusion matrix
                if "confusion_matrix" in metrics:
                    st.markdown("#### Confusion Matrix")
                    cm_fig = validator.plot_confusion_matrix(metrics["confusion_matrix"])
                    st.plotly_chart(cm_fig, use_container_width=False)
                
                # Per-phase accuracy
                if "phase_accuracy" in metrics:
                    st.markdown("#### Per-Phase Accuracy")
                    phase_acc_data = [
                        {"Phase": phase.title(), "Accuracy": f"{acc:.3f}"}
                        for phase, acc in metrics["phase_accuracy"].items()
                    ]
                    st.table(pd.DataFrame(phase_acc_data))
        
        # Export button
        st.markdown("### Export Report")
        
        if st.button("📥 Export Field Report"):
            exporter = DashboardExporter()
            
            # Prepare data for export
            session_data = {
                "session_id": selected_session.name,
                "subject_id": quality.get("subject_id", "unknown"),
                "total_records": quality.get("total_records", 0)
            }
            
            # Prepare figures (simplified for demo)
            figures = {}
            if phase_markers:
                figures["phase_comparison"] = validator.plot_phase_comparison(df, phase_markers)
            
            # Prepare metrics
            export_metrics = {
                "signal_quality": quality
            }
            
            if phase_markers and predictions:
                export_metrics["model_metrics"] = metrics
                export_metrics["phase_statistics"] = phase_stats
            
            # Create report
            report_dir = exporter.create_field_report(session_data, figures, export_metrics)
            
            st.success(f"✅ Report exported to: {report_dir}")
            st.info("Report includes: plots (PNG/HTML), metrics (JSON), and summary (Markdown)")


def main():
    """Main dashboard application."""
    
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">🧠 StressSense-360 Dashboard v2</h1>', unsafe_allow_html=True)
    st.markdown("Real-time stress detection with live mode and field validation")
    
    # Sidebar
    st.sidebar.title("⚙️ Configuration")
    
    # Data source selection
    data_source = st.sidebar.radio(
        "Data Source",
        ["📁 Load CSV", "🎬 Demo", "🔴 Live Mode"],
        index=1
    )
    
    dashboard_data = st.session_state.dashboard_data
    model_path = "results/models/Full LSTM-TCN (Multimodal)_fold1.pth"
    
    # Main tabs
    tab1, tab2 = st.tabs(["📊 Dashboard", "🔬 Field Validation"])
    
    with tab1:
        # Handle data sources (same as v1 for CSV and Demo)
        if data_source == "🔴 Live Mode":
            render_session_controls()
            
            # Live mode display
            if st.session_state.live_mode_active:
                st.info("🔴 **Live Mode Active** - Dashboard will auto-refresh every 2 seconds")
                
                # Auto-refresh every 2 seconds
                time.sleep(2)
                st.rerun()
            else:
                st.info("Start a session using the controls in the sidebar to begin live monitoring")
        
        elif data_source == "🎬 Demo":
            # Demo mode (from v1)
            demo_path = "output/sessions/demo_long_S01_20241002.csv"
            
            if Path(demo_path).exists():
                if dashboard_data.raw_data is None:
                    with st.spinner("Loading demo data..."):
                        if dashboard_data.load_csv(demo_path):
                            st.sidebar.success(f"Demo loaded: {len(dashboard_data.raw_data)} records")
                else:
                    st.sidebar.info(f"Demo loaded: {len(dashboard_data.raw_data)} records")
            else:
                st.sidebar.error(f"Demo file not found: {demo_path}")
        
        elif data_source == "📁 Load CSV":
            # CSV loading (from v1)
            st.sidebar.write("**Upload or select CSV file**")
            
            csv_files = list(Path("output/sessions").glob("*.csv"))
            
            if csv_files:
                selected_file = st.sidebar.selectbox(
                    "Available CSVs",
                    csv_files,
                    format_func=lambda x: x.name
                )
                
                if st.sidebar.button("Load Selected File"):
                    with st.spinner("Loading data..."):
                        if dashboard_data.load_csv(str(selected_file)):
                            st.sidebar.success(f"Loaded {len(dashboard_data.raw_data)} records")
        
        # Run pipeline
        if dashboard_data.raw_data is not None:
            if st.sidebar.button("🚀 Run Pipeline", type="primary"):
                with st.spinner("Running inference pipeline..."):
                    if dashboard_data.run_pipeline(model_path):
                        st.sidebar.success("Pipeline complete!")
        
        # Display statistics
        if dashboard_data.raw_data is not None:
            stats = dashboard_data.get_stats()
            if stats:
                st.sidebar.write("**Pipeline Statistics**")
                st.sidebar.metric("Records", stats.get("records_processed", 0))
                st.sidebar.metric("Predictions", stats.get("predictions_made", 0))
                st.sidebar.metric("Interventions", stats.get("interventions_triggered", 0))
        
        # Render main panels (from v1)
        if dashboard_data.raw_data is not None:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                plot_raw_signals(dashboard_data.raw_data, st.session_state.phase_markers)
            
            with col2:
                st.subheader("📊 Data Overview")
                st.metric("Total Records", len(dashboard_data.raw_data))
                st.metric("Duration", 
                         f"{(dashboard_data.raw_data['timestamp'].max() - dashboard_data.raw_data['timestamp'].min()).total_seconds() / 60:.1f} min")
                st.metric("Subject", dashboard_data.subject_id)
            
            plot_features_and_model(dashboard_data.inference_results, dashboard_data.raw_data)
            
            col1, col2 = st.columns([3, 2])
            
            with col1:
                plot_pcsi_and_interventions(dashboard_data.inference_results)
            
            with col2:
                plot_metrics(dashboard_data.inference_results)
        
        else:
            st.info("👈 Select a data source from the sidebar to begin")
    
    with tab2:
        render_field_validation_tab()


if __name__ == "__main__":
    main()
