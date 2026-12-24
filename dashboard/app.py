"""
StressSense-360 Dashboard
=========================

Interactive dashboard for real-time stress detection visualization.

Panels:
1. Raw Signals - GSR, BPM, temperature time series
2. Features & Model - Feature heatmap, stress classification, forecast trajectory
3. P-CSI & Interventions - P-CSI score over time, intervention tiers, messages
4. Metrics - Confusion matrix, accuracy, F1, AUC (when ground truth available)

Usage:
    streamlit run dashboard/app.py

Author: StressSense-360 Team
Date: 2024-10-02
"""

import sys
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


# Page config
st.set_page_config(
    page_title="StressSense-360 Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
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
</style>
""", unsafe_allow_html=True)


class DashboardData:
    """Manages dashboard data loading and processing."""
    
    def __init__(self):
        self.raw_data: Optional[pd.DataFrame] = None
        self.inference_results: List[Dict] = []
        self.engine: Optional[StressSenseEngine] = None
        self.subject_id: str = "S01"
    
    def load_csv(self, file_path: str) -> bool:
        """Load CSV data."""
        try:
            self.raw_data = pd.read_csv(file_path, comment='#')
            
            # Normalize timestamp column
            if "timestamp_ms" in self.raw_data.columns:
                self.raw_data["timestamp"] = pd.to_datetime(
                    self.raw_data["timestamp_ms"], unit='ms'
                )
            elif "timestamp" in self.raw_data.columns:
                if self.raw_data["timestamp"].dtype == 'int64':
                    self.raw_data["timestamp"] = pd.to_datetime(
                        self.raw_data["timestamp"], unit='ms'
                    )
                else:
                    self.raw_data["timestamp"] = pd.to_datetime(
                        self.raw_data["timestamp"]
                    )
            
            return True
        except Exception as e:
            st.error(f"Failed to load CSV: {e}")
            return False
    
    def run_pipeline(self, model_path: str) -> bool:
        """Run pipeline on loaded data."""
        if self.raw_data is None:
            st.error("No data loaded")
            return False
        
        try:
            # Initialize engine
            self.engine = StressSenseEngine(
                model_path=model_path,
                subject_id=self.subject_id,
                device="cpu"
            )
            
            # Process records
            self.inference_results = []
            
            for _, row in self.raw_data.iterrows():
                record = {
                    "timestamp": row["timestamp"],
                    "GSR": float(row["GSR"]),
                    "BPM": float(row["BPM"]),
                    "RR_interval": float(row["RR_interval"]),
                    "skin_temp": float(row["skin_temp"]),
                    "SDNN": row.get("SDNN"),
                    "RMSSD": row.get("RMSSD"),
                    "pNN50": row.get("pNN50")
                }
                
                result = self.engine.process_record(record)
                if result:
                    self.inference_results.append(result)
            
            return True
        except Exception as e:
            st.error(f"Pipeline failed: {e}")
            import traceback
            st.code(traceback.format_exc())
            return False
    
    def get_stats(self) -> Dict:
        """Get engine statistics."""
        if self.engine:
            return self.engine.get_statistics()
        return {}


def plot_raw_signals(data: pd.DataFrame, phase_markers: Optional[List] = None):
    """Panel 1: Plot raw signal time series."""
    st.subheader("📊 Panel 1: Raw Signals")
    
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        subplot_titles=("GSR (μS)", "Heart Rate (BPM)", "Skin Temperature (°C)"),
        vertical_spacing=0.08
    )
    
    # GSR
    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data["GSR"],
            mode='lines',
            name='GSR',
            line=dict(color='#2ecc71', width=2)
        ),
        row=1, col=1
    )
    
    # BPM
    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data["BPM"],
            mode='lines',
            name='BPM',
            line=dict(color='#e74c3c', width=2)
        ),
        row=2, col=1
    )
    
    # Temperature
    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data["skin_temp"],
            mode='lines',
            name='Temperature',
            line=dict(color='#3498db', width=2)
        ),
        row=3, col=1
    )
    
    # Add phase markers if available
    if phase_markers:
        for marker in phase_markers:
            for i in range(1, 4):
                fig.add_vline(
                    x=marker["timestamp"],
                    line_dash="dash",
                    line_color="gray",
                    annotation_text=marker["label"],
                    row=i, col=1
                )
    
    fig.update_layout(
        height=600,
        showlegend=False,
        hovermode='x unified'
    )
    
    fig.update_xaxes(title_text="Time", row=3, col=1)
    
    st.plotly_chart(fig, use_container_width=True)


def plot_features_and_model(results: List[Dict], data: pd.DataFrame):
    """Panel 2: Feature heatmap and model outputs."""
    st.subheader("🧠 Panel 2: Features & Model Predictions")
    
    if not results:
        st.info("No predictions yet - waiting for sufficient data (10 windows)")
        return
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["Stress Classification", "Forecast Trajectory", "Feature Overview"])
    
    with tab1:
        # Stress classification bar
        timestamps = [r["timestamp"] for r in results]
        stress_classes = [r["stress_class"] for r in results]
        stress_probs = [r["stress_prob"] for r in results]
        
        # Map classes to labels
        class_labels = {0: "Baseline", 1: "Low Stress", 2: "Medium Stress", 3: "High Stress"}
        class_colors = {0: "#2ecc71", 1: "#f39c12", 2: "#e67e22", 3: "#e74c3c"}
        
        fig = go.Figure()
        
        # Stress probability line
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=stress_probs,
                mode='lines+markers',
                name='Stress Probability',
                line=dict(color='#9b59b6', width=3),
                yaxis='y2'
            )
        )
        
        # Class bars
        colors = [class_colors[c] for c in stress_classes]
        labels = [class_labels[c] for c in stress_classes]
        
        fig.add_trace(
            go.Bar(
                x=timestamps,
                y=[1] * len(timestamps),
                name='Stress Class',
                marker=dict(color=colors),
                text=labels,
                textposition='inside',
                hovertemplate='%{text}<br>Time: %{x}<extra></extra>'
            )
        )
        
        fig.update_layout(
            height=400,
            yaxis=dict(title="Class", range=[0, 1.2], showticklabels=False),
            yaxis2=dict(title="Stress Probability", overlaying='y', side='right', range=[0, 1]),
            xaxis=dict(title="Time"),
            hovermode='x unified',
            showlegend=True
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Class distribution
        col1, col2, col3, col4 = st.columns(4)
        class_counts = {c: stress_classes.count(c) for c in [0, 1, 2, 3]}
        
        col1.metric("Baseline", class_counts[0])
        col2.metric("Low Stress", class_counts[1])
        col3.metric("Medium Stress", class_counts[2])
        col4.metric("High Stress", class_counts[3])
    
    with tab2:
        # Forecast trajectory (if available in results)
        st.write("**Forecast Probability Trajectory**")
        
        if "forecast_prob" in results[0]:
            forecast_probs = [r.get("forecast_prob", 0.5) for r in results]
            
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=timestamps,
                    y=forecast_probs,
                    mode='lines+markers',
                    name='Forecast p̂_t',
                    line=dict(color='#3498db', width=3),
                    fill='tozeroy',
                    fillcolor='rgba(52, 152, 219, 0.2)'
                )
            )
            
            # Add threshold line
            fig.add_hline(
                y=0.5,
                line_dash="dash",
                line_color="gray",
                annotation_text="Threshold (0.5)"
            )
            
            fig.update_layout(
                height=300,
                yaxis=dict(title="Forecast Probability", range=[0, 1]),
                xaxis=dict(title="Time"),
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Forecast probability not available in results")
    
    with tab3:
        # Signal statistics overview
        st.write("**Signal Statistics Summary**")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("GSR (μS)", f"{data['GSR'].mean():.2f}", 
                     f"±{data['GSR'].std():.2f}")
            st.metric("Range", f"{data['GSR'].min():.1f} - {data['GSR'].max():.1f}")
        
        with col2:
            st.metric("BPM", f"{data['BPM'].mean():.1f}", 
                     f"±{data['BPM'].std():.1f}")
            st.metric("Range", f"{int(data['BPM'].min())} - {int(data['BPM'].max())}")
        
        with col3:
            st.metric("Temperature (°C)", f"{data['skin_temp'].mean():.2f}", 
                     f"±{data['skin_temp'].std():.2f}")
            st.metric("Range", f"{data['skin_temp'].min():.1f} - {data['skin_temp'].max():.1f}")


def plot_pcsi_and_interventions(results: List[Dict]):
    """Panel 3: P-CSI trajectory and interventions."""
    st.subheader("🚨 Panel 3: P-CSI & Interventions")
    
    if not results:
        st.info("No P-CSI data yet - waiting for predictions")
        return
    
    timestamps = [r["timestamp"] for r in results]
    pcsi_scores = [r["pcsi_score"] for r in results]
    tiers = [r["intervention"]["tier"] for r in results]
    
    # P-CSI trajectory with thresholds
    fig = go.Figure()
    
    # P-CSI line
    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=pcsi_scores,
            mode='lines+markers',
            name='P-CSI Score',
            line=dict(color='#9b59b6', width=3),
            marker=dict(size=8)
        )
    )
    
    # Threshold lines (data-driven thresholds)
    fig.add_hline(y=16.53, line_dash="dash", line_color="#f39c12", 
                  annotation_text="Tier 1 (16.53)", annotation_position="right")
    fig.add_hline(y=27.60, line_dash="dash", line_color="#e67e22", 
                  annotation_text="Tier 2 (27.60)", annotation_position="right")
    fig.add_hline(y=35.79, line_dash="dash", line_color="#e74c3c", 
                  annotation_text="Tier 3 (35.79)", annotation_position="right")
    
    fig.update_layout(
        height=400,
        yaxis=dict(title="P-CSI Score"),
        xaxis=dict(title="Time"),
        hovermode='x unified',
        showlegend=True
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Intervention statistics
    st.write("**Intervention Summary**")
    
    col1, col2, col3, col4 = st.columns(4)
    tier_counts = {t: tiers.count(t) for t in [0, 1, 2, 3]}
    
    col1.metric("No Intervention", tier_counts[0], delta=None)
    col2.metric("Tier 1 (Nudge)", tier_counts[1], delta="Low" if tier_counts[1] > 0 else None)
    col3.metric("Tier 2 (Active)", tier_counts[2], delta="Medium" if tier_counts[2] > 0 else None)
    col4.metric("Tier 3 (Alert)", tier_counts[3], delta="High" if tier_counts[3] > 0 else None)
    
    # Recent interventions
    interventions = [r for r in results if r["intervention"]["tier"] > 0]
    
    if interventions:
        st.write("**Recent Interventions**")
        
        # Show last 5 interventions
        for intervention in interventions[-5:]:
            tier = intervention["intervention"]["tier"]
            message = intervention["intervention"]["message"]
            timestamp = intervention["timestamp"].strftime("%H:%M:%S")
            pcsi = intervention["pcsi_score"]
            
            if tier == 1:
                css_class = "intervention-tier-1"
                emoji = "💛"
            elif tier == 2:
                css_class = "intervention-tier-2"
                emoji = "🧡"
            else:
                css_class = "intervention-tier-3"
                emoji = "❤️"
            
            st.markdown(
                f'<div class="{css_class}">'
                f'{emoji} <b>Tier {tier}</b> at {timestamp} (P-CSI: {pcsi:.2f})<br>'
                f'{message}'
                f'</div>',
                unsafe_allow_html=True
            )
            st.write("")
    else:
        st.info("No interventions triggered - stress levels within normal range")


def plot_metrics(results: List[Dict], ground_truth: Optional[pd.DataFrame] = None):
    """Panel 4: Performance metrics (when ground truth available)."""
    st.subheader("📈 Panel 4: Performance Metrics")
    
    if not results:
        st.info("No predictions yet")
        return
    
    if ground_truth is None:
        st.info("Ground truth labels not provided - showing prediction statistics only")
        
        # Show prediction statistics
        col1, col2, col3 = st.columns(3)
        
        stress_probs = [r["stress_prob"] for r in results]
        pcsi_scores = [r["pcsi_score"] for r in results]
        
        col1.metric("Avg Stress Prob", f"{np.mean(stress_probs):.3f}")
        col2.metric("Avg P-CSI", f"{np.mean(pcsi_scores):.2f}")
        col3.metric("Total Predictions", len(results))
        
        # Stress probability distribution
        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=stress_probs,
                nbinsx=20,
                name='Stress Probability',
                marker=dict(color='#3498db')
            )
        )
        
        fig.update_layout(
            height=300,
            xaxis=dict(title="Stress Probability", range=[0, 1]),
            yaxis=dict(title="Frequency"),
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        return
    
    # TODO: Implement confusion matrix and metrics when ground truth is available
    st.write("**Confusion Matrix & Metrics** (Coming in field validation)")
    st.info("This panel will show accuracy, F1-score, and confusion matrix when ground truth phase labels are provided")


def main():
    """Main dashboard application."""
    
    # Header
    st.markdown('<h1 class="main-header">🧠 StressSense-360 Dashboard</h1>', unsafe_allow_html=True)
    st.markdown("Real-time stress detection and intervention system")
    
    # Sidebar - Data Source Selection
    st.sidebar.title("⚙️ Configuration")
    
    data_source = st.sidebar.radio(
        "Data Source",
        ["📁 Load CSV", "🎬 Demo", "🔴 Live (Coming Soon)"],
        index=1  # Default to Demo
    )
    
    # Initialize session state
    if 'dashboard_data' not in st.session_state:
        st.session_state.dashboard_data = DashboardData()
    
    dashboard_data = st.session_state.dashboard_data
    
    # Model path
    model_path = "results/models/Full LSTM-TCN (Multimodal)_fold1.pth"
    
    # Data loading based on source
    data_loaded = False
    
    if data_source == "📁 Load CSV":
        st.sidebar.write("**Upload or select CSV file**")
        
        # File selection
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
                        data_loaded = True
        
        # File upload
        uploaded_file = st.sidebar.file_uploader("Or upload CSV", type=["csv"])
        if uploaded_file:
            with st.spinner("Processing upload..."):
                # Save temporarily and load
                temp_path = Path("output/sessions") / uploaded_file.name
                temp_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(temp_path, 'wb') as f:
                    f.write(uploaded_file.getbuffer())
                
                if dashboard_data.load_csv(str(temp_path)):
                    st.sidebar.success(f"Loaded {len(dashboard_data.raw_data)} records")
                    data_loaded = True
    
    elif data_source == "🎬 Demo":
        # Load demo data
        demo_path = "output/sessions/demo_long_S01_20241002.csv"
        
        if Path(demo_path).exists():
            if dashboard_data.raw_data is None:
                with st.spinner("Loading demo data..."):
                    if dashboard_data.load_csv(demo_path):
                        st.sidebar.success(f"Demo loaded: {len(dashboard_data.raw_data)} records")
                        data_loaded = True
            else:
                data_loaded = True
                st.sidebar.info(f"Demo loaded: {len(dashboard_data.raw_data)} records")
        else:
            st.sidebar.error(f"Demo file not found: {demo_path}")
    
    else:  # Live mode
        st.sidebar.info("Live mode coming in Epic 6")
        st.info("🔴 **Live Mode** will connect to real-time data stream from the NeuroSense Glove")
        return
    
    # Subject selector
    if data_loaded and dashboard_data.raw_data is not None:
        if "subject_id" in dashboard_data.raw_data.columns:
            subjects = dashboard_data.raw_data["subject_id"].unique()
            if len(subjects) > 1:
                selected_subject = st.sidebar.selectbox("Subject", subjects)
                dashboard_data.subject_id = selected_subject
        
        # Run pipeline button
        if st.sidebar.button("🚀 Run Pipeline", type="primary"):
            with st.spinner("Running inference pipeline..."):
                if dashboard_data.run_pipeline(model_path):
                    st.sidebar.success("Pipeline complete!")
                else:
                    st.sidebar.error("Pipeline failed")
    
    # Main content
    if dashboard_data.raw_data is not None:
        # Show statistics
        stats = dashboard_data.get_stats()
        if stats:
            st.sidebar.write("**Pipeline Statistics**")
            st.sidebar.metric("Records", stats.get("records_processed", 0))
            st.sidebar.metric("Windows", stats.get("windows_created", 0))
            st.sidebar.metric("Predictions", stats.get("predictions_made", 0))
            st.sidebar.metric("Interventions", stats.get("interventions_triggered", 0))
        
        # Render panels
        col1, col2 = st.columns([2, 1])
        
        with col1:
            plot_raw_signals(dashboard_data.raw_data)
        
        with col2:
            st.subheader("📊 Data Overview")
            st.metric("Total Records", len(dashboard_data.raw_data))
            st.metric("Duration", 
                     f"{(dashboard_data.raw_data['timestamp'].max() - dashboard_data.raw_data['timestamp'].min()).total_seconds() / 60:.1f} min")
            st.metric("Subject", dashboard_data.subject_id)
        
        # Second row
        plot_features_and_model(dashboard_data.inference_results, dashboard_data.raw_data)
        
        # Third row
        col1, col2 = st.columns([3, 2])
        
        with col1:
            plot_pcsi_and_interventions(dashboard_data.inference_results)
        
        with col2:
            plot_metrics(dashboard_data.inference_results)
    
    else:
        # Welcome screen
        st.info("👈 Select a data source from the sidebar to begin")
        
        st.markdown("""
        ### Welcome to StressSense-360
        
        This dashboard visualizes real-time stress detection from physiological signals.
        
        **Features:**
        - 📊 **Raw Signals**: GSR, heart rate, and temperature monitoring
        - 🧠 **Model Predictions**: AI-powered stress classification
        - 🚨 **P-CSI Tracking**: Predictive Cognitive Stress Index
        - 💡 **Smart Interventions**: Tiered stress reduction recommendations
        
        **Getting Started:**
        1. Select "Demo" to explore with sample data
        2. Or load your own CSV file
        3. Click "Run Pipeline" to see predictions
        
        **Data Format:**
        CSV files should contain: `timestamp, GSR, BPM, RR_interval, skin_temp`
        """)


if __name__ == "__main__":
    main()
