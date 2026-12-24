"""
Field Validation Analysis
=========================

Analyzes field data quality and model performance with ground truth.

Author: StressSense-360 Team
Date: 2024-11-26
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class FieldValidator:
    """Validates field data quality and model performance."""
    
    def __init__(self):
        self.phase_mapping = {
            "baseline": 0,
            "cognitive_stress": 1,
            "physical_stress": 1,
            "stress": 1,
            "recovery": 2
        }
    
    def compute_signal_quality(self, df: pd.DataFrame) -> Dict:
        """Compute signal quality metrics."""
        if df.empty:
            return {}
        
        # Total records
        total_records = len(df)
        
        # Valid records (no NaN in key columns)
        required_cols = ["GSR", "BPM", "RR_interval", "skin_temp"]
        valid_records = df[required_cols].notna().all(axis=1).sum()
        valid_percentage = (valid_records / total_records) * 100
        
        # Dropout count (consecutive missing records)
        dropouts = 0
        consecutive_missing = 0
        for _, row in df.iterrows():
            if row[required_cols].isna().any():
                consecutive_missing += 1
            else:
                if consecutive_missing > 2:  # Count as dropout if >2 consecutive
                    dropouts += 1
                consecutive_missing = 0
        
        # Sampling interval consistency
        if "timestamp" in df.columns and len(df) > 1:
            df_sorted = df.sort_values("timestamp")
            intervals = df_sorted["timestamp"].diff().dt.total_seconds().dropna()
            mean_interval = intervals.mean()
            std_interval = intervals.std()
            expected_interval = 15.0  # seconds
            consistency = max(0, 100 - abs(mean_interval - expected_interval) / expected_interval * 100)
        else:
            mean_interval = 15.0
            std_interval = 0.0
            consistency = 100.0
        
        # Signal ranges
        signal_ranges = {}
        for col in required_cols:
            if col in df.columns:
                signal_ranges[col] = {
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std())
                }
        
        return {
            "total_records": total_records,
            "valid_records": valid_records,
            "valid_percentage": valid_percentage,
            "dropout_count": dropouts,
            "mean_sampling_interval": mean_interval,
            "std_sampling_interval": std_interval,
            "sampling_consistency": consistency,
            "signal_ranges": signal_ranges
        }
    
    def compute_phase_statistics(self, df: pd.DataFrame, 
                                 phase_markers: List[Dict]) -> Dict:
        """Compute per-phase signal statistics."""
        if df.empty or not phase_markers:
            return {}
        
        # Convert timestamps
        df = df.copy()
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        
        # Assign phases to records
        df["phase"] = "baseline"  # Default
        
        for i, marker in enumerate(phase_markers):
            marker_time = pd.to_datetime(marker["timestamp"])
            
            # Find next marker time (or end of session)
            if i < len(phase_markers) - 1:
                next_marker_time = pd.to_datetime(phase_markers[i + 1]["timestamp"])
            else:
                next_marker_time = df["timestamp"].max()
            
            # Assign phase to records in this time range
            mask = (df["timestamp"] >= marker_time) & (df["timestamp"] < next_marker_time)
            df.loc[mask, "phase"] = marker["phase"]
        
        # Compute statistics per phase
        phase_stats = {}
        
        for phase in df["phase"].unique():
            phase_df = df[df["phase"] == phase]
            
            if len(phase_df) > 0:
                phase_stats[phase] = {
                    "count": len(phase_df),
                    "GSR": {
                        "mean": float(phase_df["GSR"].mean()),
                        "std": float(phase_df["GSR"].std()),
                        "median": float(phase_df["GSR"].median())
                    },
                    "BPM": {
                        "mean": float(phase_df["BPM"].mean()),
                        "std": float(phase_df["BPM"].std()),
                        "median": float(phase_df["BPM"].median())
                    },
                    "skin_temp": {
                        "mean": float(phase_df["skin_temp"].mean()),
                        "std": float(phase_df["skin_temp"].std()),
                        "median": float(phase_df["skin_temp"].median())
                    }
                }
        
        return phase_stats
    
    def compute_model_metrics(self, predictions: List[Dict], 
                             phase_markers: List[Dict]) -> Dict:
        """Compute model performance metrics with ground truth."""
        if not predictions or not phase_markers:
            return {}
        
        # Create DataFrame from predictions
        pred_df = pd.DataFrame(predictions)
        pred_df["timestamp"] = pd.to_datetime(pred_df["timestamp"])
        
        # Assign ground truth labels based on phases
        pred_df["true_label"] = 0  # Default: baseline
        
        for i, marker in enumerate(phase_markers):
            marker_time = pd.to_datetime(marker["timestamp"])
            
            if i < len(phase_markers) - 1:
                next_marker_time = pd.to_datetime(phase_markers[i + 1]["timestamp"])
            else:
                next_marker_time = pred_df["timestamp"].max()
            
            # Map phase to label
            label = self.phase_mapping.get(marker["phase"].lower(), 0)
            
            # Assign to predictions
            mask = (pred_df["timestamp"] >= marker_time) & (pred_df["timestamp"] < next_marker_time)
            pred_df.loc[mask, "true_label"] = label
        
        # Binary classification: stress (1) vs non-stress (0)
        pred_df["true_binary"] = (pred_df["true_label"] > 0).astype(int)
        pred_df["pred_binary"] = (pred_df["stress_class"] > 0).astype(int)
        
        # Compute metrics
        y_true = pred_df["true_binary"].values
        y_pred = pred_df["pred_binary"].values
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        
        # Per-phase accuracy
        phase_accuracy = {}
        for phase in pred_df["true_label"].unique():
            phase_mask = pred_df["true_label"] == phase
            if phase_mask.sum() > 0:
                phase_acc = accuracy_score(
                    y_true[phase_mask],
                    y_pred[phase_mask]
                )
                phase_name = [k for k, v in self.phase_mapping.items() if v == phase]
                if phase_name:
                    phase_accuracy[phase_name[0]] = phase_acc
        
        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "confusion_matrix": cm.tolist(),
            "phase_accuracy": phase_accuracy,
            "sample_count": len(pred_df)
        }
    
    def plot_phase_comparison(self, df: pd.DataFrame, 
                             phase_markers: List[Dict]) -> go.Figure:
        """Create box plots comparing signals across phases."""
        if df.empty or not phase_markers:
            return go.Figure()
        
        # Prepare data with phases
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["phase"] = "baseline"
        
        for i, marker in enumerate(phase_markers):
            marker_time = pd.to_datetime(marker["timestamp"])
            if i < len(phase_markers) - 1:
                next_marker_time = pd.to_datetime(phase_markers[i + 1]["timestamp"])
            else:
                next_marker_time = df["timestamp"].max()
            
            mask = (df["timestamp"] >= marker_time) & (df["timestamp"] < next_marker_time)
            df.loc[mask, "phase"] = marker["phase"]
        
        # Create subplots
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=("GSR (μS)", "Heart Rate (BPM)", "Temperature (°C)")
        )
        
        phases = df["phase"].unique()
        colors = {"baseline": "#2ecc71", "cognitive_stress": "#e67e22", 
                 "physical_stress": "#e74c3c", "stress": "#e67e22", "recovery": "#3498db"}
        
        # GSR box plot
        for phase in phases:
            phase_data = df[df["phase"] == phase]["GSR"]
            fig.add_trace(
                go.Box(y=phase_data, name=phase, marker_color=colors.get(phase, "#95a5a6")),
                row=1, col=1
            )
        
        # BPM box plot
        for phase in phases:
            phase_data = df[df["phase"] == phase]["BPM"]
            fig.add_trace(
                go.Box(y=phase_data, name=phase, marker_color=colors.get(phase, "#95a5a6"),
                      showlegend=False),
                row=1, col=2
            )
        
        # Temperature box plot
        for phase in phases:
            phase_data = df[df["phase"] == phase]["skin_temp"]
            fig.add_trace(
                go.Box(y=phase_data, name=phase, marker_color=colors.get(phase, "#95a5a6"),
                      showlegend=False),
                row=1, col=3
            )
        
        fig.update_layout(height=400, showlegend=True)
        
        return fig
    
    def plot_confusion_matrix(self, cm: List[List[int]]) -> go.Figure:
        """Plot confusion matrix heatmap."""
        labels = ["Non-Stress", "Stress"]
        
        # Normalize
        cm_array = np.array(cm)
        cm_normalized = cm_array.astype('float') / cm_array.sum(axis=1)[:, np.newaxis]
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=cm_normalized,
            x=labels,
            y=labels,
            text=cm_array,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=True
        ))
        
        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted",
            yaxis_title="True",
            height=400,
            width=400
        )
        
        return fig
    
    def generate_field_report(self, session_dir: Path) -> Dict:
        """Generate comprehensive field validation report."""
        report = {
            "session_id": session_dir.name,
            "timestamp": datetime.now().isoformat(),
            "signal_quality": {},
            "phase_statistics": {},
            "model_metrics": {}
        }
        
        # Load data
        csv_path = session_dir / "raw_data.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, comment='#')
            report["signal_quality"] = self.compute_signal_quality(df)
        
        # Load phase markers
        markers_path = session_dir / "phase_markers.json"
        phase_markers = []
        if markers_path.exists():
            with open(markers_path, 'r') as f:
                data = json.load(f)
                phase_markers = data.get("markers", [])
        
        # Phase statistics
        if not df.empty and phase_markers:
            report["phase_statistics"] = self.compute_phase_statistics(df, phase_markers)
        
        # Model metrics (from inference log)
        inference_path = session_dir / "inference_log.jsonl"
        if inference_path.exists():
            predictions = []
            with open(inference_path, 'r') as f:
                for line in f:
                    if line.strip():
                        predictions.append(json.loads(line))
            
            if predictions and phase_markers:
                report["model_metrics"] = self.compute_model_metrics(predictions, phase_markers)
        
        return report


if __name__ == "__main__":
    """Test field validator."""
    from datetime import datetime, timedelta
    
    # Create test data
    timestamps = [datetime.now() + timedelta(seconds=i*15) for i in range(60)]
    df = pd.DataFrame({
        "timestamp": timestamps,
        "GSR": np.random.uniform(2, 10, 60),
        "BPM": np.random.uniform(60, 100, 60),
        "RR_interval": np.random.uniform(600, 1000, 60),
        "skin_temp": np.random.uniform(31, 34, 60)
    })
    
    validator = FieldValidator()
    
    # Test signal quality
    quality = validator.compute_signal_quality(df)
    print("Signal Quality:", quality)
    assert quality["valid_percentage"] == 100.0
    
    # Test phase markers
    phase_markers = [
        {"timestamp": timestamps[0].isoformat(), "phase": "baseline"},
        {"timestamp": timestamps[20].isoformat(), "phase": "stress"},
        {"timestamp": timestamps[40].isoformat(), "phase": "recovery"}
    ]
    
    phase_stats = validator.compute_phase_statistics(df, phase_markers)
    print("Phase Stats:", phase_stats.keys())
    
    print("\n✅ Field validator test passed")
