"""
Export Utilities
===============

Export dashboard plots and metrics to files.

Author: StressSense-360 Team
Date: 2024-11-26
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import plotly.graph_objects as go
import pandas as pd


class DashboardExporter:
    """Exports dashboard content to various formats."""
    
    def __init__(self, output_dir: str = "output/field_report"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def export_figure(self, fig: go.Figure, name: str, 
                     formats: List[str] = ["png", "html"]) -> Dict[str, Path]:
        """Export a Plotly figure to file(s)."""
        exported = {}
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{name}_{timestamp}"
        
        try:
            if "png" in formats:
                png_path = self.output_dir / f"{base_name}.png"
                fig.write_image(str(png_path), width=1200, height=800)
                exported["png"] = png_path
            
            if "html" in formats:
                html_path = self.output_dir / f"{base_name}.html"
                fig.write_html(str(html_path))
                exported["html"] = html_path
            
            if "json" in formats:
                json_path = self.output_dir / f"{base_name}.json"
                with open(json_path, 'w') as f:
                    json.dump(fig.to_dict(), f, indent=2)
                exported["json"] = json_path
        
        except Exception as e:
            print(f"Error exporting figure: {e}")
        
        return exported
    
    def export_metrics(self, metrics: Dict, name: str = "metrics") -> Path:
        """Export metrics dictionary to JSON."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{name}_{timestamp}.json"
        filepath = self.output_dir / filename
        
        try:
            # Convert numpy types to Python native types
            def convert_types(obj):
                import numpy as np
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {k: convert_types(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_types(item) for item in obj]
                return obj
            
            metrics_converted = convert_types(metrics)
            
            with open(filepath, 'w') as f:
                json.dump(metrics_converted, f, indent=2)
            return filepath
        except Exception as e:
            print(f"Error exporting metrics: {e}")
            return None
    
    def export_dataframe(self, df: pd.DataFrame, name: str, 
                        formats: List[str] = ["csv"]) -> Dict[str, Path]:
        """Export DataFrame to file(s)."""
        exported = {}
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{name}_{timestamp}"
        
        try:
            if "csv" in formats:
                csv_path = self.output_dir / f"{base_name}.csv"
                df.to_csv(csv_path, index=False)
                exported["csv"] = csv_path
            
            if "excel" in formats:
                excel_path = self.output_dir / f"{base_name}.xlsx"
                df.to_excel(excel_path, index=False)
                exported["excel"] = excel_path
            
            if "json" in formats:
                json_path = self.output_dir / f"{base_name}.json"
                df.to_json(json_path, orient='records', indent=2)
                exported["json"] = json_path
        
        except Exception as e:
            print(f"Error exporting DataFrame: {e}")
        
        return exported
    
    def create_field_report(self, session_data: Dict, 
                          figures: Dict[str, go.Figure],
                          metrics: Dict) -> Path:
        """Create comprehensive field validation report."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_dir = self.output_dir / f"report_{timestamp}"
        report_dir.mkdir(parents=True, exist_ok=True)
        
        # Export all figures
        for fig_name, fig in figures.items():
            try:
                fig.write_html(str(report_dir / f"{fig_name}.html"))
                fig.write_image(str(report_dir / f"{fig_name}.png"), 
                              width=1200, height=800)
            except Exception as e:
                print(f"Error exporting {fig_name}: {e}")
        
        # Export metrics
        metrics_path = report_dir / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Create summary report (Markdown)
        summary_path = report_dir / "REPORT.md"
        self._write_summary_report(summary_path, session_data, metrics)
        
        # Create manifest
        manifest = {
            "timestamp": timestamp,
            "session_id": session_data.get("session_id", "unknown"),
            "subject_id": session_data.get("subject_id", "unknown"),
            "figures": list(figures.keys()),
            "files": [
                "metrics.json",
                "REPORT.md"
            ] + [f"{name}.png" for name in figures.keys()] + \
                [f"{name}.html" for name in figures.keys()]
        }
        
        with open(report_dir / "manifest.json", 'w') as f:
            json.dump(manifest, f, indent=2)
        
        return report_dir
    
    def _write_summary_report(self, path: Path, session_data: Dict, metrics: Dict):
        """Write Markdown summary report."""
        lines = [
            "# StressSense-360 Field Validation Report",
            "",
            f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Session ID**: {session_data.get('session_id', 'N/A')}",
            f"**Subject ID**: {session_data.get('subject_id', 'N/A')}",
            "",
            "---",
            "",
            "## Session Summary",
            ""
        ]
        
        # Session info
        if "session_start" in session_data:
            lines.append(f"- **Start Time**: {session_data['session_start']}")
        if "elapsed_seconds" in session_data:
            duration_min = session_data['elapsed_seconds'] / 60
            lines.append(f"- **Duration**: {duration_min:.1f} minutes")
        if "phase_count" in session_data:
            lines.append(f"- **Phase Transitions**: {session_data['phase_count']}")
        
        lines.extend(["", "## Signal Quality", ""])
        
        # Signal quality metrics
        if "signal_quality" in metrics:
            sq = metrics["signal_quality"]
            lines.append(f"- **Total Records**: {sq.get('total_records', 0)}")
            lines.append(f"- **Valid Records**: {sq.get('valid_records', 0)} ({sq.get('valid_percentage', 0):.1f}%)")
            lines.append(f"- **Dropout Count**: {sq.get('dropout_count', 0)}")
            lines.append(f"- **Sampling Interval**: {sq.get('mean_sampling_interval', 15):.1f}s ± {sq.get('std_sampling_interval', 0):.1f}s")
            lines.append(f"- **Sampling Consistency**: {sq.get('sampling_consistency', 100):.1f}%")
        
        lines.extend(["", "## Model Performance", ""])
        
        # Model metrics
        if "model_metrics" in metrics:
            mm = metrics["model_metrics"]
            lines.append(f"- **Accuracy**: {mm.get('accuracy', 0):.3f}")
            lines.append(f"- **Precision**: {mm.get('precision', 0):.3f}")
            lines.append(f"- **Recall**: {mm.get('recall', 0):.3f}")
            lines.append(f"- **F1-Score**: {mm.get('f1_score', 0):.3f}")
            lines.append(f"- **Sample Count**: {mm.get('sample_count', 0)}")
            
            if "phase_accuracy" in mm:
                lines.extend(["", "### Per-Phase Accuracy", ""])
                for phase, acc in mm["phase_accuracy"].items():
                    lines.append(f"- **{phase.title()}**: {acc:.3f}")
        
        lines.extend(["", "## Visualizations", ""])
        lines.append("See attached PNG and HTML files for interactive charts:")
        lines.append("- Raw signals time series")
        lines.append("- Model predictions and forecast")
        lines.append("- P-CSI trajectory with interventions")
        lines.append("- Phase-wise signal comparison")
        lines.append("- Confusion matrix")
        
        lines.extend(["", "---", "", "*Report generated by StressSense-360 Dashboard*"])
        
        with open(path, 'w') as f:
            f.write('\n'.join(lines))


if __name__ == "__main__":
    """Test exporter."""
    
    # Create test figure
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=[1, 2, 3, 4], mode='lines', name='test'))
    fig.update_layout(title="Test Figure")
    
    # Initialize exporter
    exporter = DashboardExporter(output_dir="output/test_export")
    
    # Test figure export (HTML only, PNG requires kaleido)
    exported = exporter.export_figure(fig, "test_plot", formats=["html", "json"])
    print(f"Exported figure: {exported}")
    assert "html" in exported
    
    # Test metrics export
    metrics = {"accuracy": 0.85, "f1": 0.82}
    metrics_path = exporter.export_metrics(metrics, "test_metrics")
    print(f"Exported metrics: {metrics_path}")
    assert metrics_path.exists()
    
    # Test DataFrame export
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    df_exported = exporter.export_dataframe(df, "test_data", formats=["csv", "json"])
    print(f"Exported DataFrame: {df_exported}")
    assert "csv" in df_exported
    
    print("\n✅ Exporter test passed")
