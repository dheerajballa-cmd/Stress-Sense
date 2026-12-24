"""
Logging utilities for standardized results generation pipeline.

This module provides functions to log predictions and measurements from evaluation
loops across different experiment scripts. All logged data is saved to CSV files
that can be processed by make_results.py to generate LaTeX tables and figures.

Usage in evaluation loops:
    from src.modeling.log_helpers import log_predictions
    
    # In cross-validation loop after getting predictions
    log_predictions(
        experiment_name="ablation_study",
        fold=fold,
        y_true=y_test,
        y_pred=predictions,
        y_scores=prediction_scores,  # Optional probability scores
        metadata={"model_config": "Full LSTM-TCN", "modality": "multimodal"}
    )
    
    # For threshold analysis
    log_predictions(
        experiment_name="threshold_sensitivity", 
        fold=None,  # No folds in threshold analysis
        y_true=None,  # No ground truth for intervention counting
        y_pred=None,
        metadata={
            "threshold_low": 16.53,
            "threshold_med": 27.60, 
            "threshold_high": 35.79,
            "tier_counts": tier_counts,
            "total_interventions": total_interventions
        }
    )
"""

import os
import pandas as pd
from datetime import datetime
from typing import Optional, Dict, Any, Union
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def log_predictions(
    experiment_name: str,
    fold: Optional[int] = None,
    y_true: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
    y_scores: Optional[np.ndarray] = None,
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Log predictions and metadata to CSV files for standardized results pipeline.
    
    Args:
        experiment_name: Name of the experiment (e.g., "ablation_study", "wesad_eval")
        fold: Fold number for cross-validation (None for non-CV experiments)
        y_true: Ground truth labels (None for threshold analysis)
        y_pred: Predicted labels (None for threshold analysis)
        y_scores: Prediction scores/probabilities (optional)
        metadata: Additional experiment-specific data to log
    """
    
    # Create results directory if it doesn't exist
    os.makedirs("results", exist_ok=True)
    
    # Prepare predictions data
    if y_true is not None and y_pred is not None:
        pred_data = {
            'experiment': experiment_name,
            'fold': fold,
            'timestamp': datetime.now().isoformat(),
            'sample_id': list(range(len(y_true))),
            'y_true': y_true.tolist() if hasattr(y_true, 'tolist') else list(y_true),
            'y_pred': y_pred.tolist() if hasattr(y_pred, 'tolist') else list(y_pred),
        }
        
        if y_scores is not None:
            pred_data['y_scores'] = y_scores.tolist() if hasattr(y_scores, 'tolist') else list(y_scores)
        
        # Add metadata as additional columns
        if metadata:
            for key, value in metadata.items():
                pred_data[key] = [value] * len(y_true)
        
        # Convert to DataFrame and append to predictions.csv
        pred_df = pd.DataFrame(pred_data)
        predictions_file = "results/predictions.csv"
        
        if os.path.exists(predictions_file):
            pred_df.to_csv(predictions_file, mode='a', header=False, index=False)
        else:
            pred_df.to_csv(predictions_file, index=False)
    
    # Log measurements (metrics and metadata)
    measurement_data = {
        'experiment': experiment_name,
        'fold': fold,
        'timestamp': datetime.now().isoformat(),
    }
    
    # Calculate metrics if we have predictions
    if y_true is not None and y_pred is not None:
        measurement_data.update({
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred, average='weighted'),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'n_samples': len(y_true),
            'class_distribution': str(np.bincount(y_true).tolist()),
        })
    
    # Add all metadata to measurements
    if metadata:
        measurement_data.update(metadata)
    
    # Convert to DataFrame and append to measurements.csv
    meas_df = pd.DataFrame([measurement_data])
    measurements_file = "results/measurements.csv"
    
    if os.path.exists(measurements_file):
        meas_df.to_csv(measurements_file, mode='a', header=False, index=False)
    else:
        meas_df.to_csv(measurements_file, index=False)


def log_simulation_period(
    experiment_name: str,
    period_id: str,
    stress_level: float,
    interventions_triggered: int,
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Log one row per stress period for simulation experiments.
    
    Args:
        experiment_name: "federated_simulation"
        period_id: Unique identifier for the stress period
        stress_level: Stress level during this period
        interventions_triggered: Number of interventions in this period
        metadata: Additional data (client_id, round_number, etc.)
    """
    
    measurement_data = {
        'experiment': experiment_name,
        'period_id': period_id,
        'timestamp': datetime.now().isoformat(),
        'stress_level': stress_level,
        'interventions_triggered': interventions_triggered,
    }
    
    if metadata:
        measurement_data.update(metadata)
    
    # Log to measurements.csv
    meas_df = pd.DataFrame([measurement_data])
    measurements_file = "results/measurements.csv"
    
    if os.path.exists(measurements_file):
        meas_df.to_csv(measurements_file, mode='a', header=False, index=False)
    else:
        meas_df.to_csv(measurements_file, index=False)


def clear_logs() -> None:
    """Clear existing log files to start fresh."""
    for filename in ["results/predictions.csv", "results/measurements.csv"]:
        if os.path.exists(filename):
            os.remove(filename)
            print(f"Cleared {filename}")