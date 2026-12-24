"""
Real-Time Stress Detection Engine (Epic 4)
==========================================

Orchestrates the complete pipeline:
  raw records → windows → features → sequences → predictions → P-CSI → interventions

Usage:
    from pipeline.engine import StressSenseEngine
    
    engine = StressSenseEngine(
        model_path="results/models/Full LSTM-TCN (Multimodal)_fold1.pth",
        subject_id="S01"
    )
    
    # Process incoming records
    for record in data_stream:
        result = engine.process_record(record)
        if result:
            print(f"P-CSI: {result['pcsi_score']:.2f}")
            print(f"Intervention: {result['intervention']}")

Author: StressSense-360 Team
Date: 2024-10-02
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

import numpy as np
import pandas as pd

from pipeline.window_buffer import WindowBuffer
from pipeline.feature_extractor import FeatureExtractor
from pipeline.sequence_buffer import SequenceBuffer
from pipeline.inference import StressPredictor
from pipeline.pcsi import PCSICalculator
from pipeline.intervention import InterventionSelector

logger = logging.getLogger(__name__)


class StressSenseEngine:
    """
    Main orchestration engine for real-time stress detection.
    
    Coordinates all pipeline stages and maintains state across records.
    """
    
    def __init__(
        self,
        model_path: str,
        subject_id: str,
        window_size: int = 5,
        window_step: int = 2,
        sequence_length: int = 10,
        pcsi_thresholds: Optional[List[float]] = None,
        device: str = "cpu",
        output_dir: Optional[str] = None
    ):
        """
        Initialize the StressSense engine.
        
        Args:
            model_path: Path to trained PyTorch model checkpoint
            subject_id: Subject identifier (e.g., "S01")
            window_size: Number of records per window (default: 5)
            window_step: Records between windows (default: 2, 60% overlap)
            sequence_length: Number of windows per sequence (default: 10)
            pcsi_thresholds: [low, medium, high] thresholds for P-CSI
            device: PyTorch device ("cpu" or "cuda")
            output_dir: Optional directory for logging outputs
        """
        self.subject_id = subject_id
        self.window_size = window_size
        self.window_step = window_step
        self.sequence_length = sequence_length
        self.device = device
        
        # Initialize pipeline components
        logger.info(f"Initializing StressSense engine for {subject_id}")
        
        self.window_buffer = WindowBuffer(
            window_size=window_size,
            step=window_step
        )
        
        self.feature_extractor = FeatureExtractor()
        
        self.sequence_buffer = SequenceBuffer(
            sequence_length=sequence_length
        )
        
        self.predictor = StressPredictor(
            model_path=model_path,
            device=device
        )
        
        self.pcsi_calculator = PCSICalculator()
        
        self.intervention_selector = InterventionSelector(
            thresholds=pcsi_thresholds
        )
        
        # State tracking
        self.records_processed = 0
        self.windows_created = 0
        self.sequences_created = 0
        self.predictions_made = 0
        
        # History buffers
        self.prediction_history: List[float] = []
        self.pcsi_history: List[float] = []
        self.intervention_history: List[Dict[str, Any]] = []
        
        # Output logging
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._init_output_files()
        
        logger.info(
            f"Engine initialized: window={window_size}/{window_step}, "
            f"seq_len={sequence_length}, device={device}"
        )
    
    def _init_output_files(self):
        """Initialize output CSV files for logging."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Predictions log
        self.predictions_file = self.output_dir / f"predictions_{self.subject_id}_{timestamp}.csv"
        with open(self.predictions_file, 'w') as f:
            f.write("timestamp,record_idx,stress_prob,stress_class\n")
        
        # P-CSI log
        self.pcsi_file = self.output_dir / f"pcsi_{self.subject_id}_{timestamp}.csv"
        with open(self.pcsi_file, 'w') as f:
            f.write("timestamp,record_idx,pcsi_score,S_t,R_t,N_t,D_t\n")
        
        # Interventions log
        self.interventions_file = self.output_dir / f"interventions_{self.subject_id}_{timestamp}.csv"
        with open(self.interventions_file, 'w') as f:
            f.write("timestamp,record_idx,pcsi_score,tier,message\n")
        
        logger.info(f"Output logging to {self.output_dir}")
    
    def process_record(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Process a single incoming record through the full pipeline.
        
        Args:
            record: Dictionary with keys:
                - timestamp: datetime
                - GSR_microS: float
                - BPM: float
                - RR_interval_ms: float
                - Temperature_C: float
        
        Returns:
            Result dictionary if intervention triggered, else None:
                - stress_prob: float (model output)
                - stress_class: int (0 or 1)
                - pcsi_score: float
                - pcsi_components: dict with S_t, R_t, N_t, D_t
                - intervention: dict with tier, message
                - record_idx: int
                - timestamp: datetime
        """
        self.records_processed += 1
        result = None
        
        # Stage 1: Window creation
        windows = self.window_buffer.add_record(record)
        
        if not windows:
            logger.debug(f"Record {self.records_processed}: buffering (no window yet)")
            return None
        
        # Process the first window (there should only be one per call with step=2)
        window = windows[0]
        self.windows_created += 1
        logger.debug(f"Record {self.records_processed}: created window #{self.windows_created}")
        
        # Stage 2: Feature extraction
        try:
            features = self.feature_extractor.extract(window)
        except Exception as e:
            logger.warning(f"Window {self.windows_created}: feature extraction failed - {e}")
            return None
        
        if features is None:
            logger.warning(f"Window {self.windows_created}: feature extraction returned None")
            return None
        
        # Stage 3: Sequence buffering
        sequence, is_ready = self.sequence_buffer.add_features(features)
        
        if not is_ready:
            logger.debug(f"Window {self.windows_created}: buffering (no sequence yet)")
            return None
        
        self.sequences_created += 1
        logger.debug(f"Window {self.windows_created}: created sequence #{self.sequences_created}")
        
        # Stage 4: Model inference
        prediction = self.predictor.predict(sequence)
        self.predictions_made += 1
        
        stress_prob = prediction["stress_prob"]
        stress_class = prediction["stress_class"]
        self.prediction_history.append(stress_prob)
        
        logger.debug(
            f"Sequence {self.sequences_created}: "
            f"stress_prob={stress_prob:.3f}, class={stress_class}"
        )
        
        # Log prediction
        if self.output_dir:
            with open(self.predictions_file, 'a') as f:
                f.write(
                    f"{record['timestamp'].isoformat()},"
                    f"{self.records_processed},"
                    f"{stress_prob:.6f},"
                    f"{stress_class}\n"
                )
        
        # Stage 5: P-CSI calculation
        # Extract discordance from features
        discordance = features.get('discordance', 0.5)
        
        # Add forecast to P-CSI calculator
        pcsi_raw, pcsi_std = self.pcsi_calculator.add_forecast(
            forecast_prob=prediction["forecast_prob"],
            discordance=discordance
        )
        
        # Use standardized P-CSI if available, otherwise raw
        pcsi_score = pcsi_std if pcsi_std is not None else pcsi_raw
        self.pcsi_history.append(pcsi_score)
        
        # Get current components
        components = self.pcsi_calculator.get_components()
        
        logger.debug(
            f"P-CSI: {pcsi_score:.2f} "
            f"(S_t={components['S_t']:.2f}, R_t={components['R_t']:.2f}, "
            f"N_t={components['N_t']:.2f})"
        )
        
        # Log P-CSI
        if self.output_dir:
            with open(self.pcsi_file, 'a') as f:
                f.write(
                    f"{record['timestamp'].isoformat()},"
                    f"{self.records_processed},"
                    f"{pcsi_score:.6f},"
                    f"{components['S_t']:.6f},"
                    f"{components['R_t']:.6f},"
                    f"{components['N_t']:.6f},"
                    f"{discordance:.6f}\n"
                )
        
        # Stage 6: Intervention selection
        tier, message = self.intervention_selector.select_intervention(
            pcsi_raw=pcsi_raw,
            forecast_prob=prediction["forecast_prob"]
        )
        
        # Create intervention dictionary
        from pipeline.intervention import InterventionTier
        intervention = {
            "triggered": tier != InterventionTier.NONE,
            "tier": tier.value,
            "message": message,
            "urgency": "high" if tier.value == 3 else ("medium" if tier.value == 2 else ("low" if tier.value == 1 else "none")),
            "rationale": f"P-CSI={pcsi_score:.2f}, forecast={prediction['forecast_prob']:.3f}"
        }
        
        if intervention["triggered"]:
            self.intervention_history.append({
                "timestamp": record["timestamp"],
                "record_idx": self.records_processed,
                "pcsi_score": pcsi_score,
                "tier": intervention["tier"],
                "message": intervention["message"]
            })
            
            logger.info(
                f"🚨 INTERVENTION (Tier {intervention['tier']}): "
                f"P-CSI={pcsi_score:.2f} - {intervention['message']}"
            )
            
            # Log intervention
            if self.output_dir:
                with open(self.interventions_file, 'a') as f:
                    f.write(
                        f"{record['timestamp'].isoformat()},"
                        f"{self.records_processed},"
                        f"{pcsi_score:.6f},"
                        f"{intervention['tier']},"
                        f"\"{intervention['message']}\"\n"
                    )
            
            # Return full result
            result = {
                "stress_prob": stress_prob,
                "stress_class": stress_class,
                "pcsi_score": pcsi_score,
                "pcsi_components": {
                    "S_t": components["S_t"],
                    "R_t": components["R_t"],
                    "N_t": components["N_t"],
                    "D_t": discordance
                },
                "intervention": {
                    "tier": intervention["tier"],
                    "message": intervention["message"],
                    "urgency": intervention["urgency"],
                    "rationale": intervention["rationale"]
                },
                "record_idx": self.records_processed,
                "timestamp": record["timestamp"]
            }
        
        return result
    
    def process_batch(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process a batch of records.
        
        Args:
            records: List of record dictionaries
        
        Returns:
            List of intervention results (only triggered interventions)
        """
        results = []
        for record in records:
            result = self.process_record(record)
            if result:
                results.append(result)
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get engine processing statistics.
        
        Returns:
            Dictionary with processing metrics
        """
        return {
            "records_processed": self.records_processed,
            "windows_created": self.windows_created,
            "sequences_created": self.sequences_created,
            "predictions_made": self.predictions_made,
            "interventions_triggered": len(self.intervention_history),
            "current_pcsi": self.pcsi_history[-1] if self.pcsi_history else None,
            "avg_stress_prob": np.mean(self.prediction_history) if self.prediction_history else None,
            "max_pcsi": max(self.pcsi_history) if self.pcsi_history else None
        }
    
    def reset(self):
        """Reset engine state (useful for testing or new sessions)."""
        self.window_buffer = WindowBuffer(
            window_size=self.window_size,
            step=self.window_step
        )
        self.sequence_buffer = SequenceBuffer(
            sequence_length=self.sequence_length
        )
        self.pcsi_calculator = PCSICalculator()
        
        self.records_processed = 0
        self.windows_created = 0
        self.sequences_created = 0
        self.predictions_made = 0
        
        self.prediction_history.clear()
        self.pcsi_history.clear()
        self.intervention_history.clear()
        
        logger.info("Engine state reset")


class MultiSubjectEngine:
    """
    Manages multiple StressSense engines for federated scenarios.
    
    Each subject gets an isolated engine with shared model.
    """
    
    def __init__(
        self,
        model_path: str,
        subject_ids: List[str],
        **engine_kwargs
    ):
        """
        Initialize multi-subject engine.
        
        Args:
            model_path: Path to trained model
            subject_ids: List of subject IDs
            **engine_kwargs: Additional arguments for StressSenseEngine
        """
        self.engines = {
            subject_id: StressSenseEngine(
                model_path=model_path,
                subject_id=subject_id,
                **engine_kwargs
            )
            for subject_id in subject_ids
        }
        
        logger.info(f"MultiSubjectEngine initialized for {len(self.engines)} subjects")
    
    def process_record(self, subject_id: str, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process record for specific subject."""
        if subject_id not in self.engines:
            raise ValueError(f"Unknown subject: {subject_id}")
        return self.engines[subject_id].process_record(record)
    
    def get_all_statistics(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all subjects."""
        return {
            subject_id: engine.get_statistics()
            for subject_id, engine in self.engines.items()
        }
    
    def get_aggregate_statistics(self) -> Dict[str, Any]:
        """Get aggregate statistics across all subjects."""
        all_stats = self.get_all_statistics()
        
        return {
            "total_records": sum(s["records_processed"] for s in all_stats.values()),
            "total_predictions": sum(s["predictions_made"] for s in all_stats.values()),
            "total_interventions": sum(s["interventions_triggered"] for s in all_stats.values()),
            "subjects": len(self.engines),
            "avg_pcsi": np.mean([
                s["current_pcsi"] for s in all_stats.values()
                if s["current_pcsi"] is not None
            ]) if any(s["current_pcsi"] is not None for s in all_stats.values()) else None
        }


if __name__ == "__main__":
    """Demo usage of StressSense engine."""
    import sys
    from datetime import timedelta
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )
    
    # Check for model
    model_path = "results/models/Full LSTM-TCN (Multimodal)_fold1.pth"
    if not Path(model_path).exists():
        logger.error(f"Model not found: {model_path}")
        sys.exit(1)
    
    # Initialize engine
    engine = StressSenseEngine(
        model_path=model_path,
        subject_id="DEMO",
        output_dir="output/engine_demo"
    )
    
    # Generate demo records (simulating gradual stress increase)
    logger.info("Generating demo data...")
    base_time = datetime.now()
    records = []
    
    for i in range(50):
        # Simulate increasing stress
        stress_factor = i / 50.0
        
        record = {
            "timestamp": base_time + timedelta(seconds=i * 15),
            "GSR_microS": 2.0 + stress_factor * 8.0 + np.random.randn() * 0.5,
            "BPM": 65 + stress_factor * 25 + np.random.randn() * 3,
            "RR_interval_ms": 920 - stress_factor * 200 + np.random.randn() * 30,
            "Temperature_C": 32.0 + stress_factor * 2.0 + np.random.randn() * 0.3
        }
        records.append(record)
    
    # Process records
    logger.info("Processing records through pipeline...")
    results = engine.process_batch(records)
    
    # Print results
    print("\n" + "=" * 60)
    print("StressSense Engine Demo Results")
    print("=" * 60)
    
    stats = engine.get_statistics()
    print(f"\n📊 Processing Statistics:")
    print(f"  Records processed: {stats['records_processed']}")
    print(f"  Predictions made: {stats['predictions_made']}")
    print(f"  Interventions triggered: {stats['interventions_triggered']}")
    print(f"  Final P-CSI: {stats['current_pcsi']:.2f}" if stats['current_pcsi'] else "  Final P-CSI: N/A")
    print(f"  Avg stress prob: {stats['avg_stress_prob']:.3f}" if stats['avg_stress_prob'] else "  Avg stress prob: N/A")
    
    if results:
        print(f"\n🚨 Interventions:")
        for r in results:
            print(f"  Record {r['record_idx']}: Tier {r['intervention']['tier']} (P-CSI={r['pcsi_score']:.2f})")
            print(f"    → {r['intervention']['message']}")
    else:
        print("\n✅ No interventions triggered (stress within normal range)")
    
    print("\n" + "=" * 60)
    logger.info("Demo complete. Check output/engine_demo/ for detailed logs.")
