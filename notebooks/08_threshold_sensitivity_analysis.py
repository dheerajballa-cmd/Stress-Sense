"""
08 - Threshold Sensitivity Analysis for JITAI
==============================================
Validates intervention thresholds through systematic sweep analysis.

This script:
1. Sweeps P-CSI and forecast probability thresholds across predefined ranges
2. Plots intervention frequency vs threshold levels (similar to Fig. 7)
3. Analyzes tier distribution and validates current vs paper thresholds
4. Provides empirical justification for optimal operational thresholds

Current implementation uses hardcoded thresholds (0.5/1.0/2.0) without justification.
Paper mentions threshold sensitivity analysis with values (0.4/0.7).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
from itertools import product

# Import our modules
from src.sensing.preprocessing import preprocess
from src.sensing.feature_extraction import build_feature_matrix
from src.sensing.fusion_layer import build_sequences
from src.modeling.lstm_tcn import HybridLSTMTCN
from src.pcsi.trajectory_features import compute_slope, compute_recovery_latency, compute_peak_frequency
from src.pcsi.discordance import compute_discordance
from src.pcsi.pcsi_score import compute_pcsi
from src.intervention.engine import evaluate_state
from src.intervention.tiers import Tier

class ThresholdSensitivityAnalyzer:
    """Analyzes intervention threshold sensitivity for JITAI system."""
    
    def __init__(self, model_path: str):
        """Initialize analyzer with trained model."""
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.results = {}
        
    def load_model_and_data(self):
        """Load trained model and validation data."""
        print("Loading model and validation data...")
        
        # Load data
        df = preprocess()
        feat_df = build_feature_matrix(df)
        X_seq, y_seq, forecast_seq, subj_ids, feat_names, scaler = build_sequences(feat_df, forecast_lookahead=24)
        
        # Use test split (last 20% of sequences)
        test_size = int(0.2 * len(X_seq))
        self.X_test = X_seq[-test_size:]
        self.y_test = y_seq[-test_size:]
        self.forecast_test = forecast_seq[-test_size:]
        
        print(f"Test set: {len(self.X_test)} sequences")
        
        # Load model
        self.model = HybridLSTMTCN(
            input_dim=self.X_test.shape[2],
            tcn_channels=[64, 64, 64, 64],
            lstm_hidden=128,
            lstm_layers=2,
            num_classes=4,
            dropout=0.3
        ).to(self.device)
        
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()
        
        # Get model predictions
        print("Generating model predictions...")
        with torch.no_grad():
            X_tensor = torch.FloatTensor(self.X_test).to(self.device)
            class_logits, forecast_probs_tensor, _ = self.model(X_tensor)
            self.forecast_probs = forecast_probs_tensor.squeeze(1).cpu().numpy()
        
        # Compute P-CSI scores
        print("Computing P-CSI scores...")
        self._compute_pcsi_scores()
        
        print(f"Forecast probabilities: mean={self.forecast_probs.mean():.3f}, range=[{self.forecast_probs.min():.3f}, {self.forecast_probs.max():.3f}]")
        print(f"P-CSI scores: mean={self.pcsi_scores.mean():.3f}, range=[{self.pcsi_scores.min():.3f}, {self.pcsi_scores.max():.3f}]")
        
    def _compute_pcsi_scores(self):
        """Compute P-CSI scores for all test sequences."""
        # Extract physiological signals from last timestep
        gsr_vals = self.X_test[:, -1, 0]
        hrv_vals = self.X_test[:, -1, 1] if self.X_test.shape[2] > 1 else np.zeros_like(gsr_vals)
        temp_vals = self.X_test[:, -1, 2] if self.X_test.shape[2] > 2 else np.zeros_like(gsr_vals)
        
        # Trajectory features
        slopes = compute_slope(self.forecast_probs)
        latencies = compute_recovery_latency(self.forecast_probs)
        peak_freqs = compute_peak_frequency(self.forecast_probs)
        discordance = compute_discordance(gsr_vals, hrv_vals, temp_vals)
        
        # Compute P-CSI scores
        self.pcsi_scores = compute_pcsi(slopes, latencies, peak_freqs, discordance)
    def sweep_thresholds(self, 
                        pcsi_range: Tuple[float, float] = (0.1, 3.0),
                        forecast_range: Tuple[float, float] = (0.1, 0.95),
                        num_points: int = 20) -> Dict[str, Any]:
        """
        Sweep intervention thresholds across specified ranges.
        
        Args:
            pcsi_range: (min, max) range for P-CSI thresholds
            forecast_range: (min, max) range for forecast probability thresholds  
            num_points: Number of threshold points to test
            
        Returns:
            Dictionary with sweep results
        """
        print("\n" + "="*60)
        print("THRESHOLD SENSITIVITY SWEEP")
        print("="*60)
        print(f"P-CSI range: {pcsi_range[0]:.1f} - {pcsi_range[1]:.1f}")
        print(f"Forecast range: {forecast_range[0]:.2f} - {forecast_range[1]:.2f}")
        print(f"Points per dimension: {num_points}")
        
        # Define threshold ranges
        pcsi_thresholds = np.linspace(pcsi_range[0], pcsi_range[1], num_points)
        forecast_thresholds = np.linspace(forecast_range[0], forecast_range[1], num_points)
        
        # Results storage
        sweep_results = {
            'pcsi_thresholds': pcsi_thresholds,
            'forecast_thresholds': forecast_thresholds,
            'intervention_counts': {},
            'tier_distributions': {},
            'single_threshold_sweeps': {}
        }
        
        # 1. Single threshold sweeps (one threshold varies, others fixed)
        print("\nRunning single threshold sweeps...")
        
        # P-CSI Tier 1 threshold sweep (Tier 2 and 3 thresholds fixed)
        print("  Sweeping P-CSI Tier 1 thresholds...")
        tier1_results = self._sweep_single_threshold(
            threshold_type='pcsi_tier1',
            threshold_values=pcsi_thresholds,
            fixed_thresholds={'pcsi_tier2': 1.0, 'pcsi_tier3': 2.0, 'forecast_tier2': 0.6, 'forecast_tier3': 0.85}
        )
        sweep_results['single_threshold_sweeps']['pcsi_tier1'] = tier1_results
        
        # P-CSI Tier 2 threshold sweep
        print("  Sweeping P-CSI Tier 2 thresholds...")
        tier2_results = self._sweep_single_threshold(
            threshold_type='pcsi_tier2',
            threshold_values=pcsi_thresholds,
            fixed_thresholds={'pcsi_tier1': 0.5, 'pcsi_tier3': 2.0, 'forecast_tier2': 0.6, 'forecast_tier3': 0.85}
        )
        sweep_results['single_threshold_sweeps']['pcsi_tier2'] = tier2_results
        
        # Forecast threshold sweeps
        print("  Sweeping Forecast Tier 2 thresholds...")
        forecast_tier2_results = self._sweep_single_threshold(
            threshold_type='forecast_tier2',
            threshold_values=forecast_thresholds,
            fixed_thresholds={'pcsi_tier1': 0.5, 'pcsi_tier2': 1.0, 'pcsi_tier3': 2.0, 'forecast_tier3': 0.85}
        )
        sweep_results['single_threshold_sweeps']['forecast_tier2'] = forecast_tier2_results
        
        # 2. Grid sweep for threshold interactions
        print("\n  Running grid sweep for threshold interactions...")
        grid_results = self._sweep_threshold_grid(pcsi_thresholds, forecast_thresholds)
        sweep_results['grid_sweep'] = grid_results
        
        self.results['threshold_sweep'] = sweep_results
        return sweep_results
    
    def _sweep_single_threshold(self, threshold_type: str, threshold_values: np.ndarray, 
                               fixed_thresholds: Dict[str, float]) -> Dict[str, Any]:
        """Sweep a single threshold while keeping others fixed."""
        
        results = {
            'threshold_values': threshold_values,
            'total_interventions': [],
            'tier_counts': {'tier1': [], 'tier2': [], 'tier3': []},
            'intervention_rate': []
        }
        
        for threshold_val in threshold_values:
            # Update the specific threshold being swept
            thresholds = fixed_thresholds.copy()
            thresholds[threshold_type] = threshold_val
            
            # Count interventions for this threshold configuration
            tier_counts, total_interventions = self._count_interventions_with_thresholds(thresholds)
            
            results['total_interventions'].append(total_interventions)
            results['tier_counts']['tier1'].append(tier_counts.get(Tier.TIER1_NUDGE.value, 0))
            results['tier_counts']['tier2'].append(tier_counts.get(Tier.TIER2_ACTIVE.value, 0))  
            results['tier_counts']['tier3'].append(tier_counts.get(Tier.TIER3_ALERT.value, 0))
            results['intervention_rate'].append(total_interventions / len(self.pcsi_scores))
        
        return results
    
    def _sweep_threshold_grid(self, pcsi_thresholds: np.ndarray, 
                             forecast_thresholds: np.ndarray) -> Dict[str, Any]:
        """Sweep threshold combinations in a 2D grid."""
        
        # For efficiency, use a smaller grid for the 2D sweep
        pcsi_grid = pcsi_thresholds[::2]  # Use every other point
        forecast_grid = forecast_thresholds[::2]
        
        intervention_matrix = np.zeros((len(pcsi_grid), len(forecast_grid)))
        tier_matrices = {
            'tier1': np.zeros((len(pcsi_grid), len(forecast_grid))),
            'tier2': np.zeros((len(pcsi_grid), len(forecast_grid))),
            'tier3': np.zeros((len(pcsi_grid), len(forecast_grid)))
        }
        
        for i, pcsi_t2 in enumerate(pcsi_grid):
            for j, forecast_t2 in enumerate(forecast_grid):
                # Use proportional thresholds
                thresholds = {
                    'pcsi_tier1': pcsi_t2 * 0.5,    # Tier 1 = 50% of Tier 2
                    'pcsi_tier2': pcsi_t2,
                    'pcsi_tier3': pcsi_t2 * 1.5,    # Tier 3 = 150% of Tier 2
                    'forecast_tier2': forecast_t2,
                    'forecast_tier3': min(0.95, forecast_t2 * 1.3)  # Tier 3 = 130% of Tier 2, capped at 0.95
                }
                
                tier_counts, total_interventions = self._count_interventions_with_thresholds(thresholds)
                
                intervention_matrix[i, j] = total_interventions
                tier_matrices['tier1'][i, j] = tier_counts.get(Tier.TIER1_NUDGE.value, 0)
                tier_matrices['tier2'][i, j] = tier_counts.get(Tier.TIER2_ACTIVE.value, 0)
                tier_matrices['tier3'][i, j] = tier_counts.get(Tier.TIER3_ALERT.value, 0)
        
        return {
            'pcsi_values': pcsi_grid,
            'forecast_values': forecast_grid, 
            'intervention_matrix': intervention_matrix,
            'tier_matrices': tier_matrices
        }
    def _count_interventions_with_thresholds(self, thresholds: Dict[str, float]) -> Tuple[Dict[int, int], int]:
        """Count interventions for a given threshold configuration."""
        
        # Custom evaluation function with specified thresholds
        def evaluate_with_thresholds(pcsi_score: float, forecast_prob: float) -> Tier:
            # Tier 3 - Either P-CSI is very high OR forecast probability is critical
            if pcsi_score >= thresholds['pcsi_tier3'] or forecast_prob >= thresholds['forecast_tier3']:
                return Tier.TIER3_ALERT
                
            # Tier 2 - P-CSI is elevated OR forecast probability is significant  
            if pcsi_score >= thresholds['pcsi_tier2'] or forecast_prob >= thresholds['forecast_tier2']:
                return Tier.TIER2_ACTIVE
                
            # Tier 1 - P-CSI shows mild stress onset
            if pcsi_score >= thresholds['pcsi_tier1']:
                return Tier.TIER1_NUDGE
                
            return Tier.NONE
        
        # Apply thresholds to all samples
        tier_assignments = []
        for pcsi, forecast in zip(self.pcsi_scores, self.forecast_probs):
            tier = evaluate_with_thresholds(pcsi, forecast)
            tier_assignments.append(tier.value)
        
        # Count interventions by tier
        tier_counts = {}
        for tier_val in tier_assignments:
            if tier_val > 0:  # Exclude NONE (0)
                tier_counts[tier_val] = tier_counts.get(tier_val, 0) + 1
        
        total_interventions = sum(tier_counts.values())
        
        return tier_counts, total_interventions
    
    def analyze_current_thresholds(self) -> Dict[str, Any]:
        """Analyze performance of current hardcoded thresholds."""
        print("\n" + "="*60)
        print("CURRENT THRESHOLD ANALYSIS")
        print("="*60)
        
        # Current implementation thresholds
        current_thresholds = {
            'pcsi_tier1': 0.5,
            'pcsi_tier2': 1.0, 
            'pcsi_tier3': 2.0,
            'forecast_tier2': 0.6,
            'forecast_tier3': 0.85
        }
        
        # Paper-mentioned thresholds (based on 0.4/0.7 reference)
        paper_thresholds = {
            'pcsi_tier1': 0.4,
            'pcsi_tier2': 0.7,
            'pcsi_tier3': 1.2,  # Extrapolated proportionally
            'forecast_tier2': 0.55,  # Slightly lower
            'forecast_tier3': 0.8   # Slightly lower
        }
        
        results = {}
        
        for name, thresholds in [('Current', current_thresholds), ('Paper', paper_thresholds)]:
            tier_counts, total_interventions = self._count_interventions_with_thresholds(thresholds)
            
            intervention_rate = total_interventions / len(self.pcsi_scores)
            
            results[name] = {
                'thresholds': thresholds,
                'tier_counts': tier_counts,
                'total_interventions': total_interventions,
                'intervention_rate': intervention_rate,
                'tier_distribution': {
                    'tier1_pct': tier_counts.get(1, 0) / max(1, total_interventions) * 100,
                    'tier2_pct': tier_counts.get(2, 0) / max(1, total_interventions) * 100, 
                    'tier3_pct': tier_counts.get(3, 0) / max(1, total_interventions) * 100
                }
            }
            
            print(f"\n{name} Thresholds:")
            print(f"  P-CSI: {thresholds['pcsi_tier1']:.1f} / {thresholds['pcsi_tier2']:.1f} / {thresholds['pcsi_tier3']:.1f}")
            print(f"  Forecast: - / {thresholds['forecast_tier2']:.2f} / {thresholds['forecast_tier3']:.2f}")
            print(f"  Total interventions: {total_interventions} ({intervention_rate:.1%})")
            print(f"  Tier 1 (Nudge): {tier_counts.get(1, 0)} ({results[name]['tier_distribution']['tier1_pct']:.1f}%)")
            print(f"  Tier 2 (Active): {tier_counts.get(2, 0)} ({results[name]['tier_distribution']['tier2_pct']:.1f}%)")
            print(f"  Tier 3 (Alert): {tier_counts.get(3, 0)} ({results[name]['tier_distribution']['tier3_pct']:.1f}%)")
        
        self.results['threshold_analysis'] = results
        return results
    
    def find_optimal_thresholds(self, target_intervention_rate: float = 0.25) -> Dict[str, Any]:
        """Find optimal thresholds based on target intervention rate."""
        print(f"\n" + "="*60)
        print("OPTIMAL THRESHOLD SEARCH")
        print("="*60)
        print(f"Target intervention rate: {target_intervention_rate:.1%}")
        
        # Use the single threshold sweep results to find optimal values
        sweep_results = self.results.get('threshold_sweep', {})
        single_sweeps = sweep_results.get('single_threshold_sweeps', {})
        
        optimal_thresholds = {}
        
        # Find threshold that achieves target intervention rate for each parameter
        for threshold_type, sweep_data in single_sweeps.items():
            intervention_rates = np.array(sweep_data['intervention_rate'])
            threshold_values = np.array(sweep_data['threshold_values'])
            
            # Find closest to target rate
            closest_idx = np.argmin(np.abs(intervention_rates - target_intervention_rate))
            optimal_threshold = threshold_values[closest_idx]
            actual_rate = intervention_rates[closest_idx]
            
            optimal_thresholds[threshold_type] = {
                'value': optimal_threshold,
                'actual_rate': actual_rate,
                'target_rate': target_intervention_rate
            }
            
            print(f"{threshold_type:15}: {optimal_threshold:.3f} (rate: {actual_rate:.1%})")
        
        # Recommend balanced thresholds
        recommended_thresholds = {
            'pcsi_tier1': optimal_thresholds.get('pcsi_tier1', {}).get('value', 0.5),
            'pcsi_tier2': optimal_thresholds.get('pcsi_tier2', {}).get('value', 1.0),
            'pcsi_tier3': 2.0,  # Keep conservative for alerts
            'forecast_tier2': optimal_thresholds.get('forecast_tier2', {}).get('value', 0.6),
            'forecast_tier3': 0.85  # Keep conservative for alerts
        }
        
        # Validate recommended thresholds
        tier_counts, total_interventions = self._count_interventions_with_thresholds(recommended_thresholds)
        actual_rate = total_interventions / len(self.pcsi_scores)
        
        # Log threshold analysis results for results pipeline
        from src.modeling.log_helpers import log_predictions
        log_predictions(
            experiment_name="threshold_sensitivity",
            fold=None,  # No folds in threshold analysis
            y_true=None,  # No ground truth for intervention counting
            y_pred=None,
            metadata={
                "pcsi_tier1_threshold": recommended_thresholds['pcsi_tier1'],
                "pcsi_tier2_threshold": recommended_thresholds['pcsi_tier2'], 
                "pcsi_tier3_threshold": recommended_thresholds['pcsi_tier3'],
                "forecast_tier2_threshold": recommended_thresholds['forecast_tier2'],
                "forecast_tier3_threshold": recommended_thresholds['forecast_tier3'],
                "target_intervention_rate": target_intervention_rate,
                "actual_intervention_rate": actual_rate,
                "total_interventions": total_interventions,
                "tier1_count": tier_counts.get(1, 0),
                "tier2_count": tier_counts.get(2, 0),
                "tier3_count": tier_counts.get(3, 0),
                "n_samples": len(self.pcsi_scores)
            }
        )
        
        print(f"\nRecommended threshold configuration:")
        print(f"  P-CSI: {recommended_thresholds['pcsi_tier1']:.2f} / {recommended_thresholds['pcsi_tier2']:.2f} / {recommended_thresholds['pcsi_tier3']:.2f}")
        print(f"  Forecast: - / {recommended_thresholds['forecast_tier2']:.2f} / {recommended_thresholds['forecast_tier3']:.2f}")
        print(f"  Resulting intervention rate: {actual_rate:.1%}")
        
        results = {
            'target_rate': target_intervention_rate,
            'optimal_individual': optimal_thresholds,
            'recommended': recommended_thresholds,
            'validation': {
                'tier_counts': tier_counts,
                'total_interventions': total_interventions,
                'actual_rate': actual_rate
            }
        }
        
        self.results['optimal_thresholds'] = results
        return results
    def create_threshold_plots(self) -> None:
        """Create comprehensive threshold sensitivity plots."""
        print("\n" + "="*60)
        print("GENERATING THRESHOLD SENSITIVITY PLOTS")
        print("="*60)
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 16))
        
        # 1. Single threshold sweeps (2x2 subplot grid)
        sweep_data = self.results['threshold_sweep']['single_threshold_sweeps']
        
        # P-CSI Tier 1 threshold sweep
        ax1 = plt.subplot(3, 3, 1)
        self._plot_single_threshold_sweep(ax1, sweep_data['pcsi_tier1'], 
                                        'P-CSI Tier 1 Threshold', 'P-CSI Threshold')
        
        # P-CSI Tier 2 threshold sweep  
        ax2 = plt.subplot(3, 3, 2)
        self._plot_single_threshold_sweep(ax2, sweep_data['pcsi_tier2'],
                                        'P-CSI Tier 2 Threshold', 'P-CSI Threshold')
        
        # Forecast Tier 2 threshold sweep
        ax3 = plt.subplot(3, 3, 3)
        self._plot_single_threshold_sweep(ax3, sweep_data['forecast_tier2'],
                                        'Forecast Tier 2 Threshold', 'Forecast Probability Threshold')
        
        # 2. Intervention rate comparison
        ax4 = plt.subplot(3, 3, 4)
        self._plot_intervention_rate_comparison(ax4)
        
        # 3. Tier distribution comparison
        ax5 = plt.subplot(3, 3, 5)
        self._plot_tier_distribution_comparison(ax5)
        
        # 4. 2D heatmap of threshold interactions
        ax6 = plt.subplot(3, 3, 6)
        self._plot_threshold_heatmap(ax6)
        
        # 5. Current vs optimal thresholds
        ax7 = plt.subplot(3, 3, 7)
        self._plot_threshold_comparison(ax7)
        
        # 6. Sensitivity summary
        ax8 = plt.subplot(3, 3, 8)
        self._plot_sensitivity_summary(ax8)
        
        # 7. Intervention frequency distribution
        ax9 = plt.subplot(3, 3, 9)
        self._plot_intervention_frequency_dist(ax9)
        
        plt.tight_layout()
        plt.savefig('results/threshold_sensitivity_analysis.png', dpi=300, bbox_inches='tight')
        print("✓ Comprehensive plot saved: results/threshold_sensitivity_analysis.png")
        
        # Create focused Fig. 7 style plot
        self._create_fig7_style_plot()
    
    def _plot_single_threshold_sweep(self, ax, sweep_data, title, xlabel):
        """Plot results for a single threshold sweep."""
        thresholds = sweep_data['threshold_values']
        
        # Plot total interventions
        ax.plot(thresholds, sweep_data['total_interventions'], 'o-', linewidth=2, markersize=4, label='Total')
        
        # Plot by tier
        ax.plot(thresholds, sweep_data['tier_counts']['tier1'], 's--', alpha=0.7, label='Tier 1 (Nudge)')
        ax.plot(thresholds, sweep_data['tier_counts']['tier2'], '^--', alpha=0.7, label='Tier 2 (Active)')
        ax.plot(thresholds, sweep_data['tier_counts']['tier3'], 'v--', alpha=0.7, label='Tier 3 (Alert)')
        
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Number of Interventions')
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Add current threshold marker if applicable
        current_thresholds = self.results['threshold_analysis']['Current']['thresholds']
        if 'pcsi_tier1' in title:
            current_val = current_thresholds['pcsi_tier1']
        elif 'pcsi_tier2' in title:
            current_val = current_thresholds['pcsi_tier2']
        elif 'forecast' in title.lower():
            current_val = current_thresholds['forecast_tier2']
        else:
            current_val = None
            
        if current_val and current_val >= thresholds.min() and current_val <= thresholds.max():
            ax.axvline(current_val, color='red', linestyle=':', alpha=0.8, label='Current')
    
    def _plot_intervention_rate_comparison(self, ax):
        """Plot intervention rate comparison between different threshold sets."""
        analysis_data = self.results['threshold_analysis']
        
        configs = list(analysis_data.keys())
        rates = [analysis_data[config]['intervention_rate'] for config in configs]
        
        bars = ax.bar(configs, rates, alpha=0.8, color=['skyblue', 'lightcoral'])
        ax.set_ylabel('Intervention Rate')
        ax.set_title('Intervention Rate by Threshold Configuration', fontweight='bold')
        ax.set_ylim(0, max(rates) * 1.2)
        
        # Add value labels on bars
        for bar, rate in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{rate:.1%}', ha='center', va='bottom', fontweight='bold')
    
    def _plot_tier_distribution_comparison(self, ax):
        """Plot tier distribution comparison."""
        analysis_data = self.results['threshold_analysis']
        
        configs = list(analysis_data.keys())
        tier1_pcts = [analysis_data[config]['tier_distribution']['tier1_pct'] for config in configs]
        tier2_pcts = [analysis_data[config]['tier_distribution']['tier2_pct'] for config in configs]
        tier3_pcts = [analysis_data[config]['tier_distribution']['tier3_pct'] for config in configs]
        
        x = np.arange(len(configs))
        width = 0.25
        
        ax.bar(x - width, tier1_pcts, width, label='Tier 1 (Nudge)', alpha=0.8)
        ax.bar(x, tier2_pcts, width, label='Tier 2 (Active)', alpha=0.8)
        ax.bar(x + width, tier3_pcts, width, label='Tier 3 (Alert)', alpha=0.8)
        
        ax.set_xlabel('Threshold Configuration')
        ax.set_ylabel('Percentage of Interventions')
        ax.set_title('Intervention Tier Distribution', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(configs)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_threshold_heatmap(self, ax):
        """Plot 2D heatmap of threshold interactions."""
        grid_data = self.results['threshold_sweep']['grid_sweep']
        
        im = ax.imshow(grid_data['intervention_matrix'], cmap='viridis', aspect='auto', origin='lower')
        
        # Set tick labels
        pcsi_ticks = np.linspace(0, len(grid_data['pcsi_values'])-1, 5).astype(int)
        forecast_ticks = np.linspace(0, len(grid_data['forecast_values'])-1, 5).astype(int)
        
        ax.set_xticks(forecast_ticks)
        ax.set_xticklabels([f'{grid_data["forecast_values"][i]:.2f}' for i in forecast_ticks])
        ax.set_yticks(pcsi_ticks)
        ax.set_yticklabels([f'{grid_data["pcsi_values"][i]:.1f}' for i in pcsi_ticks])
        
        ax.set_xlabel('Forecast Tier 2 Threshold')
        ax.set_ylabel('P-CSI Tier 2 Threshold')
        ax.set_title('Intervention Count Heatmap', fontweight='bold')
        
        # Add colorbar
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    def _plot_threshold_comparison(self, ax):
        """Plot comparison of current vs recommended thresholds."""
        if 'optimal_thresholds' not in self.results:
            ax.text(0.5, 0.5, 'Run find_optimal_thresholds() first', 
                   ha='center', va='center', transform=ax.transAxes)
            return
            
        current = self.results['threshold_analysis']['Current']['thresholds']
        recommended = self.results['optimal_thresholds']['recommended']
        
        threshold_names = ['P-CSI T1', 'P-CSI T2', 'P-CSI T3', 'Forecast T2', 'Forecast T3']
        current_vals = [current['pcsi_tier1'], current['pcsi_tier2'], current['pcsi_tier3'],
                       current['forecast_tier2'], current['forecast_tier3']]
        recommended_vals = [recommended['pcsi_tier1'], recommended['pcsi_tier2'], recommended['pcsi_tier3'],
                           recommended['forecast_tier2'], recommended['forecast_tier3']]
        
        x = np.arange(len(threshold_names))
        width = 0.35
        
        ax.bar(x - width/2, current_vals, width, label='Current', alpha=0.8)
        ax.bar(x + width/2, recommended_vals, width, label='Recommended', alpha=0.8)
        
        ax.set_xlabel('Threshold Type')
        ax.set_ylabel('Threshold Value')
        ax.set_title('Current vs Recommended Thresholds', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(threshold_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_sensitivity_summary(self, ax):
        """Plot sensitivity summary metrics."""
        # Calculate coefficient of variation for each threshold sweep
        sweep_data = self.results['threshold_sweep']['single_threshold_sweeps']
        
        sensitivities = {}
        for threshold_type, data in sweep_data.items():
            interventions = np.array(data['total_interventions'])
            # Coefficient of variation = std / mean
            cv = np.std(interventions) / np.mean(interventions) if np.mean(interventions) > 0 else 0
            sensitivities[threshold_type] = cv
        
        threshold_labels = [t.replace('_', ' ').title() for t in sensitivities.keys()]
        sensitivity_values = list(sensitivities.values())
        
        bars = ax.bar(threshold_labels, sensitivity_values, alpha=0.8)
        ax.set_ylabel('Sensitivity (Coefficient of Variation)')
        ax.set_title('Threshold Sensitivity Summary', fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        
        # Color bars by sensitivity level
        for bar, val in zip(bars, sensitivity_values):
            if val > 0.5:
                bar.set_color('red')
            elif val > 0.3:
                bar.set_color('orange') 
            else:
                bar.set_color('green')
    
    def _plot_intervention_frequency_dist(self, ax):
        """Plot distribution of intervention frequencies."""
        # Show histogram of P-CSI scores and forecast probabilities with threshold lines
        ax2 = ax.twinx()
        
        # Plot P-CSI distribution
        ax.hist(self.pcsi_scores, bins=30, alpha=0.6, label='P-CSI Scores', color='skyblue', density=True)
        ax.set_xlabel('P-CSI Score')
        ax.set_ylabel('P-CSI Density', color='blue')
        
        # Plot forecast probability distribution  
        ax2.hist(self.forecast_probs, bins=30, alpha=0.6, label='Forecast Probabilities', 
                color='lightcoral', density=True)
        ax2.set_ylabel('Forecast Density', color='red')
        
        # Add threshold lines
        current_thresholds = self.results['threshold_analysis']['Current']['thresholds']
        ax.axvline(current_thresholds['pcsi_tier1'], color='blue', linestyle='--', alpha=0.8, label='P-CSI T1')
        ax.axvline(current_thresholds['pcsi_tier2'], color='blue', linestyle='-', alpha=0.8, label='P-CSI T2')
        ax2.axvline(current_thresholds['forecast_tier2'], color='red', linestyle='-', alpha=0.8, label='Forecast T2')
        
        ax.set_title('Score Distributions with Thresholds', fontweight='bold')
        ax.legend(loc='upper left')
        ax2.legend(loc='upper right')
        
    def _create_fig7_style_plot(self):
        """Create a focused plot similar to Fig. 7 from the paper."""
        print("✓ Creating Fig. 7 style plot...")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        sweep_data = self.results['threshold_sweep']['single_threshold_sweeps']
        
        # P-CSI Tier 1 sweep
        ax = axes[0, 0]
        data = sweep_data['pcsi_tier1']
        ax.plot(data['threshold_values'], data['intervention_rate'], 'o-', linewidth=2, color='#2E86AB')
        ax.set_xlabel('P-CSI Tier 1 Threshold')
        ax.set_ylabel('Intervention Rate')
        ax.set_title('(a) P-CSI Tier 1 Sensitivity', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.axvline(0.5, color='red', linestyle='--', alpha=0.8, label='Current (0.5)')
        ax.legend()
        
        # P-CSI Tier 2 sweep
        ax = axes[0, 1] 
        data = sweep_data['pcsi_tier2']
        ax.plot(data['threshold_values'], data['intervention_rate'], 's-', linewidth=2, color='#A23B72')
        ax.set_xlabel('P-CSI Tier 2 Threshold')
        ax.set_ylabel('Intervention Rate')
        ax.set_title('(b) P-CSI Tier 2 Sensitivity', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.axvline(1.0, color='red', linestyle='--', alpha=0.8, label='Current (1.0)')
        ax.legend()
        
        # Forecast threshold sweep
        ax = axes[1, 0]
        data = sweep_data['forecast_tier2']
        ax.plot(data['threshold_values'], data['intervention_rate'], '^-', linewidth=2, color='#F18F01')
        ax.set_xlabel('Forecast Probability Threshold')
        ax.set_ylabel('Intervention Rate')
        ax.set_title('(c) Forecast Threshold Sensitivity', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.axvline(0.6, color='red', linestyle='--', alpha=0.8, label='Current (0.6)')
        ax.legend()
        
        # Combined comparison
        ax = axes[1, 1]
        analysis_data = self.results['threshold_analysis']
        configs = ['Current', 'Paper']
        rates = [analysis_data[config]['intervention_rate'] for config in configs]
        colors = ['#C73E1D', '#048A81']
        
        bars = ax.bar(configs, rates, color=colors, alpha=0.8)
        ax.set_ylabel('Intervention Rate')
        ax.set_title('(d) Threshold Configuration Comparison', fontweight='bold')
        
        for bar, rate in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{rate:.1%}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('results/threshold_sensitivity_fig7_style.png', dpi=300, bbox_inches='tight')
        print("✓ Fig. 7 style plot saved: results/threshold_sensitivity_fig7_style.png")
        plt.show()
    def generate_summary_report(self) -> pd.DataFrame:
        """Generate comprehensive summary report."""
        print("\n" + "="*60)
        print("THRESHOLD SENSITIVITY SUMMARY REPORT")
        print("="*60)
        
        # Collect key findings
        findings = []
        
        # Current vs Paper threshold comparison
        current_analysis = self.results['threshold_analysis']['Current']
        paper_analysis = self.results['threshold_analysis']['Paper']
        
        findings.append({
            'Category': 'Intervention Rate',
            'Current Thresholds': f"{current_analysis['intervention_rate']:.1%}",
            'Paper Thresholds': f"{paper_analysis['intervention_rate']:.1%}",
            'Difference': f"{paper_analysis['intervention_rate'] - current_analysis['intervention_rate']:+.1%}",
            'Finding': 'Paper thresholds increase intervention frequency' if paper_analysis['intervention_rate'] > current_analysis['intervention_rate'] else 'Current thresholds are more conservative'
        })
        
        # Tier distribution analysis
        findings.append({
            'Category': 'Tier 1 Distribution',
            'Current Thresholds': f"{current_analysis['tier_distribution']['tier1_pct']:.1f}%",
            'Paper Thresholds': f"{paper_analysis['tier_distribution']['tier1_pct']:.1f}%",
            'Difference': f"{paper_analysis['tier_distribution']['tier1_pct'] - current_analysis['tier_distribution']['tier1_pct']:+.1f}%",
            'Finding': 'More gentle nudges' if paper_analysis['tier_distribution']['tier1_pct'] > current_analysis['tier_distribution']['tier1_pct'] else 'Fewer gentle nudges'
        })
        
        findings.append({
            'Category': 'Tier 3 Distribution', 
            'Current Thresholds': f"{current_analysis['tier_distribution']['tier3_pct']:.1f}%",
            'Paper Thresholds': f"{paper_analysis['tier_distribution']['tier3_pct']:.1f}%",
            'Difference': f"{paper_analysis['tier_distribution']['tier3_pct'] - current_analysis['tier_distribution']['tier3_pct']:+.1f}%",
            'Finding': 'More alerts' if paper_analysis['tier_distribution']['tier3_pct'] > current_analysis['tier_distribution']['tier3_pct'] else 'Fewer alerts'
        })
        
        # Sensitivity analysis
        sweep_data = self.results['threshold_sweep']['single_threshold_sweeps']
        most_sensitive = max(sweep_data.keys(), 
                           key=lambda x: np.std(sweep_data[x]['intervention_rate']))
        least_sensitive = min(sweep_data.keys(),
                            key=lambda x: np.std(sweep_data[x]['intervention_rate']))
        
        findings.append({
            'Category': 'Most Sensitive Parameter',
            'Current Thresholds': most_sensitive.replace('_', ' ').title(),
            'Paper Thresholds': f"CV = {np.std(sweep_data[most_sensitive]['intervention_rate']) / np.mean(sweep_data[most_sensitive]['intervention_rate']):.3f}",
            'Difference': 'High sensitivity to threshold changes',
            'Finding': 'Requires careful calibration'
        })
        
        findings.append({
            'Category': 'Least Sensitive Parameter',
            'Current Thresholds': least_sensitive.replace('_', ' ').title(),
            'Paper Thresholds': f"CV = {np.std(sweep_data[least_sensitive]['intervention_rate']) / np.mean(sweep_data[least_sensitive]['intervention_rate']):.3f}",
            'Difference': 'Low sensitivity to threshold changes',
            'Finding': 'More robust to threshold variations'
        })
        
        # Optimal thresholds (if computed)
        if 'optimal_thresholds' in self.results:
            optimal_rate = self.results['optimal_thresholds']['validation']['actual_rate']
            target_rate = self.results['optimal_thresholds']['target_rate']
            
            findings.append({
                'Category': 'Optimal Configuration',
                'Current Thresholds': f"Target: {target_rate:.1%}",
                'Paper Thresholds': f"Achieved: {optimal_rate:.1%}",
                'Difference': f"Error: {abs(optimal_rate - target_rate):.1%}",
                'Finding': 'Good calibration' if abs(optimal_rate - target_rate) < 0.05 else 'Needs refinement'
            })
        
        # Create summary DataFrame
        summary_df = pd.DataFrame(findings)
        
        print("\nKey Findings:")
        print(summary_df.to_string(index=False))
        
        # Save detailed results
        summary_df.to_csv('results/threshold_sensitivity_summary.csv', index=False)
        
        # Save complete analysis results
        import json
        with open('results/threshold_sensitivity_complete.json', 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            json_results = {}
            for key, value in self.results.items():
                json_results[key] = self._convert_numpy_to_list(value)
            json.dump(json_results, f, indent=2, default=str)
        
        print(f"\n✅ Analysis complete!")
        print(f"📊 Summary report: results/threshold_sensitivity_summary.csv")
        print(f"📁 Complete results: results/threshold_sensitivity_complete.json")
        
        return summary_df
    
    def _convert_numpy_to_list(self, obj):
        """Convert numpy arrays to lists for JSON serialization."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: self._convert_numpy_to_list(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_to_list(v) for v in obj]
        else:
            return obj

def run_threshold_sensitivity_analysis():
    """Run complete threshold sensitivity analysis."""
    print("=" * 70)
    print("JITAI THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 70)
    print("Validating intervention thresholds through systematic sweep analysis")
    print()
    
    # Initialize analyzer
    model_path = "results/models/Full LSTM-TCN (Multimodal)_fold1.pth"
    if not Path(model_path).exists():
        print(f"❌ Model not found: {model_path}")
        print("Run notebooks/03_lstmtcn_training.py first to train models")
        return
    
    analyzer = ThresholdSensitivityAnalyzer(model_path)
    
    # Load model and data
    analyzer.load_model_and_data()
    
    # Task 1: Threshold sweep
    print("\n🔄 Task 1: Running threshold sensitivity sweep...")
    sweep_results = analyzer.sweep_thresholds(
        pcsi_range=(0.1, 3.0),
        forecast_range=(0.1, 0.95), 
        num_points=25
    )
    
    # Task 2 & 3: Analysis and plotting
    print("\n📊 Task 2-3: Analyzing current thresholds...")
    threshold_analysis = analyzer.analyze_current_thresholds()
    
    # Task 4: Find optimal thresholds
    print("\n🎯 Task 4: Finding optimal thresholds...")
    optimal_analysis = analyzer.find_optimal_thresholds(target_intervention_rate=0.25)
    
    # Task 5: Generate plots and reports
    print("\n📈 Task 5: Generating plots and reports...")
    analyzer.create_threshold_plots()
    
    # Generate summary report
    summary_df = analyzer.generate_summary_report()
    
    return analyzer, summary_df

if __name__ == '__main__':
    analyzer, summary = run_threshold_sensitivity_analysis()