"""
08b - Refined Threshold Sensitivity Analysis
===========================================
Addresses P-CSI calibration issues discovered in initial analysis.
All P-CSI scores are very high (5.87 mean), causing 100% intervention rate.

This refined analysis:
1. Recalibrates P-CSI thresholds based on actual data distribution
2. Uses percentile-based thresholds instead of hardcoded values
3. Provides realistic threshold recommendations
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

# Import our modules  
from src.sensing.preprocessing import preprocess
from src.sensing.feature_extraction import build_feature_matrix
from src.sensing.fusion_layer import build_sequences
from src.modeling.lstm_tcn import HybridLSTMTCN
from src.pcsi.trajectory_features import compute_slope, compute_recovery_latency, compute_peak_frequency
from src.pcsi.discordance import compute_discordance
from src.pcsi.pcsi_score import compute_pcsi
from src.intervention.tiers import Tier

class RefinedThresholdAnalyzer:
    """Refined threshold analyzer with data-driven calibration."""
    
    def __init__(self, model_path: str):
        """Initialize analyzer."""
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def load_and_analyze_data(self):
        """Load data and analyze P-CSI distribution."""
        print("Loading data and analyzing P-CSI distribution...")
        
        # Load data
        df = preprocess()
        feat_df = build_feature_matrix(df)
        X_seq, y_seq, forecast_seq, subj_ids, feat_names, scaler = build_sequences(feat_df, forecast_lookahead=24)
        
        self.X_test = X_seq
        self.y_test = y_seq
        self.forecast_test = forecast_seq
        
        # Load model and get predictions
        # Use the same architecture as the saved model (multimodal: 22 features, 4 TCN layers)
        self.model = HybridLSTMTCN(
            input_dim=22,  # Multimodal features
            tcn_channels=[64, 64, 64, 64], 
            lstm_hidden=128,
            lstm_layers=2,
            num_classes=4,
            dropout=0.3
        ).to(self.device)
        
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()
        
        with torch.no_grad():
            X_tensor = torch.FloatTensor(self.X_test).to(self.device)
            class_logits, forecast_probs_tensor, _ = self.model(X_tensor)
            self.forecast_probs = forecast_probs_tensor.squeeze(1).cpu().numpy()
        
        # Compute P-CSI scores
        self._compute_pcsi_scores()
        
        print(f"Dataset: {len(self.X_test)} sequences")
        print(f"Forecast probabilities: mean={self.forecast_probs.mean():.3f}, std={self.forecast_probs.std():.3f}")
        print(f"P-CSI scores: mean={self.pcsi_scores.mean():.3f}, std={self.pcsi_scores.std():.3f}")
        
        # Analyze P-CSI distribution
        self._analyze_pcsi_distribution()
        
    def _compute_pcsi_scores(self):
        """Compute P-CSI scores."""
        gsr_vals = self.X_test[:, -1, 0]
        hrv_vals = self.X_test[:, -1, 1] if self.X_test.shape[2] > 1 else np.zeros_like(gsr_vals)
        temp_vals = self.X_test[:, -1, 2] if self.X_test.shape[2] > 2 else np.zeros_like(gsr_vals)
        
        slopes = compute_slope(self.forecast_probs)
        latencies = compute_recovery_latency(self.forecast_probs)
        peak_freqs = compute_peak_frequency(self.forecast_probs) 
        discordance = compute_discordance(gsr_vals, hrv_vals, temp_vals)
        
        self.pcsi_scores = compute_pcsi(slopes, latencies, peak_freqs, discordance)
        
        # Store components for analysis
        self.pcsi_components = {
            'slopes': slopes,
            'latencies': latencies,
            'peak_freqs': peak_freqs,
            'discordance': discordance
        }
        
    def _analyze_pcsi_distribution(self):
        """Analyze P-CSI score distribution and components."""
        print("\n" + "="*50)
        print("P-CSI DISTRIBUTION ANALYSIS") 
        print("="*50)
        
        # Overall statistics
        print(f"P-CSI Statistics:")
        print(f"  Mean: {self.pcsi_scores.mean():.3f}")
        print(f"  Std:  {self.pcsi_scores.std():.3f}")
        print(f"  Min:  {self.pcsi_scores.min():.3f}")
        print(f"  Max:  {self.pcsi_scores.max():.3f}")
        
        # Percentiles
        percentiles = [10, 25, 50, 75, 90, 95]
        print(f"\nP-CSI Percentiles:")
        for p in percentiles:
            val = np.percentile(self.pcsi_scores, p)
            print(f"  {p:2d}th: {val:.3f}")
            
        # Component analysis
        print(f"\nComponent Statistics:")
        for name, values in self.pcsi_components.items():
            print(f"  {name:12}: mean={values.mean():.3f}, std={values.std():.3f}, range=[{values.min():.3f}, {values.max():.3f}]")
        
        # Ground truth correlation
        print(f"\nCorrelation with Ground Truth:")
        print(f"  P-CSI vs Class Labels: {np.corrcoef(self.pcsi_scores, self.y_test)[0,1]:.3f}")
        print(f"  P-CSI vs Forecast Labels: {np.corrcoef(self.pcsi_scores, self.forecast_test)[0,1]:.3f}")
        print(f"  Forecast Prob vs Class Labels: {np.corrcoef(self.forecast_probs, self.y_test)[0,1]:.3f}")
        
    def generate_data_driven_thresholds(self) -> Dict[str, Dict[str, float]]:
        """Generate thresholds based on actual data distribution."""
        print("\n" + "="*50)
        print("DATA-DRIVEN THRESHOLD GENERATION")
        print("="*50)
        
        # Method 1: Percentile-based thresholds
        pcsi_percentiles = {
            'conservative': {
                'tier1': np.percentile(self.pcsi_scores, 60),  # Top 40% trigger Tier 1+
                'tier2': np.percentile(self.pcsi_scores, 80),  # Top 20% trigger Tier 2+
                'tier3': np.percentile(self.pcsi_scores, 95)   # Top 5% trigger Tier 3
            },
            'moderate': {
                'tier1': np.percentile(self.pcsi_scores, 50),  # Top 50% trigger Tier 1+
                'tier2': np.percentile(self.pcsi_scores, 70),  # Top 30% trigger Tier 2+
                'tier3': np.percentile(self.pcsi_scores, 85)   # Top 15% trigger Tier 3
            },
            'aggressive': {
                'tier1': np.percentile(self.pcsi_scores, 40),  # Top 60% trigger Tier 1+
                'tier2': np.percentile(self.pcsi_scores, 60),  # Top 40% trigger Tier 2+
                'tier3': np.percentile(self.pcsi_scores, 75)   # Top 25% trigger Tier 3
            }
        }
        
        forecast_percentiles = {
            'conservative': {
                'tier2': np.percentile(self.forecast_probs, 80),
                'tier3': np.percentile(self.forecast_probs, 95)
            },
            'moderate': {
                'tier2': np.percentile(self.forecast_probs, 70),
                'tier3': np.percentile(self.forecast_probs, 85)
            },
            'aggressive': {
                'tier2': np.percentile(self.forecast_probs, 60),
                'tier3': np.percentile(self.forecast_probs, 75)
            }
        }
        
        # Method 2: Standard deviation-based thresholds
        pcsi_mean = self.pcsi_scores.mean()
        pcsi_std = self.pcsi_scores.std()
        
        pcsi_std_based = {
            'conservative': {
                'tier1': pcsi_mean + 0.5 * pcsi_std,
                'tier2': pcsi_mean + 1.0 * pcsi_std,
                'tier3': pcsi_mean + 2.0 * pcsi_std
            },
            'moderate': {
                'tier1': pcsi_mean + 0.0 * pcsi_std,
                'tier2': pcsi_mean + 0.5 * pcsi_std,
                'tier3': pcsi_mean + 1.0 * pcsi_std
            },
            'aggressive': {
                'tier1': pcsi_mean - 0.5 * pcsi_std,
                'tier2': pcsi_mean + 0.0 * pcsi_std,
                'tier3': pcsi_mean + 0.5 * pcsi_std
            }
        }
        
        forecast_mean = self.forecast_probs.mean()
        forecast_std = self.forecast_probs.std()
        
        forecast_std_based = {
            'conservative': {
                'tier2': forecast_mean + 0.5 * forecast_std,
                'tier3': forecast_mean + 1.0 * forecast_std
            },
            'moderate': {
                'tier2': forecast_mean + 0.0 * forecast_std,
                'tier3': forecast_mean + 0.5 * forecast_std
            },
            'aggressive': {
                'tier2': forecast_mean - 0.5 * forecast_std,
                'tier3': forecast_mean + 0.0 * forecast_std
            }
        }
        
        # Combine methods
        threshold_sets = {
            'percentile_conservative': {
                'pcsi_tier1': pcsi_percentiles['conservative']['tier1'],
                'pcsi_tier2': pcsi_percentiles['conservative']['tier2'],
                'pcsi_tier3': pcsi_percentiles['conservative']['tier3'],
                'forecast_tier2': forecast_percentiles['conservative']['tier2'],
                'forecast_tier3': forecast_percentiles['conservative']['tier3']
            },
            'percentile_moderate': {
                'pcsi_tier1': pcsi_percentiles['moderate']['tier1'],
                'pcsi_tier2': pcsi_percentiles['moderate']['tier2'],
                'pcsi_tier3': pcsi_percentiles['moderate']['tier3'],
                'forecast_tier2': forecast_percentiles['moderate']['tier2'],
                'forecast_tier3': forecast_percentiles['moderate']['tier3']
            },
            'percentile_aggressive': {
                'pcsi_tier1': pcsi_percentiles['aggressive']['tier1'],
                'pcsi_tier2': pcsi_percentiles['aggressive']['tier2'],
                'pcsi_tier3': pcsi_percentiles['aggressive']['tier3'],
                'forecast_tier2': forecast_percentiles['aggressive']['tier2'],
                'forecast_tier3': forecast_percentiles['aggressive']['tier3']
            },
            'std_based_moderate': {
                'pcsi_tier1': max(0, pcsi_std_based['moderate']['tier1']),
                'pcsi_tier2': max(0, pcsi_std_based['moderate']['tier2']),
                'pcsi_tier3': max(0, pcsi_std_based['moderate']['tier3']),
                'forecast_tier2': max(0, min(1, forecast_std_based['moderate']['tier2'])),
                'forecast_tier3': max(0, min(1, forecast_std_based['moderate']['tier3']))
            },
            'original_hardcoded': {
                'pcsi_tier1': 0.5,
                'pcsi_tier2': 1.0,
                'pcsi_tier3': 2.0,
                'forecast_tier2': 0.6,
                'forecast_tier3': 0.85
            }
        }
        
        # Print threshold sets
        print("Generated threshold sets:")
        for name, thresholds in threshold_sets.items():
            print(f"\n{name.replace('_', ' ').title()}:")
            print(f"  P-CSI: {thresholds['pcsi_tier1']:.2f} / {thresholds['pcsi_tier2']:.2f} / {thresholds['pcsi_tier3']:.2f}")
            print(f"  Forecast: - / {thresholds['forecast_tier2']:.2f} / {thresholds['forecast_tier3']:.2f}")
        
        self.threshold_sets = threshold_sets
        return threshold_sets
    
    def analyze_intervention_frequencies(self) -> pd.DataFrame:
        """Analyze intervention frequencies for different threshold sets."""
        print("\n" + "="*50)
        print("INTERVENTION FREQUENCY ANALYSIS")
        print("="*50)
        
        results = []
        
        for set_name, thresholds in self.threshold_sets.items():
            # Count interventions for each tier
            tier1_count = np.sum(self.pcsi_scores > thresholds['pcsi_tier1'])
            tier2_count = np.sum((self.pcsi_scores > thresholds['pcsi_tier2']) | 
                               (self.forecast_probs > thresholds['forecast_tier2']))
            tier3_count = np.sum((self.pcsi_scores > thresholds['pcsi_tier3']) | 
                               (self.forecast_probs > thresholds['forecast_tier3']))
            
            # Calculate rates
            total_samples = len(self.pcsi_scores)
            tier1_rate = tier1_count / total_samples
            tier2_rate = tier2_count / total_samples  
            tier3_rate = tier3_count / total_samples
            total_interventions = tier1_count + tier2_count + tier3_count
            intervention_rate = total_interventions / total_samples
            
            results.append({
                'threshold_set': set_name,
                'tier1_count': tier1_count,
                'tier2_count': tier2_count,
                'tier3_count': tier3_count,
                'total_interventions': total_interventions,
                'tier1_rate': tier1_rate,
                'tier2_rate': tier2_rate,
                'tier3_rate': tier3_rate,
                'intervention_rate': intervention_rate,
                'pcsi_t1': thresholds['pcsi_tier1'],
                'pcsi_t2': thresholds['pcsi_tier2'], 
                'pcsi_t3': thresholds['pcsi_tier3'],
                'forecast_t2': thresholds['forecast_tier2'],
                'forecast_t3': thresholds['forecast_tier3']
            })
            
        results_df = pd.DataFrame(results)
        
        # Print summary
        print(f"{'Threshold Set':<25} {'Tier 1':<8} {'Tier 2':<8} {'Tier 3':<8} {'Total':<10} {'Rate':<8}")
        print("-" * 70)
        for _, row in results_df.iterrows():
            print(f"{row['threshold_set']:<25} {row['tier1_count']:<8} {row['tier2_count']:<8} {row['tier3_count']:<8} {row['total_interventions']:<10} {row['intervention_rate']:<8.2%}")
        
        self.intervention_results = results_df
        return results_df
    
    def create_figure_7_style_plot(self):
        """Create intervention frequency plot similar to Fig. 7."""
        print("\n" + "="*50)
        print("CREATING FIG. 7 STYLE INTERVENTION PLOT")
        print("="*50)
        
        # Define threshold sweep ranges based on data distribution
        pcsi_range = np.linspace(self.pcsi_scores.min(), self.pcsi_scores.max(), 50)
        forecast_range = np.linspace(self.forecast_probs.min(), self.forecast_probs.max(), 50)
        
        # Sweep P-CSI thresholds
        pcsi_interventions = []
        for thresh in pcsi_range:
            count = np.sum(self.pcsi_scores > thresh)
            rate = count / len(self.pcsi_scores)
            pcsi_interventions.append(rate)
        
        # Sweep forecast thresholds
        forecast_interventions = []
        for thresh in forecast_range:
            count = np.sum(self.forecast_probs > thresh)
            rate = count / len(self.forecast_probs)
            forecast_interventions.append(rate)
        
        # Create the plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # P-CSI threshold sweep
        ax1.plot(pcsi_range, pcsi_interventions, 'b-', linewidth=2, label='P-CSI Threshold Sweep')
        
        # Mark key thresholds
        for name, thresholds in self.threshold_sets.items():
            if 'percentile' in name:
                color = {'conservative': 'red', 'moderate': 'orange', 'aggressive': 'green'}[name.split('_')[1]]
                for tier, thresh_key in enumerate(['pcsi_tier1', 'pcsi_tier2', 'pcsi_tier3'], 1):
                    thresh = thresholds[thresh_key]
                    rate = np.sum(self.pcsi_scores > thresh) / len(self.pcsi_scores)
                    ax1.axvline(thresh, color=color, linestyle='--', alpha=0.7)
                    ax1.plot(thresh, rate, 'o', color=color, markersize=8, label=f'{name.split("_")[1].title()} T{tier}')
        
        ax1.set_xlabel('P-CSI Threshold')
        ax1.set_ylabel('Intervention Rate')
        ax1.set_title('P-CSI Threshold vs Intervention Rate\n(Similar to Fig. 7)')
        ax1.grid(True, alpha=0.3)
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Forecast threshold sweep
        ax2.plot(forecast_range, forecast_interventions, 'g-', linewidth=2, label='Forecast Threshold Sweep')
        
        # Mark key thresholds
        for name, thresholds in self.threshold_sets.items():
            if 'percentile' in name:
                color = {'conservative': 'red', 'moderate': 'orange', 'aggressive': 'green'}[name.split('_')[1]]
                for tier, thresh_key in enumerate(['forecast_tier2', 'forecast_tier3'], 2):
                    thresh = thresholds[thresh_key]
                    rate = np.sum(self.forecast_probs > thresh) / len(self.forecast_probs)
                    ax2.axvline(thresh, color=color, linestyle='--', alpha=0.7)
                    ax2.plot(thresh, rate, 's', color=color, markersize=8, label=f'{name.split("_")[1].title()} T{tier}')
        
        ax2.set_xlabel('Forecast Probability Threshold')
        ax2.set_ylabel('Intervention Rate')
        ax2.set_title('Forecast Threshold vs Intervention Rate')
        ax2.grid(True, alpha=0.3)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.savefig('results/threshold_sensitivity_fig7_style.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def create_comprehensive_analysis_plots(self):
        """Create comprehensive threshold analysis visualizations."""
        print("\n" + "="*50)
        print("CREATING COMPREHENSIVE ANALYSIS PLOTS")
        print("="*50)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. P-CSI Distribution
        axes[0,0].hist(self.pcsi_scores, bins=50, alpha=0.7, color='blue', edgecolor='black')
        axes[0,0].axvline(self.pcsi_scores.mean(), color='red', linestyle='--', label=f'Mean: {self.pcsi_scores.mean():.2f}')
        axes[0,0].set_xlabel('P-CSI Score')
        axes[0,0].set_ylabel('Frequency')
        axes[0,0].set_title('P-CSI Score Distribution')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. Forecast Probability Distribution
        axes[0,1].hist(self.forecast_probs, bins=50, alpha=0.7, color='green', edgecolor='black')
        axes[0,1].axvline(self.forecast_probs.mean(), color='red', linestyle='--', label=f'Mean: {self.forecast_probs.mean():.2f}')
        axes[0,1].set_xlabel('Forecast Probability')
        axes[0,1].set_ylabel('Frequency')
        axes[0,1].set_title('Forecast Probability Distribution')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. Intervention Rates by Threshold Set
        intervention_rates = [row['intervention_rate'] for _, row in self.intervention_results.iterrows()]
        threshold_names = [name.replace('_', '\n') for name in self.intervention_results['threshold_set']]
        colors = ['red' if 'original' in name else 'blue' for name in self.intervention_results['threshold_set']]
        
        bars = axes[0,2].bar(range(len(intervention_rates)), intervention_rates, color=colors, alpha=0.7)
        axes[0,2].set_xticks(range(len(threshold_names)))
        axes[0,2].set_xticklabels(threshold_names, rotation=45, ha='right')
        axes[0,2].set_ylabel('Total Intervention Rate')
        axes[0,2].set_title('Intervention Rates by Threshold Set')
        axes[0,2].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, rate in zip(bars, intervention_rates):
            axes[0,2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                          f'{rate:.1%}', ha='center', va='bottom', fontsize=9)
        
        # 4. P-CSI vs Ground Truth
        axes[1,0].scatter(self.pcsi_scores, self.y_test, alpha=0.6, s=20)
        axes[1,0].set_xlabel('P-CSI Score')
        axes[1,0].set_ylabel('Ground Truth Stress Class')
        axes[1,0].set_title('P-CSI vs Ground Truth')
        axes[1,0].grid(True, alpha=0.3)
        
        # 5. Forecast Prob vs Ground Truth
        axes[1,1].scatter(self.forecast_probs, self.y_test, alpha=0.6, s=20, color='green')
        axes[1,1].set_xlabel('Forecast Probability')
        axes[1,1].set_ylabel('Ground Truth Stress Class')
        axes[1,1].set_title('Forecast Prob vs Ground Truth')
        axes[1,1].grid(True, alpha=0.3)
        
        # 6. Tier-wise Intervention Breakdown
        tier_data = self.intervention_results[['tier1_rate', 'tier2_rate', 'tier3_rate']].T
        tier_data.columns = [name.replace('_', '\n') for name in self.intervention_results['threshold_set']]
        
        bottom = np.zeros(len(self.intervention_results))
        colors_tiers = ['lightblue', 'orange', 'red']
        tier_labels = ['Tier 1', 'Tier 2', 'Tier 3']
        
        for i, (tier, color, label) in enumerate(zip(tier_data.index, colors_tiers, tier_labels)):
            axes[1,2].bar(range(len(tier_data.columns)), tier_data.loc[tier], 
                         bottom=bottom, color=color, alpha=0.8, label=label)
            bottom += tier_data.loc[tier]
            
        axes[1,2].set_xticks(range(len(tier_data.columns)))
        axes[1,2].set_xticklabels(tier_data.columns, rotation=45, ha='right')
        axes[1,2].set_ylabel('Intervention Rate')
        axes[1,2].set_title('Tier-wise Intervention Breakdown')
        axes[1,2].legend()
        axes[1,2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/comprehensive_threshold_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def recommend_optimal_thresholds(self):
        """Recommend optimal thresholds based on analysis."""
        print("\n" + "="*50)
        print("OPTIMAL THRESHOLD RECOMMENDATIONS")
        print("="*50)
        
        # Target intervention rates (clinical guidance)
        target_rates = {
            'tier1': 0.30,  # 30% of time - frequent check-ins
            'tier2': 0.15,  # 15% of time - moderate interventions
            'tier3': 0.05   # 5% of time - intensive interventions
        }
        
        print("Target intervention rates (clinical best practices):")
        print(f"  Tier 1: {target_rates['tier1']:.1%} - Frequent check-ins")
        print(f"  Tier 2: {target_rates['tier2']:.1%} - Moderate interventions") 
        print(f"  Tier 3: {target_rates['tier3']:.1%} - Intensive interventions")
        
        # Find closest matches
        best_match = None
        best_score = float('inf')
        
        for _, row in self.intervention_results.iterrows():
            # Calculate distance from target rates
            t1_diff = abs(row['tier1_rate'] - target_rates['tier1'])
            t2_diff = abs(row['tier2_rate'] - target_rates['tier2'])
            t3_diff = abs(row['tier3_rate'] - target_rates['tier3'])
            
            total_score = t1_diff + t2_diff + t3_diff
            
            if total_score < best_score:
                best_score = total_score
                best_match = row
        
        print(f"\nRecommended threshold set: {best_match['threshold_set']}")
        print(f"P-CSI thresholds: {best_match['pcsi_t1']:.2f} / {best_match['pcsi_t2']:.2f} / {best_match['pcsi_t3']:.2f}")
        print(f"Forecast thresholds: - / {best_match['forecast_t2']:.2f} / {best_match['forecast_t3']:.2f}")
        print(f"Achieved rates: T1={best_match['tier1_rate']:.1%}, T2={best_match['tier2_rate']:.1%}, T3={best_match['tier3_rate']:.1%}")
        print(f"Deviation score: {best_score:.3f}")
        
        # Compare with paper values
        print(f"\nComparison with original hardcoded thresholds:")
        original = self.intervention_results[self.intervention_results['threshold_set'] == 'original_hardcoded'].iloc[0]
        print(f"Original rates: T1={original['tier1_rate']:.1%}, T2={original['tier2_rate']:.1%}, T3={original['tier3_rate']:.1%}")
        print(f"Issue: All samples trigger interventions due to high P-CSI scores")
        
        return best_match
        
def main():
    """Main analysis function."""
    print("REFINED THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 60)
    
    # Initialize analyzer with a trained multimodal model
    model_path = "results/models/Full LSTM-TCN (Multimodal)_fold1.pth"
    analyzer = RefinedThresholdAnalyzer(model_path)
    
    # Load and analyze data
    analyzer.load_and_analyze_data()
    
    # Generate data-driven thresholds
    threshold_sets = analyzer.generate_data_driven_thresholds()
    
    # Analyze intervention frequencies
    results_df = analyzer.analyze_intervention_frequencies()
    
    # Create visualizations
    analyzer.create_figure_7_style_plot()
    analyzer.create_comprehensive_analysis_plots()
    
    # Get recommendations
    optimal_thresholds = analyzer.recommend_optimal_thresholds()
    
    print(f"\nAnalysis complete! Results saved to:")
    print(f"  - results/threshold_sensitivity_fig7_style.png")
    print(f"  - results/comprehensive_threshold_analysis.png")
    
    return analyzer, results_df, optimal_thresholds

if __name__ == "__main__":
    analyzer, results_df, optimal_thresholds = main()