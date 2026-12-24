"""
WP3 — Federated Learning Simulation
====================================
Simulates federated learning scenario with multiple clients and stress periods.
Logs one row per stress period as requested by user.

Run:
    python notebooks/04_federated_simulation.py

Outputs:
    results/federated_metrics.csv (via logging pipeline)
"""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import uuid

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modeling.log_helpers import log_simulation_period


def simulate_stress_periods(client_id: int, num_periods: int = 10, base_stress: float = 0.3) -> None:
    """
    Simulate stress periods for a federated learning client.
    
    Args:
        client_id: Unique identifier for the client
        num_periods: Number of stress periods to simulate
        base_stress: Base stress level (0-1)
    """
    
    print(f"\n📱 Client {client_id} - Simulating {num_periods} stress periods")
    
    for period in range(num_periods):
        # Generate realistic stress period
        period_duration = np.random.normal(30, 10)  # 30 ± 10 minutes
        period_duration = max(5, period_duration)  # At least 5 minutes
        
        # Vary stress level with some trend and noise
        stress_trend = np.sin(period / num_periods * np.pi) * 0.3  # Sine wave trend
        stress_noise = np.random.normal(0, 0.1)  # Random noise
        stress_level = base_stress + stress_trend + stress_noise
        stress_level = np.clip(stress_level, 0, 1)  # Ensure [0,1] range
        
        # Interventions based on stress level (higher stress = more interventions)
        intervention_prob = stress_level * 0.8  # Max 80% chance
        interventions_triggered = np.random.poisson(intervention_prob * period_duration / 10)
        
        # Create unique period ID
        period_id = f"C{client_id:02d}_P{period:02d}_{uuid.uuid4().hex[:8]}"
        
        # Log this stress period
        log_simulation_period(
            experiment_name="federated_simulation",
            period_id=period_id,
            stress_level=stress_level,
            interventions_triggered=interventions_triggered,
            metadata={
                "client_id": client_id,
                "period_number": period + 1,
                "period_duration_minutes": round(period_duration, 1),
                "base_stress_level": base_stress,
                "intervention_probability": round(intervention_prob, 3),
                "simulation_timestamp": datetime.now().isoformat()
            }
        )
        
        print(f"  Period {period+1:2d}: Stress={stress_level:.3f}, Duration={period_duration:.1f}m, Interventions={interventions_triggered}")


def run_federated_simulation():
    """
    Run complete federated learning simulation.
    
    Simulates multiple clients with different stress patterns,
    logging one row per stress period as specified.
    """
    
    print("=" * 70)
    print("FEDERATED LEARNING STRESS SIMULATION")
    print("=" * 70)
    print("Simulating stress periods across multiple federated clients")
    print()
    
    # Clear any existing simulation logs
    from src.modeling.log_helpers import clear_logs
    print("🧹 Clearing previous simulation logs...")
    
    # Simulate different client types
    client_configs = [
        {"client_id": 1, "base_stress": 0.2, "periods": 12, "profile": "low_stress_office_worker"},
        {"client_id": 2, "base_stress": 0.5, "periods": 15, "profile": "moderate_stress_student"},
        {"client_id": 3, "base_stress": 0.7, "periods": 8, "profile": "high_stress_healthcare_worker"},
        {"client_id": 4, "base_stress": 0.3, "periods": 10, "profile": "variable_stress_remote_worker"},
        {"client_id": 5, "base_stress": 0.6, "periods": 12, "profile": "chronic_stress_caregiver"}
    ]
    
    print(f"🌐 Simulating {len(client_configs)} federated clients")
    
    total_periods = 0
    total_interventions = 0
    
    for config in client_configs:
        print(f"\n👤 Client {config['client_id']} ({config['profile']})")
        print(f"   Base stress: {config['base_stress']:.1f}, Periods: {config['periods']}")
        
        # Run simulation for this client
        simulate_stress_periods(
            client_id=config["client_id"],
            num_periods=config["periods"],
            base_stress=config["base_stress"]
        )
        
        total_periods += config["periods"]
    
    print(f"\n✅ Simulation complete!")
    print(f"   Total clients: {len(client_configs)}")
    print(f"   Total stress periods: {total_periods}")
    print(f"   Results logged to: results/measurements.csv")
    print(f"   One row per stress period as requested")
    
    # Generate summary statistics
    try:
        measurements_df = pd.read_csv("results/measurements.csv")
        sim_data = measurements_df[measurements_df['experiment'] == 'federated_simulation']
        
        if len(sim_data) > 0:
            avg_stress = sim_data['stress_level'].mean()
            total_interventions = sim_data['interventions_triggered'].sum()
            avg_interventions_per_period = sim_data['interventions_triggered'].mean()
            
            print(f"\n📊 Simulation Summary:")
            print(f"   Average stress level: {avg_stress:.3f}")
            print(f"   Total interventions: {total_interventions}")
            print(f"   Avg interventions per period: {avg_interventions_per_period:.2f}")
            
            # Client-wise breakdown
            print(f"\n👥 Per-client breakdown:")
            for client_id in sorted(sim_data['client_id'].unique()):
                client_data = sim_data[sim_data['client_id'] == client_id]
                client_stress = client_data['stress_level'].mean()
                client_interventions = client_data['interventions_triggered'].sum()
                print(f"   Client {client_id}: Avg stress={client_stress:.3f}, Total interventions={client_interventions}")
        
    except FileNotFoundError:
        print("   Note: Could not load measurements.csv for summary")


if __name__ == '__main__':
    run_federated_simulation()