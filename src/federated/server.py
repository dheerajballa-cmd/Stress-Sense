"""
Module C — Federated Server
=========================================================
Configures the global Flower server and aggregation strategies.
Implements FedAvg (and FedProx functionality if needed) 
for aggregating client parameters while respecting privacy.
"""

import flwr as fl
from typing import Dict, List, Optional, Tuple
from flwr.server.strategy import FedAvg

def get_strategy(num_clients: int, fraction_fit: float = 1.0, fraction_evaluate: float = 1.0):
    """
    Returns the FedAvg strategy configured for the simulation.
    """
    
    # Custom metric aggregation for the server
    def aggregate_metrics(metrics: List[Tuple[int, Dict[str, float]]]) -> Dict[str, float]:
        if not metrics:
            return {}
        
        # Calculate weighted average for accuracy
        total_examples = sum([num_examples for num_examples, _ in metrics])
        
        weighted_acc = sum([num_examples * m.get("accuracy", 0.0) for num_examples, m in metrics]) / total_examples
        
        # Track epsilon if DP is used
        epsilons = [m.get("epsilon", 0.0) for _, m in metrics if "epsilon" in m]
        avg_epsilon = sum(epsilons) / len(epsilons) if epsilons else 0.0
        
        return {
            "accuracy": weighted_acc,
            "epsilon": avg_epsilon
        }

    strategy = FedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_evaluate,
        min_fit_clients=int(num_clients * fraction_fit),
        min_evaluate_clients=int(num_clients * fraction_evaluate),
        min_available_clients=num_clients,
        evaluate_metrics_aggregation_fn=aggregate_metrics,
    )
    
    return strategy
