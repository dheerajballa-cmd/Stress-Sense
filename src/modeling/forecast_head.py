"""
Module B — Forecast Heads
=========================================================
Dual output heads for the hybrid architecture:
  Head 1: Trajectory Class (4 classes)
  Head 2: Forecast Probability (Binary: will stress escalate?)
"""

import torch
import torch.nn as nn

class DualOutputHead(nn.Module):
    def __init__(self, hidden_dim: int, num_classes: int = 4):
        super().__init__()
        
        # Head 1: Trajectory Class (Stable-Low, Escalating, Plateaued-High, Recovering)
        self.class_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        # Head 2: Forecast Probability (Will high-stress be reached in 10-15 mins?)
        self.forecast_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(self, features: torch.Tensor):
        """
        Args:
            features: (batch, hidden_dim) — Fused representations
        Returns:
            class_logits : (batch, num_classes)
            forecast_prob: (batch, 1)
        """
        class_logits = self.class_head(features)
        forecast_prob = self.forecast_head(features)
        return class_logits, forecast_prob
