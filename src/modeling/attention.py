"""
Module B — Self-Attention Fusion Layer
=========================================================
Learned weighting of the TCN (short-range) and LSTM (long-range) 
representations before passing to the output heads.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttentionFusion(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        # We concatenate the final output of TCN and LSTM, so the 
        # combined dimension is hidden_dim * 2
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2)  # 2 weights: one for TCN, one for LSTM
        )
        
    def forward(self, tcn_out: torch.Tensor, lstm_out: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tcn_out : (batch, hidden_dim) — pooled features from TCN branch
            lstm_out: (batch, hidden_dim) — final hidden state from LSTM branch
        Returns:
            fused_out: (batch, hidden_dim) — attention-weighted combination
        """
        # Concatenate along feature dimension -> (batch, hidden_dim * 2)
        combined = torch.cat([tcn_out, lstm_out], dim=-1)
        
        # Calculate attention weights -> (batch, 2)
        attn_weights = F.softmax(self.attention(combined), dim=-1)
        
        # Split weights
        w_tcn = attn_weights[:, 0].unsqueeze(-1)  # (batch, 1)
        w_lstm = attn_weights[:, 1].unsqueeze(-1) # (batch, 1)
        
        # Apply weights and sum
        fused_out = (w_tcn * tcn_out) + (w_lstm * lstm_out)
        return fused_out, attn_weights
