"""
Module B — Hybrid LSTM-TCN Architecture
=========================================================
Combines Temporal Convolutional Networks (TCN) for short-range pattern detection
with Long Short-Term Memory (LSTM) networks for long-range escalation trends.
"""

import torch
import torch.nn as nn
from .attention import SelfAttentionFusion
from .forecast_head import DualOutputHead

class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super().__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class HybridLSTMTCN(nn.Module):
    def __init__(self, 
                 input_dim: int, 
                 tcn_channels: list, 
                 lstm_hidden: int = 128, 
                 lstm_layers: int = 2, 
                 num_classes: int = 4, 
                 dropout: float = 0.4):
        super().__init__()
        
        # TCN Branch expects input shape: (batch_size, input_dim, seq_len)
        self.tcn = TemporalConvNet(input_dim, tcn_channels, kernel_size=3, dropout=dropout)
        
        # LSTM Branch expects input shape: (batch_size, seq_len, input_dim)
        self.lstm = nn.LSTM(input_dim, lstm_hidden, num_layers=lstm_layers, 
                            batch_first=True, bidirectional=True, dropout=dropout if lstm_layers > 1 else 0)
        
        # TCN outputs tcn_channels[-1] features, LSTM (bidirectional) outputs lstm_hidden * 2
        tcn_out_dim = tcn_channels[-1]
        lstm_out_dim = lstm_hidden * 2
        
        # To fuse them properly with self-attention, we project them to the same hidden_dim
        self.hidden_dim = max(tcn_out_dim, lstm_out_dim)
        
        self.tcn_proj = nn.Linear(tcn_out_dim, self.hidden_dim)
        self.lstm_proj = nn.Linear(lstm_out_dim, self.hidden_dim)
        
        # LayerNorm stabilizes training when multimodal features have different scales
        self.tcn_norm = nn.LayerNorm(self.hidden_dim)
        self.lstm_norm = nn.LayerNorm(self.hidden_dim)
        
        # Self-Attention Fusion
        self.attention_fusion = SelfAttentionFusion(self.hidden_dim)
        
        # Dual Output Heads
        self.heads = DualOutputHead(self.hidden_dim, num_classes)
        
    def forward(self, x: torch.Tensor):
        """
        Args:
            x: Input sequences (batch_size, seq_len, input_dim)
        Returns:
            class_logits, forecast_prob, attn_weights
        """
        # --- TCN Branch ---
        # TCN expects (batch, channels, length)
        x_tcn = x.transpose(1, 2)
        tcn_out = self.tcn(x_tcn)  # (batch, channels, length)
        # Use LAST timestep instead of global avg pooling to preserve temporal spikes
        tcn_out = tcn_out[:, :, -1]  # (batch, channels)
        tcn_feats = self.tcn_norm(self.tcn_proj(tcn_out))  # (batch, hidden_dim)
        
        # --- LSTM Branch ---
        lstm_out, (hn, cn) = self.lstm(x)
        # Get the final hidden state from both directions
        # hn shape: (num_layers * num_directions, batch, hidden_size)
        lstm_feats = torch.cat([hn[-2], hn[-1]], dim=1) # (batch, hidden_size * 2)
        lstm_feats = self.lstm_norm(self.lstm_proj(lstm_feats))  # (batch, hidden_dim)
        
        # --- Fusion ---
        fused_feats, attn_weights = self.attention_fusion(tcn_feats, lstm_feats)
        
        # --- Heads ---
        class_logits, forecast_prob = self.heads(fused_feats)
        
        return class_logits, forecast_prob, attn_weights
