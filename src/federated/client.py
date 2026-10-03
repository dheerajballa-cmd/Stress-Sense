"""
Module C — Federated Client
=========================================================
Implements the local client for Federated Learning using Flower.
Each client corresponds to a single subject's local data.
Applies Opacus for Differential Privacy during local fine-tuning.
"""

import warnings
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from collections import OrderedDict
import flwr as fl
from opacus import PrivacyEngine

# For optional remote checkpoint fetching
import requests
import io
import os
import tempfile

warnings.filterwarnings('ignore')

class StressClient(fl.client.NumPyClient):
    def __init__(self, model, X_train, y_train, X_val, y_val, batch_size=16, lr=1e-3, dp=False, global_model_url: str = None):
        """Federated client.

        global_model_url: optional URL (http/https) to fetch initial global checkpoint if the
        server does not provide parameters in the first round. If provided, the client will
        attempt to download and load the checkpoint when needed.
        """
        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.lr = lr
        self.dp = dp
        self.global_model_url = global_model_url
        
        # Create DataLoaders
        train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                 torch.tensor(y_train, dtype=torch.long))
        val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                               torch.tensor(y_val, dtype=torch.long))
        
        # drop_last=True for Opacus compatibility with small datasets
        self.train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        self.val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        
        # Setup loss
        self.criterion_class = nn.CrossEntropyLoss()
        self.criterion_forecast = nn.BCELoss()
        
        self.privacy_engine = None
        if self.dp and len(self.train_loader) > 0:
            from opacus.validators import ModuleValidator
            self.model = ModuleValidator.fix(self.model)
            
        # Initialize optimizer AFTER model fix
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
            
        if self.dp and len(self.train_loader) > 0:
            self.privacy_engine = PrivacyEngine()
            self.model, self.optimizer, self.train_loader = self.privacy_engine.make_private(
                module=self.model,
                optimizer=self.optimizer,
                data_loader=self.train_loader,
                noise_multiplier=1.0,
                max_grad_norm=1.0,
            )

    def _load_checkpoint_from_url(self, url: str):
        """Download a .pth checkpoint from an http(s) URL and return a state_dict.
        Returns None on failure.
        """
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            buf = io.BytesIO(resp.content)
            # Load into CPU then return
            state = torch.load(buf, map_location='cpu')
            # If the checkpoint is a dict with 'state_dict' key, normalize
            if isinstance(state, dict) and 'state_dict' in state:
                return state['state_dict']
            return state
        except Exception:
            return None

    def get_parameters(self, config):
        # Handle DP model wrappers
        if self.dp:
            return [val.cpu().numpy() for _, val in self.model._module.state_dict().items()]
        else:
            return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        # If server did not provide parameters (None or empty), try to load a checkpoint
        if not parameters:
            if self.global_model_url:
                state = self._load_checkpoint_from_url(self.global_model_url)
                if state is None:
                    # Nothing to load, keep current initialization
                    return
                # Convert loaded state (may be tensors already)
                state_dict = {}
                for k, v in state.items():
                    state_dict[k] = v if isinstance(v, torch.Tensor) else torch.tensor(v)
                if self.dp:
                    try:
                        self.model._module.load_state_dict(state_dict, strict=False)
                    except Exception:
                        # best-effort: ignore strict mismatches
                        self.model._module.load_state_dict(state_dict, strict=False)
                else:
                    try:
                        self.model.load_state_dict(state_dict, strict=False)
                    except Exception:
                        self.model.load_state_dict(state_dict, strict=False)
                return
            else:
                # No parameters and no fallback URL provided
                return

        # Normal path: parameters provided by server (list of numpy arrays)
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        if self.dp:
            self.model._module.load_state_dict(state_dict, strict=False)
        else:
            self.model.load_state_dict(state_dict, strict=False)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        
        epochs = config.get("local_epochs", 1)
        self.model.train()
        
        for epoch in range(epochs):
            for batch_X, batch_y in self.train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                batch_y_forecast = (batch_y >= 2).float().unsqueeze(1)
                
                self.optimizer.zero_grad()
                
                # Handling for Opacus GradSampleModule vs normal Module
                class_logits, forecast_prob, _ = self.model(batch_X)
                
                loss_class = self.criterion_class(class_logits, batch_y)
                loss_forecast = self.criterion_forecast(forecast_prob, batch_y_forecast)
                loss = loss_class + 0.5 * loss_forecast
                
                loss.backward()
                self.optimizer.step()
                
        epsilon = 0.0
        if self.dp and len(self.train_loader) > 0:
            epsilon = self.privacy_engine.get_epsilon(delta=1e-5)
            
        return self.get_parameters(config={}), len(self.train_loader.dataset), {"epsilon": epsilon}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        loss = 0.0
        correct = 0
        total = 0
        
        if len(self.val_loader.dataset) == 0:
            return float(loss), total, {"accuracy": 0.0}
            
        with torch.no_grad():
            for batch_X, batch_y in self.val_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                batch_y_forecast = (batch_y >= 2).float().unsqueeze(1)
                
                class_logits, forecast_prob, _ = self.model(batch_X)
                loss_class = self.criterion_class(class_logits, batch_y)
                loss_forecast = self.criterion_forecast(forecast_prob, batch_y_forecast)
                
                batch_loss = loss_class + 0.5 * loss_forecast
                loss += batch_loss.item() * batch_X.size(0)
                
                preds = torch.argmax(class_logits, dim=1)
                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)
                
        loss /= total
        accuracy = correct / total
        
        return float(loss), total, {"accuracy": accuracy}
