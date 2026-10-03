import torch
import numpy as np

from src.federated.client import StressClient


def test_client_set_parameters_no_params():
    # Simple linear model to use as placeholder
    model = torch.nn.Linear(10, 2)

    # Tiny dummy dataset
    X_train = np.random.randn(8, 10).astype(np.float32)
    y_train = np.random.randint(0, 2, size=(8,)).astype(np.int64)
    X_val = np.random.randn(4, 10).astype(np.float32)
    y_val = np.random.randint(0, 2, size=(4,)).astype(np.int64)

    client = StressClient(model, X_train, y_train, X_val, y_val, global_model_url=None)

    # Call set_parameters with None (simulates server not sending params)
    client.set_parameters(None)
    # No exception should be raised and model should remain usable
    params = client.get_parameters({})
    assert isinstance(params, list)
