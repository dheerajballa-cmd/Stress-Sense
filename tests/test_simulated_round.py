import numpy as np
import torch

from src.modeling.lstm_tcn import HybridLSTMTCN
from src.federated.client import StressClient


def make_dummy_data(n_samples=8, seq_len=5, input_dim=3, n_classes=4):
    X = np.random.randn(n_samples, seq_len, input_dim).astype(np.float32)
    y = np.random.randint(0, n_classes, size=(n_samples,))
    return X, y


def test_simple_federated_aggregation_round():
    # Two clients with small datasets
    input_dim = 3
    model1 = HybridLSTMTCN(input_dim=input_dim, tcn_channels=[16,16], lstm_hidden=16)
    model2 = HybridLSTMTCN(input_dim=input_dim, tcn_channels=[16,16], lstm_hidden=16)

    X1, y1 = make_dummy_data(n_samples=8, seq_len=5, input_dim=input_dim)
    X2, y2 = make_dummy_data(n_samples=6, seq_len=5, input_dim=input_dim)

    client1 = StressClient(model1, X1, y1, X1[:2], y1[:2], batch_size=4, dp=False)
    client2 = StressClient(model2, X2, y2, X2[:2], y2[:2], batch_size=3, dp=False)

    # Initial global parameters (from client1 model)
    init_params = client1.get_parameters({})

    # Each client performs local fit
    p1, n1, _ = client1.fit(init_params, {'local_epochs': 1})
    p2, n2, _ = client2.fit(init_params, {'local_epochs': 1})

    # Aggregate by weighted average of numpy arrays
    def weighted_average(params_list, weights):
        # params_list: list of parameter-list-of-arrays
        agg = []
        for idx in range(len(params_list[0])):
            stacked = np.stack([p[idx] for p in params_list], axis=0)  # shape (num_clients, ...)
            w = np.array(weights).astype(float)
            # Reshape weights to broadcast across parameter dimensions
            reshape = (w.shape[0],) + tuple([1] * (stacked.ndim - 1))
            w_shaped = w.reshape(reshape)
            avg = (stacked * w_shaped).sum(axis=0) / w_shaped.sum()
            agg.append(avg)
        return agg

    import numpy as np
    global_params = weighted_average([p1, p2], [n1, n2])

    # Set global params back and evaluate
    loss1, num1, metrics1 = client1.evaluate(global_params, {})
    loss2, num2, metrics2 = client2.evaluate(global_params, {})

    assert isinstance(loss1, float)
    assert isinstance(loss2, float)
    assert 'accuracy' in metrics1 and 'accuracy' in metrics2
