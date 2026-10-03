import numpy as np

from src.modeling.train import train_with_grid_search


def test_grid_search_runs_quickly():
    # Create tiny synthetic dataset
    X_train = np.random.randn(10, 5, 3)  # (N, T, features)
    y_train = np.random.randint(0, 4, size=(10,))
    X_val = np.random.randn(4, 5, 3)
    y_val = np.random.randint(0, 4, size=(4,))

    grid = {
        'lr': [1e-3],
        'batch_size': [4],
        'lstm_hidden': [16],
        'tcn_preset': ['small']
    }

    model, history, best_params = train_with_grid_search(X_train, y_train, X_val, y_val, input_dim=3, grid=grid, epochs=1, patience=1)
    # Should return a model and history dict
    assert model is not None
    assert isinstance(history, dict)
    assert best_params is not None
