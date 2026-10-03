"""
Optuna CLI wrapper for running hyperparameter sweeps.

Provides a small command-line entrypoint that calls train_with_optuna defined in train.py.
"""

import argparse

from src.modeling.train import train_with_optuna


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-trials', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--input-dim', type=int, required=True)
    parser.add_argument('--save-path', type=str, default='results/best_model_optuna.pth')
    args = parser.parse_args()

    # Example placeholders for dataset loading. Users should replace with real dataset path or generator.
    import numpy as np
    X_train = np.random.randn(50, 5, args.input_dim)
    y_train = np.random.randint(0, 4, size=(50,))
    X_val = np.random.randn(10, 5, args.input_dim)
    y_val = np.random.randint(0, 4, size=(10,))

    best_model, history, study = train_with_optuna(X_train, y_train, X_val, y_val, input_dim=args.input_dim, n_trials=args.n_trials, save_path=args.save_path, epochs=args.epochs)

    print('Best trial: ', study.best_trial)


if __name__ == '__main__':
    main()
