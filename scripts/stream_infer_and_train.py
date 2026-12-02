"""
Example streaming script using MQTTSubscriber + MQTTAdapter.

Demonstrates collecting streaming windows and performing simple online training steps
or inference with the existing HybridLSTMTCN model.

Usage (example):
    python scripts/stream_infer_and_train.py --broker test.mosquitto.org --topic test/stress_sense/#

Note: This demo runs indefinitely until interrupted.
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import argparse
import time
import numpy as np
import torch

from src.sensing.mqtt_ingest import MQTTSubscriber
from src.sensing.mqtt_adapter import MQTTAdapter
from src.modeling.lstm_tcn import HybridLSTMTCN


def online_train_step(model, optimizer, X_batch, y_batch, device):
    model.train()
    X = torch.tensor(X_batch, dtype=torch.float32, device=device)
    y = torch.tensor(y_batch, dtype=torch.long, device=device)
    optimizer.zero_grad()
    logits, forecast_prob, _ = model(X)
    criterion = torch.nn.CrossEntropyLoss()
    loss = criterion(logits, y)
    loss.backward()
    optimizer.step()
    return float(loss.item())


def main(broker, topic, batch_size, input_dim, lr):
    sub = MQTTSubscriber(broker_host=broker, topic=topic)
    adapter = MQTTAdapter()
    sub.start()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HybridLSTMTCN(input_dim=input_dim, tcn_channels=[32,32,32], lstm_hidden=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print('Started streaming. Waiting for batches...')
    try:
        for raw_batch in sub.batch_generator(batch_size=batch_size, timeout=2.0):
            # raw_batch is list of dict messages
            for X_batch, y_batch in adapter.process_messages(raw_batch):
                # y_batch may contain -1 values for unknown labels; only train on known labels
                mask = (y_batch >= 0)
                if mask.any():
                    X_tr = X_batch[mask]
                    y_tr = y_batch[mask]
                    loss = online_train_step(model, optimizer, X_tr, y_tr, device)
                    print(f"Trained on {len(y_tr)} windows - loss {loss:.4f}")
                else:
                    # No labeled data: run inference
                    model.eval()
                    X_inf = torch.tensor(X_batch, dtype=torch.float32, device=device)
                    with torch.no_grad():
                        logits, _, _ = model(X_inf)
                        preds = torch.argmax(torch.softmax(logits, dim=1), dim=1)
                    print(f"Inference on {len(preds)} windows -> {preds.cpu().numpy()}")
    except KeyboardInterrupt:
        print('Interrupted, shutting down...')
    finally:
        sub.stop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--broker', default='test.mosquitto.org')
    parser.add_argument('--topic', default='test/stress_sense/#')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--input-dim', type=int, default= len(__import__('src.sensing.preprocessing', fromlist=['ALL_SIGNAL_COLS']).ALL_SIGNAL_COLS))
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    main(args.broker, args.topic, args.batch_size, args.input_dim, args.lr)
