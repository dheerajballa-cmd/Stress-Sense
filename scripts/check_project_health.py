import sys
import traceback
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
print(f"Project root: {ROOT}")
sys.path.insert(0, str(ROOT))

modules = [
    'src.sensing.mqtt_ingest',
    'src.sensing.mqtt_adapter',
    'src.sensing.preprocessing',
    'src.sensing.feature_extraction',
    'src.modeling.train',
    'src.modeling.lstm_tcn',
    'src.modeling.optuna_cli',
    'src.federated.client',
    'src.federated.server',
    'scripts.checkpoint_server',
    'scripts.stream_infer_and_train'
]

results = {}
for mod in modules:
    try:
        m = import_module(mod)
        results[mod] = ('ok', None)
    except Exception as e:
        tb = traceback.format_exc()
        results[mod] = ('error', tb)

print('\nImport results:')
for mod, (status, info) in results.items():
    print(f"- {mod}: {status}")
    if status == 'error':
        print('  ', info.splitlines()[-1])

# Smoke-run lightweight components that don't need external services
print('\nRunning lightweight smoke checks...')
# 1) MQTTAdapter windowing
try:
    from src.sensing.mqtt_adapter import MQTTAdapter
    adapter = MQTTAdapter()
    msgs = []
    for i in range(7):
        msgs.append({'subject_id': 's1', 'seq_pos': i, 'GSR': float(i), 'BPM': 60 + i, 'Body_Temp_C': 36.0 + 0.1 * i, 'Stress': 'Normal' if i < 4 else 'High'})
    gen = adapter.process_messages(msgs)
    out = list(gen)
    print('MQTTAdapter smoke: produced', len(out) and out[0][0].shape or 0)
except Exception:
    print('MQTTAdapter smoke: FAILED')
    print(traceback.format_exc())

# 2) Train grid_search quick run
try:
    import numpy as np
    from src.modeling.train import train_with_grid_search
    X_train = np.random.randn(10, 5, 3)
    y_train = np.random.randint(0, 4, size=(10,))
    X_val = np.random.randn(4, 5, 3)
    y_val = np.random.randint(0, 4, size=(4,))
    grid = {'lr':[1e-3], 'batch_size':[4], 'lstm_hidden':[16], 'tcn_preset':['small']}
    m, h, p = train_with_grid_search(X_train, y_train, X_val, y_val, input_dim=3, grid=grid, epochs=1, patience=1)
    print('Grid search smoke: OK, history keys:', list(h.keys()))
except Exception:
    print('Grid search smoke: FAILED')
    print(traceback.format_exc())

# 3) Federated client quick instantiate + fit
try:
    import numpy as np
    import torch
    from src.modeling.lstm_tcn import HybridLSTMTCN
    from src.federated.client import StressClient
    X1 = np.random.randn(8,5,3).astype(float)
    y1 = np.random.randint(0,4,size=(8,))
    model = HybridLSTMTCN(input_dim=3, tcn_channels=[16,16], lstm_hidden=16)
    client = StressClient(model, X1, y1, X1[:2], y1[:2], batch_size=4, dp=False)
    params = client.get_parameters({})
    p, n, meta = client.fit(params, {'local_epochs':1})
    print('Federated client smoke: OK, returned', type(p), n, meta)
except Exception:
    print('Federated client smoke: FAILED')
    print(traceback.format_exc())

print('\nDone health check.')
