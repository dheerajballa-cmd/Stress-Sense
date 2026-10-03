import numpy as np
from src.sensing.mqtt_adapter import MQTTAdapter


def test_adapter_splits_windows():
    adapter = MQTTAdapter()
    # Create 7 messages for one subject; WINDOW_SIZE defaults to 5 and STEP_SIZE 2 -> produces 2 windows
    msgs = []
    for i in range(7):
        msgs.append({'subject_id': 's1', 'seq_pos': i, 'GSR': float(i), 'BPM': 60 + i, 'Body_Temp_C': 36.0 + 0.1 * i, 'Stress': 'Normal' if i < 4 else 'High'})

    gen = adapter.process_messages(msgs)
    out = list(gen)
    assert len(out) == 1  # generator yields one batch (with two windows)
    X_batch, y_batch = out[0]
    assert X_batch.shape[0] == 2
    assert X_batch.shape[1] == adapter.seq_len
    assert y_batch.shape[0] == 2
    # Check labels majority mapping
    assert (y_batch == 0).sum() == 1 or (y_batch == 2).sum() >= 1
