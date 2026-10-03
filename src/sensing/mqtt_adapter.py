"""
MQTT -> Model input adapter

Converts incoming JSON message dicts into sliding windows of raw signal rows
and yields sequence tensors (N, seq_len, input_dim) plus labels.

This module reuses preprocessing/feature_extraction constants to ensure
windows align with model expectations.
"""

from typing import List, Dict, Iterator, Tuple
import numpy as np
import pandas as pd

from .feature_extraction import WINDOW_SIZE, STEP_SIZE, HRV_METRICS, TEMP_COL
from .preprocessing import ALL_SIGNAL_COLS, LABEL_MAP


class MQTTAdapter:
    def __init__(self, seq_len: int = WINDOW_SIZE, step: int = STEP_SIZE, signal_cols: List[str] = None):
        self.seq_len = seq_len
        self.step = step
        # Default signal columns expected in message payloads. Align with preprocessing.ALL_SIGNAL_COLS
        self.signal_cols = signal_cols or ALL_SIGNAL_COLS
        # Per-subject buffers holding rows (as dicts) sorted by seq_pos
        self.buffers = {}

    def _row_from_message(self, msg: Dict) -> Dict:
        """Normalize incoming JSON message into expected row dict.
        Message must contain at minimum: subject_id, seq_pos, timestamp and signal columns.
        """
        row = {}
        # Copy necessary fields if present
        for col in self.signal_cols:
            # Some HRV metrics might be absent in lightweight devices; fill with 0.0
            row[col] = msg.get(col, 0.0)
        # Metadata
        row['subject_id'] = msg.get('subject_id')
        row['seq_pos'] = int(msg.get('seq_pos', 0))
        row['timestamp'] = msg.get('timestamp')
        # Label may be provided for supervised streaming (rare). Map it to integer if present.
        raw_label = msg.get('Stress') or msg.get('label')
        if raw_label is None:
            row['label'] = None
        else:
            if isinstance(raw_label, int):
                row['label'] = int(raw_label)
            else:
                row['label'] = LABEL_MAP.get(raw_label, None)
        return row

    def process_messages(self, messages: List[Dict]) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Feed raw JSON messages and yield (X_batch, y_batch) pairs.

        X_batch: np.ndarray shape (batch_size, seq_len, input_dim)
        y_batch: np.ndarray shape (batch_size,) integer labels (or -1 if unknown)
        """
        # Append messages into per-subject buffers
        for msg in messages:
            row = self._row_from_message(msg)
            sid = row['subject_id']
            if sid is None:
                # Skip messages missing identity
                continue
            if sid not in self.buffers:
                self.buffers[sid] = []
            # Insert preserving seq_pos order — append then sort for simplicity
            self.buffers[sid].append(row)
            self.buffers[sid].sort(key=lambda r: r.get('seq_pos', 0))

        # Now extract windows from buffers
        windows = []
        labels = []
        for sid, buf in list(self.buffers.items()):
            n = len(buf)
            start = 0
            # Slide to generate non-overlapping windows according to step
            while start + self.seq_len <= n:
                window_rows = buf[start: start + self.seq_len]
                # Build numpy array of signal columns
                X = np.stack([[float(r.get(c, 0.0)) for c in self.signal_cols] for r in window_rows], axis=0)
                # Determine label: majority label in window if available else -1
                lbls = [r.get('label') for r in window_rows if r.get('label') is not None]
                y = int(max(set(lbls), key=lbls.count)) if lbls else -1
                windows.append(X)
                labels.append(y)
                start += self.step
            # Remove consumed rows from buffer to prevent unbounded growth
            # Keep the last (seq_len - 1) rows in case of overlap
            keep_from = max(0, n - (self.seq_len - 1))
            self.buffers[sid] = buf[keep_from:]

        if windows:
            X_batch = np.stack(windows, axis=0)  # (batch, seq_len, input_dim)
            y_batch = np.array(labels, dtype=int)
            yield X_batch, y_batch

    def clear(self):
        self.buffers.clear()


if __name__ == '__main__':
    # Quick local demo
    adapter = MQTTAdapter()
    # Simulate 7 messages for one subject to produce windows of size 5 with step 2 -> 2 windows
    msgs = []
    for i in range(7):
        msgs.append({'subject_id': 'subj1', 'seq_pos': i, 'GSR': 0.1 * i, 'BPM': 60 + i, 'Body_Temp_C': 36.4 + 0.01 * i, 'Stress': 'Normal' if i < 4 else 'High'})
    for X, y in adapter.process_messages(msgs):
        print('X.shape', X.shape, 'y', y)
