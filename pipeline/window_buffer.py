"""
Window Buffer Module
====================
Accumulates incoming records into fixed-size windows with sliding step.

Window configuration (matching training):
- Window size: 5 records
- Step size: 2 records (overlapping windows)
- Each new record triggers a check for complete windows

Usage:
    from pipeline.window_buffer import WindowBuffer
    
    buffer = WindowBuffer(window_size=5, step=2)
    
    for record in records:
        windows = buffer.add_record(record)
        for window in windows:
            # Process each complete window
            features = extract_features(window)
"""

from typing import List, Dict, Any, Optional
from collections import deque


class WindowBuffer:
    """
    Accumulates records into sliding windows.
    
    Windows are emitted when complete, with configurable overlap.
    """
    
    def __init__(self, window_size: int = 5, step: int = 2):
        """
        Initialize window buffer.
        
        Args:
            window_size: Number of records per window (default: 5)
            step: Step size between windows (default: 2)
                 - step=1: Every record creates a new window (maximum overlap)
                 - step=window_size: No overlap (adjacent windows)
                 - step=2: 60% overlap (3 records shared)
        """
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        if step > window_size:
            raise ValueError(f"step ({step}) cannot exceed window_size ({window_size})")
        
        self.window_size = window_size
        self.step = step
        
        # Ring buffer for records
        self.buffer: deque = deque(maxlen=window_size)
        
        # Track last emitted window position
        self.records_since_last_window = 0
        self.total_records = 0
        self.windows_emitted = 0
    
    def add_record(self, record: Dict[str, Any]) -> List[List[Dict[str, Any]]]:
        """
        Add a new record and return any complete windows.
        
        Args:
            record: Dictionary with sensor data (GSR, BPM, RR_interval, skin_temp, etc.)
            
        Returns:
            List of complete windows (may be empty, or contain multiple windows)
            Each window is a list of `window_size` records
        """
        # Add record to buffer
        self.buffer.append(record)
        self.total_records += 1
        self.records_since_last_window += 1
        
        # Check if we have enough records for a window
        if len(self.buffer) < self.window_size:
            # Not enough records yet
            return []
        
        # Check if we should emit a window based on step size
        if self.records_since_last_window < self.step:
            # Haven't moved far enough for next window
            return []
        
        # Emit window(s)
        windows = []
        
        # Emit window when we've taken enough steps
        if len(self.buffer) == self.window_size:
            window = list(self.buffer)
            windows.append(window)
            
            self.windows_emitted += 1
            self.records_since_last_window = 0
        
        return windows
    
    def get_current_buffer(self) -> List[Dict[str, Any]]:
        """
        Get current buffer contents (may be incomplete).
        
        Returns:
            List of records currently in buffer
        """
        return list(self.buffer)
    
    def get_buffer_size(self) -> int:
        """Get number of records currently in buffer."""
        return len(self.buffer)
    
    def is_ready(self) -> bool:
        """
        Check if buffer has enough records for at least one window.
        
        Returns:
            True if buffer contains >= window_size records
        """
        return len(self.buffer) >= self.window_size
    
    def reset(self):
        """Clear buffer and reset counters."""
        self.buffer.clear()
        self.records_since_last_window = 0
        self.total_records = 0
        self.windows_emitted = 0
    
    def get_stats(self) -> Dict[str, int]:
        """
        Get buffer statistics.
        
        Returns:
            Dictionary with buffer state information
        """
        return {
            'window_size': self.window_size,
            'step': self.step,
            'buffer_size': len(self.buffer),
            'total_records': self.total_records,
            'windows_emitted': self.windows_emitted,
            'records_since_last_window': self.records_since_last_window,
            'is_ready': self.is_ready()
        }


class MultiSubjectWindowBuffer:
    """
    Maintains separate window buffers for multiple subjects.
    
    Useful when processing data from multiple subjects in a single stream.
    """
    
    def __init__(self, window_size: int = 5, step: int = 2):
        """
        Initialize multi-subject window buffer.
        
        Args:
            window_size: Number of records per window
            step: Step size between windows
        """
        self.window_size = window_size
        self.step = step
        self.buffers: Dict[str, WindowBuffer] = {}
    
    def add_record(self, record: Dict[str, Any], 
                   subject_id: Optional[str] = None) -> List[List[Dict[str, Any]]]:
        """
        Add a record for a specific subject.
        
        Args:
            record: Sensor data record
            subject_id: Subject identifier (extracted from record if not provided)
            
        Returns:
            List of complete windows for this subject
        """
        # Extract subject ID if not provided
        if subject_id is None:
            subject_id = record.get('subject_id', 'unknown')
        
        # Create buffer for this subject if it doesn't exist
        if subject_id not in self.buffers:
            self.buffers[subject_id] = WindowBuffer(
                window_size=self.window_size,
                step=self.step
            )
        
        # Add record to subject's buffer
        return self.buffers[subject_id].add_record(record)
    
    def get_buffer(self, subject_id: str) -> Optional[WindowBuffer]:
        """Get buffer for specific subject."""
        return self.buffers.get(subject_id)
    
    def get_all_stats(self) -> Dict[str, Dict[str, int]]:
        """Get statistics for all subject buffers."""
        return {
            subject_id: buffer.get_stats()
            for subject_id, buffer in self.buffers.items()
        }
    
    def reset(self, subject_id: Optional[str] = None):
        """
        Reset buffer(s).
        
        Args:
            subject_id: If provided, reset only this subject's buffer.
                       If None, reset all buffers.
        """
        if subject_id is not None:
            if subject_id in self.buffers:
                self.buffers[subject_id].reset()
        else:
            for buffer in self.buffers.values():
                buffer.reset()


def validate_window_integrity(window: List[Dict[str, Any]]) -> bool:
    """
    Validate that a window contains complete, consistent records.
    
    Checks:
    - All records present
    - Required fields exist
    - Timestamps are monotonically increasing
    - Subject ID is consistent
    
    Args:
        window: List of records
        
    Returns:
        True if window is valid, False otherwise
    """
    if not window or len(window) == 0:
        return False
    
    # Required fields
    required_fields = ['timestamp_ms', 'subject_id', 'GSR', 'BPM', 
                      'RR_interval', 'skin_temp']
    
    # Check all records have required fields
    for record in window:
        if not all(field in record for field in required_fields):
            return False
    
    # Check timestamps are increasing
    timestamps = [record['timestamp_ms'] for record in window]
    if timestamps != sorted(timestamps):
        return False
    
    # Check subject ID is consistent
    subject_ids = {record['subject_id'] for record in window}
    if len(subject_ids) > 1:
        return False
    
    return True


if __name__ == '__main__':
    # Demo usage
    print("Window Buffer Demo")
    print("=" * 60)
    
    # Create buffer with window_size=5, step=2
    buffer = WindowBuffer(window_size=5, step=2)
    
    print(f"Configuration:")
    print(f"  Window size: {buffer.window_size}")
    print(f"  Step size: {buffer.step}")
    print(f"  Overlap: {buffer.window_size - buffer.step} records")
    print()
    
    # Simulate incoming records
    for i in range(12):
        record = {
            'timestamp_ms': i * 15000,  # 15 second intervals
            'subject_id': 'S01',
            'GSR': 5.0 + i * 0.5,
            'BPM': 70 + i * 2,
            'RR_interval': 850 - i * 10,
            'skin_temp': 32.5 + i * 0.1
        }
        
        windows = buffer.add_record(record)
        
        stats = buffer.get_stats()
        print(f"Record {i+1:2d}: Buffer={stats['buffer_size']}, " +
              f"Windows emitted={len(windows)}, " +
              f"Total windows={stats['windows_emitted']}")
        
        for j, window in enumerate(windows):
            print(f"  Window {stats['windows_emitted'] - len(windows) + j + 1}: " +
                  f"Records {window[0]['timestamp_ms']//15000} to {window[-1]['timestamp_ms']//15000}")
    
    print()
    print("=" * 60)
    print("Multi-Subject Buffer Demo")
    print("=" * 60)
    
    multi_buffer = MultiSubjectWindowBuffer(window_size=5, step=2)
    
    # Simulate records from two subjects
    for i in range(8):
        # Subject 1
        record_s1 = {
            'timestamp_ms': i * 15000,
            'subject_id': 'S01',
            'GSR': 5.0 + i * 0.3,
            'BPM': 70 + i,
            'RR_interval': 850,
            'skin_temp': 32.5
        }
        
        # Subject 2
        record_s2 = {
            'timestamp_ms': i * 15000,
            'subject_id': 'S02',
            'GSR': 6.0 + i * 0.4,
            'BPM': 75 + i,
            'RR_interval': 800,
            'skin_temp': 33.0
        }
        
        windows_s1 = multi_buffer.add_record(record_s1)
        windows_s2 = multi_buffer.add_record(record_s2)
        
        if windows_s1 or windows_s2:
            print(f"\nRecord {i+1}:")
            if windows_s1:
                print(f"  S01: {len(windows_s1)} window(s) emitted")
            if windows_s2:
                print(f"  S02: {len(windows_s2)} window(s) emitted")
    
    print(f"\nFinal stats:")
    for subject_id, stats in multi_buffer.get_all_stats().items():
        print(f"  {subject_id}: {stats['windows_emitted']} windows total")
