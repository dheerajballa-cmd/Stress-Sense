"""
Sequence Buffer Module
======================
Collects feature vectors into sequences for model input.

The model expects sequences of shape (1, 10, 22):
- Batch size: 1 (single sequence)
- Sequence length: 10 (last 10 windows)
- Features: 22 (feature vector dimensionality)

Usage:
    from pipeline.sequence_buffer import SequenceBuffer
    
    buffer = SequenceBuffer(sequence_length=10, num_features=22)
    
    for feature_vector in features:
        sequence, is_ready = buffer.add_features(feature_vector)
        if is_ready:
            # Pass sequence to model
            predictions = model(sequence)
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from collections import deque


class SequenceBuffer:
    """
    Maintains a rolling buffer of feature vectors for sequence creation.
    
    Accumulates feature vectors until a complete sequence is available,
    then returns tensor of shape (1, sequence_length, num_features).
    """
    
    def __init__(self, sequence_length: int = 10, num_features: int = 22):
        """
        Initialize sequence buffer.
        
        Args:
            sequence_length: Number of feature vectors per sequence (default: 10)
            num_features: Dimensionality of each feature vector (default: 22)
        """
        if sequence_length < 1:
            raise ValueError(f"sequence_length must be >= 1, got {sequence_length}")
        if num_features < 1:
            raise ValueError(f"num_features must be >= 1, got {num_features}")
        
        self.sequence_length = sequence_length
        self.num_features = num_features
        
        # Ring buffer for feature vectors
        self.buffer: deque = deque(maxlen=sequence_length)
        
        # Counters
        self.vectors_added = 0
        self.sequences_created = 0
    
    def add_features(self, features: Dict[str, float]) -> Tuple[Optional[np.ndarray], bool]:
        """
        Add a feature vector and return sequence if ready.
        
        Args:
            features: Dictionary with 22 features (from FeatureExtractor)
            
        Returns:
            Tuple of (sequence, is_ready):
            - sequence: np.ndarray of shape (1, sequence_length, num_features) or None
            - is_ready: True if sequence is complete (>= sequence_length vectors)
        """
        # Convert features dict to array
        if isinstance(features, dict):
            # Assume features are in a standard order
            feature_array = np.array(list(features.values()), dtype=np.float32)
        else:
            # Already an array
            feature_array = np.array(features, dtype=np.float32)
        
        if len(feature_array) != self.num_features:
            raise ValueError(f"Expected {self.num_features} features, got {len(feature_array)}")
        
        # Add to buffer
        self.buffer.append(feature_array)
        self.vectors_added += 1
        
        # Check if sequence is ready
        if len(self.buffer) < self.sequence_length:
            # Not enough vectors yet - return zero-padded sequence with flag
            sequence = self._create_padded_sequence()
            return sequence, False
        
        # Create sequence from buffer
        sequence = self._create_sequence()
        self.sequences_created += 1
        
        return sequence, True
    
    def _create_sequence(self) -> np.ndarray:
        """
        Create sequence tensor from current buffer.
        
        Returns:
            Array of shape (1, sequence_length, num_features)
        """
        # Stack feature vectors
        sequence = np.stack(list(self.buffer), axis=0)  # (sequence_length, num_features)
        
        # Add batch dimension
        sequence = np.expand_dims(sequence, axis=0)  # (1, sequence_length, num_features)
        
        return sequence.astype(np.float32)
    
    def _create_padded_sequence(self) -> np.ndarray:
        """
        Create zero-padded sequence when buffer is incomplete.
        
        Pads with zeros at the beginning to reach sequence_length.
        
        Returns:
            Array of shape (1, sequence_length, num_features)
        """
        current_length = len(self.buffer)
        pad_length = self.sequence_length - current_length
        
        # Create padding
        padding = np.zeros((pad_length, self.num_features), dtype=np.float32)
        
        # Stack with current buffer
        if current_length > 0:
            current_vectors = np.stack(list(self.buffer), axis=0)
            sequence = np.vstack([padding, current_vectors])
        else:
            sequence = padding
        
        # Add batch dimension
        sequence = np.expand_dims(sequence, axis=0)  # (1, sequence_length, num_features)
        
        return sequence
    
    def is_ready(self) -> bool:
        """
        Check if buffer has enough vectors for a complete sequence.
        
        Returns:
            True if buffer contains >= sequence_length vectors
        """
        return len(self.buffer) >= self.sequence_length
    
    def get_buffer_size(self) -> int:
        """Get number of feature vectors currently in buffer."""
        return len(self.buffer)
    
    def get_current_sequence(self) -> np.ndarray:
        """
        Get current sequence (may be padded if incomplete).
        
        Returns:
            Array of shape (1, sequence_length, num_features)
        """
        if self.is_ready():
            return self._create_sequence()
        else:
            return self._create_padded_sequence()
    
    def reset(self):
        """Clear buffer and reset counters."""
        self.buffer.clear()
        self.vectors_added = 0
        self.sequences_created = 0
    
    def get_stats(self) -> Dict[str, any]:
        """
        Get buffer statistics.
        
        Returns:
            Dictionary with buffer state information
        """
        return {
            'sequence_length': self.sequence_length,
            'num_features': self.num_features,
            'buffer_size': len(self.buffer),
            'vectors_added': self.vectors_added,
            'sequences_created': self.sequences_created,
            'is_ready': self.is_ready(),
            'completion': len(self.buffer) / self.sequence_length
        }


class PerSubjectSequenceBuffer:
    """
    Maintains separate sequence buffers for multiple subjects.
    
    Useful when processing data from multiple subjects in a single stream.
    """
    
    def __init__(self, sequence_length: int = 10, num_features: int = 22):
        """
        Initialize per-subject sequence buffer.
        
        Args:
            sequence_length: Number of feature vectors per sequence
            num_features: Dimensionality of feature vectors
        """
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.buffers: Dict[str, SequenceBuffer] = {}
    
    def add_features(self, features: Dict[str, float], 
                    subject_id: str) -> Tuple[Optional[np.ndarray], bool]:
        """
        Add features for a specific subject.
        
        Args:
            features: Feature dictionary
            subject_id: Subject identifier
            
        Returns:
            Tuple of (sequence, is_ready) for this subject
        """
        # Create buffer for this subject if it doesn't exist
        if subject_id not in self.buffers:
            self.buffers[subject_id] = SequenceBuffer(
                sequence_length=self.sequence_length,
                num_features=self.num_features
            )
        
        # Add features to subject's buffer
        return self.buffers[subject_id].add_features(features)
    
    def get_buffer(self, subject_id: str) -> Optional[SequenceBuffer]:
        """Get buffer for specific subject."""
        return self.buffers.get(subject_id)
    
    def get_all_stats(self) -> Dict[str, Dict[str, any]]:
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


def validate_sequence_shape(sequence: np.ndarray, 
                           expected_shape: Tuple[int, int, int] = (1, 10, 22)) -> bool:
    """
    Validate that sequence has the expected shape.
    
    Args:
        sequence: Numpy array
        expected_shape: Expected (batch, seq_len, features) shape
        
    Returns:
        True if shape matches, False otherwise
    """
    return sequence.shape == expected_shape


def sequence_to_dict(sequence: np.ndarray, feature_names: List[str]) -> List[Dict[str, float]]:
    """
    Convert sequence tensor back to list of feature dictionaries.
    
    Useful for debugging and visualization.
    
    Args:
        sequence: Array of shape (1, sequence_length, num_features)
        feature_names: List of 22 feature names
        
    Returns:
        List of feature dictionaries (one per time step)
    """
    # Remove batch dimension
    sequence_2d = sequence[0]  # (sequence_length, num_features)
    
    # Convert each time step to dictionary
    result = []
    for time_step in sequence_2d:
        feature_dict = {name: float(value) for name, value in zip(feature_names, time_step)}
        result.append(feature_dict)
    
    return result


if __name__ == '__main__':
    # Demo usage
    print("Sequence Buffer Demo")
    print("=" * 60)
    
    # Create buffer
    buffer = SequenceBuffer(sequence_length=10, num_features=22)
    
    print(f"Configuration:")
    print(f"  Sequence length: {buffer.sequence_length}")
    print(f"  Feature count: {buffer.num_features}")
    print(f"  Expected shape: (1, {buffer.sequence_length}, {buffer.num_features})")
    print()
    
    # Simulate adding feature vectors
    print("Adding feature vectors:")
    for i in range(15):
        # Create dummy feature dict
        features = {f'feature_{j}': float(i * j) for j in range(22)}
        
        sequence, is_ready = buffer.add_features(features)
        stats = buffer.get_stats()
        
        status = "✓ READY" if is_ready else "⏳ Buffering"
        print(f"  Vector {i+1:2d}: Buffer size={stats['buffer_size']:2d}/10, " +
              f"Completion={stats['completion']*100:5.1f}%, {status}")
        
        if is_ready and i in [9, 14]:  # Print at key milestones
            print(f"    Shape: {sequence.shape}")
            print(f"    All finite: {np.all(np.isfinite(sequence))}")
    
    print()
    print("=" * 60)
    print("Multi-Subject Buffer Demo")
    print("=" * 60)
    
    multi_buffer = PerSubjectSequenceBuffer(sequence_length=10, num_features=22)
    
    # Simulate feature vectors from two subjects
    for i in range(12):
        # Subject 1
        features_s1 = {f'feature_{j}': float(i * j + 1.0) for j in range(22)}
        seq_s1, ready_s1 = multi_buffer.add_features(features_s1, 'S01')
        
        # Subject 2
        features_s2 = {f'feature_{j}': float(i * j + 2.0) for j in range(22)}
        seq_s2, ready_s2 = multi_buffer.add_features(features_s2, 'S02')
        
        if ready_s1 or ready_s2:
            print(f"\nVector {i+1}:")
            if ready_s1:
                print(f"  S01: Sequence ready, shape {seq_s1.shape}")
            if ready_s2:
                print(f"  S02: Sequence ready, shape {seq_s2.shape}")
    
    print(f"\nFinal stats:")
    for subject_id, stats in multi_buffer.get_all_stats().items():
        print(f"  {subject_id}: {stats['sequences_created']} sequences, " +
              f"buffer={stats['buffer_size']}/10")
    
    print()
    print("=" * 60)
    print("Validation Demo")
    print("=" * 60)
    
    # Test validation
    good_sequence = np.random.randn(1, 10, 22).astype(np.float32)
    bad_sequence = np.random.randn(1, 8, 22).astype(np.float32)
    
    print(f"Valid sequence (1, 10, 22): {validate_sequence_shape(good_sequence)}")
    print(f"Invalid sequence (1, 8, 22): {validate_sequence_shape(bad_sequence)}")
