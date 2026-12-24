"""
Model Inference Module
======================
Loads trained PyTorch model and runs inference on feature sequences.

The model returns:
- stress_class: Argmax of classification head (0 = not stressed, 1 = stressed)
- stress_prob: Softmax probability of stress class
- forecast_prob: Sigmoid output of forecast head (p̂_t)

Usage:
    from pipeline.inference import StressPredictor
    
    predictor = StressPredictor(model_path='results/models/best_model.pth')
    
    sequence = np.random.randn(1, 10, 22)  # From sequence buffer
    result = predictor.predict(sequence)
    
    print(f"Stress class: {result['stress_class']}")
    print(f"Stress prob: {result['stress_prob']:.3f}")
    print(f"Forecast prob: {result['forecast_prob']:.3f}")
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Union
import sys

# Add project root to path for model imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling.lstm_tcn import HybridLSTMTCN


class StressPredictor:
    """
    Wrapper for trained stress detection model.
    
    Handles model loading, inference, and output parsing.
    """
    
    def __init__(self, model_path: str, device: Optional[str] = None,
                 use_quantized: bool = False):
        """
        Initialize stress predictor.
        
        Args:
            model_path: Path to trained model checkpoint (.pth file)
            device: Device to run inference on ('cpu', 'cuda', or None for auto)
            use_quantized: Whether to use INT8 quantized model
        """
        self.model_path = Path(model_path)
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Determine device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.use_quantized = use_quantized
        
        # Load model
        self.model = self._load_model()
        
        # Statistics
        self.predictions_made = 0
    
    def _load_model(self) -> nn.Module:
        """
        Load trained model from checkpoint.
        
        Returns:
            Loaded PyTorch model in eval mode
        """
        print(f"Loading model from: {self.model_path}")
        print(f"Device: {self.device}")
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Extract model configuration from checkpoint or use defaults
        # The model expects: (batch, seq_len=10, features=22)
        input_dim = 22
        num_classes = 4  # 0=baseline, 1=low stress, 2=medium stress, 3=high stress
        
        # Initialize model architecture
        model = HybridLSTMTCN(
            input_dim=input_dim,
            num_classes=num_classes,
            tcn_channels=[64, 64, 64, 64],
            lstm_hidden=128,
            dropout=0.3
        )
        
        # Load weights
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        # Move to device and set to eval mode
        model = model.to(self.device)
        model.eval()
        
        print(f"✓ Model loaded successfully")
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Apply quantization if requested
        if self.use_quantized:
            print("Applying INT8 quantization...")
            try:
                model = torch.quantization.quantize_dynamic(
                    model, {nn.Linear, nn.LSTM}, dtype=torch.qint8
                )
                print("✓ INT8 quantization applied")
            except Exception as e:
                print(f"⚠️  Quantization failed: {e}")
                print("   Continuing with FP32 model")
        
        return model
    
    def predict(self, sequence: Union[np.ndarray, torch.Tensor]) -> Dict[str, float]:
        """
        Run inference on a sequence tensor.
        
        Args:
            sequence: Input tensor of shape (1, 10, 22) or (10, 22)
            
        Returns:
            Dictionary with:
            - stress_class: Predicted class (0-3)
            - stress_prob: Probability of stress (class > 0)
            - forecast_prob: Forecast probability p̂_t
            - class_probs: Probabilities for each class (length 4)
        """
        # Convert to tensor if numpy
        if isinstance(sequence, np.ndarray):
            sequence = torch.from_numpy(sequence).float()
        
        # Ensure correct shape (batch, seq_len, features)
        if sequence.dim() == 2:
            sequence = sequence.unsqueeze(0)  # Add batch dimension
        
        if sequence.shape != (1, 10, 22):
            raise ValueError(f"Expected shape (1, 10, 22), got {sequence.shape}")
        
        # Move to device
        sequence = sequence.to(self.device)
        
        # Run inference
        with torch.no_grad():
            # Model forward pass
            # Returns: (class_logits, forecast_prob, attention_weights)
            class_logits, forecast_prob, _ = self.model(sequence)
            
            # Classification output
            class_probs = torch.softmax(class_logits, dim=1)  # (batch, num_classes)
            stress_class = torch.argmax(class_probs, dim=1).item()  # 0-3
            
            # Stress probability (sum of all stress classes > 0)
            stress_prob = torch.sum(class_probs[:, 1:]).item()  # Sum classes 1,2,3
            
            # Forecast probability (already sigmoid in model)
            forecast_prob_value = forecast_prob.squeeze().item()
            
            # Individual class probabilities
            class_probs_list = class_probs.squeeze().cpu().numpy().tolist()
        
        self.predictions_made += 1
        
        return {
            'stress_class': int(stress_class),
            'stress_prob': float(stress_prob),
            'forecast_prob': float(forecast_prob_value),
            'class_probs': class_probs_list,
            'prediction_id': self.predictions_made
        }
    
    def predict_batch(self, sequences: Union[np.ndarray, torch.Tensor]) -> list:
        """
        Run inference on multiple sequences.
        
        Args:
            sequences: Tensor of shape (batch_size, 10, 22)
            
        Returns:
            List of prediction dictionaries
        """
        # Convert to tensor if numpy
        if isinstance(sequences, np.ndarray):
            sequences = torch.from_numpy(sequences).float()
        
        sequences = sequences.to(self.device)
        
        results = []
        with torch.no_grad():
            # Process all sequences at once
            class_logits, forecast_probs, _ = self.model(sequences)
            
            class_probs = torch.softmax(class_logits, dim=1)
            stress_classes = torch.argmax(class_probs, dim=1)
            
            # Convert to individual results
            for i in range(len(sequences)):
                stress_prob = torch.sum(class_probs[i, 1:]).item()
                
                result = {
                    'stress_class': int(stress_classes[i].item()),
                    'stress_prob': float(stress_prob),
                    'forecast_prob': float(forecast_probs[i].item()),
                    'class_probs': class_probs[i].cpu().numpy().tolist(),
                    'prediction_id': self.predictions_made + i + 1
                }
                results.append(result)
            
            self.predictions_made += len(sequences)
        
        return results
    
    def get_stats(self) -> Dict[str, any]:
        """Get predictor statistics."""
        return {
            'model_path': str(self.model_path),
            'device': str(self.device),
            'quantized': self.use_quantized,
            'predictions_made': self.predictions_made
        }


class ModelCache:
    """
    Cache for multiple models to avoid reloading.
    
    Useful when switching between FP32 and INT8 models,
    or when using different model variants.
    """
    
    def __init__(self):
        self.models: Dict[str, StressPredictor] = {}
    
    def get_or_load(self, model_path: str, device: Optional[str] = None,
                    use_quantized: bool = False) -> StressPredictor:
        """
        Get cached model or load if not in cache.
        
        Args:
            model_path: Path to model checkpoint
            device: Device to run on
            use_quantized: Whether to use quantization
            
        Returns:
            StressPredictor instance
        """
        cache_key = f"{model_path}_{device}_{use_quantized}"
        
        if cache_key not in self.models:
            self.models[cache_key] = StressPredictor(
                model_path=model_path,
                device=device,
                use_quantized=use_quantized
            )
        
        return self.models[cache_key]
    
    def clear(self):
        """Clear all cached models."""
        self.models.clear()


if __name__ == '__main__':
    # Demo usage
    print("Stress Predictor Demo")
    print("=" * 60)
    
    # Check for trained model
    model_path = Path("results/models/Full LSTM-TCN (Multimodal)_fold1.pth")
    
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("\nPlease train a model first by running:")
        print("  python notebooks/03_lstmtcn_training.py")
        sys.exit(1)
    
    # Load predictor
    try:
        predictor = StressPredictor(
            model_path=str(model_path),
            device='cpu'  # Use CPU for demo
        )
        
        print(f"\nModel loaded!")
        print(f"Stats: {predictor.get_stats()}")
        
        # Create dummy sequence
        print(f"\nRunning inference on dummy sequence...")
        dummy_sequence = np.random.randn(1, 10, 22).astype(np.float32)
        
        result = predictor.predict(dummy_sequence)
        
        print(f"\nPrediction results:")
        print(f"  Stress class: {result['stress_class']} (0=baseline, 1-3=stress)")
        print(f"  Stress probability: {result['stress_prob']:.3f}")
        print(f"  Forecast probability: {result['forecast_prob']:.3f}")
        print(f"  Class probabilities: {[f'{p:.3f}' for p in result['class_probs']]}")
        
        # Test batch prediction
        print(f"\nTesting batch prediction (3 sequences)...")
        batch_sequences = np.random.randn(3, 10, 22).astype(np.float32)
        batch_results = predictor.predict_batch(batch_sequences)
        
        print(f"Batch results:")
        for i, res in enumerate(batch_results):
            print(f"  Sequence {i+1}: class={res['stress_class']}, " +
                  f"stress_prob={res['stress_prob']:.3f}")
        
        print(f"\n✓ Inference working correctly!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
