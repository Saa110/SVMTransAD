"""
Clean baseline evaluation script.

Evaluates the best saved model on SMD dataset.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

from core.model import TransformerBlock
from core.inference import infer_hyad_phase12
from core.threshold import AdaptivePOT
from utils.data import load_npy_dataset
from utils.metrics import evaluate_predictions


def main():
    print("="*60)
    print("HyAD Baseline Evaluation")
    print("="*60)
    
    # Load data
    folder = "processed/SMD"
    prefix = "machine-1-1_"
    window_size = 30
    
    print(f"\nLoading data: {folder}/{prefix}")
    train_windows, test_windows, labels, test_data = load_npy_dataset(folder, prefix, window_size)
    
    print(f"Train windows: {train_windows.shape}")
    print(f"Test windows: {test_windows.shape}")
    
    # Load model
    model_path = "models/best_model.keras"
    print(f"\nLoading model: {model_path}")
    model = load_model(model_path, custom_objects={'TransformerBlock': TransformerBlock})
    
    model.summary()
    
    # Inference
    print("\nRunning inference...")
    train_e1, train_e2 = infer_hyad_phase12(model, tf.convert_to_tensor(train_windows, dtype=tf.float32))
    test_e1, test_e2 = infer_hyad_phase12(model, tf.convert_to_tensor(test_windows, dtype=tf.float32))
    
    # Combine scores
    train_scores = 0.5 * train_e1 + 0.5 * train_e2
    test_scores = 0.5 * test_e1 + 0.5 * test_e2
    
    print(f"Score range: [{test_scores.min():.6f}, {test_scores.max():.6f}]")
    
    # POT thresholding
    print("\nApplying POT threshold (q=0.93, level=0.07)...")
    pot = AdaptivePOT(q=0.93, level=0.07, min_excess=5)
    pot.fit(train_scores)
    
    pred_labels, threshold = pot.predict(test_scores)
    
    # Evaluate
    labels_eval = np.any(labels, axis=1)[-len(test_scores):] if labels.ndim == 2 else labels[-len(test_scores):]
    metrics = evaluate_predictions(pred_labels, labels_eval)
    
    # Results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Threshold: {threshold:.6f}")
    print(f"\nPerformance:")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TP: {metrics['tp']:5d}  FP: {metrics['fp']:5d}")
    print(f"  FN: {metrics['fn']:5d}  TN: {metrics['tn']:5d}")
    print(f"\nDetections: {pred_labels.sum()}/{len(test_scores)}")
    
    # Compare to TranAD
    tranad_f1 = 0.724
    diff = metrics['f1'] - tranad_f1
    print(f"\nvs TranAD (F1={tranad_f1}):")
    print(f"  Difference: {diff:+.4f} ({(diff/tranad_f1)*100:+.1f}%)")
    
    if diff > 0:
        print(f"\n✅ Beats TranAD by {diff:.4f}!")
    else:
        print(f"\n⚠️  Below TranAD by {-diff:.4f}")


if __name__ == "__main__":
    main()
