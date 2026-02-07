"""
Quick Fix: Run HyAD without VAR (Phase 1+2 only)
This should give you good results immediately.
"""

import os
import numpy as np
import tensorflow as tf
from hyad_complete import (
    build_hyad_model, load_npy_dataset, infer_hyad_phase12,
    AdaptivePOT, evaluate_predictions, TransformerBlock
)
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

print("="*60)
print("HyAD Quick Test (Phase 1+2 Only - No VAR)")
print("="*60)

# Load data
folder = "processed/SMD"
prefix = "machine-1-1_"
window_size = 30

train_windows, test_windows, labels, test_data = load_npy_dataset(folder, prefix, window_size)
print(f"\nData loaded:")
print(f"  Train: {train_windows.shape}")
print(f"  Test: {test_windows.shape}")
print(f"  Labels: {labels.shape}")

# Load model
model_path = "hyad_model.keras"
model = load_model(model_path, custom_objects={'TransformerBlock': TransformerBlock})
print(f"\nModel loaded from {model_path}")

# Inference (Phase 1+2 only)
print("\nRunning inference (Phase 1+2)...")
e1, e2 = infer_hyad_phase12(model, tf.convert_to_tensor(test_windows, dtype=tf.float32))

print(f"  Phase 1 scores: [{e1.min():.6f}, {e1.max():.6f}], mean={e1.mean():.6f}")
print(f"  Phase 2 scores: [{e2.min():.6f}, {e2.max():.6f}], mean={e2.mean():.6f}")

# Combined score (simple average)
combined_scores = 0.5 * e1 + 0.5 * e2

# POT thresholding
print("\nFitting POT...")
train_e1, train_e2 = infer_hyad_phase12(model, tf.convert_to_tensor(train_windows, dtype=tf.float32))
train_combined = 0.5 * train_e1 + 0.5 * train_e2

pot = AdaptivePOT(q=0.99, level=0.01, min_excess=10)  # Stricter threshold
pot.fit(train_combined)

threshold = pot.get_threshold()
pred_labels, _ = pot.predict(combined_scores)

print(f"  Threshold: {threshold:.6f}")
print(f"  Detected anomalies: {pred_labels.sum()}/{len(pred_labels)}")

# Evaluate
labels_eval = np.any(labels, axis=1)[-len(pred_labels):] if labels.ndim == 2 else labels[-len(pred_labels):]
metrics = evaluate_predictions(pred_labels, labels_eval)

print("\n" + "="*60)
print("RESULTS")
print("="*60)
print(f"Precision: {metrics['precision']:.3f}")
print(f"Recall: {metrics['recall']:.3f}")
print(f"F1 Score: {metrics['f1']:.3f}")
print(f"TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}, TN={metrics['tn']}")

# Plot
fig, axes = plt.subplots(3, 1, figsize=(14, 10))

x = np.arange(len(combined_scores))

# Plot 1: Individual scores
ax = axes[0]
ax.plot(x, e1, label='Phase 1', alpha=0.6)
ax.plot(x, e2, label='Phase 2', alpha=0.6)
ax.set_title("Component Scores")
ax.set_xlabel("Window Index")
ax.set_ylabel("Score")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Combined score with threshold
ax = axes[1]
ax.plot(x, combined_scores, label='Combined', alpha=0.7, color='blue')
ax.axhline(threshold, color='red', linestyle='--', label=f'Threshold={threshold:.4f}', linewidth=2)
ax.scatter(x[pred_labels == 1], combined_scores[pred_labels == 1], 
           color='red', label=f'Detected ({pred_labels.sum()})', zorder=5, s=15, alpha=0.7)
ax.set_title(f"HyAD Detection (F1={metrics['f1']:.3f})")
ax.set_xlabel("Window Index")
ax.set_ylabel("Anomaly Score")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Ground truth vs predictions
ax = axes[2]
ax.fill_between(x, 0, labels_eval[:len(x)], label='Ground Truth', alpha=0.3, color='green')
ax.fill_between(x, 0, pred_labels, label='Predictions', alpha=0.3, color='orange')
ax.set_title("Ground Truth vs Predictions")
ax.set_xlabel("Window Index")
ax.set_ylabel("Anomaly")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim([-0.1, 1.2])

plt.tight_layout()
plt.savefig('hyad_results_fixed.png', dpi=150, bbox_inches='tight')
print(f"\nPlot saved to hyad_results_fixed.png")
plt.show()
