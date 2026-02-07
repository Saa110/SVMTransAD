"""
Test the newly trained 15-epoch model.
"""

import numpy as np
import tensorflow as tf
from hyad_complete import (
    load_npy_dataset, infer_hyad_phase12, AdaptivePOT,
    evaluate_predictions, TransformerBlock
)
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

print("="*60)
print("Testing 15-Epoch Model")
print("="*60)

# Load data
folder = "processed/SMD"
prefix = "machine-1-1_"
window_size = 30

train_windows, test_windows, labels, test_data = load_npy_dataset(folder, prefix, window_size)
model = load_model('hyad_model_15epochs.keras', custom_objects={'TransformerBlock': TransformerBlock})

print(f"\nData loaded: {len(train_windows)} train, {len(test_windows)} test")

# Get scores
print("\nComputing anomaly scores...")
train_e1, train_e2 = infer_hyad_phase12(model, tf.convert_to_tensor(train_windows, dtype=tf.float32))
test_e1, test_e2 = infer_hyad_phase12(model, tf.convert_to_tensor(test_windows, dtype=tf.float32))

train_scores = 0.5 * train_e1 + 0.5 * train_e2
test_scores = 0.5 * test_e1 + 0.5 * test_e2

print(f"  Train scores: [{train_scores.min():.6f}, {train_scores.max():.6f}], mean={train_scores.mean():.6f}")
print(f"  Test scores: [{test_scores.min():.6f}, {test_scores.max():.6f}], mean={test_scores.mean():.6f}")

# Prepare labels
labels_eval = np.any(labels, axis=1)[-len(test_scores):] if labels.ndim == 2 else labels[-len(test_scores):]

# Test with best POT params from earlier
print("\nTesting with optimal POT parameters (from tuning)...")
pot = AdaptivePOT(q=0.93, level=0.07, min_excess=5)
pot.fit(train_scores)

threshold = pot.get_threshold()
pred_labels, _ = pot.predict(test_scores)

metrics = evaluate_predictions(pred_labels, labels_eval)

print("\n" + "="*60)
print("RESULTS (15-Epoch Model)")
print("="*60)
print(f"POT Parameters: q=0.93, level=0.07")
print(f"Threshold: {threshold:.6f}")
print(f"\nPerformance:")
print(f"  Precision: {metrics['precision']:.3f}")
print(f"  Recall:    {metrics['recall']:.3f}")
print(f"  F1 Score:  {metrics['f1']:.3f}")
print(f"\nDetections: {pred_labels.sum()}/{len(test_scores)}")
print(f"Confusion Matrix: TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}")

# Compare with 3-epoch model
print("\n" + "="*60)
print("COMPARISON")
print("="*60)
print("3-Epoch Model:  F1=0.701 (from earlier)")
print(f"15-Epoch Model: F1={metrics['f1']:.3f}")
improvement = metrics['f1'] - 0.701
print(f"Improvement:    {improvement:+.3f} ({(improvement/0.701)*100:+.1f}%)")

if improvement > 0.05:
    print("\n✅ SIGNIFICANT IMPROVEMENT! Training longer helped a lot!")
elif improvement > 0.02:
    print("\n✓ Modest improvement. Model is getting better.")
elif improvement > 0:
    print("\n⚠️  Small improvement. May be reaching performance ceiling.")
else:
    print("\n❌ No improvement. Model may have overfitted or 3 epochs was enough.")

# Plot
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

x = np.arange(len(test_scores))

# Plot 1: Scores
ax = axes[0]
ax.plot(x, test_scores, label='Anomaly Score', alpha=0.7, color='blue')
ax.axhline(threshold, color='red', linestyle='--', label=f'Threshold={threshold:.4f}', linewidth=2)
ax.scatter(x[pred_labels == 1], test_scores[pred_labels == 1], 
           color='red', label=f'Detected ({pred_labels.sum()})', zorder=5, s=15, alpha=0.7)
ax.set_title(f"15-Epoch Model Detection (F1={metrics['f1']:.3f})")
ax.set_xlabel("Window Index")
ax.set_ylabel("Anomaly Score")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Ground truth vs predictions
ax = axes[1]
ax.fill_between(x, 0, labels_eval[:len(x)], label='Ground Truth', alpha=0.3, color='green')
ax.fill_between(x, 0, pred_labels, label='Predictions', alpha=0.3, color='orange')
ax.set_title("Ground Truth vs Predictions")
ax.set_xlabel("Window Index")
ax.set_ylabel("Label")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim([-0.1, 1.2])

plt.tight_layout()
plt.savefig('15epoch_results.png', dpi=150, bbox_inches='tight')
print(f"\nPlot saved to 15epoch_results.png")
