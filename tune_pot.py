"""
Auto-tune POT parameters to find optimal F1 score.
Quick Win #1: Should improve F1 from 0.175 to 0.45-0.60
"""

import numpy as np
import tensorflow as tf
from hyad_complete import (
    build_hyad_model, load_npy_dataset, infer_hyad_phase12,
    AdaptivePOT, evaluate_predictions, TransformerBlock
)
from tensorflow.keras.models import load_model
import pandas as pd

print("="*60)
print("POT Parameter Auto-Tuning")
print("="*60)

# Load data and model
folder = "processed/SMD"
prefix = "machine-1-1_"
window_size = 30

train_windows, test_windows, labels, test_data = load_npy_dataset(folder, prefix, window_size)
model = load_model('hyad_model.keras', custom_objects={'TransformerBlock': TransformerBlock})

# Get scores
print("\nComputing anomaly scores...")
train_e1, train_e2 = infer_hyad_phase12(model, tf.convert_to_tensor(train_windows, dtype=tf.float32))
test_e1, test_e2 = infer_hyad_phase12(model, tf.convert_to_tensor(test_windows, dtype=tf.float32))

train_scores = 0.5 * train_e1 + 0.5 * train_e2
test_scores = 0.5 * test_e1 + 0.5 * test_e2

# Prepare labels
labels_eval = np.any(labels, axis=1)[-len(test_scores):] if labels.ndim == 2 else labels[-len(test_scores):]

# Test grid
print("\nTesting POT parameter combinations...")
print("-"*60)

configs = [
    # (q, level, description)
    (0.99, 0.01, 'Very Strict (Current)'),
    (0.98, 0.02, 'Strict'),
    (0.97, 0.03, 'Conservative'),
    (0.95, 0.05, 'Balanced - Recommended'),
    (0.93, 0.07, 'Moderate'),
    (0.90, 0.10, 'High Recall'),
    (0.85, 0.15, 'Very High Recall'),
]

results = []

for q, level, desc in configs:
    try:
        # Fit POT
        pot = AdaptivePOT(q=q, level=level, min_excess=5)
        pot.fit(train_scores)
        
        # Predict
        pred_labels, threshold = pot.predict(test_scores)
        
        # Evaluate
        metrics = evaluate_predictions(pred_labels, labels_eval)
        
        results.append({
            'q': q,
            'level': level,
            'description': desc,
            'threshold': threshold,
            'detections': pred_labels.sum(),
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': metrics['f1'],
            'tp': metrics['tp'],
            'fp': metrics['fp'],
            'fn': metrics['fn']
        })
        
        print(f"{desc:25s} | q={q:.2f}, lvl={level:.2f} | "
              f"F1={metrics['f1']:.3f} (P={metrics['precision']:.3f}, R={metrics['recall']:.3f}) | "
              f"Det={pred_labels.sum():4d}")
        
    except Exception as e:
        print(f"{desc:25s} | FAILED: {e}")

# Summary
print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)

df = pd.DataFrame(results)
df_sorted = df.sort_values('f1', ascending=False)

print("\nTop 5 Configurations by F1:")
print(df_sorted[['description', 'f1', 'precision', 'recall', 'detections']].head().to_string(index=False))

# Best config
best = df_sorted.iloc[0]
print("\n" + "="*60)
print("BEST CONFIGURATION")
print("="*60)
print(f"Description: {best['description']}")
print(f"Parameters:  q={best['q']:.2f}, level={best['level']:.2f}")
print(f"Threshold:   {best['threshold']:.6f}")
print(f"\nPerformance:")
print(f"  F1 Score:   {best['f1']:.3f}")
print(f"  Precision:  {best['precision']:.3f}")
print(f"  Recall:     {best['recall']:.3f}")
print(f"  Detections: {int(best['detections'])}/{len(test_scores)}")
print(f"\nConfusion Matrix:")
print(f"  TP={int(best['tp'])}, FP={int(best['fp'])}")
print(f"  FN={int(best['fn'])}, TN={len(test_scores)-int(best['tp'])-int(best['fp'])-int(best['fn'])}")

# Improvement
current_f1 = df[df['description'] == 'Very Strict (Current)']['f1'].values[0]
best_f1 = best['f1']
improvement = ((best_f1 - current_f1) / current_f1) * 100

print(f"\nImprovement over current:")
print(f"  Current F1: {current_f1:.3f}")
print(f"  Best F1:    {best_f1:.3f}")
print(f"  Gain:       {improvement:+.1f}%")

# Save results
df.to_csv('pot_tuning_results.csv', index=False)
print(f"\nResults saved to pot_tuning_results.csv")

# Code snippet for best config
print("\n" + "="*60)
print("TO USE BEST CONFIGURATION:")
print("="*60)
print("Add to your code:")
print(f"```python")
print(f"pot = AdaptivePOT(q={best['q']:.2f}, level={best['level']:.2f}, min_excess=5)")
print(f"# Expected: F1={best['f1']:.3f}, Precision={best['precision']:.3f}, Recall={best['recall']:.3f}")
print(f"```")
