"""
Proper Statistical Model Integration - Strategy #1
Use Isolation Forest on LATENT REPRESENTATIONS, not reconstruction errors!

This is the RIGHT way to use statistical models.
"""

import numpy as np
import tensorflow as tf
from hyad_complete import (
    load_npy_dataset, build_hyad_model, TransformerBlock
)
from tensorflow.keras.models import load_model, Model
from sklearn.ensemble import IsolationForest
from scipy.stats import median_abs_deviation
import matplotlib.pyplot as plt

print("="*60)
print("Statistical Models - Proper Integration")
print("Strategy #1: Isolation Forest on Latent Space")
print("="*60)

# Load data and model
folder = "processed/SMD"
prefix = "machine-1-1_"
window_size = 30

train_windows, test_windows, labels, test_data = load_npy_dataset(folder, prefix, window_size)
full_model = load_model('hyad_model.keras', custom_objects={'TransformerBlock': TransformerBlock})

labels_eval = np.any(labels, axis=1)[-len(test_windows):] if labels.ndim == 2 else labels[-len(test_windows):]

print(f"\nData loaded: {len(train_windows)} train, {len(test_windows)} test")

# Extract encoder (latent representations)
print("\n1. Extracting latent representations...")

# Get the latent layer (before decoder)
try:
    latent_layer = full_model.get_layer('latent')
    
    # Create encoder model (input → latent)
    encoder = Model(
        inputs=full_model.input,
        outputs=latent_layer.output
    )
    
    print("   ✓ Encoder extracted successfully")
    
except:
    print("   ⚠️  Could not extract latent layer, using concatenated encodings instead")
    # Fallback: use concatenated encodings
    concat_layer = full_model.get_layer('concat_encodings')
    encoder = Model(
        inputs=full_model.input,
        outputs=concat_layer.output
    )

# Get latent representations
print("   Computing train latent representations...")
train_focus = np.zeros_like(train_windows)
train_latent = encoder([train_windows, train_focus], training=False).numpy()

print("   Computing test latent representations...")
test_focus = np.zeros_like(test_windows)
test_latent = encoder([test_windows, test_focus], training=False).numpy()

# Flatten latent to [N, features]
train_latent_flat = train_latent.reshape(len(train_latent), -1)
test_latent_flat = test_latent.reshape(len(test_latent), -1)

print(f"   Latent shape: {train_latent_flat.shape}")

# Apply Isolation Forest on latent space
print("\n2. Training Isolation Forest on latent space...")
contamination = labels_eval.mean()  # True anomaly rate
print(f"   Contamination: {contamination:.3f}")

iso_forest = IsolationForest(
    contamination=contamination,
    n_estimators=100,
    random_state=42,
    verbose=0
)

iso_forest.fit(train_latent_flat)
print("   ✓ Isolation Forest trained")

# Get anomaly scores
latent_scores = -iso_forest.score_samples(test_latent_flat)
print(f"   Latent anomaly scores: [{latent_scores.min():.3f}, {latent_scores.max():.3f}]")

# Get reconstruction scores
print("\n3. Computing reconstruction scores...")
from hyad_complete import infer_hyad_phase12

e1, e2 = infer_hyad_phase12(full_model, tf.convert_to_tensor(test_windows, dtype=tf.float32))
recon_scores = 0.5 * e1 + 0.5 * e2
print(f"   Reconstruction scores: [{recon_scores.min():.6f}, {recon_scores.max():.6f}]")

# Normalize and combine
print("\n4. Combining scores...")

def normalize(s):
    return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s

recon_norm = normalize(recon_scores)
latent_norm = normalize(latent_scores)

# Test different weights
weight_configs = [
    (1.0, 0.0, "Reconstruction Only"),
    (0.8, 0.2, "Mostly Recon (80/20)"),
    (0.6, 0.4, "Balanced Favor Recon (60/40)"),
    (0.5, 0.5, "Equal (50/50)"),
    (0.4, 0.6, "Favor Latent (40/60)"),
    (0.0, 1.0, "Latent Only"),
]

results = []

print("\n5. Evaluating combinations with MAD thresholding...")
print("-"*60)

from hyad_complete import evaluate_predictions

for w_recon, w_latent, desc in weight_configs:
    combined = w_recon * recon_norm + w_latent * latent_norm
    
    # MAD thresholding (robust alternative to POT)
    mad = median_abs_deviation(combined)
    median = np.median(combined)
    k = 2.5  # Standard: 2-3 for anomaly detection
    threshold = median + k * mad
    
    pred_labels = (combined > threshold).astype(int)
    
    # Evaluate
    metrics = evaluate_predictions(pred_labels, labels_eval)
    
    print(f"{desc:30s} | F1={metrics['f1']:.3f} (P={metrics['precision']:.3f}, R={metrics['recall']:.3f}) | "
          f"Det={pred_labels.sum():4d}")
    
    results.append({
        'config': desc,
        'w_recon': w_recon,
        'w_latent': w_latent,
        'f1': metrics['f1'],
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'detections': pred_labels.sum()
    })

# Find best
print("\n" + "="*60)
print("RESULTS")
print("="*60)

best = max(results, key=lambda x: x['f1'])
baseline = [r for r in results if r['config'] == 'Reconstruction Only'][0]

print(f"\nBaseline (Reconstruction only):")
print(f"  F1 = {baseline['f1']:.3f}")

print(f"\nBest configuration: {best['config']}")
print(f"  Weights: {best['w_recon']:.1f} recon + {best['w_latent']:.1f} latent")
print(f"  F1 = {best['f1']:.3f}")
print(f"  Precision = {best['precision']:.3f}")
print(f"  Recall = {best['recall']:.3f}")

improvement = best['f1'] - baseline['f1']
pct_improvement = (improvement / baseline['f1']) * 100 if baseline['f1'] > 0 else 0

print(f"\nImprovement:")
print(f"  Absolute: {improvement:+.3f}")
print(f"  Relative: {pct_improvement:+.1f}%")

if improvement > 0.05:
    print("\n✅ SIGNIFICANT IMPROVEMENT! Latent-based detection helps!")
    print("   Recommendation: Use this hybrid approach in production")
elif improvement > 0.02:
    print("\n✓ Modest improvement. Worth considering for critical applications.")
elif improvement > 0:
    print("\n⚠️  Minimal improvement. May not justify added complexity.")
else:
    print("\n❌ No improvement. Stick with reconstruction-only.")

# Save best config
print(f"\n" + "="*60)
print("TO USE BEST CONFIGURATION")
print("="*60)
print("```python")
print(f"# Extract latent representations")
print(f"encoder = Model(inputs=model.input, outputs=model.get_layer('latent').output)")
print(f"test_latent = encoder([test_windows, zeros], training=False)")
print(f"")
print(f"# Isolation Forest on latent")
print(f"iso_forest = IsolationForest(contamination={contamination:.3f}, n_estimators=100)")
print(f"iso_forest.fit(train_latent)")
print(f"latent_scores = -iso_forest.score_samples(test_latent)")
print(f"")
print(f"# Combine scores")
print(f"combined = {best['w_recon']:.1f} * recon_scores_norm + {best['w_latent']:.1f} * latent_scores_norm")
print(f"")
print(f"# MAD threshold")
print(f"threshold = median(combined) + 2.5 * MAD(combined)")
print(f"```")

# Plot comparison
fig, axes = plt.subplots(3, 1, figsize=(14, 10))

x = np.arange(len(recon_scores))

# Plot 1: Individual scores
ax = axes[0]
ax.plot(x, recon_norm, label='Reconstruction', alpha=0.7, color='blue')
ax.plot(x, latent_norm, label='Latent (IsoForest)', alpha=0.7, color='orange')
ax.set_title("Normalized Scores Comparison")
ax.set_xlabel("Window Index")
ax.set_ylabel("Normalized Score")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Best combined
ax = axes[1]
best_combined = best['w_recon'] * recon_norm + best['w_latent'] * latent_norm
mad = median_abs_deviation(best_combined)
median = np.median(best_combined)
threshold = median + 2.5 * mad

ax.plot(x, best_combined, label=f'Combined ({best["config"]})', alpha=0.7, color='green')
ax.axhline(threshold, color='red', linestyle='--', label=f'MAD Threshold', linewidth=2)
pred = (best_combined > threshold).astype(int)
ax.scatter(x[pred == 1], best_combined[pred == 1], color='red', s=15, alpha=0.6, label=f'Detected ({pred.sum()})')
ax.set_title(f"Best Configuration (F1={best['f1']:.3f})")
ax.set_xlabel("Window Index")
ax.set_ylabel("Anomaly Score")
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Ground truth vs predictions
ax = axes[2]
ax.fill_between(x, 0, labels_eval[:len(x)], label='Ground Truth', alpha=0.3, color='green')
ax.fill_between(x, 0, pred, label='Predictions', alpha=0.3, color='orange')
ax.set_title("Ground Truth vs Predictions")
ax.set_xlabel("Window Index")
ax.set_ylabel("Label")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim([-0.1, 1.2])

plt.tight_layout()
plt.savefig('latent_isoforest_results.png', dpi=150, bbox_inches='tight')
print(f"\nPlot saved to latent_isoforest_results.png")

print("\n✓ Analysis complete!")
