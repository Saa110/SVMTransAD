"""
Test simple statistical models that actually work.
Alternative to VAR: Exponential Smoothing + Isolation Forest
"""

import numpy as np
import tensorflow as tf
from hyad_complete import (
    load_npy_dataset, infer_hyad_phase12, AdaptivePOT,
    evaluate_predictions, TransformerBlock
)
from tensorflow.keras.models import load_model
from sklearn.ensemble import IsolationForest
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("Testing Alternative Statistical Models")
print("="*60)

# Load data
folder = "processed/SMD"
prefix = "machine-1-1_"
window_size = 30

train_windows, test_windows, labels, test_data = load_npy_dataset(folder, prefix, window_size)
model = load_model('hyad_model.keras', custom_objects={'TransformerBlock': TransformerBlock})

# Get transformer scores
print("\n1. Computing Transformer scores...")
train_e1, train_e2 = infer_hyad_phase12(model, tf.convert_to_tensor(train_windows, dtype=tf.float32))
test_e1, test_e2 = infer_hyad_phase12(model, tf.convert_to_tensor(test_windows, dtype=tf.float32))

transformer_train = 0.5 * train_e1 + 0.5 * train_e2
transformer_test = 0.5 * test_e1 + 0.5 * test_e2

labels_eval = np.any(labels, axis=1)[-len(test_e1):] if labels.ndim == 2 else labels[-len(test_e1):]

print(f"   Transformer scores: [{transformer_test.min():.6f}, {transformer_test.max():.6f}]")

# Method 1: Isolation Forest on reconstruction errors
print("\n2. Testing Isolation Forest...")
contamination = labels_eval.mean()  # Use true anomaly rate
print(f"   Contamination: {contamination:.3f}")

iso_forest = IsolationForest(
    contamination=contamination,
    random_state=42,
    n_estimators=100
)

# Train on training errors
iso_forest.fit(transformer_train.reshape(-1, 1))

# Score test errors
iso_scores = -iso_forest.score_samples(transformer_test.reshape(-1, 1))  # Negative = lower is more abnormal
print(f"   Isolation Forest scores: [{iso_scores.min():.6f}, {iso_scores.max():.6f}]")

# Method 2: Exponential Smoothing per feature
print("\n3. Testing Exponential Smoothing...")

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    
    # Compute forecast errors for each feature
    exp_smooth_errors = []
    
    for feature_idx in range(test_data.shape[1]):
        train_feature = test_data[:len(train_windows), feature_idx]
        test_feature = test_data[window_size-1:window_size-1+len(test_windows), feature_idx]
        
        # Simple exponential smoothing
        alpha = 0.3
        smoothed = [train_feature[0]]
        for val in train_feature[1:]:
            smoothed.append(alpha * val + (1 - alpha) * smoothed[-1])
        
        # Forecast = last smoothed value
        forecast = smoothed[-1]
        
        # Error for each test point
        errors = np.abs(test_feature - forecast)
        exp_smooth_errors.append(errors)
    
    # Average error across features
    exp_smooth_scores = np.mean(exp_smooth_errors, axis=0)
    print(f"   Exp Smoothing scores: [{exp_smooth_scores.min():.6f}, {exp_smooth_scores.max():.6f}]")
    has_exp_smooth = True
    
except ImportError:
    print("   ⚠️  statsmodels not available, skipping")
    has_exp_smooth = False

# Combine scores
print("\n4. Combining Scores...")

# Normalize to [0,1]
def normalize(s):
    return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s

transformer_norm = normalize(transformer_test)
iso_norm = normalize(iso_scores)

if has_exp_smooth:
    exp_norm = normalize(exp_smooth_scores)
    
    # Test different combinations
    combinations = {
        'Transformer Only': transformer_norm,
        'Transformer + IsoForest (0.7/0.3)': 0.7 * transformer_norm + 0.3 * iso_norm,
        'Transformer + IsoForest (0.5/0.5)': 0.5 * transformer_norm + 0.5 * iso_norm,
        'Transformer + ExpSmooth (0.7/0.3)': 0.7 * transformer_norm + 0.3 * exp_norm,
        'All Three (0.5/0.25/0.25)': 0.5 * transformer_norm + 0.25 * iso_norm + 0.25 * exp_norm,
    }
else:
    combinations = {
        'Transformer Only': transformer_norm,
        'Transformer + IsoForest (0.7/0.3)': 0.7 * transformer_norm + 0.3 * iso_norm,
        'Transformer + IsoForest (0.5/0.5)': 0.5 * transformer_norm + 0.5 * iso_norm,
    }

# Normalize training scores too
transformer_train_norm = normalize(transformer_train)
iso_train = iso_forest.score_samples(transformer_train.reshape(-1, 1))
iso_train_norm = normalize(-iso_train)

if has_exp_smooth:
    # For training, use mean of training data as forecast baseline
    exp_smooth_train_errors = []
    for feature_idx in range(test_data.shape[1]):
        train_feature = test_data[:len(train_windows)+window_size, feature_idx]
        baseline = np.mean(train_feature[:window_size])
        # Compute errors starting from window_size
        errors = np.abs(train_feature[window_size:] - baseline)
        exp_smooth_train_errors.append(errors)
    exp_smooth_train = np.mean(exp_smooth_train_errors, axis=0)
    # Ensure exactly same length as train_windows
    min_len = min(len(exp_smooth_train), len(transformer_train))
    exp_smooth_train = exp_smooth_train[:min_len]
    transformer_train_norm = transformer_train_norm[:min_len]
    iso_train_norm = iso_train_norm[:min_len]
    exp_train_norm = normalize(exp_smooth_train)

    # Also trim test scores to match
    min_test_len = min(len(exp_smooth_scores), len(transformer_test))
    transformer_test_trimmed = transformer_test[:min_test_len]
    iso_scores_trimmed = iso_scores[:min_test_len]
    exp_smooth_scores_trimmed = exp_smooth_scores[:min_test_len]
    labels_eval_trimmed = labels_eval[:min_test_len]
    
    # Re-normalize after trimming
    transformer_norm = normalize(transformer_test_trimmed)
    iso_norm = normalize(iso_scores_trimmed)
    exp_norm = normalize(exp_smooth_scores_trimmed)
    labels_eval = labels_eval_trimmed
    

# Build training combinations
train_combinations = {
    'Transformer Only': transformer_train_norm,
}

if has_exp_smooth:
    train_combinations.update({
        'Transformer + IsoForest (0.7/0.3)': 0.7 * transformer_train_norm + 0.3 * iso_train_norm,
        'Transformer + IsoForest (0.5/0.5)': 0.5 * transformer_train_norm + 0.5 * iso_train_norm,
        'Transformer + ExpSmooth (0.7/0.3)': 0.7 * transformer_train_norm + 0.3 * exp_train_norm,
        'All Three (0.5/0.25/0.25)': 0.5 * transformer_train_norm + 0.25 * iso_train_norm + 0.25 * exp_train_norm,
    })
else:
    train_combinations.update({
        'Transformer + IsoForest (0.7/0.3)': 0.7 * transformer_train_norm + 0.3 * iso_train_norm,
        'Transformer + IsoForest (0.5/0.5)': 0.5 * transformer_train_norm + 0.5 * iso_train_norm,
    })

# Evaluate each combination
print("\n5. Evaluating Combinations...")
print("-"*60)

results = []

for name, combined_scores in combinations.items():
    # Use POT with matching training combination
    pot = AdaptivePOT(q=0.93, level=0.07)  # Use the best params from tuning
    
    # Fit on corresponding training combination
    train_scores_for_combo = train_combinations[name]
    pot.fit(train_scores_for_combo)
    
    # Predict
    pred_labels, threshold = pot.predict(combined_scores)
    
    # Evaluate
    metrics = evaluate_predictions(pred_labels, labels_eval)
    
    print(f"{name:35s} | F1={metrics['f1']:.3f} (P={metrics['precision']:.3f}, R={metrics['recall']:.3f})")
    
    results.append({
        'method': name,
        'f1': metrics['f1'],
        'precision': metrics['precision'],
        'recall': metrics['recall']
    })


# Summary
print("\n" + "="*60)
print("SUMMARY")
print("="*60)

best = max(results, key=lambda x: x['f1'])
baseline = [r for r in results if r['method'] == 'Transformer Only'][0]

print(f"\nBaseline (Transformer only):")
print(f"  F1: {baseline['f1']:.3f}")

print(f"\nBest method: {best['method']}")
print(f"  F1: {best['f1']:.3f}")
print(f"  Improvement: {(best['f1'] - baseline['f1']):.3f} ({((best['f1']/baseline['f1'])-1)*100:+.1f}%)")

if best['f1'] > baseline['f1'] + 0.02:
    print("\n✓ Statistical model helps! Consider using this combination.")
else:
    print("\n⚠️  Minimal improvement. Transformer alone is best.")

print("\n💡 Recommendation:")
print("  1. If improvement > 5%: Use the hybrid approach")
print("  2. Otherwise: Focus on improving transformer (more epochs, bigger model)")
