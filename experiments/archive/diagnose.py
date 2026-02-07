"""
Diagnostic script to identify issues in HyAD results.
Checks: data, model, inference, labels
"""

import numpy as np
import tensorflow as tf
import os

print("="*60)
print("HyAD Diagnostics")
print("="*60)

# 1. Check data
print("\n1. CHECKING DATA...")
train = np.load('processed/SMD/machine-1-1_train.npy')
test = np.load('processed/SMD/machine-1-1_test.npy')
labels = np.load('processed/SMD/machine-1-1_labels.npy')

print(f"Train shape: {train.shape}, range: [{train.min():.3f}, {train.max():.3f}]")
print(f"Test shape: {test.shape}, range: [{test.min():.3f}, {test.max():.3f}]")
print(f"Labels shape: {labels.shape}")

# Check if labels are per-timestep or per-feature
if labels.ndim == 2:
    labels_timestep = np.any(labels, axis=1).astype(int)
    print(f"Labels are 2D (per-feature)")
    print(f"Anomaly timesteps: {labels_timestep.sum()}/{len(labels_timestep)} = {100*labels_timestep.mean():.1f}%")
else:
    labels_timestep = labels
    print(f"Labels are 1D (per-timestep)")
    print(f"Anomalies: {labels.sum()}/{len(labels)} = {100*labels.mean():.1f}%")

# 2. Create windows
print("\n2. CREATING WINDOWS...")
window_size = 30

def create_windows(data, window_size):
    T, F = data.shape
    windows = []
    for t in range(window_size - 1, T):
        window = data[t - window_size + 1:t + 1]
        windows.append(window)
    return np.array(windows)

train_windows = create_windows(train, window_size)
test_windows = create_windows(test, window_size)

print(f"Train windows: {train_windows.shape}")
print(f"Test windows: {test_windows.shape}")

# 3. Check model
print("\n3. CHECKING MODEL...")
from hyad_complete import TransformerBlock

if os.path.exists('hyad_model.keras'):
    model = tf.keras.models.load_model('hyad_model.keras', 
                                       custom_objects={'TransformerBlock': TransformerBlock})
    print("✓ Model loaded successfully")
    print(f"Model input shape: {model.input_shape}")
    print(f"Model output shape: {model.output_shape}")
else:
    print("✗ Model file not found!")
    exit(1)

# 4. Test inference on small batch
print("\n4. TESTING INFERENCE...")
test_batch = test_windows[:10]
focus_batch = np.zeros_like(test_batch)

try:
    o1, o2 = model([test_batch, focus_batch], training=False)
    print(f"✓ Inference successful")
    print(f"Output 1 shape: {o1.shape}, range: [{o1.numpy().min():.3f}, {o1.numpy().max():.3f}]")
    print(f"Output 2 shape: {o2.shape}, range: [{o2.numpy().min():.3f}, {o2.numpy().max():.3f}]")
    
    # Check reconstruction error
    error1 = np.mean((o1.numpy() - test_batch)**2, axis=(1,2))
    print(f"Reconstruction errors (first 10): {error1}")
    print(f"Error range: [{error1.min():.6f}, {error1.max():.6f}]")
    
    if error1.max() < 0.0001:
        print("⚠️  WARNING: Errors are extremely small! Model might be overfitting or not trained.")
    
except Exception as e:
    print(f"✗ Inference failed: {e}")
    exit(1)

# 5. Check full inference scores
print("\n5. CHECKING FULL INFERENCE...")
from hyad_complete import infer_hyad_phase12

e1, e2 = infer_hyad_phase12(model, tf.convert_to_tensor(test_windows, dtype=tf.float32))

print(f"Phase 1 scores: shape={e1.shape}, range=[{e1.min():.6f}, {e1.max():.6f}], mean={e1.mean():.6f}")
print(f"Phase 2 scores: shape={e2.shape}, range=[{e2.min():.6f}, {e2.max():.6f}], mean={e2.mean():.6f}")

# Check distribution
print(f"\nPhase 1 percentiles:")
for p in [50, 90, 95, 99, 99.9]:
    print(f"  {p}th: {np.percentile(e1, p):.6f}")

# 6. Check labels alignment
print("\n6. CHECKING LABEL ALIGNMENT...")
print(f"Test data has {len(test)} timesteps")
print(f"Test windows: {len(test_windows)} windows")
print(f"Labels: {len(labels_timestep)} timesteps")

aligned_labels = labels_timestep[-(len(test_windows)):]
print(f"Aligned labels: {len(aligned_labels)}, anomalies: {aligned_labels.sum()}")

# 7. Check training scores
print("\n7. CHECKING TRAINING SCORES...")
train_e1, train_e2 = infer_hyad_phase12(model, tf.convert_to_tensor(train_windows[:1000], dtype=tf.float32))
print(f"Train Phase 1: range=[{train_e1.min():.6f}, {train_e1.max():.6f}], mean={train_e1.mean():.6f}")

# 8. POT threshold check
print("\n8. CHECKING POT THRESHOLD...")
from hyad_complete import AdaptivePOT

try:
    pot = AdaptivePOT(q=0.90, level=0.05)
    combined_train = 0.5 * train_e1 + 0.5 * train_e2
    pot.fit(combined_train)
    threshold = pot.get_threshold()
    print(f"✓ POT fitted successfully")
    print(f"Initial threshold (q=0.90): {pot.initial_threshold:.6f}")
    print(f"Dynamic threshold: {threshold:.6f}")
    
    combined_test = 0.5 * e1 + 0.5 * e2
    pred_labels, _ = pot.predict(combined_test)
    print(f"Predicted anomalies: {pred_labels.sum()}/{len(pred_labels)}")
    
    if pred_labels.sum() == 0:
        print("⚠️  NO ANOMALIES DETECTED!")
        print("   Issue: Threshold too high or scores too low")
        
except Exception as e:
    print(f"✗ POT failed: {e}")

# DIAGNOSIS
print("\n" + "="*60)
print("DIAGNOSIS")
print("="*60)

issues = []

if e1.max() < 0.01:
    issues.append("❌ Scores are too small (<0.01) - model likely overfitted or undertrained")

if e1.max() < threshold:
    issues.append("❌ Max score < threshold - nothing will be detected")

if np.std(e1) < 0.001:
    issues.append("❌ Scores have very low variance - model not discriminating")

if len(issues) == 0:
    print("✓ No obvious issues found")
else:
    print("Issues found:")
    for issue in issues:
        print(f"  {issue}")

print("\n" + "="*60)
print("RECOMMENDATIONS")
print("="*60)

print("1. Try longer training (current: 3 epochs)")
print("2. Check if model is saturated (sigmoid activation issue)")
print("3. Try different POT parameters (lower q, higher level)")
print("4. Consider data preprocessing (maybe needs different normalization)")
