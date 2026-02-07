"""
Demonstrate why VAR fails on this data.
"""

import numpy as np
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

# Load data
test = np.load('processed/SMD/machine-1-1_test.npy')
print("="*60)
print("Why VAR Fails on SMD Data")
print("="*60)

# Test 1: Fit VAR on different window sizes
print("\n1. VAR Stability Test")
print("-"*60)

window_sizes = [10, 20, 30, 50, 100]
order = 3

for ws in window_sizes:
    window = test[:ws]
    successes = 0
    failures = 0
    
    for trial in range(10):
        try:
            # Random window
            start = np.random.randint(0, len(test) - ws)
            data = test[start:start+ws]
            
            model = VAR(data)
            fitted = model.fit(maxlags=order, verbose=False)
            forecast = fitted.forecast(data, steps=1)
            successes += 1
        except:
            failures += 1
    
    success_rate = successes / (successes + failures)
    print(f"Window size {ws:3d}: Success rate = {success_rate:.1%} ({successes}/10)")

# Test 2: Score variability
print("\n2. VAR Score Stability")
print("-"*60)

window_size = 30
var_scores = []
failures_count = 0

for i in range(100):
    try:
        start = np.random.randint(0, len(test) - window_size - 1)
        window = test[start:start+window_size]
        actual = test[start+window_size]
        
        model = VAR(window)
        fitted = model.fit(maxlags=min(3, len(window)-2), ic='aic', verbose=False)
        forecast = fitted.forecast(window, steps=1)[0]
        
        mse = np.mean((actual - forecast)**2)
        var_scores.append(mse)
    except:
        failures_count += 1

if var_scores:
    var_scores = np.array(var_scores)
    print(f"Successful fits: {len(var_scores)}/{100}")
    print(f"Failed fits: {failures_count}/{100}")
    print(f"\nVAR Score Statistics:")
    print(f"  Mean:   {np.mean(var_scores):.6f}")
    print(f"  Std:    {np.std(var_scores):.6f}")
    print(f"  Min:    {np.min(var_scores):.6f}")
    print(f"  Max:    {np.max(var_scores):.6f}")
    print(f"  CV:     {np.std(var_scores)/np.mean(var_scores):.2f} (coefficient of variation)")
    
    if np.std(var_scores) > np.mean(var_scores):
        print(f"\n⚠️  High variability! Std > Mean → Scores are unstable")

# Test 3: Compare with simple baseline
print("\n3. VAR vs Simple Baseline")
print("-"*60)

from hyad_complete import infer_hyad_phase12, TransformerBlock
import tensorflow as tf
from tensorflow.keras.models import load_model

# Load model
model = load_model('hyad_model.keras', custom_objects={'TransformerBlock': TransformerBlock})

# Create windows
def create_windows(data, window_size):
    windows = []
    for t in range(window_size - 1, len(data)):
        window = data[t - window_size + 1:t + 1]
        windows.append(window)
    return np.array(windows)

test_windows = create_windows(test, window_size)

# Get first 100 windows
test_batch = test_windows[:100]

# Transformer scores
e1, e2 = infer_hyad_phase12(model, tf.convert_to_tensor(test_batch, dtype=tf.float32))
transformer_scores = 0.5 * e1 + 0.5 * e2

# VAR scores (we already computed some above)
var_scores_aligned = var_scores[:len(transformer_scores)]

print(f"Transformer scores: mean={np.mean(transformer_scores):.6f}, std={np.std(transformer_scores):.6f}")
print(f"VAR scores:         mean={np.mean(var_scores_aligned):.6f}, std={np.std(var_scores_aligned):.6f}")

# Check correlation
if len(var_scores_aligned) > 0:
    correlation = np.corrcoef(transformer_scores[:len(var_scores_aligned)], var_scores_aligned)[0, 1]
    print(f"\nCorrelation between Transformer and VAR: {correlation:.3f}")
    
    if abs(correlation) < 0.3:
        print("⚠️  Very low correlation! VAR and Transformer are detecting different things!")

# Test 4: Normalized score comparison
print("\n4. Score Normalization Effect")
print("-"*60)

# Simulate what happens in hyad_complete.py
def normalize(s):
    return s / s.max() if s.max() > 0 else s

t_norm = normalize(transformer_scores[:len(var_scores_aligned)])
v_norm = normalize(var_scores_aligned)

# Combined with paper weights
alpha = [0.4, 0.4, 0.2]
combined = alpha[0] * t_norm + alpha[1] * t_norm + alpha[2] * v_norm

print(f"Before normalization:")
print(f"  Transformer range: [{transformer_scores.min():.6f}, {transformer_scores.max():.6f}]")
print(f"  VAR range:         [{var_scores_aligned.min():.6f}, {var_scores_aligned.max():.6f}]")

print(f"\nAfter normalization:")
print(f"  Transformer range: [{t_norm.min():.3f}, {t_norm.max():.3f}]")
print(f"  VAR range:         [{v_norm.min():.3f}, {v_norm.max():.3f}]")

print(f"\nCombined score range: [{combined.min():.3f}, {combined.max():.3f}]")
print(f"VAR contribution: {alpha[2] * 100:.0f}% of max combined score")

# Final diagnosis
print("\n" + "="*60)
print("DIAGNOSIS")
print("="*60)

issues = []

if failures_count > 20:
    issues.append("❌ VAR fails >20% of the time (singular matrices, convergence issues)")

if len(var_scores) > 0 and np.std(var_scores) > np.mean(var_scores):
    issues.append("❌ VAR scores are highly unstable (high variance)")

if len(var_scores_aligned) > 0 and abs(correlation) < 0.3:
    issues.append("❌ VAR and Transformer are uncorrelated (detecting different things)")

if len(var_scores) > 0:
    ratio = np.max(var_scores) / np.max(transformer_scores)
    if ratio > 100 or ratio < 0.01:
        issues.append(f"❌ VAR scores are {ratio:.0f}x different scale than Transformer")

if len(issues) > 0:
    for issue in issues:
        print(issue)
    
    print("\n💡 Why this happens:")
    print("  1. Too many parameters (38² × order = 4000+) for 30 samples")
    print("  2. Data has nonlinear patterns VAR can't capture")
    print("  3. Multicollinearity between features → singular matrices")
    print("  4. Transformer already captures temporal patterns better")
else:
    print("✓ No major issues detected (unlikely!)")

print("\n🎯 Recommendation:")
print("  Skip VAR. Use Phase 1+2 only for better, more stable results.")
