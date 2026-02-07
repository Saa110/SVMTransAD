"""
Retrain model with more epochs for better performance.
Quick Win #2: Expected F1 improvement +15-25%
"""

import numpy as np
import os
from hyad_complete import build_hyad_model, load_npy_dataset, train_hyad

print("="*60)
print("HyAD Extended Training")
print("="*60)

# Configuration
folder = "processed/SMD"
prefix = "machine-1-1_"
window_size = 30
num_epochs = 15  # Increased from 3

# Load data
print(f"\nLoading dataset from {folder}...")
train_windows, test_windows, labels, test_data = load_npy_dataset(
    folder, prefix, window_size
)
print(f"Train windows: {train_windows.shape}")

# Build model
print("\nBuilding HyAD model...")
model = build_hyad_model(
    window_size=window_size,
    num_features=train_windows.shape[2],
    embed_dim=64,
    num_heads=4,
    ff_dim=128
)

# Train
print(f"\nTraining for {num_epochs} epochs...")
print("(This will take ~10-15 minutes)\n")

train_hyad(model, train_windows, num_epochs=num_epochs, batch_size=64, epsilon=1.01)

# Save
model_path = f"hyad_model_{num_epochs}epochs.keras"
model.save(model_path)
print(f"\n✓ Model saved to {model_path}")

print("\n" + "="*60)
print("NEXT STEPS")
print("="*60)
print("1. Test the new model:")
print(f"   - Edit quick_test.py line 27")
print(f"   - Change: model_path = '{model_path}'")
print("   - Run: python quick_test.py")
print("\n2. Expected improvements:")
print("   - Better score separation")
print("   - Higher recall without sacrificing precision")
print("   - F1 should improve to 0.65-0.75")
print("\n3. Then tune POT with:")
print("   python tune_pot.py")
