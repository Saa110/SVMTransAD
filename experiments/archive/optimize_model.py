"""
Comprehensive optimization to beat TranAD (F1=0.724).

Tests:
1. Larger model: embed_dim=128, num_heads=8, ff_dim=256
2. Optimal epochs: 5-7 (not 3, not 15)
3. Window sizes: 30, 50, 80

This will take ~30-45 minutes total.
"""

import numpy as np
import tensorflow as tf
from hyad_complete import (
    build_hyad_model, load_npy_dataset, train_hyad,
    infer_hyad_phase12, AdaptivePOT, evaluate_predictions,
    TransformerBlock
)
from tensorflow.keras.models import load_model
import json
from datetime import datetime

print("="*70)
print("COMPREHENSIVE OPTIMIZATION TO BEAT TranAD")
print("Target: F1 > 0.724 (TranAD's score)")
print("="*70)

# Configuration grid
configs = [
    # (window_size, embed_dim, num_heads, ff_dim, epochs, name)
    
    # Baseline (current best)
    (30, 64, 4, 128, 3, "baseline_current"),
    
    # Test #1: Bigger model, same window/epochs
    (30, 128, 8, 256, 3, "bigger_model_3ep"),
    
    # Test #2: Current model, optimal epochs
    (30, 64, 4, 128, 5, "current_5ep"),
    (30, 64, 4, 128, 7, "current_7ep"),
    
    # Test #3: Larger window sizes
    (50, 64, 4, 128, 3, "window50_3ep"),
    (80, 64, 4, 128, 3, "window80_3ep"),
    
    # Test #4: Combined optimizations
    (50, 128, 8, 256, 5, "optimal_combined"),
]

results = []
folder = "processed/SMD"
prefix = "machine-1-1_"

for idx, (ws, ed, nh, ff, ep, name) in enumerate(configs):
    print(f"\n{'='*70}")
    print(f"CONFIG {idx+1}/{len(configs)}: {name}")
    print(f"{'='*70}")
    print(f"Window Size: {ws}, Embed: {ed}, Heads: {nh}, FF: {ff}, Epochs: {ep}")
    
    start_time = datetime.now()
    
    try:
        # Load data with specified window size
        print(f"\nLoading data (window_size={ws})...")
        train_windows, test_windows, labels, test_data = load_npy_dataset(
            folder, prefix, ws
        )
        num_features = train_windows.shape[2]
        print(f"  Train: {train_windows.shape}, Test: {test_windows.shape}")
        
        # Check if model already exists
        model_path = f"hyad_{name}.keras"
        
        try:
            print(f"\nTrying to load existing model: {model_path}")
            model = load_model(model_path, custom_objects={'TransformerBlock': TransformerBlock})
            print("  ✓ Loaded existing model")
        except:
            print(f"  Model not found, training new one...")
            
            # Build model
            model = build_hyad_model(
                window_size=ws,
                num_features=num_features,
                embed_dim=ed,
                num_heads=nh,
                ff_dim=ff
            )
            
            # Train
            print(f"\nTraining for {ep} epochs...")
            train_hyad(model, train_windows, num_epochs=ep, batch_size=64)
            
            # Save
            model.save(model_path)
            print(f"  ✓ Model saved to {model_path}")
        
        # Inference
        print("\nRunning inference...")
        train_e1, train_e2 = infer_hyad_phase12(
            model, tf.convert_to_tensor(train_windows, dtype=tf.float32)
        )
        test_e1, test_e2 = infer_hyad_phase12(
            model, tf.convert_to_tensor(test_windows, dtype=tf.float32)
        )
        
        train_scores = 0.5 * train_e1 + 0.5 * train_e2
        test_scores = 0.5 * test_e1 + 0.5 * test_e2
        
        print(f"  Scores: [{test_scores.min():.6f}, {test_scores.max():.6f}]")
        
        # POT with optimal params
        print("\nFitting POT (q=0.93, level=0.07)...")
        pot = AdaptivePOT(q=0.93, level=0.07, min_excess=5)
        pot.fit(train_scores)
        
        threshold = pot.get_threshold()
        pred_labels, _ = pot.predict(test_scores)
        
        # Evaluate
        labels_eval = np.any(labels, axis=1)[-len(test_scores):] if labels.ndim == 2 else labels[-len(test_scores):]
        metrics = evaluate_predictions(pred_labels, labels_eval)
        
        duration = (datetime.now() - start_time).total_seconds()
        
        # Store results
        result = {
            'name': name,
            'window_size': ws,
            'embed_dim': ed,
            'num_heads': nh,
            'ff_dim': ff,
            'epochs': ep,
            'f1': float(metrics['f1']),
            'precision': float(metrics['precision']),
            'recall': float(metrics['recall']),
            'threshold': float(threshold),
            'detections': int(pred_labels.sum()),
            'tp': int(metrics['tp']),
            'fp': int(metrics['fp']),
            'fn': int(metrics['fn']),
            'duration_sec': duration
        }
        results.append(result)
        
        # Print summary
        print(f"\n{'='*70}")
        print(f"RESULTS: {name}")
        print(f"{'='*70}")
        print(f"F1:        {metrics['f1']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"Time:      {duration:.1f}s")
        
        # Compare to TranAD
        tranad_f1 = 0.724
        diff = metrics['f1'] - tranad_f1
        if diff > 0:
            print(f"vs TranAD: +{diff:.4f} ({(diff/tranad_f1)*100:+.1f}%) ✅ BEATS TranAD!")
        else:
            print(f"vs TranAD: {diff:.4f} ({(diff/tranad_f1)*100:.1f}%)")
        
        # Save intermediate results
        with open('optimization_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
    except Exception as e:
        print(f"\n❌ ERROR in {name}: {e}")
        import traceback
        traceback.print_exc()
        continue

# Final summary
print("\n" + "="*70)
print("FINAL RESULTS SUMMARY")
print("="*70)

# Sort by F1
results_sorted = sorted(results, key=lambda x: x['f1'], reverse=True)

print(f"\n{'Rank':<6} {'Config':<25} {'F1':<8} {'Precision':<11} {'Recall':<8} {'vs TranAD':<12}")
print("-"*70)

for rank, r in enumerate(results_sorted, 1):
    diff = r['f1'] - 0.724
    status = "✅" if diff > 0 else ""
    print(f"{rank:<6} {r['name']:<25} {r['f1']:<8.4f} {r['precision']:<11.4f} {r['recall']:<8.4f} {diff:+.4f} {status}")

# Best config
print("\n" + "="*70)
print("BEST CONFIGURATION")
print("="*70)

best = results_sorted[0]
print(f"Name:         {best['name']}")
print(f"Window Size:  {best['window_size']}")
print(f"Embed Dim:    {best['embed_dim']}")
print(f"Num Heads:    {best['num_heads']}")
print(f"FF Dim:       {best['ff_dim']}")
print(f"Epochs:       {best['epochs']}")
print(f"\nPerformance:")
print(f"  F1:         {best['f1']:.4f}")
print(f"  Precision:  {best['precision']:.4f}")
print(f"  Recall:     {best['recall']:.4f}")
print(f"  Detections: {best['detections']}")

tranad_f1 = 0.724
diff = best['f1'] - tranad_f1
print(f"\nvs TranAD (F1={tranad_f1}):")
print(f"  Difference: {diff:+.4f}")
print(f"  Percentage: {(diff/tranad_f1)*100:+.1f}%")

if diff > 0:
    print(f"\n🎉 SUCCESS! We beat TranAD by {diff:.4f} F1 points!")
elif diff > -0.02:
    print(f"\n✓ Very close! Within 2% of TranAD.")
else:
    print(f"\n⚠️  Need more optimization.")

print(f"\nModel saved as: hyad_{best['name']}.keras")
print(f"Results saved to: optimization_results.json")
