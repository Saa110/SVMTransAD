"""
HyAD Ablation Study & Evaluation Framework

This script runs comprehensive ablation studies to validate
the contribution of each phase in the HyAD architecture.
"""

import numpy as np
import os
import json
import pandas as pd
from datetime import datetime
import tensorflow as tf
from hyad_complete import (
    build_hyad_model, load_npy_dataset, train_hyad, 
    infer_hyad_full, AdaptivePOT, evaluate_predictions,
    TransformerBlock
)


class HyADAblationStudy:
    """Run ablation studies for HyAD architecture."""
    
    def __init__(self, dataset_folder, prefix, window_size=30):
        self.dataset_folder = dataset_folder
        self.prefix = prefix
        self.window_size = window_size
        self.results = {}
        
    def load_data(self, less=False):
        """Load dataset."""
        print(f"Loading dataset: {self.dataset_folder}/{self.prefix}")
        self.train_windows, self.test_windows, self.labels, self.test_data = \
            load_npy_dataset(self.dataset_folder, self.prefix, self.window_size, less)
        print(f"  Train: {self.train_windows.shape}, Test: {self.test_windows.shape}")
        
    def train_or_load_model(self, model_name="hyad_ablation.keras", force_retrain=False):
        """Train or load model."""
        model_path = f"models/{model_name}"
        os.makedirs("models", exist_ok=True)
        
        if os.path.exists(model_path) and not force_retrain:
            print(f"Loading model from {model_path}...")
            self.model = tf.keras.models.load_model(
                model_path, 
                custom_objects={'TransformerBlock': TransformerBlock}
            )
        else:
            print("Training new model...")
            self.model = build_hyad_model(
                self.window_size,
                self.train_windows.shape[2],
                embed_dim=64,
                num_heads=4,
                ff_dim=128
            )
            train_hyad(self.model, self.train_windows, num_epochs=5)
            self.model.save(model_path)
            print(f"Model saved to {model_path}")
    
    def run_configuration(self, config_name, use_var, alpha_weights, var_order=3):
        """
        Run single configuration and evaluate.
        
        Args:
            config_name: Name for this configuration
            use_var: Whether to use Phase 3
            alpha_weights: [α1, α2, α3] for score combination
            var_order: VAR model order
            
        Returns:
            metrics: Dict with evaluation metrics
        """
        print(f"\n{'='*60}")
        print(f"Configuration: {config_name}")
        print(f"  Use VAR: {use_var}")
        print(f"  Weights: {alpha_weights}")
        print(f"  VAR Order: {var_order if use_var else 'N/A'}")
        print(f"{'='*60}")
        
        # Get training scores for POT (without VAR for speed)
        train_scores, _ = infer_hyad_full(
            self.model,
            tf.convert_to_tensor(self.train_windows, dtype=tf.float32),
            self.test_data,
            self.window_size,
            use_var=False,
            alpha_weights=[0.5, 0.5, 0.0]
        )
        
        # Get test scores with specified configuration
        test_scores, component_scores = infer_hyad_full(
            self.model,
            tf.convert_to_tensor(self.test_windows, dtype=tf.float32),
            self.test_data,
            self.window_size,
            use_var=use_var,
            var_order=var_order,
            alpha_weights=alpha_weights
        )
        
        # POT thresholding
        pot = AdaptivePOT(q=0.90, level=0.05)
        pot.fit(train_scores)
        pred_labels, threshold = pot.predict(test_scores)
        
        # Evaluate
        labels_eval = (self.labels[-len(pred_labels):] if self.labels.ndim == 1 
                      else np.any(self.labels, axis=1)[-len(pred_labels):])
        metrics = evaluate_predictions(pred_labels, labels_eval)
        metrics['threshold'] = threshold
        metrics['config_name'] = config_name
        
        # Store component scores for analysis
        metrics['component_stats'] = {
            'phase1_mean': float(np.mean(component_scores['phase1'])),
            'phase1_std': float(np.std(component_scores['phase1'])),
            'phase2_mean': float(np.mean(component_scores['phase2'])),
            'phase2_std': float(np.std(component_scores['phase2'])),
        }
        
        if use_var:
            metrics['component_stats']['phase3_mean'] = float(np.mean(component_scores['phase3_var']))
            metrics['component_stats']['phase3_std'] = float(np.std(component_scores['phase3_var']))
        
        print(f"\nResults:")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1: {metrics['f1']:.4f}")
        
        return metrics
    
    def run_ablation_study(self):
        """Run complete ablation study with all configurations."""
        configs = [
            # Phase 1 only
            {
                'name': 'Phase1_Only',
                'use_var': False,
                'alpha_weights': [1.0, 0.0, 0.0],
                'var_order': 0
            },
            # Phase 1 + 2
            {
                'name': 'Phase1+2',
                'use_var': False,
                'alpha_weights': [0.5, 0.5, 0.0],
                'var_order': 0
            },
            # Full (equal weights)
            {
                'name': 'Full_Equal',
                'use_var': True,
                'alpha_weights': [0.33, 0.33, 0.34],
                'var_order': 3
            },
            # Full (paper weights)
            {
                'name': 'Full_Paper',
                'use_var': True,
                'alpha_weights': [0.4, 0.4, 0.2],
                'var_order': 3
            },
            # VAR order variations
            {
                'name': 'Full_VAR_Order_5',
                'use_var': True,
                'alpha_weights': [0.4, 0.4, 0.2],
                'var_order': 5
            },
        ]
        
        results = []
        for config in configs:
            metrics = self.run_configuration(
                config['name'],
                config['use_var'],
                config['alpha_weights'],
                config['var_order']
            )
            results.append(metrics)
        
        self.results = results
        return results
    
    def save_results(self, output_file='ablation_results.json'):
        """Save results to file."""
        os.makedirs('results', exist_ok=True)
        output_path = os.path.join('results', output_file)
        
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\nResults saved to {output_path}")
        
        # Also save as CSV for easy viewing
        df = pd.DataFrame(self.results)
        csv_path = output_path.replace('.json', '.csv')
        df.to_csv(csv_path, index=False)
        print(f"CSV saved to {csv_path}")
        
    def print_summary(self):
        """Print summary comparison."""
        print("\n" + "="*80)
        print("ABLATION STUDY SUMMARY")
        print("="*80)
        
        df = pd.DataFrame(self.results)
        summary = df[['config_name', 'precision', 'recall', 'f1']].copy()
        summary = summary.round(4)
        
        print(summary.to_string(index=False))
        print("\n" + "="*80)
        
        # Find best configuration
        best_idx = df['f1'].idxmax()
        best_config = df.iloc[best_idx]
        
        print(f"\nBest Configuration: {best_config['config_name']}")
        print(f"  F1 Score: {best_config['f1']:.4f}")
        print(f"  Precision: {best_config['precision']:.4f}")
        print(f"  Recall: {best_config['recall']:.4f}")
        
        # Compare Phase1+2 vs Full
        phase12_f1 = df[df['config_name'] == 'Phase1+2']['f1'].values[0]
        full_f1 = df[df['config_name'] == 'Full_Paper']['f1'].values[0]
        improvement = ((full_f1 - phase12_f1) / phase12_f1) * 100
        
        print(f"\nVAR Contribution Analysis:")
        print(f"  Phase1+2 F1: {phase12_f1:.4f}")
        print(f"  Full (with VAR) F1: {full_f1:.4f}")
        print(f"  Improvement: {improvement:+.2f}%")
        
        if improvement < 2:
            print("  ⚠️  VAR provides <2% improvement - may not justify complexity")
        elif improvement < 5:
            print("  ℹ️  VAR provides modest improvement")
        else:
            print("  ✓ VAR provides significant improvement")


def run_multiple_datasets():
    """Run ablation on multiple datasets."""
    datasets = [
        {'folder': 'processed/SMD', 'prefix': 'machine-1-1_', 'name': 'SMD-1-1'},
        # Add more datasets as needed
    ]
    
    all_results = {}
    
    for dataset in datasets:
        print(f"\n{'#'*80}")
        print(f"# Dataset: {dataset['name']}")
        print(f"{'#'*80}\n")
        
        study = HyADAblationStudy(dataset['folder'], dataset['prefix'])
        study.load_data()
        study.train_or_load_model(f"hyad_{dataset['name']}.keras")
        results = study.run_ablation_study()
        study.save_results(f"ablation_{dataset['name']}.json")
        study.print_summary()
        
        all_results[dataset['name']] = results
    
    return all_results


if __name__ == "__main__":
    print("HyAD Ablation Study Framework")
    print("="*80)
    
    # Run on single dataset
    study = HyADAblationStudy('processed/SMD', 'machine-1-1_', window_size=30)
    study.load_data(less=False)
    study.train_or_load_model(force_retrain=False)
    
    # Run ablation study
    results = study.run_ablation_study()
    
    # Save and display results
    study.save_results()
    study.print_summary()
    
    print("\n✓ Ablation study complete!")
