"""
Complete HyAD Implementation (3-Phase Architecture)
Hybrid Anomaly Detection with Transformers and VAR
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from scipy.stats import genpareto
import matplotlib.pyplot as plt
from tqdm import tqdm
from tensorflow.keras.models import load_model

# Import VAR forecasting
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.var_forecasting import VARWindowForecaster, HybridVARScorer


def positional_encoding(length, depth):
    """Generate positional encodings."""
    pos = tf.range(length, dtype=tf.float32)[:, tf.newaxis]
    i = tf.range(depth, dtype=tf.float32)[tf.newaxis, :]
    angle_rates = 1 / tf.pow(10000., (2 * (i // 2)) / tf.cast(depth, tf.float32))
    angle_rads = pos * angle_rates
    sines = tf.sin(angle_rads[:, 0::2])
    cosines = tf.cos(angle_rads[:, 1::2])
    return tf.concat([sines, cosines], axis=-1)


class TransformerBlock(layers.Layer):
    """Transformer block with multi-head attention."""
    
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation='relu'),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization()
        self.layernorm2 = layers.LayerNormalization()
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate

    def call(self, inputs, training, mask=None):
        attn_output = self.att(inputs, inputs, attention_mask=mask)
        out1 = self.layernorm1(inputs + self.dropout1(attn_output, training=training))
        ffn_output = self.ffn(out1)
        return self.layernorm2(out1 + self.dropout2(ffn_output, training=training))

    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'ff_dim': self.ff_dim,
            'rate': self.rate,
        })
        return config


def build_hyad_model(window_size, num_features, embed_dim=64, num_heads=4, ff_dim=128):
    """
    Build complete HyAD model (Phase 1 & 2).
    Phase 3 (VAR) is separate as it's fitted per-window during inference.
    
    Architecture matches paper specification with shared encoder.
    """
    # Inputs
    window_input = layers.Input(shape=(window_size, num_features), name='window')
    focus_input = layers.Input(shape=(window_size, num_features), name='focus')
    
    # Project to embedding dimension
    window_proj = layers.Dense(embed_dim, name='window_proj')(window_input)
    focus_proj = layers.Dense(embed_dim, name='focus_proj')(focus_input)
    
    # Positional encoding
    pe = positional_encoding(window_size, embed_dim)
    window_pe = window_proj + pe
    focus_pe = focus_proj + pe
    
    # SHARED Transformer encoder (critical fix)
    shared_encoder = TransformerBlock(embed_dim, num_heads, ff_dim, name='shared_encoder')
    
    window_encoded = shared_encoder(window_pe, training=True)
    focus_encoded = shared_encoder(focus_pe, training=True)
    
    # Concatenate encodings
    combined = layers.Concatenate(name='concat_encodings')([window_encoded, focus_encoded])
    
    # Dense compression to latent space
    latent = layers.Dense(embed_dim, activation='relu', name='latent')(combined)
    
    # Dual decoders
    decoder1 = layers.Dense(num_features, activation='sigmoid', name='decoder1')(latent)
    decoder2 = layers.Dense(num_features, activation='sigmoid', name='decoder2')(latent)
    
    model = Model(inputs=[window_input, focus_input], outputs=[decoder1, decoder2], name='HyAD')
    return model


def create_windows(data, window_size):
    """Create sliding windows from time series data."""
    T, F = data.shape
    windows = []
    focus_scores = []
    
    for t in range(window_size - 1, T):
        window = data[t - window_size + 1:t + 1]
        windows.append(window)
        focus_scores.append(np.zeros_like(window))
    
    return np.array(windows), np.array(focus_scores)


@tf.function
def train_step(model, optimizer, window_batch, epsilon, epoch):
    """Single training step with adversarial loss."""
    focus_batch = tf.zeros_like(window_batch)
    
    with tf.GradientTape(persistent=True) as tape:
        # Phase 1: Initial reconstruction with zero focus
        o1, o2 = model([window_batch, focus_batch], training=True)
        focus_score = tf.math.squared_difference(o1, window_batch)
        
        # Phase 2: Focus-conditioned reconstruction
        _, o2_focus = model([window_batch, focus_score], training=True)
        
        # Dynamic weight scheduling
        n = tf.cast(epoch + 1, tf.float32)
        w_rec = tf.math.pow(epsilon, -n)
        w_adv = 1.0 - w_rec
        
        # Loss functions as per paper
        l1 = w_rec * tf.reduce_mean(tf.square(o1 - window_batch)) + \
             w_adv * tf.reduce_mean(tf.square(o2_focus - window_batch))
        
        l2 = w_rec * tf.reduce_mean(tf.square(o2 - window_batch)) - \
             w_adv * tf.reduce_mean(tf.square(o2_focus - window_batch))
        
        total_loss = l1 + l2
    
    grads = tape.gradient(total_loss, model.trainable_weights)
    optimizer.apply_gradients(zip(grads, model.trainable_weights))
    
    return total_loss, l1, l2


def train_hyad(model, X_windows, num_epochs=10, batch_size=64, epsilon=1.01):
    """Train HyAD model."""
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    dataset = tf.data.Dataset.from_tensor_slices(X_windows).batch(batch_size).shuffle(1000)
    
    for epoch in range(num_epochs):
        total_l1 = total_l2 = count = 0
        
        for step, batch in enumerate(tqdm(dataset, desc=f"Epoch {epoch+1}/{num_epochs}")):
            loss, l1, l2 = train_step(model, optimizer, batch, epsilon, epoch)
            total_l1 += l1.numpy()
            total_l2 += l2.numpy()
            count += 1
        
        print(f"Epoch {epoch+1}: L1={total_l1/count:.5f}, L2={total_l2/count:.5f}")


def infer_hyad_phase12(model, test_windows):
    """
    Inference for Phase 1 & 2 (deep learning components).
    Returns reconstruction errors from both phases.
    """
    focus_zeros = tf.zeros_like(test_windows)
    
    # Phase 1
    o1, _ = model([test_windows, focus_zeros], training=False)
    focus = tf.math.squared_difference(o1, test_windows)
    
    # Phase 2
    _, o2_focus = model([test_windows, focus], training=False)
    
    # Compute errors
    e1 = tf.reduce_mean(tf.square(o1 - test_windows), axis=[1, 2])  # [N]
    e2_focus = tf.reduce_mean(tf.square(o2_focus - test_windows), axis=[1, 2])  # [N]
    
    return e1.numpy(), e2_focus.numpy()


def infer_hyad_full(model, test_windows, test_data_full, window_size, 
                    use_var=True, var_order=3, alpha_weights=None):
    """
    Complete HyAD inference with all 3 phases.
    
    Args:
        model: Trained HyAD model
        test_windows: Windowed test data [N, W, F]
        test_data_full: Full test data for VAR [T, F]
        window_size: Window size
        use_var: Whether to use Phase 3 (VAR)
        var_order: VAR model order
        alpha_weights: [α1, α2, α3] weights for combining scores
        
    Returns:
        combined_scores: Final anomaly scores
        component_scores: Dict with individual phase scores
    """
    # Default weights: equal contribution
    if alpha_weights is None:
        if use_var:
            alpha_weights = [0.4, 0.4, 0.2]  # Phase1, Phase2, VAR
        else:
            alpha_weights = [0.5, 0.5, 0.0]
    
    # Phase 1 & 2: Deep learning
    e1, e2_focus = infer_hyad_phase12(model, test_windows)
    
    # Phase 3: VAR forecasting (if enabled)
    if use_var:
        print("Running Phase 3: VAR forecasting...")
        var_forecaster = VARWindowForecaster(order=var_order)
        e_var = var_forecaster.score_windows(test_data_full, window_size)
        
        # Ensure same length (VAR may produce different length)
        min_len = min(len(e1), len(e2_focus), len(e_var))
        e1 = e1[:min_len]
        e2_focus = e2_focus[:min_len]
        e_var = e_var[:min_len]
    else:
        e_var = np.zeros_like(e1)
    
    # Normalize scores to [0, 1] for fair combination
    def normalize_scores(scores):
        if scores.max() > 0:
            return scores / scores.max()
        return scores
    
    e1_norm = normalize_scores(e1)
    e2_norm = normalize_scores(e2_focus)
    e_var_norm = normalize_scores(e_var)
    
    # Tri-modal fusion
    combined_scores = (alpha_weights[0] * e1_norm + 
                      alpha_weights[1] * e2_norm + 
                      alpha_weights[2] * e_var_norm)
    
    component_scores = {
        'phase1': e1,
        'phase2': e2_focus,
        'phase3_var': e_var,
        'phase1_norm': e1_norm,
        'phase2_norm': e2_norm,
        'phase3_var_norm': e_var_norm
    }
    
    return combined_scores, component_scores


class AdaptivePOT:
    """Peaks-Over-Threshold for dynamic thresholding."""
    
    def __init__(self, q=0.98, level=0.02, min_excess=5):
        self.q = q
        self.level = level
        self.min_excess = min_excess
        self.initialized = False
        self.initial_threshold = None
        self.gpd_params = None
        self.threshold_history = []
        self.excess_buffer = []

    def fit(self, init_scores):
        """Fit POT on initialization scores."""
        self.initial_threshold = np.quantile(init_scores, self.q)
        excesses = init_scores[init_scores > self.initial_threshold] - self.initial_threshold
        
        if len(excesses) < self.min_excess:
            raise ValueError(f"Not enough excesses ({len(excesses)}) to fit GPD.")
        
        self.gpd_params = genpareto.fit(excesses)
        self.initialized = True
        self.threshold_history.append(self.get_threshold())
        self.excess_buffer = list(excesses)

    def get_threshold(self):
        """Get current anomaly threshold."""
        if not self.initialized:
            raise RuntimeError("POT not initialized. Call fit() first.")
        return self.initial_threshold + genpareto.ppf(1 - self.level, *self.gpd_params)

    def predict(self, scores):
        """Predict anomalies based on current threshold."""
        if not self.initialized:
            raise RuntimeError("POT not initialized.")
        
        dynamic_threshold = self.get_threshold()
        self.threshold_history.append(dynamic_threshold)
        binary_labels = (scores > dynamic_threshold).astype(int)
        
        return binary_labels, dynamic_threshold

    def update(self, new_scores):
        """Update POT with new scores (streaming mode)."""
        excesses = new_scores[new_scores > self.initial_threshold] - self.initial_threshold
        
        if len(excesses) > 0:
            self.excess_buffer.extend(excesses)
        
        if len(self.excess_buffer) >= self.min_excess:
            self.gpd_params = genpareto.fit(self.excess_buffer)
            new_threshold = self.get_threshold()
            self.threshold_history.append(new_threshold)


def load_npy_dataset(folder, prefix="", window_size=30, less=False):
    """Load dataset from .npy files."""
    if folder == "processed/Trace_Anomaly":
        train = np.load(os.path.join(folder, "train_x.npy")).astype(np.float32)
        test = np.load(os.path.join(folder, "test_x.npy")).astype(np.float32)
        labels = np.load(os.path.join(folder, "test_y.npy")).astype(int)
    else:
        train = np.load(os.path.join(folder, f"{prefix}train.npy")).astype(np.float32)
        test = np.load(os.path.join(folder, f"{prefix}test.npy")).astype(np.float32)
        labels = np.load(os.path.join(folder, f"{prefix}labels.npy")).astype(int)
    
    if less:
        train = train[:int(0.2 * len(train))]
    
    train_windows, _ = create_windows(train, window_size)
    test_windows, _ = create_windows(test, window_size)
    
    return train_windows, test_windows, labels, test


def evaluate_predictions(pred_labels, true_labels):
    """Compute evaluation metrics."""
    # Align lengths
    min_len = min(len(pred_labels), len(true_labels))
    pred = pred_labels[:min_len]
    true = true_labels[:min_len]
    
    tp = np.sum((pred == 1) & (true == 1))
    fp = np.sum((pred == 1) & (true == 0))
    fn = np.sum((pred == 0) & (true == 1))
    tn = np.sum((pred == 0) & (true == 0))
    
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-10)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn
    }


if __name__ == "__main__":
    print("="*60)
    print("HyAD: Hybrid Anomaly Detection (3-Phase Architecture)")
    print("="*60)
    
    # Configuration
    folder = "processed/SMD"
    prefix = "machine-1-1_"
    window_size = 30
    less = False
    use_var_phase = True  # Set to False to test without Phase 3
    var_order = 3
    
    # Load data
    print(f"\nLoading dataset from {folder}...")
    train_windows, test_windows, labels, test_data = load_npy_dataset(
        folder, prefix, window_size, less
    )
    print(f"Train windows: {train_windows.shape}")
    print(f"Test windows: {test_windows.shape}")
    print(f"Labels: {labels.shape}")
    
    # Build or load model
    model_path = "hyad_model.keras"
    if os.path.exists(model_path):
        print(f"\nLoading existing model from {model_path}...")
        model = load_model(model_path, custom_objects={'TransformerBlock': TransformerBlock})
    else:
        print("\nBuilding new HyAD model...")
        model = build_hyad_model(
            window_size=window_size,
            num_features=train_windows.shape[2],
            embed_dim=64,
            num_heads=4,
            ff_dim=128
        )
        
        print("\nTraining HyAD...")
        train_hyad(model, train_windows, num_epochs=3, batch_size=64)
        model.save(model_path)
        print(f"Model saved to {model_path}")
    
    # Inference
    print("\n" + "="*60)
    print("Running Full HyAD Inference (Phase 1 + 2 + 3)")
    print("="*60)
    
    # Get training scores for POT fitting
    train_scores_combined, _ = infer_hyad_full(
        model,
        tf.convert_to_tensor(train_windows, dtype=tf.float32),
        test_data,  # Not used for training inference
        window_size,
        use_var=False  # Don't use VAR for training scores
    )
    
    # Get test scores with all phases
    test_scores_combined, component_scores = infer_hyad_full(
        model,
        tf.convert_to_tensor(test_windows, dtype=tf.float32),
        test_data,
        window_size,
        use_var=use_var_phase,
        var_order=var_order,
        alpha_weights=[0.4, 0.4, 0.2] if use_var_phase else [0.5, 0.5, 0.0]
    )
    
    # POT thresholding
    print("\nFitting POT threshold...")
    pot = AdaptivePOT(q=0.90, level=0.05, min_excess=5)
    pot.fit(train_scores_combined)
    
    # Predict
    pred_labels, final_threshold = pot.predict(test_scores_combined)
    
    # Evaluate
    labels_eval = labels[-len(pred_labels):] if labels.ndim == 1 else np.any(labels, axis=1)[-len(pred_labels):]
    metrics = evaluate_predictions(pred_labels, labels_eval)
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Configuration:")
    print(f"  - Window size: {window_size}")
    print(f"  - Phase 3 (VAR) enabled: {use_var_phase}")
    print(f"  - VAR order: {var_order if use_var_phase else 'N/A'}")
    print(f"\nMetrics:")
    print(f"  - Precision: {metrics['precision']:.3f}")
    print(f"  - Recall: {metrics['recall']:.3f}")
    print(f"  - F1 Score: {metrics['f1']:.3f}")
    print(f"  - Threshold: {final_threshold:.4f}")
    
    # Plot results
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Plot 1: Component scores
    ax = axes[0]
    x = np.arange(len(test_scores_combined))
    ax.plot(x, component_scores['phase1_norm'], label='Phase 1 (D1)', alpha=0.7)
    ax.plot(x, component_scores['phase2_norm'], label='Phase 2 (D2+Focus)', alpha=0.7)
    if use_var_phase:
        ax.plot(x, component_scores['phase3_var_norm'], label='Phase 3 (VAR)', alpha=0.7)
    ax.set_title("Component Scores (Normalized)")
    ax.set_xlabel("Window Index")
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Combined scores and detections
    ax = axes[1]
    ax.plot(x, test_scores_combined, label='Combined Score', alpha=0.7, color='blue')
    ax.axhline(final_threshold, color='red', linestyle='--', label='POT Threshold')
    ax.scatter(x[pred_labels == 1], test_scores_combined[pred_labels == 1], 
               color='red', label='Detected Anomalies', zorder=5, s=20)
    ax.set_title("HyAD Anomaly Detection")
    ax.set_xlabel("Window Index")
    ax.set_ylabel("Anomaly Score")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Confusion visualization
    ax = axes[2]
    ax.plot(x, labels_eval[:len(x)], label='Ground Truth', alpha=0.7, color='green')
    ax.plot(x, pred_labels, label='Predictions', alpha=0.7, color='orange')
    ax.set_title("Ground Truth vs Predictions")
    ax.set_xlabel("Window Index")
    ax.set_ylabel("Label")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([-0.1, 1.1])
    
    plt.tight_layout()
    plt.savefig('hyad_results.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to hyad_results.png")
    plt.show()
