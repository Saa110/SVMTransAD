import os
from tensorflow.keras import layers, Model
import numpy as np
from scipy.stats import genpareto
import matplotlib.pyplot as plt
import tensorflow as tf
from tqdm import tqdm
from tensorflow.keras.models import load_model
def load_npy_dataset(folder, prefix="", window_size=30, less=False):
    """
    Load dataset from .npy files and prepare windows.

    Args:
        folder: directory containing .npy files
        prefix: e.g., 'machine-1-1_' for SMD
        window_size: length of sliding window
        less: use smaller subset of training data

    Returns:
        train_windows: [N_train, window_size, F]
        test_windows: [N_test, window_size, F]
        labels: [T_test] or [T_test, F]
    """
    if folder == "processed/Trace_Anomaly":
        train = np.load(os.path.join(folder, f"train_x.npy")).astype(np.float32)
        test = np.load(os.path.join(folder, f"test_x.npy")).astype(np.float32)
        labels = np.load(os.path.join(folder, f"test_y.npy")).astype(int)
    else:
        train = np.load(os.path.join(folder, f"{prefix}train.npy")).astype(np.float32)
        test = np.load(os.path.join(folder, f"{prefix}test.npy")).astype(np.float32)
        labels = np.load(os.path.join(folder, f"{prefix}labels.npy")).astype(int)

    if less:
        train = train[:int(0.2 * len(train))]

    train_windows, _ = create_windows(train, window_size)
    test_windows, _ = create_windows(test, window_size)

    return train_windows, test_windows, labels

def positional_encoding(length, depth):
    pos = tf.range(length, dtype=tf.float32)[:, tf.newaxis]
    i = tf.range(depth, dtype=tf.float32)[tf.newaxis, :]
    angle_rates = 1 / tf.pow(10000., (2 * (i // 2)) / tf.cast(depth, tf.float32))
    angle_rads = pos * angle_rates
    sines = tf.sin(angle_rads[:, 0::2])
    cosines = tf.cos(angle_rads[:, 1::2])
    return tf.concat([sines, cosines], axis=-1)

class TransformerBlock(layers.Layer):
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

def build_tranad_model(window_size, num_features, embed_dim=64, num_heads=4, ff_dim=128):
    # Inputs: window [B, W, F] and focus score [B, W, F]
    window_input = layers.Input(shape=(window_size, num_features))
    focus_input = layers.Input(shape=(window_size, num_features))

    # Apply positional encoding
    # Project input to embedding dimension
    window_proj = layers.Dense(embed_dim)(window_input)
    focus_proj = layers.Dense(embed_dim)(focus_input)

    # Apply positional encoding (should be [window_size, embed_dim])
    pe = positional_encoding(window_size, embed_dim)
    window_pe = window_proj + pe
    focus_pe = focus_proj + pe

    # Context encoder (self-attention over full sequence)
    context_encoded = TransformerBlock(embed_dim, num_heads, ff_dim)(focus_pe, training=True)

    # Window encoder (masked attention)
    # (simplified without look-ahead mask here for brevity)
    window_encoded = TransformerBlock(embed_dim, num_heads, ff_dim)(window_pe, training=True)

    # Combine window + context
    combined = layers.Concatenate()([window_encoded, context_encoded])
    encoded = layers.Dense(embed_dim, activation='relu')(combined)

    # Two decoders (for adversarial training)
    decoder1 = layers.Dense(num_features, activation='sigmoid', name='decoder1')(encoded)
    decoder2 = layers.Dense(num_features, activation='sigmoid', name='decoder2')(encoded)

    return Model(inputs=[window_input, focus_input], outputs=[decoder1, decoder2])

def create_windows(data, window_size):
    """
    Create sliding windows from multivariate time series.

    Args:
        data: ndarray of shape [T, F] (T time steps, F features)
        window_size: Size of each window

    Returns:
        window_tensor: shape [N, window_size, F]
        focus_tensor: shape [N, window_size, F] (initially zeros)
    """
    T, F = data.shape
    windows = []
    focus_scores = []
    for t in range(window_size - 1, T):
        window = data[t - window_size + 1:t + 1]
        windows.append(window)
        focus_scores.append(np.zeros_like(window))  # zeros at first

    return np.array(windows), np.array(focus_scores)

@tf.function
def train_step(model, optimizer, window_batch, epsilon, epoch):
    # Initial focus is zeros
    focus_batch = tf.zeros_like(window_batch)

    with tf.GradientTape(persistent=True) as tape:
        # Phase 1 — two decoders
        o1, o2 = model([window_batch, focus_batch], training=True)
        focus_score = tf.math.squared_difference(o1, window_batch)  # shape: [B, T, F]

        # Phase 2 — decoder2 re-used
        _, o2_focus = model([window_batch, focus_score], training=True)

        # Compute losses
        n = tf.cast(epoch + 1, tf.float32)
        w_rec = tf.math.pow(epsilon, -n)
        w_adv = 1.0 - w_rec

        # L1: decoder1 (reconstruction + adversarial assist)
        l1 = w_rec * tf.reduce_mean(tf.square(o1 - window_batch)) + \
             w_adv * tf.reduce_mean(tf.square(o2_focus - window_batch))

        # L2: decoder2 (adversarial)
        l2 = w_rec * tf.reduce_mean(tf.square(o2 - window_batch)) - \
             w_adv * tf.reduce_mean(tf.square(o2_focus - window_batch))

        total_loss = l1 + l2

    # Compute gradients
    grads = tape.gradient(total_loss, model.trainable_weights)
    optimizer.apply_gradients(zip(grads, model.trainable_weights))
    return total_loss, l1, l2

def train_tranad(model, X_windows, num_epochs=10, batch_size=64, epsilon=1.01):
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    dataset = tf.data.Dataset.from_tensor_slices(X_windows).batch(batch_size).shuffle(1000)

    for epoch in range(num_epochs):
        total_l1 = total_l2 = count = 0
        # Use tqdm for progress bar
        for step, batch in enumerate(tqdm(dataset, desc=f"Epoch {epoch+1}")):
            loss, l1, l2 = train_step(model, optimizer, batch, epsilon, epoch)
            total_l1 += l1.numpy()
            total_l2 += l2.numpy()
            count += 1
        print(f"Epoch {epoch+1}: L1 = {total_l1 / count:.5f}, L2 = {total_l2 / count:.5f}")

def infer_tranad(model, test_windows):
    focus_zeros = tf.zeros_like(test_windows)

    # Phase 1: initial reconstruction
    o1, _ = model([test_windows, focus_zeros], training=False)
    focus = tf.math.squared_difference(o1, test_windows)

    # Phase 2: focus-conditioned reconstruction
    _, o2_focus = model([test_windows, focus], training=False)

    # Final anomaly score
    score1 = tf.reduce_mean(tf.square(o1 - test_windows), axis=[1, 2])  # [B]
    score2 = tf.reduce_mean(tf.square(o2_focus - test_windows), axis=[1, 2])  # [B]
    anomaly_scores = 0.5 * (score1 + score2)

    return anomaly_scores.numpy()

class AdaptivePOT:
    def __init__(self, q=0.98, level=0.02, min_excess=5):
        self.q = q
        self.level = level
        self.min_excess = min_excess
        self.initialized = False
        self.initial_threshold = None
        self.gpd_params = None
        self.threshold_history = []  # Track threshold changes
        self.excess_buffer = []      # Buffer for accumulating excesses

    def fit(self, init_scores):
        self.initial_threshold = np.quantile(init_scores, self.q)
        excesses = init_scores[init_scores > self.initial_threshold] - self.initial_threshold
        if len(excesses) < self.min_excess:
            raise ValueError("Not enough excesses to fit GPD.")
        self.gpd_params = genpareto.fit(excesses)
        self.initialized = True
        self.threshold_history.append(self.get_threshold())
        self.excess_buffer = list(excesses)  # Start buffer with initial excesses

    def get_threshold(self):
        if not self.initialized:
            raise RuntimeError("POT not initialized. Call fit() first.")
        return self.initial_threshold + genpareto.ppf(1 - self.level, *self.gpd_params)

    def predict(self, scores):
        if not self.initialized:
            raise RuntimeError("POT not initialized. Call fit() first.")
        dynamic_threshold = self.get_threshold()
        self.threshold_history.append(dynamic_threshold)
        binary_labels = (scores > dynamic_threshold).astype(int)
        return binary_labels, dynamic_threshold

    def update(self, new_scores):
        excesses = new_scores[new_scores > self.initial_threshold] - self.initial_threshold
        if len(excesses) > 0:
            self.excess_buffer.extend(excesses)
        if len(self.excess_buffer) >= self.min_excess:
            self.gpd_params = genpareto.fit(self.excess_buffer)
            new_threshold = self.get_threshold()
            self.threshold_history.append(new_threshold)
            print(f"[POT] Updated threshold: {new_threshold}")


if __name__ == "__main__":
    folder = "processed/SMD"
    prefix = "machine-1-1_"  # Or "" if no prefix
    window_size = 30
    less = False

    # Load from .npy files
    train_windows, test_windows, labels = load_npy_dataset(folder, prefix, window_size, less)

    # Check if model exists
    model_path = "tranad_model.keras"
    if os.path.exists(model_path):
        print("Loading existing model...")
        model = load_model(model_path, custom_objects={'TransformerBlock': TransformerBlock})
    else:
        print("Training new model...")
        model = build_tranad_model(window_size, num_features=train_windows.shape[2])
        train_tranad(model, train_windows, num_epochs=3)
        # Save the trained model
        model.save(model_path)  # Keras format

    # Inference for train set (for POT fitting)
    train_scores = infer_tranad(model, tf.convert_to_tensor(train_windows, dtype=tf.float32))

    # Initialize and fit AdaptivePOT
    pot = AdaptivePOT(q=0.90, level=0.05, min_excess=5)
    pot.fit(train_scores)

    # Inference for test set
    scores = infer_tranad(model, tf.convert_to_tensor(test_windows, dtype=tf.float32))

    # Streaming thresholding and prediction
    stream_pred_labels = []
    stream_thresholds = []
    for i in range(len(scores)):
        # Predict using current threshold
        pred, threshold = pot.predict(np.array([scores[i]]))
        stream_pred_labels.append(pred[0])
        stream_thresholds.append(threshold)
        # Update POT with the new score (simulate online/streaming)
        pot.update(np.array([scores[i]]))
        print(f"[Main] Step {i}, Score: {scores[i]}, Threshold: {threshold}")

    # Convert to numpy arrays
    stream_pred_labels = np.array(stream_pred_labels)
    stream_thresholds = np.array(stream_thresholds)

    # Evaluate if labels exist
    labels_eval = labels[-len(stream_pred_labels):] if labels.ndim == 1 else np.any(labels, axis=1)[-len(stream_pred_labels):]
    tp = np.sum((stream_pred_labels == 1) & (labels_eval == 1))
    precision = tp / max(np.sum(stream_pred_labels), 1)
    recall = tp / max(np.sum(labels_eval), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1)
    print(f"Final Threshold: {stream_thresholds[-1]:.4f} | Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}")

    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot 1: Anomaly scores and threshold
    ax1.plot(scores, label='Anomaly Score', alpha=0.7)
    ax1.plot(stream_thresholds, color='red', linestyle='--', label='Dynamic POT Threshold')
    ax1.scatter(np.where(stream_pred_labels)[0], scores[stream_pred_labels == 1], color='red', label='Anomalies', zorder=5)
    ax1.set_title("TranAD Anomaly Detection")
    ax1.set_xlabel("Time Window Index")
    ax1.set_ylabel("Score")
    ax1.legend()
    
    # Add metrics as text on the first plot
    metrics_text = f"Final Threshold: {stream_thresholds[-1]:.4f}\nPrecision: {precision:.3f}\nRecall: {recall:.3f}\nF1: {f1:.3f}"
    ax1.text(0.99, 0.95, metrics_text, fontsize=10, color='black',
             ha='right', va='top', transform=ax1.transAxes,
             bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray'))
    
    # Plot 2: Threshold changes over time
    ax2.plot(stream_thresholds, label='Dynamic Threshold', color='green', linewidth=2)
    ax2.set_title("POT Threshold Changes Over Time")
    ax2.set_xlabel("Update Step")
    ax2.set_ylabel("Threshold Value")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
