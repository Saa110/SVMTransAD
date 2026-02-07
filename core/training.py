"""
Training utilities for HyAD model.
"""

import tensorflow as tf
from tqdm import tqdm


def train_hyad(model, train_windows, num_epochs=3, batch_size=64, verbose=True):
    """
    Train HyAD model with dual reconstruction objectives.
    
    Args:
        model: Keras Model
        train_windows: Training data (N, window_size, num_features)
        num_epochs: Number of training epochs
        batch_size: Batch size
        verbose: Show progress bar
    """
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    
    @tf.function
    def train_step(batch):
        focus = tf.zeros_like(batch)  # Focus on reconstruction (all zeros)
        
        with tf.GradientTape() as tape:
            pred1, pred2 = model([batch, focus], training=True)
            
            # Phase 1: Normal reconstruction
            loss1 = tf.reduce_mean(tf.square(batch - pred1))
            
            # Phase 2: Focus-conditioned reconstruction  
            loss2 = tf.reduce_mean(tf.square(batch - pred2))
            
            # Combined loss
            total_loss = loss1 + loss2
        
        grads = tape.gradient(total_loss, model.trainable_weights)
        optimizer.apply_gradients(zip(grads, model.trainable_weights))
        
        return loss1, loss2
    
    # Training loop
    dataset = tf.data.Dataset.from_tensor_slices(train_windows)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    for epoch in range(num_epochs):
        epoch_losses1 = []
        epoch_losses2 = []
        
        iterator = tqdm(dataset, desc=f"Epoch {epoch+1}/{num_epochs}") if verbose else dataset
        
        for batch in iterator:
            l1, l2 = train_step(batch)
            epoch_losses1.append(l1.numpy())
            epoch_losses2.append(l2.numpy())
        
        avg_l1 = sum(epoch_losses1) / len(epoch_losses1)
        avg_l2 = sum(epoch_losses2) / len(epoch_losses2)
        
        if verbose:
            print(f"Epoch {epoch+1}: L1={avg_l1:.5f}, L2={avg_l2:.5f}")
