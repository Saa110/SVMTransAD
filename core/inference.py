"""
Inference utilities for HyAD model.
"""

import numpy as np
import tensorflow as tf


def infer_hyad_phase12(model, windows):
    """
    Run inference on Phase 1+2 (Transformer reconstruction).
    
    Args:
        model: Trained HyAD model
        windows: Test windows (N, window_size, num_features)
        
    Returns:
        e1, e2: Reconstruction error arrays for Phase 1 and 2
    """
    focus = tf.zeros_like(windows)
    pred1, pred2 = model([windows, focus], training=False)
    
    # Mean squared error across features and time
    e1 = tf.reduce_mean(tf.square(windows - pred1), axis=[1, 2]).numpy()
    e2 = tf.reduce_mean(tf.square(windows - pred2), axis=[1, 2]).numpy()
    
    return e1, e2


def get_latent_representations(model, windows):
    """
    Extract latent representations from encoder.
    
    Args:
        model: Trained HyAD model
        windows: Input windows
        
    Returns:
        latent: Latent representations
    """
    from tensorflow.keras.models import Model
    
    try:
        latent_layer = model.get_layer('latent')
        encoder = Model(inputs=model.input, outputs=latent_layer.output)
    except:
        # Fallback: use concatenated encodings
        concat_layer = model.get_layer('concat_encodings')
        encoder = Model(inputs=model.input, outputs=concat_layer.output)
    
    focus = tf.zeros_like(windows)
    latent = encoder([windows, focus], training=False)
    
    return latent.numpy()
