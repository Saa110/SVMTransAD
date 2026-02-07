"""
Core HyAD Model Architecture

Transformer-based anomaly detection with dual decoders.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


def positional_encoding(length, depth):
    """Generate positional encodings for transformer."""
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
    Build HyAD model (Phase 1 & 2).
    
    Args:
        window_size: Length of temporal window
        num_features: Number of features
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        ff_dim: Feed-forward dimension
        
    Returns:
        Keras Model with dual decoders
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
    
    # Shared Transformer encoder
    shared_encoder = TransformerBlock(embed_dim, num_heads, ff_dim, name='shared_encoder')
    
    window_encoded = shared_encoder(window_pe, training=True)
    focus_encoded = shared_encoder(focus_pe, training=True)
    
    # Concatenate encodings
    combined = layers.Concatenate(name='concat_encodings')([window_encoded, focus_encoded])
    
    # Dense compression to latent space
    latent = layers.Dense(embed_dim, activation='relu', name='latent')(combined)
    
    # Dual decoders
    decoder1 = TransformerBlock(embed_dim, num_heads, ff_dim, name='decoder1')
    decoder2 = TransformerBlock(embed_dim, num_heads, ff_dim, name='decoder2')
    
    decoded1 = decoder1(latent, training=True)
    decoded2 = decoder2(latent, training=True)
    
    # Output projections
    output1 = layers.Dense(num_features, name='output1')(decoded1)
    output2 = layers.Dense(num_features, name='output2')(decoded2)
    
    model = Model(inputs=[window_input, focus_input], outputs=[output1, output2])
    return model
