"""
Evaluation metrics for anomaly detection.
"""

import numpy as np


def evaluate_predictions(pred_labels, true_labels):
    """
    Compute standard anomaly detection metrics.
    
    Args:
        pred_labels: Binary predictions
        true_labels: Ground truth binary labels
        
    Returns:
        Dictionary with precision, recall, F1, and confusion matrix values
    """
    tp = np.sum((pred_labels == 1) & (true_labels == 1))
    fp = np.sum((pred_labels == 1) & (true_labels == 0))
    fn = np.sum((pred_labels == 0) & (true_labels == 1))
    tn = np.sum((pred_labels == 0) & (true_labels == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn
    }


def point_adjust(labels, predictions):
    """
    Point-adjust predictions (reward detecting any point in anomaly segment).
    
    Args:
        labels: True binary labels
        predictions: Predicted binary labels
        
    Returns:
        Adjusted predictions
    """
    # Find anomaly segments
    segments = []
    start = None
    
    for i, label in enumerate(labels):
        if label == 1 and start is None:
            start = i
        elif label == 0 and start is not None:
            segments.append((start, i))
            start = None
    
    if start is not None:
        segments.append((start, len(labels)))
    
    # Adjust predictions
    adjusted = predictions.copy()
    for start, end in segments:
        if np.any(predictions[start:end] == 1):
            # Detected at least one point in segment → mark whole segment
            adjusted[start:end] = 1
    
    return adjusted
