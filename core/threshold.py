"""
Thresholding methods for anomaly detection.
"""

import numpy as np
from scipy.stats import genpareto


class AdaptivePOT:
    """Peaks-Over-Threshold anomaly detection."""
    
    def __init__(self, q=0.93, level=0.07, min_excess=5):
        """
        Initialize POT detector.
        
        Args:
            q: Quantile for initial threshold
            level: Level for extreme value theory
            min_excess: Minimum number of excesses for stable fitting
        """
        self.q = q
        self.level = level
        self.min_excess = min_excess
        self.threshold = None
        self.scale = None
        self.shape = None
        
    def fit(self, init_scores):
        """Fit POT on initialization scores."""
        self.initial_threshold = np.quantile(init_scores, self.q)
        
        # Get excesses
        exceeds = init_scores > self.initial_threshold
        excesses = init_scores[exceeds] - self.initial_threshold
        
        if len(excesses) < self.min_excess:
            # Not enough data, use simple threshold
            self.threshold = np.quantile(init_scores, self.q + self.level)
            return
        
        # Fit Generalized Pareto Distribution
        try:
            self.shape, _, self.scale = genpareto.fit(excesses, floc=0)
            
            # Calculate threshold
            n = len(init_scores)
            n_exceed = len(excesses)
            gamma = n_exceed / n
            
            threshold_excess = genpareto.ppf(1 - self.level * gamma, self.shape, scale=self.scale)
            self.threshold = self.initial_threshold + threshold_excess
            
        except:
            # Fit failed, use quantile
            self.threshold = np.quantile(init_scores, self.q + self.level)
    
    def predict(self, scores):
        """
        Predict anomalies.
        
        Args:
            scores: Anomaly scores
            
        Returns:
            labels: Binary predictions
            threshold: Applied threshold
        """
        if self.threshold is None:
            raise ValueError("Must call fit() before predict()")
        
        labels = (scores > self.threshold).astype(int)
        return labels, self.threshold
    
    def get_threshold(self):
        """Get the detection threshold."""
        return self.threshold
