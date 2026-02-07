"""
Phase 3: VAR Forecasting Module for HyAD
Implements Vector Autoregression for statistical anomaly scoring
"""

import numpy as np
from statsmodels.tsa.api import VAR
from statsmodels.tools.sm_exceptions import ConvergenceWarning
import warnings

warnings.filterwarnings('ignore', category=ConvergenceWarning)


class VARForecaster:
    """
    Vector AutoRegression forecaster for Phase 3 of HyAD.
    
    Provides statistical anomaly scores based on VAR model predictions.
    Implements graceful fallback when VAR fitting fails.
    """
    
    def __init__(self, order=5, lookback=100, min_samples=50):
        """
        Initialize VAR forecaster.
        
        Args:
            order: VAR model order (p in VAR(p))
            lookback: Number of historical points to use for fitting
            min_samples: Minimum samples required for fitting
        """
        self.order = order
        self.lookback = lookback
        self.min_samples = min_samples
        self.fit_success_rate = []
        
    def forecast_single(self, history):
        """
        Forecast next timestep using VAR on historical data.
        
        Args:
            history: Array of shape [T, F] where T >= min_samples
            
        Returns:
            forecast: Array of shape [F] - predicted values
            success: bool - whether VAR fitting succeeded
        """
        try:
            # Ensure sufficient history
            if len(history) < self.min_samples:
                return None, False
            
            # Take lookback window
            data = history[-self.lookback:] if len(history) > self.lookback else history
            
            # Fit VAR model
            model = VAR(data)
            fitted = model.fit(maxlags=self.order, ic='aic', verbose=False)
            
            # Forecast one step ahead
            forecast = fitted.forecast(data, steps=1)[0]
            
            return forecast, True
            
        except Exception as e:
            # Graceful fallback on any error
            return None, False
    
    def compute_var_errors(self, data, window_size=30):
        """
        Compute VAR forecasting errors for entire time series.
        
        Args:
            data: Array of shape [T, F]
            window_size: Size of sliding window
            
        Returns:
            var_errors: Array of shape [T - window_size] - MSE errors
            success_rate: Fraction of successful fits
        """
        T, F = data.shape
        var_errors = []
        successes = []
        
        # For each position after initial window
        for t in range(window_size, T):
            # Get history up to current point
            history = data[:t]
            actual = data[t]
            
            # Try to forecast
            forecast, success = self.forecast_single(history)
            successes.append(success)
            
            if success and forecast is not None:
                # Compute MSE
                error = np.mean((actual - forecast) ** 2)
                var_errors.append(error)
            else:
                # Neutral score on failure
                var_errors.append(0.0)
        
        success_rate = np.mean(successes) if successes else 0.0
        self.fit_success_rate.append(success_rate)
        
        return np.array(var_errors), success_rate


class VARWindowForecaster:
    """
    VAR forecaster adapted for sliding window input.
    Compatible with HyAD's window-based architecture.
    """
    
    def __init__(self, order=3, min_window_for_var=10):
        """
        Initialize window-based VAR forecaster.
        
        Args:
            order: VAR model order
            min_window_for_var: Minimum window size to attempt VAR
        """
        self.order = order
        self.min_window_for_var = min_window_for_var
        
    def score_windows(self, test_data, window_size=30):
        """
        Score windows using VAR forecasting.
        
        Args:
            test_data: Array of shape [T, F] - full test data
            window_size: Size of each window
            
        Returns:
            var_scores: Array of length (T - window_size + 1)
        """
        T, F = test_data.shape
        var_scores = []
        
        for t in range(window_size - 1, T):
            # Get current window
            window_start = t - window_size + 1
            window = test_data[window_start:t+1]
            
            # Try to fit VAR on this window and predict last point
            score = self._score_single_window(window)
            var_scores.append(score)
        
        return np.array(var_scores)
    
    def _score_single_window(self, window):
        """
        Score a single window using VAR.
        
        Args:
            window: Array of shape [window_size, F]
            
        Returns:
            score: Scalar anomaly score
        """
        try:
            window_size, F = window.shape
            
            # Need enough points for VAR
            if window_size < self.min_window_for_var:
                return 0.0
            
            # Use all but last point to predict last point
            train = window[:-1]
            actual = window[-1]
            
            # Fit VAR
            model = VAR(train)
            fitted = model.fit(maxlags=min(self.order, len(train) - 2), ic='aic', verbose=False)
            
            # Forecast
            forecast = fitted.forecast(train, steps=1)[0]
            
            # MSE between forecast and actual
            mse = np.mean((actual - forecast) ** 2)
            
            return mse
            
        except Exception as e:
            # Return neutral score on failure
            return 0.0


class HybridVARScorer:
    """
    Hybrid approach: Use VAR only when confidence is warranted.
    Implements adaptive complexity as suggested in critique.
    """
    
    def __init__(self, order=3, uncertainty_threshold=0.5):
        """
        Initialize hybrid VAR scorer.
        
        Args:
            order: VAR model order
            uncertainty_threshold: Use VAR only if uncertainty above this
        """
        self.order = order
        self.uncertainty_threshold = uncertainty_threshold
        self.var_forecaster = VARWindowForecaster(order=order)
        
    def score_with_uncertainty(self, test_data, window_size, transformer_scores):
        """
        Compute VAR scores only for high-uncertainty windows.
        
        Args:
            test_data: Full test data
            window_size: Window size
            transformer_scores: Scores from transformer (for uncertainty estimation)
            
        Returns:
            var_scores: Array of VAR scores (0 for low-uncertainty windows)
        """
        # Estimate uncertainty from transformer scores
        # High variance in local neighborhood = high uncertainty
        uncertainty = self._estimate_uncertainty(transformer_scores)
        
        # Get VAR scores for all windows
        var_scores = self.var_forecaster.score_windows(test_data, window_size)
        
        # Zero out VAR scores for low-uncertainty windows
        var_scores[uncertainty < self.uncertainty_threshold] = 0.0
        
        return var_scores, uncertainty
    
    def _estimate_uncertainty(self, scores, window=5):
        """
        Estimate uncertainty from score variance in local window.
        
        Args:
            scores: Array of scores
            window: Local window size for variance computation
            
        Returns:
            uncertainty: Array of same length as scores
        """
        uncertainty = np.zeros_like(scores)
        
        for i in range(len(scores)):
            start = max(0, i - window)
            end = min(len(scores), i + window + 1)
            local_scores = scores[start:end]
            uncertainty[i] = np.std(local_scores)
        
        # Normalize to [0, 1]
        if uncertainty.max() > 0:
            uncertainty = uncertainty / uncertainty.max()
        
        return uncertainty


# Simple baseline forecasters for comparison
class SimpleForecasters:
    """Collection of simple forecasting baselines."""
    
    @staticmethod
    def exponential_smoothing(data, alpha=0.3):
        """
        Exponential smoothing forecast.
        Fast, stable alternative to VAR.
        """
        smoothed = np.zeros_like(data)
        smoothed[0] = data[0]
        
        for t in range(1, len(data)):
            smoothed[t] = alpha * data[t] + (1 - alpha) * smoothed[t-1]
        
        # Forecast = last smoothed value
        return smoothed
    
    @staticmethod
    def linear_extrapolation(window):
        """
        Simple linear extrapolation from last two points.
        """
        if len(window) < 2:
            return window[-1]
        
        # Linear trend from last two points
        last = window[-1]
        prev = window[-2]
        forecast = last + (last - prev)
        
        return forecast
    
    @staticmethod
    def moving_average(data, window_size=5):
        """
        Moving average forecast.
        """
        if len(data) < window_size:
            return np.mean(data, axis=0)
        
        return np.mean(data[-window_size:], axis=0)
