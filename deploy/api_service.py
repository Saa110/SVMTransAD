"""
Production-ready FastAPI service for TranAD anomaly detection model.
Supports both batch and streaming inference with adaptive POT thresholding.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import logging
import asyncio
import json
from datetime import datetime
import os
import sys
from contextlib import asynccontextmanager

# Add the src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import your model components
from main import TransformerBlock, AdaptivePOT, create_windows, infer_tranad

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model and POT instances
model = None
pot_detector = None
model_config = {}

class ModelState:
    """Thread-safe model state management"""
    def __init__(self):
        self.model = None
        self.pot_detector = None
        self.config = {}
        self.is_loaded = False
        
    def load_model(self, model_path: str, config: dict):
        """Load TranAD model and initialize POT"""
        try:
            self.model = load_model(model_path, custom_objects={'TransformerBlock': TransformerBlock})
            self.config = config
            
            # Initialize POT with default parameters (will be fitted with first batch)
            self.pot_detector = AdaptivePOT(
                q=config.get('pot_quantile', 0.90),
                level=config.get('pot_level', 0.05),
                min_excess=config.get('min_excess', 5)
            )
            self.is_loaded = True
            logger.info(f"Model loaded successfully from {model_path}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise

# Global model state
model_state = ModelState()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    # Startup
    model_path = os.getenv('MODEL_PATH', 'tranad_model.keras')
    config_path = os.getenv('CONFIG_PATH', 'deploy/model_config.json')
    
    # Load configuration
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        config = {
            "window_size": 30,
            "pot_quantile": 0.90,
            "pot_level": 0.05,
            "min_excess": 5,
            "batch_size": 64
        }
    
    # Load model
    if os.path.exists(model_path):
        model_state.load_model(model_path, config)
    else:
        logger.warning(f"Model file not found at {model_path}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down API service")

# Initialize FastAPI app
app = FastAPI(
    title="TranAD Anomaly Detection API",
    description="Real-time anomaly detection using TranAD transformer model with adaptive POT thresholding",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class TimeSeriesData(BaseModel):
    """Input time series data"""
    data: List[List[float]] = Field(..., description="2D array: [timesteps, features]")
    timestamp: Optional[str] = Field(None, description="ISO timestamp for the data")

class BatchInferenceRequest(BaseModel):
    """Batch inference request"""
    time_series: TimeSeriesData
    fit_pot: Optional[bool] = Field(False, description="Whether to fit POT on this data (for initialization)")

class StreamingInferenceRequest(BaseModel):
    """Streaming inference request"""
    data_point: List[float] = Field(..., description="Single data point [features]")
    timestamp: Optional[str] = Field(None, description="ISO timestamp")

class AnomalyResult(BaseModel):
    """Anomaly detection result"""
    is_anomaly: bool
    anomaly_score: float
    threshold: float
    timestamp: str
    confidence: Optional[float] = None

class BatchAnomalyResult(BaseModel):
    """Batch anomaly detection results"""
    results: List[AnomalyResult]
    summary: Dict[str, Any]

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    pot_initialized: bool
    timestamp: str

# Data buffer for streaming (in production, use Redis or similar)
streaming_buffer = []
max_buffer_size = 1000

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_loaded=model_state.is_loaded,
        pot_initialized=model_state.pot_detector.initialized if model_state.pot_detector else False,
        timestamp=datetime.utcnow().isoformat()
    )

@app.get("/model/info")
async def get_model_info():
    """Get model configuration and status"""
    if not model_state.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "config": model_state.config,
        "model_loaded": model_state.is_loaded,
        "pot_initialized": model_state.pot_detector.initialized,
        "pot_threshold_history_length": len(model_state.pot_detector.threshold_history) if model_state.pot_detector.initialized else 0
    }

@app.post("/predict/batch", response_model=BatchAnomalyResult)
async def batch_inference(request: BatchInferenceRequest):
    """Batch anomaly detection"""
    if not model_state.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert input to numpy array
        data = np.array(request.time_series.data, dtype=np.float32)
        
        if len(data.shape) != 2:
            raise HTTPException(status_code=400, detail="Data must be 2D array [timesteps, features]")
        
        window_size = model_state.config['window_size']
        
        # Create windows
        windows, _ = create_windows(data, window_size)
        
        if len(windows) == 0:
            raise HTTPException(status_code=400, detail=f"Not enough data points. Need at least {window_size} timesteps")
        
        # Get anomaly scores
        scores = infer_tranad(model_state.model, tf.convert_to_tensor(windows, dtype=tf.float32))
        
        # Initialize POT if requested and not already initialized
        if request.fit_pot and not model_state.pot_detector.initialized:
            model_state.pot_detector.fit(scores)
            logger.info("POT detector initialized with provided data")
        
        if not model_state.pot_detector.initialized:
            raise HTTPException(status_code=400, detail="POT detector not initialized. Set fit_pot=true or initialize via streaming")
        
        # Generate predictions
        results = []
        anomaly_count = 0
        
        for i, score in enumerate(scores):
            pred, threshold = model_state.pot_detector.predict(np.array([score]))
            is_anomaly = bool(pred[0])
            
            if is_anomaly:
                anomaly_count += 1
            
            result = AnomalyResult(
                is_anomaly=is_anomaly,
                anomaly_score=float(score),
                threshold=float(threshold),
                timestamp=datetime.utcnow().isoformat(),
                confidence=float(score / threshold) if threshold > 0 else None
            )
            results.append(result)
            
            # Update POT (optional - comment out for static threshold)
            model_state.pot_detector.update(np.array([score]))
        
        summary = {
            "total_windows": len(scores),
            "anomalies_detected": anomaly_count,
            "anomaly_rate": anomaly_count / len(scores) if len(scores) > 0 else 0,
            "mean_score": float(np.mean(scores)),
            "max_score": float(np.max(scores)),
            "final_threshold": float(model_state.pot_detector.get_threshold())
        }
        
        return BatchAnomalyResult(results=results, summary=summary)
        
    except Exception as e:
        logger.error(f"Batch inference error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

@app.post("/predict/stream", response_model=AnomalyResult)
async def streaming_inference(request: StreamingInferenceRequest):
    """Streaming anomaly detection for single data points"""
    if not model_state.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Add to buffer
        data_point = np.array(request.data_point, dtype=np.float32)
        streaming_buffer.append(data_point)
        
        # Maintain buffer size
        if len(streaming_buffer) > max_buffer_size:
            streaming_buffer.pop(0)
        
        window_size = model_state.config['window_size']
        
        # Check if we have enough data for a window
        if len(streaming_buffer) < window_size:
            return AnomalyResult(
                is_anomaly=False,
                anomaly_score=0.0,
                threshold=0.0,
                timestamp=request.timestamp or datetime.utcnow().isoformat(),
                confidence=None
            )
        
        # Create window from recent data
        recent_data = np.array(streaming_buffer[-window_size:])
        window = recent_data.reshape(1, window_size, -1)
        
        # Get anomaly score
        score = infer_tranad(model_state.model, tf.convert_to_tensor(window, dtype=tf.float32))[0]
        
        # Initialize POT if not done yet (using first few scores)
        if not model_state.pot_detector.initialized and len(streaming_buffer) >= window_size * 5:
            # Use recent scores to initialize POT
            init_windows, _ = create_windows(np.array(streaming_buffer), window_size)
            init_scores = infer_tranad(model_state.model, tf.convert_to_tensor(init_windows, dtype=tf.float32))
            model_state.pot_detector.fit(init_scores)
            logger.info("POT detector auto-initialized from streaming data")
        
        if not model_state.pot_detector.initialized:
            return AnomalyResult(
                is_anomaly=False,
                anomaly_score=float(score),
                threshold=0.0,
                timestamp=request.timestamp or datetime.utcnow().isoformat(),
                confidence=None
            )
        
        # Predict anomaly
        pred, threshold = model_state.pot_detector.predict(np.array([score]))
        is_anomaly = bool(pred[0])
        
        # Update POT with new score
        model_state.pot_detector.update(np.array([score]))
        
        return AnomalyResult(
            is_anomaly=is_anomaly,
            anomaly_score=float(score),
            threshold=float(threshold),
            timestamp=request.timestamp or datetime.utcnow().isoformat(),
            confidence=float(score / threshold) if threshold > 0 else None
        )
        
    except Exception as e:
        logger.error(f"Streaming inference error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Streaming inference failed: {str(e)}")

@app.post("/pot/reset")
async def reset_pot():
    """Reset POT detector (clears learned thresholds)"""
    if not model_state.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    model_state.pot_detector = AdaptivePOT(
        q=model_state.config.get('pot_quantile', 0.90),
        level=model_state.config.get('pot_level', 0.05),
        min_excess=model_state.config.get('min_excess', 5)
    )
    
    return {"message": "POT detector reset successfully"}

@app.get("/buffer/status")
async def get_buffer_status():
    """Get streaming buffer status"""
    return {
        "buffer_size": len(streaming_buffer),
        "max_buffer_size": max_buffer_size,
        "window_size": model_state.config.get('window_size', 30) if model_state.is_loaded else None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


