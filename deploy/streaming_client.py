"""
Example streaming client for real-time anomaly detection.
Demonstrates how to send data to the TranAD API service.
"""

import asyncio
import aiohttp
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
import time
from typing import List, Optional
import argparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TranADStreamingClient:
    """Client for streaming data to TranAD API service"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = None
        
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def health_check(self) -> dict:
        """Check API health"""
        async with self.session.get(f"{self.base_url}/health") as response:
            return await response.json()
    
    async def get_model_info(self) -> dict:
        """Get model information"""
        async with self.session.get(f"{self.base_url}/model/info") as response:
            return await response.json()
    
    async def batch_predict(self, data: np.ndarray, fit_pot: bool = False) -> dict:
        """Send batch data for prediction"""
        payload = {
            "time_series": {
                "data": data.tolist(),
                "timestamp": datetime.utcnow().isoformat()
            },
            "fit_pot": fit_pot
        }
        
        async with self.session.post(f"{self.base_url}/predict/batch", json=payload) as response:
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"Batch prediction failed: {error_text}")
            return await response.json()
    
    async def stream_predict(self, data_point: List[float], timestamp: Optional[str] = None) -> dict:
        """Send single data point for streaming prediction"""
        payload = {
            "data_point": data_point,
            "timestamp": timestamp or datetime.utcnow().isoformat()
        }
        
        async with self.session.post(f"{self.base_url}/predict/stream", json=payload) as response:
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"Stream prediction failed: {error_text}")
            return await response.json()
    
    async def reset_pot(self) -> dict:
        """Reset POT detector"""
        async with self.session.post(f"{self.base_url}/pot/reset") as response:
            return await response.json()

class DataSimulator:
    """Simulate time series data with anomalies"""
    
    def __init__(self, num_features: int = 5, anomaly_prob: float = 0.05):
        self.num_features = num_features
        self.anomaly_prob = anomaly_prob
        self.t = 0
        
    def generate_normal_point(self) -> np.ndarray:
        """Generate normal data point"""
        # Simulate normal behavior with some seasonality and noise
        base = np.sin(self.t * 0.1) + 0.5 * np.sin(self.t * 0.05)
        noise = np.random.normal(0, 0.1, self.num_features)
        trend = 0.001 * self.t
        
        return base + trend + noise
    
    def generate_anomaly_point(self) -> np.ndarray:
        """Generate anomalous data point"""
        normal_point = self.generate_normal_point()
        
        # Add different types of anomalies
        anomaly_type = np.random.choice(['spike', 'shift', 'noise'])
        
        if anomaly_type == 'spike':
            # Random feature spike
            feature_idx = np.random.randint(0, self.num_features)
            normal_point[feature_idx] += np.random.uniform(2, 5) * np.random.choice([-1, 1])
        elif anomaly_type == 'shift':
            # Level shift in all features
            normal_point += np.random.uniform(1, 3) * np.random.choice([-1, 1])
        else:  # noise
            # High noise
            normal_point += np.random.normal(0, 1, self.num_features)
            
        return normal_point
    
    def generate_point(self) -> tuple[np.ndarray, bool]:
        """Generate next data point"""
        self.t += 1
        
        is_anomaly = np.random.random() < self.anomaly_prob
        
        if is_anomaly:
            return self.generate_anomaly_point(), True
        else:
            return self.generate_normal_point(), False

async def simulate_real_time_stream(client: TranADStreamingClient, 
                                  duration_minutes: int = 10,
                                  frequency_hz: float = 1.0,
                                  num_features: int = 5):
    """Simulate real-time streaming data"""
    simulator = DataSimulator(num_features=num_features)
    
    logger.info(f"Starting {duration_minutes}-minute simulation at {frequency_hz} Hz")
    
    start_time = time.time()
    end_time = start_time + (duration_minutes * 60)
    interval = 1.0 / frequency_hz
    
    anomaly_count = 0
    detected_count = 0
    total_count = 0
    
    while time.time() < end_time:
        try:
            # Generate data point
            data_point, is_true_anomaly = simulator.generate_point()
            
            # Send for prediction
            result = await client.stream_predict(data_point.tolist())
            
            total_count += 1
            if is_true_anomaly:
                anomaly_count += 1
            if result['is_anomaly']:
                detected_count += 1
            
            # Log interesting results
            if result['is_anomaly'] or is_true_anomaly:
                status = "✓" if result['is_anomaly'] == is_true_anomaly else "✗"
                logger.info(f"{status} T={total_count:4d} | True: {'🚨' if is_true_anomaly else '✅'} | "
                          f"Pred: {'🚨' if result['is_anomaly'] else '✅'} | "
                          f"Score: {result['anomaly_score']:.4f} | "
                          f"Threshold: {result['threshold']:.4f}")
            
            # Wait for next interval
            await asyncio.sleep(interval)
            
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            await asyncio.sleep(1)
    
    # Final statistics
    logger.info(f"\n=== Simulation Complete ===")
    logger.info(f"Total points: {total_count}")
    logger.info(f"True anomalies: {anomaly_count}")
    logger.info(f"Detected anomalies: {detected_count}")
    logger.info(f"True anomaly rate: {anomaly_count/total_count:.3f}")
    logger.info(f"Detection rate: {detected_count/total_count:.3f}")

async def initialize_with_batch_data(client: TranADStreamingClient, 
                                   num_features: int = 5,
                                   num_points: int = 200):
    """Initialize POT detector with batch data"""
    logger.info("Generating initialization data...")
    
    simulator = DataSimulator(num_features=num_features, anomaly_prob=0.02)  # Lower anomaly rate for init
    
    data = []
    for _ in range(num_points):
        point, _ = simulator.generate_point()
        data.append(point)
    
    data_array = np.array(data)
    
    logger.info(f"Sending {num_points} points for POT initialization...")
    result = await client.batch_predict(data_array, fit_pot=True)
    
    logger.info(f"POT initialized. Detected {result['summary']['anomalies_detected']} anomalies "
               f"in initialization data (rate: {result['summary']['anomaly_rate']:.3f})")
    
    return result

async def main():
    parser = argparse.ArgumentParser(description="TranAD Streaming Client")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--duration", type=int, default=5, help="Simulation duration in minutes")
    parser.add_argument("--frequency", type=float, default=1.0, help="Data frequency in Hz")
    parser.add_argument("--features", type=int, default=5, help="Number of features")
    parser.add_argument("--skip-init", action="store_true", help="Skip POT initialization")
    
    args = parser.parse_args()
    
    async with TranADStreamingClient(args.url) as client:
        # Health check
        try:
            health = await client.health_check()
            logger.info(f"API Health: {health}")
            
            if not health['model_loaded']:
                logger.error("Model not loaded in API service!")
                return
                
        except Exception as e:
            logger.error(f"Cannot connect to API: {e}")
            return
        
        # Initialize POT if needed
        if not args.skip_init:
            try:
                await initialize_with_batch_data(client, args.features)
            except Exception as e:
                logger.error(f"POT initialization failed: {e}")
                # Continue anyway - POT will auto-initialize during streaming
        
        # Start streaming simulation
        await simulate_real_time_stream(
            client, 
            duration_minutes=args.duration,
            frequency_hz=args.frequency,
            num_features=args.features
        )

if __name__ == "__main__":
    asyncio.run(main())


