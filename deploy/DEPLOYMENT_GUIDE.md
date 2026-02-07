# TranAD Anomaly Detection - Deployment Guide

This guide covers deploying your TranAD anomaly detection model into production environments.

## 🏗️ Architecture Overview

The deployment consists of:
- **FastAPI service** - REST API for batch and streaming inference
- **Adaptive POT detector** - Real-time threshold adaptation
- **Monitoring stack** - Prometheus metrics + Grafana dashboards
- **Containerization** - Docker containers for portability
- **Orchestration** - Kubernetes or ECS for scalability

## 🚀 Quick Start (Local Development)

### 1. Prepare Your Model
```bash
# Ensure your model is trained and saved
python main.py  # This will create tranad_model.keras

# Copy model to deployment directory
cp tranad_model.keras deploy/
```

### 2. Start the API Service
```bash
cd deploy
pip install -r requirements-api.txt
python api_service.py
```

### 3. Test the API
```bash
# Health check
curl http://localhost:8000/health

# Start streaming simulation
python streaming_client.py --duration 2 --frequency 1.0
```

## 🐳 Docker Deployment

### Build and Run
```bash
# Build the container
docker build -f deploy/Dockerfile -t tranad-api .

# Run with docker-compose (recommended)
cd deploy
docker-compose up -d

# Or run container directly
docker run -d \
  -p 8000:8000 \
  -v $(pwd)/tranad_model.keras:/app/models/tranad_model.keras:ro \
  tranad-api
```

### Monitor Services
```bash
# Check container health
docker-compose ps

# View logs
docker-compose logs -f tranad-api

# Access monitoring
open http://localhost:3000  # Grafana (admin/admin)
open http://localhost:9090  # Prometheus
```

## ☸️ Kubernetes Deployment

### Prerequisites
- Kubernetes cluster (1.19+)
- kubectl configured
- Ingress controller (nginx recommended)

### Deploy to Kubernetes
```bash
# Create namespace
kubectl create namespace tranad

# Upload your model to a PVC or use init container to download from S3
kubectl create -f deploy/kubernetes/model-pvc.yaml

# Deploy the application
kubectl apply -f deploy/kubernetes/deployment.yaml
kubectl apply -f deploy/kubernetes/ingress.yaml

# Check deployment status
kubectl get pods -n tranad
kubectl get services -n tranad
```

### Access the Service
```bash
# Port forward for testing
kubectl port-forward service/tranad-api-service 8000:8000 -n tranad

# Or use ingress
echo "Update /etc/hosts: $(kubectl get ingress -n tranad -o jsonpath='{.items[0].status.loadBalancer.ingress[0].ip}') tranad-api.yourdomain.com"
```

## ☁️ AWS Deployment

### Option 1: ECS with CloudFormation
```bash
# Upload model to S3
aws s3 cp tranad_model.keras s3://your-bucket/models/

# Build and push Docker image to ECR
aws ecr get-login-password --region us-west-2 | docker login --username AWS --password-stdin <account>.dkr.ecr.us-west-2.amazonaws.com
docker build -f deploy/Dockerfile -t tranad-api .
docker tag tranad-api:latest <account>.dkr.ecr.us-west-2.amazonaws.com/tranad-api:latest
docker push <account>.dkr.ecr.us-west-2.amazonaws.com/tranad-api:latest

# Deploy CloudFormation stack
aws cloudformation create-stack \
  --stack-name tranad-api \
  --template-body file://deploy/aws/cloudformation.yaml \
  --parameters ParameterKey=VpcId,ParameterValue=vpc-xxx \
               ParameterKey=SubnetIds,ParameterValue="subnet-xxx,subnet-yyy" \
               ParameterKey=ModelS3Bucket,ParameterValue=your-bucket \
  --capabilities CAPABILITY_IAM
```

### Option 2: EKS (Elastic Kubernetes Service)
```bash
# Create EKS cluster
eksctl create cluster --name tranad-cluster --region us-west-2 --nodes 3

# Deploy as in Kubernetes section above
kubectl apply -f deploy/kubernetes/
```

## 📊 API Usage Examples

### Batch Inference
```python
import requests
import numpy as np

# Generate sample data [timesteps, features]
data = np.random.normal(0, 1, (100, 5)).tolist()

response = requests.post("http://localhost:8000/predict/batch", json={
    "time_series": {"data": data},
    "fit_pot": True  # Initialize POT with this data
})

results = response.json()
print(f"Detected {results['summary']['anomalies_detected']} anomalies")
```

### Streaming Inference
```python
import requests

# Send single data point
data_point = [1.2, -0.5, 0.8, 2.1, -1.0]

response = requests.post("http://localhost:8000/predict/stream", json={
    "data_point": data_point
})

result = response.json()
if result['is_anomaly']:
    print(f"🚨 Anomaly detected! Score: {result['anomaly_score']:.4f}")
```

### Using the Streaming Client
```bash
# Real-time simulation with 5 features at 1 Hz for 10 minutes
python deploy/streaming_client.py --features 5 --frequency 1.0 --duration 10

# High-frequency testing
python deploy/streaming_client.py --frequency 10.0 --duration 1
```

## 🔧 Configuration

### Model Configuration (`deploy/model_config.json`)
```json
{
  "window_size": 30,           // Sliding window size
  "pot_quantile": 0.90,        // POT initial quantile
  "pot_level": 0.05,           // POT significance level
  "min_excess": 5,             // Minimum excesses for POT
  "batch_size": 64,            // Inference batch size
  "deployment_config": {
    "max_buffer_size": 1000,   // Streaming buffer size
    "auto_pot_init_threshold": 150,  // Auto-init POT after N points
    "enable_metrics": true     // Enable Prometheus metrics
  }
}
```

### Environment Variables
```bash
MODEL_PATH=/app/models/tranad_model.keras  # Path to trained model
CONFIG_PATH=/app/deploy/model_config.json   # Configuration file
LOG_LEVEL=INFO                              # Logging level
```

## 📈 Monitoring and Alerting

### Prometheus Metrics
- `tranad_requests_total` - Total API requests
- `tranad_inference_duration_seconds` - Model inference latency
- `tranad_anomalies_detected_total` - Anomalies detected
- `tranad_pot_threshold` - Current POT threshold
- `tranad_memory_usage_bytes` - Memory usage

### Grafana Dashboards
Access Grafana at `http://localhost:3000` (admin/admin) to view:
- Request rate and latency
- Anomaly detection rate
- POT threshold evolution
- System metrics

### Alerts (via Prometheus Alertmanager)
- API service down
- High anomaly rate
- High inference latency
- POT threshold drift

## 🔄 Production Considerations

### Scaling
- **Horizontal**: Multiple API instances behind load balancer
- **Vertical**: Increase CPU/memory for each instance
- **Auto-scaling**: Based on CPU utilization or request rate

### Data Pipeline
```python
# For production streaming, consider:
# 1. Message queues (Apache Kafka, AWS Kinesis)
# 2. Stream processing (Apache Flink, AWS Kinesis Analytics)
# 3. Data buffering (Redis, Apache Pulsar)

# Example Kafka consumer integration:
from kafka import KafkaConsumer
import json

consumer = KafkaConsumer('sensor-data', 
                        bootstrap_servers=['localhost:9092'],
                        value_deserializer=lambda m: json.loads(m.decode('utf-8')))

for message in consumer:
    data_point = message.value['sensors']
    response = requests.post("http://tranad-api:8000/predict/stream", 
                           json={"data_point": data_point})
    # Handle response...
```

### Security
- Use HTTPS in production
- Implement API authentication (JWT tokens)
- Network policies in Kubernetes
- Security groups in AWS
- Input validation and rate limiting

### Model Updates
```bash
# Zero-downtime model updates:
# 1. Upload new model to shared storage
# 2. Update ConfigMap/environment variable
# 3. Rolling restart of pods/containers

kubectl set env deployment/tranad-api MODEL_VERSION=v2
kubectl rollout restart deployment/tranad-api
```

### Backup and Recovery
- Model files in versioned storage (S3, GCS)
- Configuration in version control
- Database backups for POT state (if persisted)
- Container registry for images

## 🐛 Troubleshooting

### Common Issues

1. **Model not loading**
   ```bash
   # Check model file exists and permissions
   ls -la tranad_model.keras
   
   # Check container logs
   docker logs tranad-api
   ```

2. **POT not initializing**
   ```bash
   # Send batch data for initialization
   curl -X POST http://localhost:8000/predict/batch \
     -H "Content-Type: application/json" \
     -d '{"time_series": {"data": [[1,2,3,4,5], ...repeated 50 times...]}, "fit_pot": true}'
   ```

3. **High memory usage**
   ```bash
   # Check buffer size
   curl http://localhost:8000/buffer/status
   
   # Reset POT detector
   curl -X POST http://localhost:8000/pot/reset
   ```

4. **Performance issues**
   ```bash
   # Monitor metrics
   curl http://localhost:8000/metrics
   
   # Check resource usage
   kubectl top pods
   ```

### Health Checks
```bash
# API health
curl http://localhost:8000/health

# Model info
curl http://localhost:8000/model/info

# Prometheus metrics
curl http://localhost:8000/metrics
```

## 📝 Best Practices

1. **Model Serving**
   - Use immutable model versions
   - Implement A/B testing for model updates
   - Monitor model drift and performance

2. **Data Quality**
   - Validate input data format
   - Handle missing values gracefully
   - Log data quality issues

3. **Monitoring**
   - Set up comprehensive alerting
   - Track business metrics (anomaly rates)
   - Monitor infrastructure metrics

4. **Testing**
   - Unit tests for API endpoints
   - Integration tests with real data
   - Load testing for performance

5. **Documentation**
   - API documentation (FastAPI auto-generates)
   - Deployment runbooks
   - Incident response procedures

---

For additional support or questions, check the logs, metrics, and consider the troubleshooting section above.





