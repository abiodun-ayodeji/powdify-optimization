# Powdify - Gas Atomization Process Optimization

An ML-powered web application for optimizing gas atomization processes in metal powder manufacturing.

## Overview

Powdify uses machine learning models (XGBoost) and multi-objective optimization (NSGA-II) to find optimal process parameters that maximize powder yield while minimizing energy consumption.

## Features

- **Machine Learning Predictions**: Pre-trained XGBoost models predict powder yield and energy consumption
- **Multi-Objective Optimization**: NSGA-II algorithm balances yield vs energy efficiency
- **Interactive Web Interface**: Streamlit-based UI for parameter tuning and visualization
- **Dockerized Deployment**: Ready for cloud deployment with Docker container

## Quick Start

### Using Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/powdify.git
cd powdify

# Build and run with Docker
docker build -t powdify-app .
docker run -p 8501:8501 powdify-app

# Or use docker-compose
docker-compose up
```

Access the application at http://localhost:8501

### Local Installation

```bash
# Install dependencies
pip install -r requirements_docker.txt

# Run the application
streamlit run streamlit_app_NSGA_2_XGB.py
```

## Process Parameters

The model optimizes four key parameters:
- **Spray Nozzle Temperature** (500-600°C)
- **Gas Flow Rate** (15-24 m³/min)  
- **Spray Nozzle Pressure** (22-28 bar)
- **Metal Flow Rate** (8-18 kg/min)

## Model Performance

- Powder Yield Prediction: R² = 0.97
- Energy Consumption Prediction: R² = 0.98

## Technology Stack

- **Frontend**: Streamlit
- **ML Framework**: scikit-learn 1.3.1, XGBoost 2.0.1
- **Optimization**: DEAP (NSGA-II)
- **Containerization**: Docker
- **Data Processing**: pandas, numpy

## Deployment

### AWS ECS
```bash
# Build and push to ECR
aws ecr get-login-password | docker login --username AWS --password-stdin [your-ecr-uri]
docker tag powdify-app:latest [your-ecr-uri]/powdify-app:latest
docker push [your-ecr-uri]/powdify-app:latest
```

### Azure Container Instances
```bash
# Push to Azure Container Registry
az acr build --registry [your-registry] --image powdify-app .
az container create --resource-group [your-rg] --name powdify --image [your-registry].azurecr.io/powdify-app --ports 8501
```

### Google Cloud Run
```bash
# Deploy to Cloud Run
gcloud run deploy powdify --source . --port 8501
```

## Requirements

- Python 3.9+
- Docker (for containerized deployment)
- 2GB RAM minimum
- Modern web browser

## License

MIT License - See LICENSE file for details

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

## Support

For issues and questions, please open a GitHub issue.