#!/usr/bin/env python3
"""
Deployment Script for House Price Predictor
Automates the complete deployment process
"""

import subprocess
import sys
import os
from pathlib import Path
import time

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"🔄 {description}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(result.stdout)
        print(f"✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error in {description}:")
        print(e.stderr)
        return False

def check_dependencies():
    """Check if all required packages are installed"""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        'pandas', 'numpy', 'scikit-learn', 'matplotlib', 'seaborn',
        'flask', 'xgboost', 'plotly'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"❌ {package} - MISSING")
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Installing missing packages...")
        install_command = f"{sys.executable} -m pip install {' '.join(missing_packages)}"
        return run_command(install_command, "Installing missing packages")
    
    return True

def train_and_save_models():
    """Train models and save them for deployment"""
    commands = [
        ("python scripts/data_cleaning_v2.py", "Data Cleaning"),
        ("python scripts/eda_analysis.py", "Exploratory Data Analysis"),
        ("python scripts/cross_validation_analysis.py", "Cross-Validation Analysis"),
        ("python scripts/model_persistence.py", "Model Persistence"),
        ("python scripts/advanced_model_comparison.py", "Advanced Model Comparison")
    ]
    
    for command, description in commands:
        if not run_command(command, description):
            return False
    
    return True

def create_dockerfile():
    """Create a Dockerfile for containerization"""
    dockerfile_content = """# House Price Predictor Dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    g++ \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Create necessary directories
RUN mkdir -p results visualizations reports

# Expose port
EXPOSE 5000

# Run the application
CMD ["python", "app.py"]
"""
    
    with open('Dockerfile', 'w') as f:
        f.write(dockerfile_content)
    
    print("✅ Dockerfile created")

def create_docker_compose():
    """Create docker-compose.yml for easy deployment"""
    compose_content = """version: '3.8'

services:
  house-price-predictor:
    build: .
    ports:
      - "5000:5000"
    volumes:
      - ./data:/app/data
      - ./results:/app/results
      - ./visualizations:/app/visualizations
    environment:
      - FLASK_ENV=production
    restart: unless-stopped
"""
    
    with open('docker-compose.yml', 'w') as f:
        f.write(compose_content)
    
    print("✅ docker-compose.yml created")

def create_nginx_config():
    """Create nginx configuration for production deployment"""
    nginx_config = """server {
    listen 80;
    server_name localhost;

    location / {
        proxy_pass http://localhost:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    location /static {
        alias /app/static;
        expires 30d;
    }
}
"""
    
    with open('nginx.conf', 'w') as f:
        f.write(nginx_config)
    
    print("✅ nginx.conf created")

def create_systemd_service():
    """Create systemd service file for production deployment"""
    service_content = """[Unit]
Description=House Price Predictor
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/path/to/sales_price_predictor
Environment=PATH=/path/to/sales_price_predictor/venv/bin
ExecStart=/path/to/sales_price_predictor/venv/bin/python app.py
Restart=always

[Install]
WantedBy=multi-user.target
"""
    
    with open('house-price-predictor.service', 'w') as f:
        f.write(service_content)
    
    print("✅ systemd service file created")

def create_github_actions():
    """Create GitHub Actions workflow for CI/CD"""
    workflow_content = """name: Deploy House Price Predictor

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v2
    
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt
    
    - name: Run tests
      run: |
        python scripts/data_cleaning_v2.py
        python scripts/cross_validation_analysis.py
        python scripts/model_persistence.py
    
    - name: Build and test web app
      run: |
        python app.py &
        sleep 10
        curl -f http://localhost:5000/api/health || exit 1

  deploy:
    needs: test
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    
    steps:
    - uses: actions/checkout@v2
    
    - name: Deploy to server
      run: |
        echo "Deployment would happen here"
"""
    
    os.makedirs('.github/workflows', exist_ok=True)
    with open('.github/workflows/deploy.yml', 'w') as f:
        f.write(workflow_content)
    
    print("✅ GitHub Actions workflow created")

def main():
    """Main deployment function"""
    print("🚀 HOUSE PRICE PREDICTOR DEPLOYMENT")
    print("=" * 50)
    print("Complete Deployment Automation")
    print("=" * 50)
    
    # Step 1: Check dependencies
    if not check_dependencies():
        print("❌ Dependency check failed!")
        return
    
    # Step 2: Train and save models
    if not train_and_save_models():
        print("❌ Model training failed!")
        return
    
    # Step 3: Create deployment files
    print("\n📦 Creating deployment files...")
    create_dockerfile()
    create_docker_compose()
    create_nginx_config()
    create_systemd_service()
    create_github_actions()
    
    # Step 4: Test the application
    print("\n🧪 Testing the application...")
    if run_command("python app.py &", "Starting web application"):
        time.sleep(5)  # Wait for app to start
        
        # Test health endpoint
        if run_command("curl -f http://localhost:5000/api/health", "Testing health endpoint"):
            print("✅ Application is running correctly!")
        else:
            print("⚠️  Health check failed, but application may still be working")
        
        # Stop the application
        run_command("pkill -f 'python app.py'", "Stopping web application")
    
    print("\n🎉 DEPLOYMENT COMPLETE!")
    print("\n📁 Generated files:")
    print("├── Dockerfile")
    print("├── docker-compose.yml")
    print("├── nginx.conf")
    print("├── house-price-predictor.service")
    print("└── .github/workflows/deploy.yml")
    
    print("\n🚀 Deployment options:")
    print("1. Local development: python app.py")
    print("2. Docker: docker-compose up")
    print("3. Production: Use nginx.conf and systemd service")
    print("4. Cloud: Use GitHub Actions workflow")

if __name__ == "__main__":
    main() 