# Use a light python image
FROM python:3.11-slim

# Set work directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy codebase
COPY . .

# Create necessary directories
RUN mkdir -p data/raw data/processed models reports logs

# Expose FastAPI and Streamlit ports
EXPOSE 8000
EXPOSE 8501

# Run bootstrap and start FastAPI server by default
CMD ["python", "src/api/main.py"]
