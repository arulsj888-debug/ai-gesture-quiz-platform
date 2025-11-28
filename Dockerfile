# Use full Python 3.12 base image for compatibility with binary packages like cv2, insightface
FROM python:3.12

# Set working directory inside the container
WORKDIR /app

# Install system dependencies
# - libpoppler-cpp-dev, poppler-utils: required by pdfplumber
# - build-essential: compilers for building Python packages
# - libgl1: required by OpenCV (cv2)
# - git, cmake, ffmpeg: useful for insightface and media processing
RUN apt-get update && apt-get install -y \
    libpoppler-cpp-dev \
    poppler-utils \
    build-essential \
    libgl1 \
    git \
    cmake \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements.txt to leverage Docker layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the full application code into the container
COPY . .

# Expose the port the app runs on
EXPOSE 8027

# Set environment variable to ensure Flask runs in production mode
ENV FLASK_ENV=production

# Default command to run the application
CMD ["python", "src/app.py"]
