FROM python:3.12-slim

# Fix Debian repository HTTP 403 Forbidden on restricted networks using HTTPS mirrors
RUN rm -rf /etc/apt/sources.list.d/* 2>/dev/null || true && \
    echo "deb https://deb.debian.org/debian bookworm main" > /etc/apt/sources.list && \
    echo "deb https://deb.debian.org/debian-security bookworm-security main" >> /etc/apt/sources.list && \
    apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 curl ca-certificates && rm -rf /var/lib/apt/lists/*

# Environment settings
ENV PYTHONUNBUFFERED=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    HF_HOME=/home/appuser/.cache/huggingface

# Create non-root user for container security
RUN groupadd -g 1000 appgroup && \
    useradd -u 1000 -g appgroup -s /bin/bash -m appuser

WORKDIR /app

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY . .

# Ensure cache, data, and files directories exist with proper ownership
RUN mkdir -p /home/appuser/.cache/huggingface \
             data/storage data/logs data/texts data/flows data/pdfs \
             data/chunking_logs data/crawler data/converted data/new_uploads \
             files araT5/models assets && \
    chmod -R 777 /home/appuser/.cache && \
    chown -R appuser:appgroup /app /home/appuser/.cache

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

CMD ["python", "main.py", "serve", "--port", "8000", "--workers", "4"]
