FROM python:3.11-slim

WORKDIR /app

# Native libs commonly required by PDF/DOCX/scientific/FAISS Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r ./backend/requirements.txt

# Copy backend code and required data directories
COPY backend/ ./backend/
COPY data/ ./data/

ENV PYTHONPATH=/app:/app/backend \
    PYTHONUNBUFFERED=1

WORKDIR /app/backend

EXPOSE 5000

CMD ["python", "app.py"]