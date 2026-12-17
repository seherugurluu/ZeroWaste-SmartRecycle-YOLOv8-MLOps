FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Runtime dependencies for the FastAPI inference service.
RUN pip install --no-cache-dir \
    "fastapi>=0.115,<1" \
    "uvicorn[standard]>=0.30,<1" \
    "python-multipart>=0.0.9,<1" \
    "Pillow>=10.4,<11" \
    "pytest>=8,<9"

# CPU-only wheels keep the deployment image usable on ordinary cloud servers.
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    "torch==2.5.0+cpu" \
    "torchvision==0.20.0+cpu"

COPY app/ app/
COPY src/ src/
COPY tests/ tests/
COPY models/cnn/best_model.pth models/cnn/best_model.pth
COPY reports/cnn/ reports/cnn/

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
