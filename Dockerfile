FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=2 \
    ORT_NUM_THREADS=2 \
    CODEBRIM_BACKEND=onnx \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_ANALYTICS_ENABLED=False

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt

RUN mkdir -p /app/modelos /app/data /app/runs \
    && curl -fsSL "https://github.com/V1larinho/DL_P2_TP2-G6/releases/download/v2-onnx/dinov2_vits14.onnx" \
       -o /app/modelos/dinov2_vits14.onnx

COPY app.py ./
COPY src/ ./src/
COPY modelos/cabeca_vits14.json ./modelos/cabeca_vits14.json
COPY data/.gitkeep data/splits.csv data/splits.json ./data/
COPY runs/.gitkeep runs/emb_vits14.npy runs/emb_vits14_index.csv ./runs/

EXPOSE 7860

CMD ["python", "-u", "app.py"]
