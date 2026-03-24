FROM python:3.12-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    numpy \
    jinja2 \
    python-multipart \
    pydantic-settings

WORKDIR /app
COPY src/sonic/ /app/sonic/
COPY data/embeddings/effnet_embeddings.npz /app/data/embeddings/effnet_embeddings.npz
COPY data/embeddings/musicnn_embeddings.npz /app/data/embeddings/musicnn_embeddings.npz
COPY data/embeddings/clap_embeddings.npz /app/data/embeddings/clap_embeddings.npz
COPY data/embeddings/manifest.json /app/data/embeddings/manifest.json

ENV PYTHONUNBUFFERED=1
ENV SONIC_MUSIC_ROOT=/music
ENV SONIC_EMBEDDINGS_DIR=/app/data/embeddings
ENV SONIC_MANIFEST_PATH=/app/data/embeddings/manifest.json

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "sonic.app:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000"]
