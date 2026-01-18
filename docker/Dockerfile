FROM python:3.11-slim

WORKDIR /app

# system deps (opencv itp.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 1) najpierw requirements (żeby cache działał)
COPY requirements.txt /app/requirements.txt

# 2) Torch CPU-only (bez pobierania nvidia_*_cu12)
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2

# 3) reszta paczek z PyPI
RUN pip install --no-cache-dir -r /app/requirements.txt

# 4) dopiero teraz kopiuj cały projekt
COPY . /app

ENV PYTHONPATH=/app

ENTRYPOINT ["bash", "/app/docker/entrypoint.sh"]
