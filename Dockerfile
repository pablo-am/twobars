FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    STOCKFISH=/usr/games/stockfish

RUN apt-get update && apt-get install -y --no-install-recommends \
      git \
      stockfish \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first to keep the container compact, then app deps + Maia-3
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir \
      "chess>=1.11.0" \
      "fastapi>=0.115.0" \
      "httpx>=0.27.0" \
      "huggingface-hub>=0.25.0" \
      "numpy>=2.0.0" \
      "pydantic>=2.9.0" \
      "uvicorn>=0.32.0" \
 && pip install --no-cache-dir --no-deps "git+https://github.com/CSSLab/maia3.git"

COPY app ./app
COPY docs/static/engine ./docs/static/engine
COPY LICENSE README.md ./

RUN mkdir -p /cache/huggingface

EXPOSE 8765

CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8765"]
