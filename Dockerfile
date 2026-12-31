FROM node:22-bookworm-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Speech service (CPU build of PyTorch keeps the image smaller)
COPY stt/requirements.txt stt/requirements.txt
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && /opt/venv/bin/pip install --no-cache-dir -r stt/requirements.txt

# Discord bot
COPY bot/package.json bot/package.json
RUN cd bot && npm install --omit=dev

COPY . .

# Downloaded model files live here. Attach a volume at /data so restarts don't re-download ~4 GB.
ENV HF_HOME=/data/hf
CMD ["sh", "start.sh"]
