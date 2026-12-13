FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download InsightFace buffalo_sc model
RUN python -c "from insightface.app import FaceAnalysis; fa = FaceAnalysis(name='buffalo_sc', providers=['CPUExecutionProvider']); fa.prepare(ctx_id=-1, det_size=(640, 640))"

# Pre-download lightweight Indian-English Vosk model (~36 MB) for 'Pravakta' wake-word detection
RUN python -c "import os, urllib.request, zipfile; os.makedirs('/app/models', exist_ok=True); z='/tmp/vosk.zip'; urllib.request.urlretrieve('https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip', z); zipfile.ZipFile(z).extractall('/app/models'); os.remove(z)"

COPY prompts.py company_knowledge.py vision.py server.py ./
COPY static ./static
COPY face-service/app.py ./face-service/app.py
COPY start.sh ./start.sh
RUN chmod +x ./start.sh && mkdir -p /app/data

EXPOSE 8008

HEALTHCHECK --interval=60s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8008/healthz', timeout=3); urllib.request.urlopen('http://127.0.0.1:8100/health', timeout=3)" || exit 1

CMD ["./start.sh"]
