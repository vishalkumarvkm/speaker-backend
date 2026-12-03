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

COPY prompts.py vision.py server.py ./
COPY face-service/app.py ./face-service/app.py
COPY start.sh ./start.sh
RUN chmod +x ./start.sh && mkdir -p /app/data

EXPOSE 8008

CMD ["./start.sh"]
