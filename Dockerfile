FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY prompts.py company_knowledge.py vision.py server.py ./
COPY static ./static
COPY start.sh ./start.sh
RUN chmod +x ./start.sh && mkdir -p /app/data

EXPOSE 8008

HEALTHCHECK --interval=60s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8008/healthz', timeout=3)" || exit 1

CMD ["./start.sh"]
