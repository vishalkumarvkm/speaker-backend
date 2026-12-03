#!/bin/sh
set -e

uvicorn app:app --app-dir /app/face-service --host 127.0.0.1 --port 8100 &
exec uvicorn server:app --host 0.0.0.0 --port 8008
