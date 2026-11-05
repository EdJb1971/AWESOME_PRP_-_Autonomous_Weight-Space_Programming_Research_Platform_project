# Multi-stage Dockerfile for WeightForge (Slice 10.2)
FROM node:22-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
COPY frontend/patches ./patches
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.14-slim AS runtime
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WEIGHTFORGE_HOST=0.0.0.0 \
    WEIGHTFORGE_PORT=8000 \
    WEIGHTFORGE_DATA_DIR=/data/weightforge

COPY pyproject.toml requirements.lock README.md ./
COPY weightforge ./weightforge
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

RUN pip install --no-cache-dir -e .
VOLUME ["/data/weightforge"]
EXPOSE 8000
CMD ["weightforge", "serve", "--host", "0.0.0.0", "--port", "8000", "--allow-remote"]
