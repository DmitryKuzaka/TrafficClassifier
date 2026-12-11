FROM node:24-bookworm-slim AS frontend-build
WORKDIR /frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts ./
COPY frontend/src/ ./src/
COPY frontend/e2e/ ./e2e/
RUN npm run build

FROM python:3.13-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.12.10 /uv /usr/local/bin/uv
WORKDIR /app

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
COPY traffic_classifier/ ./traffic_classifier/
COPY sql/ ./sql/
COPY --from=frontend-build /frontend/dist/ ./frontend/dist/

USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "traffic_classifier.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
