FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY backend ./backend
COPY src ./src
COPY signal-ai/dist ./signal-ai/dist
COPY train_and_export_rl.py serve_dashboard.py ./

RUN pip install --upgrade pip && pip install .

RUN useradd --create-home --uid 10001 apeiron && \
    mkdir -p /app/data /app/models && chown -R apeiron:apeiron /app
USER apeiron

EXPOSE 8888
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8888", "--proxy-headers"]
