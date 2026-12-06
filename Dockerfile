FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

WORKDIR /app

# Install locked dependencies first (cached layer unless requirements change)
COPY requirements.txt requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock

# Copy application code
COPY . .

# Bind mounts need write access for UID 1000 before the worker is started.
RUN mkdir -p /app/data /app/logs /app/reports /app/models /data \
    && adduser --disabled-password --gecos "" --uid 1000 bot \
    && chown bot:bot /app/data /app/logs /app/reports /app/models /data

ARG RUN_AS_USER=bot
USER ${RUN_AS_USER}
ARG BOT_BUILD_REVISION=unknown
ENV BOT_BUILD_REVISION=${BOT_BUILD_REVISION}
LABEL org.opencontainers.image.revision=${BOT_BUILD_REVISION}

# Health check — hits the /api/health endpoint
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/api/health')" || exit 1

EXPOSE 8080

# Default to JSON logging in container
ENV LOG_FORMAT=json
ENV PORT=8080
# CRITICAL: Disable Python stdout/stderr buffering so logs appear in real-time
# Without this, Railway/Docker log collectors may miss log output entirely
ENV PYTHONUNBUFFERED=1

CMD ["python", "-u", "main.py"]
