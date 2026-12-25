# The crash buyer without the rest of the bot: a few packages, no keys, about 80 MB of memory.
# Built by install.sh.  Package versions are those of requirements.lock.
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
RUN pip install --no-cache-dir --disable-pip-version-check --root-user-action=ignore \
    certifi==2026.10.18 charset-normalizer==3.4.7 idna==3.15 numpy==2.4.6 requests==2.34.2 urllib3==2.8.0
WORKDIR /app
COPY config.py ./
COPY src ./src
COPY scripts ./scripts
ENV HL_BOT_DB=/data/bot.db HOME=/tmp PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHON_DOTENV_DISABLED=1
USER 10001:10001
CMD ["python", "-m", "scripts.crash_buyer", "run"]
