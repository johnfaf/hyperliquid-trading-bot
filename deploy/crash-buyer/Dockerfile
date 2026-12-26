# The crash buyer without the rest of the bot, built by install.sh.
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
WORKDIR /app
COPY requirements.lock ./
# Paper trading needs numpy and requests; orders are signed with eth-account and msgpack.  The rest is what
# those four need.  Versions and checksums come from requirements.lock.
RUN python -c "import re; want = set('annotated-types bitarray certifi charset-normalizer ckzg cytoolz eth-abi eth-account \
    eth-hash eth-keyfile eth-keys eth-rlp eth-typing eth-utils hexbytes idna msgpack numpy parsimonious pycryptodome pydantic \
    pydantic-core regex requests rlp toolz typing-extensions typing-inspection urllib3'.split()); \
    blocks = re.split(r'\n(?=[A-Za-z0-9])', open('requirements.lock').read()); \
    open('small.lock', 'w').write('\n'.join(b for b in blocks if b.split('==')[0] in want))" \
    && pip install --no-cache-dir --disable-pip-version-check --root-user-action=ignore --no-deps --require-hashes -r small.lock
COPY config.py ./
COPY src ./src
COPY scripts ./scripts
ENV HL_BOT_DB=/data/bot.db HOME=/tmp PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHON_DOTENV_DISABLED=1
RUN python -c "import scripts.crash_buyer, src.trading.crash_orders, src.trading.testnet, src.trading.real_money"
USER 10001:10001
CMD ["python", "-m", "scripts.crash_buyer", "run"]
