# Build and run end-to-end on sample data (generate -> smoke tests -> price -> summary):
#   docker build -t bondpricer . && docker run --rm bondpricer
# Benchmarks (results written to ./out/benchmarks.json on the host):
#   docker run --rm -v "$PWD/out:/app/out" bondpricer make bench
# Web UI (then open http://127.0.0.1:8000/):
#   docker run --rm -p 8000:8000 bondpricer python -m bondpricer serve --host 0.0.0.0
#
# Base image: exact Python patch release AND the multi-arch index digest, so the build cannot
# drift if the tag is ever re-pushed. Debian bookworm (glibc 2.36) satisfies numpy 2.4.4's
# manylinux_2_28 wheel. Every pin in requirements.txt has a cp312 manylinux x86_64 wheel or a
# pure-Python wheel, and pip is told to refuse source builds (--only-binary=:all:).
FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first (exact pins, wheels only) so code edits do not invalidate this layer.
COPY requirements.txt ./
RUN pip install --only-binary=:all: -r requirements.txt && pip check

COPY pyproject.toml Makefile ./
COPY src ./src
COPY tests ./tests

RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

CMD ["make", "run"]
