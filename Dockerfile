# Build and run end-to-end on sample data (generate -> tests -> price -> summary):
#   docker build -t bondpricer . && docker run --rm bondpricer
# Benchmarks (results written to ./out/benchmarks.json on the host):
#   docker run --rm -v "$PWD/out:/app/out" bondpricer make bench
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first (exact pins, wheels only) so code edits do not invalidate this layer.
COPY requirements.txt ./
RUN pip install --only-binary=:all: -r requirements.txt

COPY pyproject.toml Makefile ./
COPY src ./src
COPY tests ./tests

RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

CMD ["make", "run"]
