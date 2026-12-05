FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --no-deps -r /app/requirements.lock

COPY pyproject.toml /app/pyproject.toml
COPY src /app/src
COPY tests /app/tests
COPY data /app/data
COPY benchmarks /app/benchmarks

EXPOSE 8000

CMD ["sh", "-c", "pytest -v && python -m benchmarks.run_all"]
