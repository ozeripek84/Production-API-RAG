FROM ghcr.io/astral-sh/uv:python3.13-trixie-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_NO_DEV=1 UV_NO_SYNC=1

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project

COPY src ./src
COPY data ./data
COPY evals/results/quality.json ./evals/results/
RUN uv sync --locked

# The two search models (56 MB) and the vectors are part of the image, so a container starts without a network.
RUN uv run rag-api prepare

RUN useradd --create-home app && mkdir -p var && chown -R app .cache var
USER app
VOLUME /app/var

EXPOSE 8000
HEALTHCHECK --interval=10s --start-period=30s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uv", "run", "rag-api", "serve", "--host", "0.0.0.0"]
