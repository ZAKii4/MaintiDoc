# Une seule image pour les quatre services Python ; compose.yaml choisit la commande de chacun.
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
RUN useradd --create-home --uid 10001 maintidoc
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project --no-cache

COPY maintidoc ./maintidoc
COPY maintenance ./maintenance
COPY pdfs ./pdfs
RUN mkdir -p maintidoc/data maintidoc/logs data_demo models /home/maintidoc/.cache && chown -R maintidoc:maintidoc /home/maintidoc /app/maintidoc/data /app/maintidoc/logs /app/data_demo
USER maintidoc
