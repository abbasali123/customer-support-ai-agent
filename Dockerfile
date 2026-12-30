FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY alembic.ini ./
COPY migrations ./migrations
COPY data/kb ./data/kb
COPY data/eval ./data/eval
COPY .streamlit ./.streamlit
RUN useradd --create-home --uid 1000 app && mkdir -p /app/data && chown -R app /app
USER app

EXPOSE 8501 8000
# Default: Streamlit UI. The API command is overridden in docker-compose.
CMD ["streamlit", "run", "src/support_agent/ui/app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]
