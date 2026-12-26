FROM python:3.12-slim

WORKDIR /app
RUN useradd --create-home app

# Install dependencies before copying the code, so code changes reuse this layer.
COPY pyproject.toml README.md ./
RUN mkdir -p src/bioinsight && touch src/bioinsight/__init__.py \
    && pip install --no-cache-dir -e ".[postgres,dashboard]"

COPY src ./src
COPY dashboard ./dashboard
COPY .streamlit ./.streamlit
COPY models ./models
COPY results ./results
COPY examples ./examples

USER app
EXPOSE 8000 8501
CMD ["uvicorn", "bioinsight.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
