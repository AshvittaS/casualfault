# CausalFault — CPU image.
# Runs: tests, synthetic experiments, the RAG app with the mock reader, the report, the API.
# Real-LLM experiments: set --build-arg WITH_LLM=1 (CPU torch; slow) or use Dockerfile.gpu.
#
#   docker build -t causalfault .
#   docker run --rm causalfault                      # test suite
#   docker run --rm -v ./results:/app/results causalfault python main.py rag --mock
FROM python:3.11-slim

ARG WITH_LLM=0
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    HF_HOME=/hf-cache \
    CAUSALFAULT_HOST=0.0.0.0

WORKDIR /app

# dependency layer first (cached across code changes)
COPY pyproject.toml README.md ./
RUN mkdir causalfault && touch causalfault/__init__.py \
 && pip install -e ".[dev,api]" \
 && if [ "$WITH_LLM" = "1" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu \
      && pip install -e ".[llm]"; \
    fi

COPY . .
RUN pip install --no-deps -e . \
 && useradd --create-home --uid 1000 cw \
 && mkdir -p /app/results /hf-cache && chown -R cw /app/results /hf-cache
USER cw

EXPOSE 8000
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
