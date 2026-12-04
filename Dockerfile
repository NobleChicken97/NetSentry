FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt ./
# The generic Linux torch wheel pulls CUDA dependencies. The demo runs on a CPU-only
# Compose host, so install the compatible CPU wheel first; requirements.txt then
# reuses it for sentence-transformers and graph modules.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
    && pip install --no-cache-dir -r requirements.txt

COPY . ./

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/v1/health', timeout=3)" || exit 1

CMD ["python", "run.py", "--host", "0.0.0.0", "--port", "8000", "--seed-demo"]
