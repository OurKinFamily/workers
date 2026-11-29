FROM python:3.12-slim

WORKDIR /app

# System deps for OpenCV and InsightFace
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    # Fail the build if the CPU onnxruntime wheel sneaked in: it shares a package
    # dir with onnxruntime-gpu and would silently put every model on CPU.
    && ! pip show onnxruntime >/dev/null 2>&1

COPY face/ ./face/

CMD ["python", "-m", "face", "serve"]
