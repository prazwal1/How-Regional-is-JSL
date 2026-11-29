# Web demo for "How Regional is JSL?" (demo/app.py), CPU only.
#
#   docker build -t jsl-demo .
#   docker run --rm -p 7860:7860 jsl-demo        # open http://localhost:7860
#
# The image holds the code, the final model (outputs/final_model, about 4 MB) and the demo assets
# (aggregates only). No corpus video, landmark file or per-signer table is copied (see .dockerignore).
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOST=0.0.0.0 \
    PORT=7860

# OpenCV and MediaPipe need libGL and glib; DejaVu is the font used in the skeleton animations.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY demo/requirements-docker.txt /tmp/requirements.txt
RUN pip install --index-url ${TORCH_INDEX} torch==2.11.0 torchaudio==2.11.0 \
 && pip install -r /tmp/requirements.txt

COPY src/jslr ./src/jslr
COPY outputs/final_model ./outputs/final_model
COPY demo/app.py ./demo/app.py
COPY demo/assets ./demo/assets

# Run as an unprivileged user (uid 1000, which Hugging Face Spaces also expects).
RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/', timeout=4)"
CMD ["python", "demo/app.py"]
