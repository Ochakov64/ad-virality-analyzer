FROM python:3.12-slim

# System deps: git (for cloning tribev2), ffmpeg (video processing), curl (yt-dlp)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git ffmpeg curl ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/*

# yt-dlp
RUN curl -L https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp \
    -o /usr/local/bin/yt-dlp && chmod +x /usr/local/bin/yt-dlp

WORKDIR /app

# Clone tribev2 and patch torch version constraint
RUN git clone https://github.com/facebookresearch/tribev2.git tribev2_repo && \
    sed -i 's/torch<2\.7,>=2\.5\.1/torch>=2.5.1/' tribev2_repo/setup.cfg 2>/dev/null || true

# Install tribev2 with plotting extras + analysis deps
RUN pip install --no-cache-dir -e "tribev2_repo/[plotting]" && \
    pip install --no-cache-dir nilearn matplotlib pandas anthropic ollama

# Copy application code
COPY analyze.py report.py run.py suggest.py ./

# Model weights and results are mounted at runtime — never baked into the image
VOLUME ["/app/model_cache", "/app/results"]

ENV HF_HOME=/app/model_cache
ENV MPLBACKEND=Agg

ENTRYPOINT ["python", "run.py"]
CMD ["--help"]
