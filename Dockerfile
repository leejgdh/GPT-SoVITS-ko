ARG CUDA_VERSION=12.6.3
ARG UBUNTU_VERSION=24.04
FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu${UBUNTU_VERSION} AS builder-infer

WORKDIR /app/module-services/tts-service/GPT-SoVITS-ko

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev \
        build-essential \
    && ln -sf /usr/bin/python3.12 /usr/bin/python3 \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
COPY main.py _setup_paths.py config.yaml ./
COPY src/                         src/
COPY scripts/_bootstrap.py        scripts/_bootstrap.py
COPY scripts/inference/           scripts/inference/
COPY GPT_SoVITS/AR                GPT_SoVITS/AR/
COPY GPT_SoVITS/BigVGAN           GPT_SoVITS/BigVGAN/
COPY GPT_SoVITS/TTS_infer_pack    GPT_SoVITS/TTS_infer_pack/
COPY GPT_SoVITS/configs           GPT_SoVITS/configs/
COPY GPT_SoVITS/eres2net          GPT_SoVITS/eres2net/
COPY GPT_SoVITS/f5_tts            GPT_SoVITS/f5_tts/
COPY GPT_SoVITS/feature_extractor GPT_SoVITS/feature_extractor/
COPY GPT_SoVITS/module            GPT_SoVITS/module/
COPY GPT_SoVITS/text              GPT_SoVITS/text/
COPY GPT_SoVITS/*.py              GPT_SoVITS/
COPY tools/audio/        tools/audio/
COPY tools/AP_BWE_main/  tools/AP_BWE_main/
COPY tools/label-review.html tools/label-review.html
COPY tools/tts-demo.html tools/tts-demo.html
COPY tools/model_versions.py tools/model_versions.py
COPY tools/utils/        tools/utils/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --python /usr/bin/python3.12

RUN /app/module-services/tts-service/GPT-SoVITS-ko/.venv/bin/python -m nltk.downloader \
        -d /app/module-services/tts-service/GPT-SoVITS-ko/.venv/nltk_data \
        averaged_perceptron_tagger_eng \
        cmudict \
        punkt_tab
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu${UBUNTU_VERSION} AS builder-train

WORKDIR /app/module-services/tts-service/GPT-SoVITS-ko

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev \
        build-essential \
    && ln -sf /usr/bin/python3.12 /usr/bin/python3 \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
COPY main.py _setup_paths.py config.yaml ./
COPY src/        src/
COPY scripts/    scripts/
COPY tools/      tools/

COPY GPT_SoVITS/AR                GPT_SoVITS/AR/
COPY GPT_SoVITS/BigVGAN           GPT_SoVITS/BigVGAN/
COPY GPT_SoVITS/TTS_infer_pack    GPT_SoVITS/TTS_infer_pack/
COPY GPT_SoVITS/configs           GPT_SoVITS/configs/
COPY GPT_SoVITS/eres2net          GPT_SoVITS/eres2net/
COPY GPT_SoVITS/f5_tts            GPT_SoVITS/f5_tts/
COPY GPT_SoVITS/feature_extractor GPT_SoVITS/feature_extractor/
COPY GPT_SoVITS/module            GPT_SoVITS/module/
COPY GPT_SoVITS/text              GPT_SoVITS/text/
COPY GPT_SoVITS/*.py              GPT_SoVITS/

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --python /usr/bin/python3.12 \
        --extra training --extra voice-checker

RUN /app/module-services/tts-service/GPT-SoVITS-ko/.venv/bin/python -m nltk.downloader \
        -d /app/module-services/tts-service/GPT-SoVITS-ko/.venv/nltk_data \
        averaged_perceptron_tagger_eng \
        cmudict \
        punkt_tab
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu${UBUNTU_VERSION} AS train

WORKDIR /app/module-services/tts-service/GPT-SoVITS-ko

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-dev gcc \
        ffmpeg libsndfile1 \
    && ln -sf /usr/bin/python3.12 /usr/bin/python3 \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder-train /app/module-services/tts-service/GPT-SoVITS-ko \
                          /app/module-services/tts-service/GPT-SoVITS-ko

RUN mkdir -p /app/module-services/tts-service/GPT-SoVITS-ko/logs \
             /app/module-services/tts-service/GPT-SoVITS-ko/data

ENV PATH="/app/module-services/tts-service/GPT-SoVITS-ko/.venv/bin:${PATH}"
ENV PYTHONUNBUFFERED=1
ENV TTS_MODE=train
EXPOSE 8000

CMD ["python", "main.py", "serve"]
FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu${UBUNTU_VERSION} AS infer

WORKDIR /app/module-services/tts-service/GPT-SoVITS-ko

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        ffmpeg libsndfile1 \
    && ln -sf /usr/bin/python3.12 /usr/bin/python3 \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder-infer /app/module-services/tts-service/GPT-SoVITS-ko \
                          /app/module-services/tts-service/GPT-SoVITS-ko

RUN mkdir -p /app/module-services/tts-service/GPT-SoVITS-ko/logs \
             /app/module-services/tts-service/GPT-SoVITS-ko/data

ENV PATH="/app/module-services/tts-service/GPT-SoVITS-ko/.venv/bin:${PATH}"
ENV PYTHONUNBUFFERED=1
ENV TTS_MODE=infer
EXPOSE 8000

CMD ["python", "main.py", "serve"]
