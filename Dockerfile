ARG BASE_TAG=2.15.0-cuda13.2-cudnn9

# ---- builder: CUDA 拡張 (causal-conv1d) をコンパイルする ----
# torch 2.15 + CUDA 13 用のビルド済み wheel が配布されていないため、nvcc のある devel イメージでビルドする
FROM pytorch/pytorch:${BASE_TAG}-devel AS builder
# RTX A6000 = sm_86。対象を絞ってビルド時間を短縮する
ENV TORCH_CUDA_ARCH_LIST="8.6" \
	CAUSAL_CONV1D_FORCE_BUILD=TRUE \
	MAX_JOBS=8
RUN pip wheel --no-build-isolation --no-deps -w /wheels causal-conv1d==1.7.0

# ---- runtime ----
#FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime
FROM pytorch/pytorch:${BASE_TAG}-runtime
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update -y && \
	apt-get install -y curl python3-pip git vim less wget libgl1-mesa-dev libglib2.0-0 && \
	apt-get clean && \
	rm -rf /var/lib/apt/lists/*
RUN curl -sSf https://install.astral.sh/uv | sh
# venv は使わずベースイメージの Python に直接入れる (torch 2.15.0+cu132 を二重に入れないため。
# uv は venv の system-site-packages を依存解決で考慮せず、torch を入れ直してしまう)
ENV UV_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1
RUN uv pip install Pillow "transformers>=5.5.0" "accelerate>=1.0" opencv-python torchsde gradio peft \
	sentencepiece protobuf spacy diffusers torchvision timm
#RUN python3 -m spacy download en_core_web_sm

# Qwen3.5 系 (FLUX.3 の prompt upsampler) の高速カーネル
COPY --from=builder /wheels /tmp/wheels
RUN uv pip install /tmp/wheels/causal_conv1d-*.whl flash-linear-attention && rm -rf /tmp/wheels

WORKDIR /app
