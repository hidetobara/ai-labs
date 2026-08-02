#FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update -y && \
	apt-get install -y curl python3-pip git vim less wget libgl1-mesa-dev libglib2.0-0 && \
	apt-get clean && \
	rm -rf /var/lib/apt/lists/*
RUN curl -sSf https://install.astral.sh/uv | sh
WORKDIR /root
RUN uv venv
RUN uv pip install Pillow transformers accelerate opencv-python torchsde gradio peft \
	sentencepiece protobuf spacy diffusers torchvision
#RUN python3 -m spacy download en_core_web_sm

WORKDIR /app
ENV PATH="/root/.venv/bin:$PATH"
