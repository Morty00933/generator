FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# Базовые пакеты + Python
RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-venv \
    git wget curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3 1

RUN python -m pip install --upgrade pip

WORKDIR /app

COPY requirements.txt /app/requirements.txt

# Ставим PyTorch с CUDA 12.x
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Ставим остальные зависимости
RUN pip install -r requirements.txt

# Кэш Hugging Face внутри контейнера
ENV HF_HOME=/app/.cache/huggingface
ENV TRANSFORMERS_CACHE=/app/.cache/huggingface/transformers
ENV DIFFUSERS_CACHE=/app/.cache/huggingface/diffusers

COPY . /app

CMD ["/bin/bash"]
