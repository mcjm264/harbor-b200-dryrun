FROM nvidia/cuda:13.1.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip git curl ca-certificates rclone \
    && rm -rf /var/lib/apt/lists/*

# Versions proven by the KefkaFT run on this exact base model/architecture:
# Axolotl 0.21.0, transformers 5.20.1, torch 2.14 (cu13x via axolotl deps).
RUN pip install --no-cache-dir \
    "axolotl==0.21.0" \
    torchvision \
    "transformers==5.20.1" \
    huggingface_hub datasets pyyaml

WORKDIR /workspace
