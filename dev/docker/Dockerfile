# CUDA development environment for AprilTag-JetsonON.
# CUDA 12.6 matches JetPack 6.2.x on the Jetson Orin Nano.
# Requires an NVIDIA GPU and the NVIDIA container runtime (docker --gpus).
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        ninja-build \
        git \
        pkg-config \
        libopencv-dev \
        libjpeg-dev \
        python3 \
        python3-pip \
        python3-numpy \
        python3-opencv \
        python3-pytest \
        openjdk-21-jdk-headless \
    && rm -rf /var/lib/apt/lists/*

# NetworkTables (NT4) Python bindings for the fusion service adapter.
RUN pip install --break-system-packages --no-cache-dir pyntcore==2026.2.2

WORKDIR /work
CMD ["bash"]
