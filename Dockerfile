FROM nvidia/cuda:12.6.0-cudnn-devel-ubuntu22.04

ENV CUDA_PATH /usr/local/cuda
ENV CUDA_INCLUDE_PATH /usr/local/cuda/include
ENV CUDA_LIBRARY_PATH /usr/local/cuda/lib64

# Set timezone
ENV TZ=Europe/London DEBIAN_FRONTEND=noninteractive

# Install dependencies and Python 3.8
RUN apt update && apt install -y \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa && apt update \
    && apt install -y \
    git \
    python3.8 \
    python3-pip \
    python3.8-venv \
    python3-setuptools \
    python3-wheel \
    # --- ADDED FOR MUJOCO RENDERING ---
    libglvnd0 \
    libgl1 \
    libglx0 \
    libegl1 \
    libgles2 \
    mesa-utils \
    # ----------------------------------
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Environment variables for MuJoCo headless rendering
ENV MUJOCO_GL=egl
ENV PYOPENGL_PLATFORM=egl

# Create local user
ARG UID
ARG GID

RUN if [ ${UID:-0} -ne 0 ] && [ ${GID:-0} -ne 0 ]; then \
    # Check if group ID already exists
    EXISTING_GROUP=$(getent group ${GID} | cut -d: -f1); \
    if [ -z "$EXISTING_GROUP" ]; then \
        groupadd -g ${GID} duser; \
        GROUP_NAME="duser"; \
    else \
        GROUP_NAME=$EXISTING_GROUP; \
    fi; \
    # Create user and link to the group name (whether new or existing)
    useradd -l -u ${UID} -g $GROUP_NAME -m duser || \
    useradd -l -u ${UID} -g $GROUP_NAME duser; \
    # Ensure home directory permissions
    chown --changes --silent --no-dereference --recursive ${UID}:${GID} /home/duser \
    ;fi

USER duser
WORKDIR /home/duser

# Install Python packages
ENV PATH="/home/duser/.local/bin:$PATH"
RUN python3 -m pip install --upgrade pip

# Note: installing mujoco and the patched PyOpenGL directly
RUN pip install jax[cuda12]==0.4.37
RUN pip install git+https://github.com/mcfletch/pyopengl.git

WORKDIR /home/duser/ogbench
