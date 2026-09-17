# Reference environment. Vendor-neutral: runs on any host with NVIDIA runtime.
#
#   docker build -t dfa-vla .
#   docker run --gpus all -it -v $(pwd)/runs:/app/runs dfa-vla
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1

# Headless GL for MuJoCo/robosuite. Without these, every rollout fails on a GL
# context error that is easy to mistake for a policy problem.
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
        git build-essential patchelf \
        libgl1 libglew-dev libosmesa6-dev libegl1 \
        libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY dfa_vla ./dfa_vla
RUN pip install --no-cache-dir -e ".[dev]"

COPY . .
RUN SKIP_DEPS=1 bash setup.sh || true

CMD ["/bin/bash"]
