# =============================================================================
# DTVF Framework  Master Dockerfile
# Base  : nvidia/cuda:12.4.1-devel-ubuntu22.04
# Target: RTX 4090 (Ada Lovelace, sm_89)
# =============================================================================
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

#  Build arguments .
ARG TORCH_CUDA_ARCH_LIST="8.9"
ARG TORCH_VERSION="2.4.0"
ARG TORCHVISION_VERSION="0.19.0"
ARG TORCHAUDIO_VERSION="2.4.0"
ARG DEBIAN_FRONTEND=noninteractive

# Expose arch list as ENV so child processes inherit it
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV TCNN_CUDA_ARCHITECTURES=89
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

#  System dependencies 
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Build essentials
    build-essential cmake ninja-build git wget curl \
    # Python
    python3.10 python3.10-dev python3-pip python3.10-venv \
    # OpenCV / image I/O
    libopencv-dev libjpeg-dev libpng-dev libtiff-dev \
    # Colmap deps
    libboost-all-dev libeigen3-dev libflann-dev libfreeimage-dev \
    libmetis-dev libgoogle-glog-dev libgflags-dev libsqlite3-dev \
    libglew-dev qtbase5-dev libqt5opengl5-dev libcgal-dev \
    # OpenGL / display (headless)
    libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 \
    freeglut3-dev libglfw3-dev \
    # USD build deps
    libtbb-dev libblosc-dev \
    # Misc
    ffmpeg unzip p7zip-full rsync ca-certificates \
  && rm -rf /var/lib/apt/lists/*

#  Symlink python3.10 as default python 
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
 && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
 && python -m pip install --upgrade pip setuptools wheel

#  PyTorch (CUDA 12.4 wheels) 
RUN pip install --no-cache-dir \
    torch==${TORCH_VERSION} \
    torchvision==${TORCHVISION_VERSION} \
    torchaudio==${TORCHAUDIO_VERSION} \
    --index-url https://download.pytorch.org/whl/cu124

#  tiny-cuda-nn (compiled against sm_89) 
RUN pip install --no-cache-dir \
    --no-build-isolation git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch

#  gsplat 
RUN pip install --no-cache-dir gsplat

#  Nerfstudio (latest) 
RUN pip install --no-cache-dir nerfstudio

#  COLMAP (build from source for CUDA support) 
RUN apt-get update && apt-get install -y --no-install-recommends libopenimageio-dev openimageio-tools libsuitesparse-dev libceres-dev
RUN git clone --depth 1 https://github.com/colmap/colmap.git /opt/colmap \
 && cmake -S /opt/colmap -B /opt/colmap/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCUDA_ENABLED=ON \
      -DCMAKE_CUDA_ARCHITECTURES=89 \
      -GNinja \
 && cmake --build /opt/colmap/build --target install -j"$(nproc)" \
 && rm -rf /opt/colmap/build

#  Physics stack 
RUN pip install --no-cache-dir \
    pybullet \
    pyvista \
    numpy \
    scipy \
    trimesh \
    open3d

#  USD-Core (pxr) 
# Use the pre-built PyPI wheel (usd-core) which ships the pxr namespace
RUN pip install --no-cache-dir usd-core

#  Visualisation / utilities 
RUN pip install --no-cache-dir \
    matplotlib \
    Pillow \
    tqdm \
    tyro \
    rich \
    watchdog \
    psutil \
    pytest \
    pytest-cov

#  Copy project source 
WORKDIR /workspace
COPY . /workspace

# Install the local package in editable mode (if setup.py / pyproject.toml present)
RUN if [ -f "pyproject.toml" ] || [ -f "setup.py" ]; then \
      pip install --no-cache-dir -e .; \
    fi

#  Default command 
CMD ["bash"]
