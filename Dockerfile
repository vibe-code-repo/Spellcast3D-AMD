# Spellcast3D-AMD: Spellcast3D (https://github.com/IgorAherne/spellcast3d) on AMD graphics cards with ROCm 7.2.
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
#
# Stages:
#   base        ROCm 7.2.2 (Ubuntu 22.04) + the system packages every stage needs
#   sdcpp       stable-diffusion.cpp (Qwen-Image's engine) built for HIP, plus a tiny libcudart.so.12 stand-in
#   skintokens  skin-tokens.cpp (the Rig stage's SkinTokens) built with its Vulkan backend
#   app         Spellcast3D itself: its own Python, the hub's venvs, one shared ROCm PyTorch venv for the GPU tools
#
# AI models are NOT part of the image: they live in the volume mounted at /opt/spellcast3d/models and are
# downloaded at the first start (about 113 GB, see README.md).
#
#   docker compose build            (or: ./run.sh build)
#
# Tested only with an AMD Radeon RX 7900 XT (gfx1100). GPU_TARGETS selects the GPU architecture the HIP code is
# compiled for; other values are untested.

ARG ROCM_IMAGE=rocm/dev-ubuntu-22.04:7.2.2-complete

############################################################################################ base
FROM ${ROCM_IMAGE} AS base
ARG GPU_TARGETS=gfx1100
ENV DEBIAN_FRONTEND=noninteractive \
    ROCM_PATH=/opt/rocm \
    HIP_PLATFORM=amd \
    GPU_TARGETS=${GPU_TARGETS}
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl wget unzip xz-utils ca-certificates build-essential cmake ninja-build pkg-config \
        libgl1 libglib2.0-0 libegl1 libxkbcommon0 libvulkan1 mesa-vulkan-drivers vulkan-tools \
    && rm -rf /var/lib/apt/lists/*

############################################################################################ sdcpp
# Spellcast3D's pinned fork of stable-diffusion.cpp, built for HIP instead of CUDA. The patch stubs out the
# NVIDIA-only int8 (W8A8 / MMQX, inline PTX) paths, which ggml then serves with its generic kernels.
FROM base AS sdcpp
ARG SD_REPO=https://github.com/IgorAherne/stable-diffusion.cpp
ARG SD_COMMIT=15c897ba35dc4d4076bbd96c9a9678bbfc434608
ARG BUILD_JOBS=8
COPY amd/patches/sdcpp-ggml-hip.patch docker/cudart_shim.cpp /tmp/sdcpp-in/
RUN set -eux; \
    git clone --filter=blob:none "$SD_REPO" /tmp/sdcpp-src; \
    cd /tmp/sdcpp-src; git checkout -q "$SD_COMMIT"; \
    git submodule update --init --recursive --depth 1 ggml thirdparty/libwebm thirdparty/libwebp; \
    git -C ggml apply /tmp/sdcpp-in/sdcpp-ggml-hip.patch; \
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_HIPBLAS=ON -DGGML_HIP=ON \
        -DAMDGPU_TARGETS="$GPU_TARGETS" -DGPU_TARGETS="$GPU_TARGETS" \
        -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
        -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_EXAMPLES=OFF -DGGML_NATIVE=OFF; \
    ninja -C build -j"$BUILD_JOBS"; \
    mkdir -p /opt/sdcpp-hip; \
    find build -name 'libstable-diffusion.so*' -exec cp -v {} /opt/sdcpp-hip/ \; ; \
    g++ -shared -fPIC -O2 /tmp/sdcpp-in/cudart_shim.cpp -o /opt/sdcpp-hip/libcudart.so.12 \
        -I/opt/rocm/include -D__HIP_PLATFORM_AMD__=1 -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,/opt/rocm/lib; \
    cd /; rm -rf /tmp/sdcpp-src /tmp/sdcpp-in

############################################################################################ skintokens
# skin-tokens.cpp (C++23, GGML, Vulkan), with Ubuntu 22.04's gcc 12 (a source file needs <optional>, which newer
# standard libraries include indirectly: it is forced in). Ubuntu 22.04 has too old a CMake, nlohmann-json and Vulkan SDK for it:
# CMake comes from Kitware's release, nlohmann-json and SPIRV-Headers from their repositories, glslc and the Vulkan
# headers from LunarG's SDK.
FROM base AS skintokens
ARG SKINTOKENS_REPO=https://github.com/localai-org/skin-tokens.cpp
ARG SKINTOKENS_COMMIT=43e885af2eadee9c40aa85849b71528d1c958293
ARG CMAKE_VERSION=3.31.8
ARG CMAKE_SHA256=630615d8e98ac33eba7fbe472626dff5c899c85af3c024585ae109166a6909d0
ARG NLOHMANN_JSON_VERSION=3.11.3
ARG VULKAN_SDK_VERSION=1.4.321.1
# The SDK file as downloaded for the first test build (empty: printed instead of checked).
ARG VULKAN_SDK_SHA256=f22a3625bd4d7a32e7a0d926ace16d5278c149e938dac63cecc00537626cbf73
ARG SPIRV_HEADERS_TAG=vulkan-sdk-1.4.321.0
ARG BUILD_JOBS=8
RUN apt-get update && apt-get install -y --no-install-recommends gcc-12 g++-12 && rm -rf /var/lib/apt/lists/*
RUN set -eux; mkdir -p /tmp/st-tools; cd /tmp/st-tools; \
    curl -fsSL -o cmake.tgz "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-x86_64.tar.gz"; \
    echo "${CMAKE_SHA256}  cmake.tgz" | sha256sum -c -; \
    mkdir -p /opt/cmake; tar -xzf cmake.tgz -C /opt/cmake --strip-components=1; \
    curl -fsSL -o vk.tar.xz "https://sdk.lunarg.com/sdk/download/${VULKAN_SDK_VERSION}/linux/vulkansdk-linux-x86_64-${VULKAN_SDK_VERSION}.tar.xz"; \
    if [ -n "$VULKAN_SDK_SHA256" ]; then echo "${VULKAN_SDK_SHA256}  vk.tar.xz" | sha256sum -c -; \
    else echo "Vulkan SDK sha256 (not checked): $(sha256sum vk.tar.xz)"; fi; \
    mkdir -p /opt/vulkan-sdk; \
    tar -xJf vk.tar.xz -C /opt/vulkan-sdk --strip-components=2 --wildcards \
        "${VULKAN_SDK_VERSION}/x86_64/bin/glslc" "${VULKAN_SDK_VERSION}/x86_64/include/*" \
        "${VULKAN_SDK_VERSION}/x86_64/lib/libvulkan.so*"; \
    git clone -q --depth 1 --branch "v${NLOHMANN_JSON_VERSION}" https://github.com/nlohmann/json /tmp/st-tools/json; \
    /opt/cmake/bin/cmake -S /tmp/st-tools/json -B /tmp/st-tools/json/build -DJSON_BuildTests=OFF -DCMAKE_INSTALL_PREFIX=/usr/local; \
    /opt/cmake/bin/cmake --install /tmp/st-tools/json/build; \
    git clone -q --depth 1 --branch "$SPIRV_HEADERS_TAG" https://github.com/KhronosGroup/SPIRV-Headers /tmp/st-tools/spirv; \
    /opt/cmake/bin/cmake -S /tmp/st-tools/spirv -B /tmp/st-tools/spirv/build -DSPIRV_HEADERS_ENABLE_TESTS=OFF -DCMAKE_INSTALL_PREFIX=/usr/local; \
    /opt/cmake/bin/cmake --install /tmp/st-tools/spirv/build; \
    cd /; rm -rf /tmp/st-tools; /opt/vulkan-sdk/bin/glslc --version
ENV VULKAN_SDK=/opt/vulkan-sdk
RUN set -eux; \
    git clone -q "$SKINTOKENS_REPO" /tmp/skin-tokens.cpp; cd /tmp/skin-tokens.cpp; \
    git checkout -q "$SKINTOKENS_COMMIT"; git submodule update --init --recursive; \
    /opt/cmake/bin/cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=gcc-12 -DCMAKE_CXX_COMPILER=g++-12 -DCMAKE_CXX_FLAGS="-include optional" \
        -DSKINTOKENS_BUILD_TESTS=OFF -DSKINTOKENS_ENABLE_VULKAN=ON \
        -DVulkan_INCLUDE_DIR=/opt/vulkan-sdk/include -DVulkan_LIBRARY=/opt/vulkan-sdk/lib/libvulkan.so \
        -DVulkan_GLSLC_EXECUTABLE=/opt/vulkan-sdk/bin/glslc \
        -DCMAKE_INSTALL_PREFIX=/opt/skin-tokens -DCMAKE_INSTALL_RPATH='$ORIGIN/../lib;$ORIGIN'; \
    /opt/cmake/bin/cmake --build build -j"$BUILD_JOBS"; \
    /opt/cmake/bin/cmake --install build; \
    cp LICENSE NOTICE /opt/skin-tokens/; \
    cd /; rm -rf /tmp/skin-tokens.cpp; \
    /opt/skin-tokens/bin/skintokens-cli --help > /dev/null 2>&1 || /opt/skin-tokens/bin/skintokens-cli --version || true; \
    ldd /opt/skin-tokens/bin/skintokens-cli

############################################################################################ app
FROM base AS app
ARG GPU_TARGETS=gfx1100
ARG BUILD_JOBS=8
ARG SPELLCAST_UID=1000
ARG SPELLCAST_GID=1000
ARG TORCH_INDEX=https://download.pytorch.org/whl/rocm7.2
ARG TORCH_VERSION=2.11.0
ARG TORCHVISION_VERSION=0.26.0

# The user the app runs as (its files, the volumes' owner); the GPU groups come from docker-compose (group_add).
RUN (getent group "$SPELLCAST_GID" || groupadd -g "$SPELLCAST_GID" spellcast) \
    && useradd -m -u "$SPELLCAST_UID" -g "$SPELLCAST_GID" -s /bin/bash spellcast \
    && mkdir -p /opt/spellcast3d && chown "$SPELLCAST_UID:$SPELLCAST_GID" /opt/spellcast3d

# Spellcast3D asks nvidia-smi for the card: a stand-in that reads the AMD card from sysfs.
COPY docker/nvidia-smi /usr/local/bin/nvidia-smi
COPY --from=sdcpp /opt/sdcpp-hip /opt/sdcpp-hip
RUN chmod 755 /usr/local/bin/nvidia-smi \
    && ln -s /opt/sdcpp-hip/libcudart.so.12 /usr/lib/x86_64-linux-gnu/libcudart.so.12
COPY --from=skintokens /opt/skin-tokens /opt/skin-tokens

ENV HOME=/home/spellcast USER=spellcast LOGNAME=spellcast \
    SPELLCAST_ROCM=1 \
    SPELLCAST_NO_BROWSER=1 \
    PIXAL3D_NAF_ATTENTION=torch \
    LD_LIBRARY_PATH=/opt/rocm/lib/llvm/lib \
    TORCHINDUCTOR_CACHE_DIR=/home/spellcast/.cache/inductor \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
USER spellcast
WORKDIR /opt/spellcast3d

# 1. Spellcast3D's own Python (python-build-standalone 3.11, SHA-256 checked by tools/environment.sh)
COPY --chown=spellcast:spellcast tools/ /opt/spellcast3d/tools/
RUN bash -c '. tools/environment.sh && "$PY" --version' && rm -rf code/tmp

# 2. The GPU tools' shared venv (Pixal3D + Hi3D, LATO.2, TriFlow): ROCm PyTorch and the packages the port was
#    tested with (docker/requirements-rocm72.txt, installed without dependency resolution: the exact set).
COPY --chown=spellcast:spellcast docker/requirements-rocm72.txt /opt/spellcast3d/docker/
RUN set -eux; V=code/venvs/rocm72; \
    tools/python/bin/python3 -m venv "$V"; \
    "$V/bin/pip" install -q "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" --index-url "$TORCH_INDEX"; \
    "$V/bin/pip" install -q --no-deps -r docker/requirements-rocm72.txt; \
    "$V/bin/python" -c "import torch; print('torch', torch.__version__, 'hip', torch.version.hip)"

# 3. Pixal3D's CUDA extensions, hipified and compiled for ROCm (cumesh, flex_gemm, o_voxel)
COPY --chown=spellcast:spellcast docker/build_ext.sh docker/prep_cumesh.sh docker/patch_setup_hip.py /opt/spellcast3d/docker/
RUN set -eux; export MAX_JOBS="$BUILD_JOBS" BUILD_DIR=/tmp/sc3d-ext; \
    for ext in flex_gemm cumesh o_voxel; do bash docker/build_ext.sh "$ext"; done; \
    rm -rf /tmp/sc3d-ext

# 4. Spellcast3D's source, its tools' pinned checkouts (git submodules) and the ROCm patch for Pixal3D
COPY --chown=spellcast:spellcast . /opt/spellcast3d/
RUN set -eux; \
    git submodule update --init --depth 1 -- code/pixal3d code/hi3d code/instant-meshes code/lato2 code/triflow; \
    git -C code/pixal3d apply ../../amd/patches/pixal3d-rocm.patch; \
    mkdir -p code/tmp code/logs; \
    cd code && ../tools/python/bin/python3 ../docker/rocm_setup.py prepare

# 5. The hub's and Instant Meshes' venvs with Spellcast3D's own installer; Qwen-Image's small venv; TriFlow's
#    mesh decimator; the GPU tools pointed at the shared venv; the shims on its path; the installer told that the
#    GPU tools are installed (so it only fetches their AI models at the first start, see docker/rocm_setup.py).
RUN set -eux; \
    tools/python/bin/python3 code/install.py --only hub,imesh; \
    V=code/venvs/rocm72; \
    CC=gcc CXX=g++ "$V/bin/pip" install -q --no-deps --no-build-isolation code/triflow/third_party/pyfqmr-triflow; \
    echo /opt/spellcast3d/code/rocm_shims > "$V/lib/python3.11/site-packages/rocm_shims.pth"; \
    for t in pixal3d lato2 triflow; do ln -sfn rocm72 "code/venvs/$t"; done; \
    cd code && ../tools/python/bin/python3 ../docker/rocm_setup.py qwen-venv && \
    ../tools/python/bin/python3 ../docker/rocm_setup.py mark; \
    rm -rf /opt/spellcast3d/code/tmp/* /home/spellcast/.cache/pip

# TriFlow's renderer (pyrender) needs libGLU; Spellcast3D's installer checks for it. (Last, so that the cached layers
# above stay valid.)
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libglu1-mesa && rm -rf /var/lib/apt/lists/*
USER spellcast

VOLUME ["/opt/spellcast3d/models", "/opt/spellcast3d/projects", "/opt/spellcast3d/exports"]
ENTRYPOINT ["/opt/spellcast3d/docker/entrypoint.sh"]
