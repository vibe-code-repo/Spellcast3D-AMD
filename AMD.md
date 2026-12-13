# Spellcast3D-AMD: technical notes

How Spellcast3D (built for NVIDIA / CUDA) runs on an AMD Radeon RX 7900 XT (gfx1100) with ROCm 7.2.2 and
PyTorch 2.11.0+rocm7.2. Everything AMD-specific is switched on by `SPELLCAST_ROCM=1`; without it the code behaves as
upstream's.

## Layout inside the image

| Path | What |
|---|---|
| `/opt/spellcast3d` | the repository (branch `amd`), with the tools' submodules checked out at their pinned commits |
| `tools/python` | Spellcast3D's own Python 3.11 (python-build-standalone, fetched by `tools/environment.sh`) |
| `code/venvs/hub`, `imesh` | made by Spellcast3D's own installer (`install.py --only hub,imesh`), unchanged |
| `code/venvs/qwen` | Qwen-Image's small venv (fastapi, uvicorn, pillow), as its installer step makes it |
| `code/venvs/rocm72` | **one shared GPU venv**: torch 2.11.0+rocm7.2, `docker/requirements-rocm72.txt`, the hipified extensions |
| `code/venvs/{pixal3d,lato2,triflow}` | symlinks to `rocm72` |
| `/opt/sdcpp-hip` | `libstable-diffusion.so` (HIP build) and `libcudart.so.12` (stand-in, also linked into `/usr/lib/x86_64-linux-gnu`) |
| `/opt/skin-tokens` | skin-tokens.cpp (`bin/skintokens-cli`, Vulkan and CPU backends) |
| `/usr/local/bin/nvidia-smi` | a stand-in that reports the AMD card from sysfs in nvidia-smi's CSV format (compute capability 8.0) |

Spellcast3D's installer would put NVIDIA's CUDA PyTorch into the GPU tools' venvs. The image builds those venvs
itself and then records Pixal3D, LATO.2, TriFlow and Qwen-Image as installed in `code/venvs/install-state.json`, with
the fingerprints the installer computes (`docker/rocm_setup.py mark`). At the first start the hub's background
installer therefore runs only their `repair()` step, which downloads the missing AI models. If you change a tool's
requirements, rebuild the image rather than letting the installer reinstall it.

## Stand-ins for CUDA-only packages (`code/rocm_shims`)

The folder is appended to the GPU venv's `sys.path` (`rocm_shims.pth`), so a real package installed in the venv takes
precedence; TriFlow's adapter puts the folder first on `PYTHONPATH`.

| Package | Used by | Stand-in | Limits |
|---|---|---|---|
| `spconv` | Pixal3D / Hi3D decoders, TriFlow | submanifold 3D convolution as a gather over a coordinate hash table; spconv 2.x weight layout; `SparseConvTensor`, `ConvAlgo`, `ops`, `core_cc` stubs | strided / inverse convolutions raise `NotImplementedError`; Pixal3D's `conv_spconv` takes its `torch.mm` "products" path |
| `torchsparse` | TriFlow (Direct3D-S2) | stride-1 and 1x1x1 convolutions, torchsparse 2.1 layout, Minkowski offset order | no downsampling / transposed convolutions |
| `flash_attn` | LATO.2, TriFlow, Pixal3D parts | `flash_attn_func` / `*_varlen_*` on `torch.nn.functional.scaled_dot_product_attention` with contiguous q/k/v | slower; no dropout / window options |
| `nvdiffrast.torch` | utils3d, renders | z-buffer rasterizer via `scatter_reduce`, `interpolate`, bilinear `texture` | no antialiasing, no mipmaps, zero image derivatives |
| `pytorch3d.ops` | `knn_points`, `knn_gather`, `ball_query` | chunked `torch.cdist` | memory-bound for very large point sets |
| `natten` | Pixal3D's NAF | importable only | `PIXAL3D_NAF_ATTENTION=torch` (set in the image) runs NAF's own torch path |
| `pyrender` | TriFlow (training-time previews) | import stub | raises when used |

## Changes in the hub (`SPELLCAST_ROCM=1`)

* `adapters/pixal3d.py`: attention `sdpa`, SageAttention and int8 off, `--low-vram on`.
* `adapters/lato2.py`, `adapters/triflow.py`: `--attn sdpa`; TriFlow gets the stand-ins first on its path.
* `launchers/pixal3d_server.py`: float64 `index_add_` (atomics) hung the GPU on RDNA3, so two small sums run on the
  CPU; `SC3D_SKIP_INNER=1` skips the hidden-inner-copy clean-up (its BVH kernels hung the GPU in tests).
* `launchers/qwen_server.py`, `qwen_sdcpp.py`: no SageAttention; the HIP build links ggml statically.
* `install/sdcpp.py`: the engine is copied from `/opt/sdcpp-hip` instead of NVIDIA's release zip; no CUDA packages;
  the check accepts a `ROCm` device.
* `install/components.py`: no Pixal3D calibration (it times NVIDIA-only kernels the ROCm build never runs).
* `amd/patches/pixal3d-rocm.patch` (Pixal3D checkout): Hi3D's `native_convolutions` tolerates the missing compiled
  spconv; Hi3D's fused kernels (inline PTX) are off.

## stable-diffusion.cpp for HIP

Spellcast3D's fork of stable-diffusion.cpp (commit `15c897b`) is built with `-DSD_HIPBLAS=ON -DGGML_HIP=ON` for
`GPU_TARGETS`. `amd/patches/sdcpp-ggml-hip.patch` stubs out the fork's W8A8 / MMQX int8 matrix paths, which are written
in NVIDIA inline PTX; ggml falls back to its MMQ kernels. Spellcast3D's Qwen server also calls a few CUDA runtime
functions through `libcudart.so.12`; `docker/cudart_shim.cpp` forwards them to HIP and reports compute capability 8.0.

## Pixal3D's extensions

`docker/build_ext.sh` builds `flex_gemm`, `cumesh` and `o_voxel` at the commits Spellcast3D's Linux wheels use, with
PyTorch's hipify: `docker/patch_setup_hip.py` replaces the nvcc flags by ones clang knows, `docker/prep_cumesh.sh`
turns CUB into hipCUB / rocPRIM and fixes two host/device annotations.

## Rig stage (SkinTokens)

`adapters/skintokens.py` (hub side) and `launchers/skintokens_server.py` (a small server in Instant Meshes' venv) run
`skintokens-cli rig` once per prop, on Vulkan (RADV) or the CPU, and lay the skeleton and skin weights into a copy of
the prop's model so its UVs and textures stay. The page `static/js/stages/rigging.js` shows the rig with its bones,
lets you pose a bone, paint its weights and play a test animation. Settings: device, model (baked low poly or the 3D
model), SkinTokens' weight clean-up.

Program and models are found as follows (first match wins):

| | default in the image | overrides |
|---|---|---|
| program | `/opt/skin-tokens/bin/skintokens-cli` (else `skintokens-cli` on `PATH`) | `SPELLCAST_SKINTOKENS_BIN`, or `SPELLCAST_SKINTOKENS_DIR` (a checkout: `build/release/bin`) |
| models | `models/skintokens/F16` (fetched by `docker/fetch_skintokens.py`) | `SPELLCAST_SKINTOKENS_MODELS`, or `SPELLCAST_SKINTOKENS_DIR` (`models/SkinTokens-GGUF/F16`) |

Optional fallback for a program built on another system: `SPELLCAST_SKINTOKENS_LOADER` (a dynamic loader to start it
with), `SPELLCAST_SKINTOKENS_LIBS` (its library folder) and `SPELLCAST_SKINTOKENS_VULKAN_ICD` (the Vulkan driver's
`.so`). The image does not need them.

## Hardware notes (RX 7900 XT, gfx1100)

* No fast fp64 atomics and no TF32: see the CPU sums above; TF32 settings have no effect.
* `HSA_OVERRIDE_GFX_VERSION=11.0.0` was set in all tests (compose default).
* torch's aotriton SDPA kernels gave wrong results with non-contiguous q/k/v under ROCm 6.4; the stand-ins make
  them contiguous (kept for 7.2).
* FLUX.3 Klein renders blank images; the cause is not known.
