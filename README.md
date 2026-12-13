# Spellcast3D-AMD

> **Fork of [Spellcast3D](https://github.com/IgorAherne/spellcast3d) by Igor Aherne – original repository:
> https://github.com/IgorAherne/spellcast3d**
>
> All credit for Spellcast3D – its idea, its stage-by-stage workflow, the hub, the page and the integration of every
> tool – goes to Igor Aherne. Thank you, Igor, for making it free and open source. This fork only ports it to AMD
> graphics cards (ROCm) and adds a rigging stage. Spellcast3D's own description, features and usage guide are in
> [README-upstream.md](README-upstream.md) (the original README, unchanged).

Spellcast3D-AMD runs Spellcast3D on an **AMD Radeon** graphics card with **ROCm 7.2**, in a Docker container.
It is an unofficial community port; it is neither made nor supported by Igor Aherne or AMD. Please report problems of
the AMD port here, not in the original repository.

## Status

**Tested only on one PC:** AMD Radeon RX 7900 XT, 20 GB (gfx1100), ROCm 7.2.2, PyTorch 2.11.0+rocm7.2, Linux host
with the `amdgpu` kernel driver. Other cards (RDNA2, RDNA4, Instinct, APUs) are **untested**; they may need another
`GPU_TARGETS` / `HSA_OVERRIDE_GFX_VERSION` and may not work at all.

What works on that card:

| Stage | Tool | On ROCm |
|---|---|---|
| Images | Qwen-Image 2.1 (stable-diffusion.cpp, built for HIP) | works |
| Images | FLUX.3 Klein (optional) | **produces blank images** – use Qwen-Image |
| 3D | Pixal3D, Hi3D refinement | works (torch SDPA, no SageAttention / int8 kernels) |
| Omni-Texture | Qwen-Image 2.1 | works |
| Retopo | Instant Meshes, LATO.2, TriFlow | work (LATO.2 / TriFlow on torch SDPA and the stand-ins below) |
| Projection | Instant Meshes | works |
| **Rig** (new) | SkinTokens ([skin-tokens.cpp](https://github.com/localai-org/skin-tokens.cpp), Vulkan) | works; with a test view (pick a bone, pose it, weight view, test animation) |

Forge Neo (the optional Stable Diffusion WebUI image backend) is not part of this port.

## What this fork changes

* **ROCm stand-ins** (`code/rocm_shims/`): pure-PyTorch replacements for CUDA-only packages – `spconv`, `torchsparse`,
  `flash_attn`, `nvdiffrast`, `pytorch3d.ops`, `natten`, `pyrender` – put on the GPU venv's path.
* **AMD switches in the hub** (all behind `SPELLCAST_ROCM=1`, the image sets it): torch SDPA instead of
  flash-attention / SageAttention, no int8 kernels, low-VRAM mode for Pixal3D, fp64 atomics moved to the CPU,
  Qwen-Image's engine from the HIP build, Pixal3D's CUDA calibration skipped. Details in [AMD.md](AMD.md).
* **A new Rig stage** (between Projection and Pivots): SkinTokens gives a prop a skeleton and skin weights; the
  rigged model is exported as `<prop>_rigged.glb`.
* **A Dockerfile** that builds everything from source on top of AMD's ROCm 7.2.2 image.
* A small fix that is not AMD-specific: MoGe-2's weights moved from `Ruicheng/moge-2-vitl` to `microsoft/moge-2-vitl`.

## Requirements

* Linux x86_64 with the **`amdgpu` kernel driver** loaded (`/dev/kfd` and `/dev/dri` present). The ROCm user space
  is inside the image; the host needs only the kernel driver (a recent distribution kernel has it).
* Your user may access the GPU: the groups `video` and `render` (`./run.sh` finds their IDs).
* **Docker** with Compose v2 (`docker compose`).
* Disk: about **40 GB** for the image (the ROCm base image alone is ~29 GB) and about **113 GB** for the AI models,
  plus room for projects. An SSD is strongly recommended (see *Known limitations / Help wanted*).
* RAM: 32 GB recommended. VRAM: tested with 20 GB.

## Quick start

```sh
git clone <this repository> Spellcast3D-AMD && cd Spellcast3D-AMD
./run.sh build        # builds the image: an hour or more (compiles stable-diffusion.cpp, skin-tokens.cpp, 3 extensions)
./run.sh              # starts it in the background
./run.sh logs -f      # follow the first start (model downloads)
```

Then open **http://127.0.0.1:7770**. Stop it with `./run.sh down`.

`docker compose build` uses BuildKit (the buildx plugin). Without it, build with the classic builder instead and
start as above: `DOCKER_BUILDKIT=0 docker build --build-arg SPELLCAST_UID=$(id -u) --build-arg SPELLCAST_GID=$(id -g)
-t spellcast3d-amd:latest .` (this is how the image was test-built).

Without `run.sh`:

```sh
export VIDEO_GID=$(getent group video | cut -d: -f3) RENDER_GID=$(getent group render | cut -d: -f3)
export SPELLCAST_UID=$(id -u) SPELLCAST_GID=$(id -g)
docker compose build && docker compose up -d
```

The container uses the host's network (`network_mode: host`): the hub, like the original, listens on **127.0.0.1
only** and refuses other clients, so the page is reachable from this PC only. Its tools use the ports 7771–7777 on
127.0.0.1; do not run two instances at once.

Settings (environment variables, e.g. in a `.env` file next to `docker-compose.yml`):

| Variable | Default | Meaning |
|---|---|---|
| `SPELLCAST_PORT` | `7770` | the hub's port |
| `MODELS_DIR`, `PROJECTS_DIR`, `EXPORTS_DIR` | named volumes | a host folder to bind-mount instead (writable by `SPELLCAST_UID`) |
| `GPU_TARGETS` | `gfx1100` | (build) the GPU architecture HIP code is compiled for |
| `BUILD_JOBS` | `8` | (build) parallel compile jobs |
| `HSA_OVERRIDE_GFX_VERSION` | `11.0.0` | as tested on the RX 7900 XT |
| `SPELLCAST_NO_INSTALL` | `0` | `1`: start without the background installer (no downloads) |
| `SPELLCAST_SKINTOKENS_DOWNLOAD` | `1` | `0`: do not fetch SkinTokens' models |

## Models and downloads

The image contains **no AI models**. At the first start the hub's background installer (Spellcast3D's own) downloads
the models of Qwen-Image 2.1, Pixal3D (with MoGe-2, RMBG-2.0, DINOv3), LATO.2 and TriFlow into the `models` volume, and
the entrypoint fetches SkinTokens' F16 GGUF bundle (`LocalAI-io/SkinTokens-GGUF`, pinned revision, SHA-256 checked,
~1.2 GB). Hi3D's models (~11 GB) and optional models (FLUX.3 Klein, the full Qwen-Image model) are downloaded on
request from the page. Altogether about **113 GB**. Downloads resume after an interruption; models you already have
can be copied into the volume first (layout: `models/README.txt`).

## Known limitations / Help wanted

* **FLUX.3 Klein** produces blank images under ROCm. Qwen-Image 2.1 works and is the default.
* **Stand-ins of unverified quality**: `spconv` implements submanifold convolutions only; `torchsparse` stride-1
  convolutions only; `nvdiffrast` (rasterizer without antialiasing, bilinear textures without mipmaps),
  `pytorch3d.ops` (kNN / ball query) and `natten` are plain-PyTorch stand-ins. Their results have not been measured
  against the CUDA originals.
* **RDNA3** has no fast fp64 atomics and no TF32: a few float64 sums run on the CPU; some steps are slower than on an
  NVIDIA card of the same class.
* **Rig stage**: the bones are named `bone_0`, `bone_1`, … (SkinTokens predicts no names); it runs on Vulkan (RADV),
  not on ROCm, or on the CPU.
* Pixal3D's per-card calibration (which times NVIDIA kernels) is skipped; the 3D stage runs with fixed choices.
* **Heavy disk writes**: the first start downloads ~113 GB, and building the image writes several tens of GB. On an
  old or QLC SSD watch for NVMe errors (`journalctl -k | grep -i nvme`).
* **Windows is not supported.** WSL2 with ROCm-on-WSL is untested: there the GPU appears as `/dev/dxg` instead of
  `/dev/kfd` and `/dev/dri`, so `docker-compose.yml` would need other devices, and the Rig stage (Vulkan) would fall
  back to the CPU. Reports and patches are welcome.
* **Only tested on an RX 7900 XT (RDNA3, gfx1100).** RDNA4 cards (for example the RX 9070, gfx1201) and other RDNA3
  models are untested; `HSA_OVERRIDE_GFX_VERSION` defaults to `11.0.0` and must be changed or removed for them.
  Reports from other cards are welcome.
* Forge Neo is not supported.

## Relationship to the original

This fork follows the upstream repository (git remote `upstream`); the AMD work lives on the branch `amd` on top of
Spellcast3D 1.1.2 (commit `6c1b0d4`). The intent is to offer the changes back to Spellcast3D as pull requests where
Igor wants them – for example the `SPELLCAST_ROCM` switches and the Rig stage – so that this fork can shrink or end.

## License

Spellcast3D and this fork are licensed under the **GNU Affero General Public License v3.0** (`LICENSE`, `code/LICENSE`;
Copyright (c) 2026 Igor Aherne). The changes of this fork are licensed under the same terms; see [NOTICE](NOTICE)
for the list of modifications and their date.

The AI tools and models Spellcast3D runs keep their own licenses, some of them **non-commercial** (for example
TriFlow's ADPNCL 1.0, MoGe-2's weights under CC BY-NC-SA 4.0, RMBG-2.0 under CC BY-NC 4.0). The original's
plain-language summary is in [`README - LICENSE.txt`](README%20-%20LICENSE.txt); [NOTICE](NOTICE) lists the
components this fork adds. Check each license before you use results commercially.
