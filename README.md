<p align="center">
  <a href="https://meetbanthia.github.io/fastgrt-page/">
    <img src="asset/FastGRT-navy.png" alt="FastGRT logo" width="260">
  </a>
</p>

<h1 align="center">FastGRT: Accelerating Training of<br>3D Gaussian Ray Tracing</h1>

<p align="center">
  <a href="https://meetbanthia.github.io/fastgrt-page/"><img src="https://img.shields.io/badge/Project-Page-2ea44f" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2611.11586"><img src="https://img.shields.io/badge/arXiv-2611.11586-b31b1b" alt="arXiv 2611.11586"></a>
</p>

<p align="center">
  <a href="https://meetbanthia.github.io/fastgrt-page/"><b>Project page</b></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2611.11586"><b>Paper</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

FastGRT is a Vulkan implementation of 3D Gaussian Ray Tracing (3DGRT) that trains faster than the original OptiX
implementation. It renders the same Gaussians with the same method; the changes are in how the work is scheduled on
the GPU:

- **Hit reuse.** The forward pass stores each ray's hits, and the backward pass reads them back instead of tracing
  the ray again.
- **Gradient aggregation.** Gradients for the same Gaussian are summed across a subgroup before the atomic writes to
  global memory.
- **Hybrid BVH updates.** The acceleration structure is refitted in place between periodic full rebuilds instead of
  being rebuilt every step.

In the paper, FastGRT trains 1.9–4.97× faster than 3DGRT at matching image quality. Storing the hits costs extra GPU
memory (see [Requirements](#requirements)). Per-scene results and figures are on the
[project page](https://meetbanthia.github.io/fastgrt-page/).

The training pipeline (datasets, model, losses, densification, optimizer) comes from NVIDIA's
[3dgrut](https://github.com/nv-tlabs/3dgrut). FastGRT replaces its OptiX tracer with Vulkan ray-tracing pipelines and
compute shaders, which share memory with PyTorch through CUDA–Vulkan interop.

> **Status:** the code is released and the instructions below are complete, but this repository has not yet been
> re-run end to end on all the paper's scenes. See [TODO](#todo).

## Requirements

- Linux (x86-64).
- An NVIDIA GPU with hardware ray tracing (RT cores). Its driver must support Vulkan 1.3 with
  `VK_KHR_acceleration_structure` and `VK_KHR_ray_tracing_pipeline`, and a subgroup size of 32.
  The tracer refuses to start on any other subgroup size.
- CUDA Toolkit 12.8 (`nvcc`). The tracer is compiled on the first run.
- The [Vulkan SDK](https://vulkan.lunarg.com/sdk/home), which provides the headers, the loader and the `glslc`
  shader compiler. We used 1.4.350.1.
- Python 3.11 (we use conda).

The paper's results were measured on an NVIDIA RTX PRO 6000 Blackwell (96 GB, driver 610.43.02). This release has
also been run on an L40S (48 GB).

**GPU memory.** FastGRT keeps each ray's hits for the backward pass, so it needs more memory than 3DGRT. At standard
resolution the peak is 10–13 GiB for the Mip-NeRF 360 indoor scenes and 31–49 GiB for the outdoor scenes, against
5–8 GiB and 20–33 GiB for 3DGRT (Table 3 of the paper). Bicycle at 1/4 resolution needs a 48 GB card or larger.

## Installation

```bash
git clone https://github.com/meetbanthia/fastgrt.git
cd fastgrt

# Vulkan SDK: download the Linux tarball from https://vulkan.lunarg.com/sdk/home, unpack it, then
source /path/to/vulkansdk/<version>/setup-env.sh   # sets VULKAN_SDK and puts glslc on PATH

# Python environment
conda create -n fastgrt python=3.11 -y
conda activate fastgrt
conda install -c conda-forge gcc=11 gxx=11 -y      # host compiler we built with
export CUDA_HOME=/usr/local/cuda-12.8              # path to your CUDA 12.8 toolkit

pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip install --no-build-isolation \
    "fused-ssim @ git+https://github.com/rahul-goel/fused-ssim@1272e21a282342e89537159e4bad508b19b34157"
```

`fused-ssim` is used by the training loss and is not installed by `pip install -e .`, so the last step is required.

Check that Vulkan sees the NVIDIA GPU:

```bash
vulkaninfo --summary | grep -i -A2 nvidia
```

If only CPU or Mesa devices appear, the Vulkan loader cannot find the NVIDIA driver. Point it at the driver's ICD
file, for example `export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` (the path differs between systems).
In a container, the NVIDIA graphics libraries must also be mounted, e.g. with `--nv` in Apptainer/Singularity.

The first training run compiles the tracer, which takes a few minutes; later runs reuse the PyTorch extension cache.
The shaders are recompiled on every start so that config changes apply.

## Data

FastGRT trains on scenes in COLMAP format. The paper uses:

- **Mip-NeRF 360**: `360_v2.zip` from the [Mip-NeRF 360 page](https://jonbarron.info/mipnerf360/).
- **Tanks and Temples** and **Deep Blending**: `tandt_db.zip` (the COLMAP versions prepared by 3DGS) from the
  [3D Gaussian Splatting repository](https://github.com/graphdeco-inria/gaussian-splatting#running).
- **Zip-NeRF**: the scenes alameda, berlin, london and nyc from the [Zip-NeRF page](https://jonbarron.info/zipnerf/).
  We use the original fisheye release; the loader reads its `OPENCV_FISHEYE` cameras directly.

The commands below assume this layout:

```
data/
├── mipnerf360/   bicycle  bonsai  counter  garden  kitchen  room  stump
├── tandt/        train  truck
├── db/           drjohnson  playroom
└── zipnerf/      alameda  berlin  london  nyc
```

Each scene folder contains `images/` and `sparse/0/` (`cameras.bin`, `images.bin`, `points3D.bin`).
`dataset.downsample_factor=k` reads the images from `images_k/`. Mip-NeRF 360 and Zip-NeRF ship these folders. For
your own scene, create `images_k/` before training at factor *k*. Every 8th image is held out for testing.

Resolutions used in the paper:

| Dataset | Scenes | Standard resolution | Full resolution |
|---|---|---|---|
| Mip-NeRF 360, indoor | bonsai, counter, kitchen, room | `downsample_factor=2` | `downsample_factor=1` |
| Mip-NeRF 360, outdoor | bicycle, garden, stump | `downsample_factor=4` | `downsample_factor=1` |
| Tanks and Temples | train, truck | `downsample_factor=1` | — |
| Deep Blending | drjohnson, playroom | `downsample_factor=1` | — |
| Zip-NeRF | alameda, berlin, london, nyc | `downsample_factor=8` | — |

## Training

Train one scene with the paper config:

```bash
python train.py --config-name paper/3dgrt/colmap_ours.yaml \
    path=data/mipnerf360/bonsai dataset.downsample_factor=2 \
    out_dir=runs experiment_name=bonsai
```

This trains for 30,000 iterations, then renders the test views and reports PSNR, SSIM and LPIPS. The training time
appears in the final table of the log.

The run is written to `runs/bonsai/bonsai-<ddmm_HHMMSS>/`:

| File | Contents |
|---|---|
| `ckpt_last.pt` | final checkpoint |
| `ours_7000/ckpt_7000.pt`, `ours_30000/ckpt_30000.pt` | checkpoints at the steps in `checkpoint.iterations` |
| `ours_30000/renders/` | test-view renders |
| `metrics.json` | test PSNR, SSIM and LPIPS |
| `parsed.yaml` | the fully resolved config |
| `events.out.tfevents.*` | TensorBoard logs |

Any config value can be overridden on the command line using Hydra syntax, e.g. `n_iterations=7000`. Useful overrides:

| Override | Effect |
|---|---|
| `enable_writer=false` | turns off TensorBoard logging; we used this for the timings in the paper |
| `num_workers=16` | data-loader workers (default 24); the paper runs used 16 |
| `use_wandb=true` | logs to Weights & Biases |
| `export_ply.enabled=true` | writes the trained Gaussians to `export_last.ply` in the run folder |

### All scenes in the paper

These are the settings of the paper's runs (`enable_writer=false num_workers=16`):

```bash
ARGS="--config-name paper/3dgrt/colmap_ours.yaml enable_writer=false num_workers=16"

# Standard resolution
for s in bonsai counter kitchen room; do
  python train.py $ARGS path=data/mipnerf360/$s dataset.downsample_factor=2 out_dir=runs/std experiment_name=$s
done
for s in bicycle garden stump; do
  python train.py $ARGS path=data/mipnerf360/$s dataset.downsample_factor=4 out_dir=runs/std experiment_name=$s
done
for s in tandt/train tandt/truck db/drjohnson db/playroom; do
  python train.py $ARGS path=data/$s dataset.downsample_factor=1 out_dir=runs/std experiment_name=${s#*/}
done

# Zip-NeRF (1/8 resolution, as in 3DGRT)
for s in alameda berlin london nyc; do
  python train.py $ARGS path=data/zipnerf/$s dataset.downsample_factor=8 out_dir=runs/zipnerf experiment_name=$s
done

# Full resolution (Mip-NeRF 360)
for s in bonsai counter kitchen room bicycle garden stump; do
  python train.py $ARGS path=data/mipnerf360/$s dataset.downsample_factor=1 out_dir=runs/full experiment_name=$s
done
```

The speedups in the paper compare against the OptiX 3DGRT implementation in
[3dgrut at commit `e6f4552`](https://github.com/nv-tlabs/3dgrut/tree/e6f4552), trained on the same GPU with the same
settings. This repository contains only FastGRT. Run 3dgrut separately to reproduce the comparison.

### Configuration

`configs/paper/3dgrt/colmap_ours.yaml` is the config used for every result in the paper. It builds on
`base_ours.yaml`, `base_ours_reference.yaml` and `configs/base_gs.yaml`. It uses the 3DGS densification schedule
(`configs/strategy/gs.yaml`), a density learning rate of 0.09, kernel degree 4 and icosahedron primitives.

All FastGRT optimisations are on by default. Two settings let you turn parts off, e.g. for ablations:

| Setting | Default | Meaning |
|---|---|---|
| `render.max_consecutive_bvh_update` | `15` | Refit the BVH in place for up to this many steps between full rebuilds. Densification always triggers a rebuild. `0` or `1` rebuilds every step, as 3DGRT does. |
| `render.subgroup_atomics` | `true` | Sum each Gaussian's gradients across the subgroup before the atomic writes. `false` gives every ray its own atomic adds. |

`render.primitive_type` selects the BVH primitive: `icosahedron` (the paper's setting) or `instances`.

## Rendering a checkpoint

```bash
python render.py --checkpoint runs/bonsai/bonsai-<ddmm_HHMMSS>/ckpt_last.pt --out-dir renders/bonsai
```

This renders the test views and writes the images and `metrics.json` under
`renders/bonsai/<experiment_name>/<scene>-<ddmm_HHMMSS>/`. The dataset path is read from the checkpoint; use
`--path` if the data has moved. As in 3dgrut, rendering turns on density clamping and stops rays at transmittance
0.03, so the metrics can differ slightly from those reported at the end of training.

## TODO

- [x] Release Vulkan ray tracer and training code
- [x] Setup and usage instructions
- [ ] Re-run this release end to end on all paper scenes
- [ ] Scripts to reproduce the paper's tables and figures (timing comparison with 3DGRT, ablations)
- [ ] Release pretrained checkpoints

## Citation

```bibtex
@article{banthia2026fastgrt,
  title   = {FastGRT: Accelerating Training of 3D Gaussian Ray Tracing},
  author  = {Banthia, Meet and Liu, Xiaoteng and Zhao, Hexu and Panda, Aurojit and Li, Jinyang},
  journal = {arXiv preprint arXiv:2611.11586},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.11586}
}
```

FastGRT builds on 3DGRT and its implementation in [3dgrut](https://github.com/nv-tlabs/3dgrut):

```bibtex
@article{loccoz20243dgrt,
  author  = {Nicolas Moenne-Loccoz and Ashkan Mirzaei and Or Perel and Riccardo de Lutio and Janick Martinez Esturo
             and Gavriel State and Sanja Fidler and Nicholas Sharp and Zan Gojcic},
  title   = {3D Gaussian Ray Tracing: Fast Tracing of Particle Scenes},
  journal = {ACM Transactions on Graphics and SIGGRAPH Asia},
  year    = {2024}
}
```

## License

Apache-2.0 (see [LICENSE](LICENSE)). This repository contains code from 3dgrut, released by NVIDIA under the
Apache-2.0 license. [NOTICE](NOTICE) lists our changes.
