# Flow Matching with Uncertainty Quantification and Guidance

[![arXiv](https://img.shields.io/badge/arXiv-2602.10326-b31b1b.svg)](https://arxiv.org/abs/2602.10326)

**UA-Flow** is an uncertainty-aware extension of flow matching that predicts both a velocity mean and heteroscedastic variance, then propagates this uncertainty along the ODE trajectory during sampling. The resulting per-sample uncertainty estimate serves two roles: a reliability score for filtering generated samples, and a control signal for uncertainty-aware guidance during generation.

## Installation

Requires [Nix](https://nixos.org/download/) with flakes enabled. A CUDA-capable host is recommended for training.

```bash
nix develop
```

## Dataset Preparation

### CIFAR-10

Torchvision downloads CIFAR-10 automatically. Point `data_path` to any writable directory:

```bash
data_path=./data
```

### ImageNet

Expects a standard `ImageFolder` layout with a `train/` split:

```
/path/to/imagenet/
  train/
    n01440764/
    n01443537/
    ...
```

Point `data_path` to the root directory containing `train/`.

### Precomputed Latents (optional)

Precomputing VAE latents once significantly speeds up latent-space training:

```bash
python -m image.cache_latents \
  --dataset imagenet_128 \
  --data_path /path/to/imagenet \
  --output_dir /path/to/latent_cache \
  --batch_size 32 \
  --latent_dtype fp16
```

This produces a directory with a `metadata.json` file and sharded `.pt` files. Pass this directory as `latent_cache_dir` in latent training configs.

## Training

All training commands use Hydra configs from `configs/image/train/`. Any config field can be overridden on the command line as `key=value`.

Some presets default to multi-GPU training (`nodes: 2` or `nodes: 4`, one process per GPU). On a machine with fewer GPUs, override the process count, e.g. `nodes=1`.

### Presets

| Config name | Entrypoint | Description |
|---|---|---|
| `cifar10_vanilla` | `image/train.py` | Vanilla flow matching baseline |
| `cifar10_aleatoric_scratch` | `image/train.py` | UA-Flow trained from scratch |
| `cifar10_aleatoric_finetune` | `image/train.py` | UA-Flow fine-tuned from a vanilla checkpoint |
| `cifar10_aleatoric_no_hat_scratch` | `image/train.py` | UA-Flow without hat-term correction |
| `imagenet128_latent_vanilla` | `image/train_latent.py` | Vanilla DiT-B/2 on ImageNet-128 latents |
| `imagenet128_latent_aleatoric_finetune` | `image/train_latent.py` | UA-Flow fine-tuned from a latent vanilla checkpoint |
| `imagenet256_latent_aleatoric_finetune` | `image/train_latent.py` | UA-Flow fine-tuned for ImageNet-256 (from [LFM](https://github.com/VinAIResearch/LFM) pretrained weights) |

### Pretrained weights

The fine-tuning presets expect a vanilla checkpoint via `init_from_vanilla`:

- **CIFAR-10 / ImageNet-128**: train the corresponding vanilla preset first (`cifar10_vanilla`, `imagenet128_latent_vanilla`) and point `init_from_vanilla` at the resulting checkpoint.
- **ImageNet-256**: uses the pretrained latent flow matching checkpoint `model_875.pth` from [VinAIResearch/LFM](https://github.com/VinAIResearch/LFM) (ImageNet-256 model). Download it from the LFM repository and set `init_from_vanilla` to its path.

### Training from scratch

```bash
python -m image.train \
  --use-hydra \
  --config-path ../configs/image/train \
  --config-name cifar10_aleatoric_scratch \
  data_path=./data \
  output_dir=./output_dir/cifar10_aleatoric
```

### Fine-tuning from a vanilla checkpoint

Pass `init_from_vanilla` to initialize the uncertainty head from a pretrained vanilla model:

```bash
python -m image.train \
  --use-hydra \
  --config-path ../configs/image/train \
  --config-name cifar10_aleatoric_finetune \
  init_from_vanilla=/path/to/checkpoints/cifar10_vanilla/checkpoint.pth \
  output_dir=./output_dir/cifar10_aleatoric_finetune
```

## Evaluation

All evaluation scripts use the same Hydra pattern:

```bash
python -m evaluation.<script> \
  --use-hydra \
  --config-path ../configs/image/result \
  --config-name <preset>
```

The `checkpoint` and `data_path` fields can be overridden on the command line.

### `evaluation/percentile_uncertainty_evaluation.py`

Generates samples with UA-Flow uncertainty estimates and computes FID, Precision, and Recall across uncertainty percentile thresholds. Measures how generation quality correlates with predicted uncertainty.

Optionally estimates the semantic variance of samples using CLIP embeddings in the same generation pass. Enabled by setting `clip_model` (e.g. `clip_model=ViT-B/32`) in the config or on the command line.

Configs: `percentile_uncertainty_evaluation_cifar10`, `percentile_uncertainty_evaluation_imagenet128`, `percentile_uncertainty_evaluation_imagenet256`

### `evaluation/guidance_grid_metrics.py`

Sweeps a grid of uncertainty-aware guidance scales and computes FID, Precision, and Recall at each point. Characterizes the guidance–quality tradeoff for U-CG and U-CFG.

Configs: `guidance_grid_metrics_cifar10`, `guidance_grid_metrics_imagenet128`, `guidance_grid_metrics_imagenet256`

### `evaluation/cfg_scale_metrics.py`

Sweeps standard CFG scale values and logs FID, Inception Score, Precision, and Recall. Used as a baseline comparison for guidance experiments.

Configs: `cfg_scale_metrics`, `cfg_scale_metrics_imagenet128`, `cfg_scale_metrics_imagenet256`

## Repository Structure

```
flow_matching/         # Core UA-Flow library
  loss/                # Aleatoric NLL / beta-NLL objectives
  path/                # Probability paths and schedulers
  solver/              # ODE solvers, incl. uncertainty-aware solver
  utils/               # Shared wrappers and helpers

image/                 # Training entrypoints
  train.py             # Image-space training
  train_latent.py      # Latent-space (DiT + SD-VAE) training
  cache_latents.py     # Precompute and cache VAE latents

models/                # Backbone architectures
training/              # Training-loop internals (loop, eval, IO, distributed)
evaluation/            # Evaluation scripts
configs/
  image/train/         # Training Hydra presets
  image/result/        # Evaluation Hydra presets
nix/                   # Nix package overlays for reproducible environment
```

## Citation

```bibtex
@article{han2026uaflow,
  title   = {Flow Matching with Uncertainty Quantification and Guidance},
  author  = {Juyeop Han and Lukas Lao Beyer and Sertac Karaman},
  journal = {arXiv preprint arXiv:2602.10326},
  year    = {2026}
}
```

## License

This repository is released under the [MIT License](LICENSE), except for the following files adapted from Meta Platforms projects, which remain under [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/), Copyright © Meta Platforms, Inc.:

**From [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching):**
- `flow_matching/` base files: `path/`, `solver/ode_solver.py`, `solver/solver.py`, `solver/utils.py`, `utils/model_wrapper.py`, `utils/utils.py`, `__init__.py`
- `image/train.py`, `image/train_arg_parser.py`
- `training/` (all files)
- `models/ema.py`, `models/model_configs.py`, `models/nn.py`, `models/unet.py`

**From [facebookresearch/DiT](https://github.com/facebookresearch/DiT)**, CC-BY-NC-4.0, Copyright © Meta Platforms, Inc.:
- `models/DiT.py`

**From [kynkaat/improved-precision-and-recall-metric](https://github.com/kynkaat/improved-precision-and-recall-metric)**, CC-BY-NC-4.0, Copyright © NVIDIA Corporation:
- `evaluation/metric/precision_and_recall.py`

**From [Bytedance TiTok](https://github.com/bytedance/1d-tokenizer) and [mseitzer/pytorch-fid](https://github.com/mseitzer/pytorch-fid)**, Apache 2.0:
- `evaluation/metric/fid_statistics.py`, `evaluation/metric/inception.py`

## Acknowledgements

- Flow matching library: [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching) — Lipman et al., *Flow Matching Guide and Codebase*, arXiv 2412.06264
- DiT backbone: [facebookresearch/DiT](https://github.com/facebookresearch/DiT) — Peebles & Xie, *Scalable Diffusion Models with Transformers*, ICCV 2023
- UNet backbone: adapted from [openai/guided-diffusion](https://github.com/openai/guided-diffusion) via facebookresearch/flow_matching
- ImageNet-256 pretrained latent FM weights: [VinAIResearch/LFM](https://github.com/VinAIResearch/LFM)
- FID statistics and Inception model: [Bytedance TiTok](https://github.com/bytedance/1d-tokenizer) and [mseitzer/pytorch-fid](https://github.com/mseitzer/pytorch-fid) (Apache 2.0)
- Precision-Recall metrics: [kynkaat/improved-precision-and-recall-metric](https://github.com/kynkaat/improved-precision-and-recall-metric) (NVIDIA, CC-BY-NC-4.0)
