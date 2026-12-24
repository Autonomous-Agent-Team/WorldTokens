<h2 align="center">
  World Tokens: Enhancing Embodied Policies with Training-Time World Modeling
</h2>

<p align="center">
  <b>ICLR 2027</b><br>
  Qu Tang, Benhui Zhuang, Bo Yuan, Xue Yu, Longteng Guo, Junlan Feng<br>
  <i>JIUTIAN Research &nbsp;·&nbsp; Zhongguancun Academy</i>
</p>

<div align="center">
  <img src="assets/world_tokens.png" width="95%" alt="World Tokens Architecture" />
</div>

[GitHub](https://github.com/Autonomous-Agent-Team/WorldTokens) · [Hugging Face](https://huggingface.co/redherring21/WorldTokens)

This release covers **inference and evaluation on LIBERO and LIBERO-Plus only**. Both benchmarks use the same self-contained **6.20 GB** checkpoint. No training data, separate Qwen weights or Cosmos download is needed. Simulation assets are required only for evaluation.

**World Tokens** introduces an exclusive predictive interface that transfers physical dynamics supervision from a pretrained video world model into a fast vision-language-action (VLA) controller—**without running any video model at test time**:

- During training, a **World Adapter** (~0.5B, 12-layer Transformer) transforms Qwen3-VL hidden states into $K=256$ **world tokens** that simultaneously serve as **(i)** the Action Head's **sole** visual-language context and **(ii)** the conditioning of a jointly fine-tuned future-video denoiser given only a coarse layout cue.
- **At deployment, the entire video world-model branch is deleted.** Inference runs strictly through `Qwen3-VL-2B` → `World Adapter` → `Flow-Matching DiT-B` (4 Euler steps) at **~62 ms per 8-step action chunk** on a single H100 GPU, requiring **zero** Cosmos / video-diffusion dependencies.

---

## Results & Model Zoo

### Standard LIBERO Benchmark

| Method | Embodied Action PT | Latency (ms) | Spatial | Object | Goal | Long (`libero_10`) | Avg. |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Qwen-DiT (matched baseline) | ✗ | 52 | 97.6 | 98.8 | 98.2 | 92.8 | 96.9 |
| **World Tokens (ours)** | ✗ | **62** | **99.6** | **98.8** | **97.4** | **97.0** | **98.2** |

### Zero-Shot LIBERO-Plus Perturbation Benchmark (10,026 Tasks)

Trained **only** on standard LIBERO demonstrations and evaluated zero-shot across all 7 perturbation dimensions:

| Method | Camera | Robot | Language | Light | Background | Noise | Layout | Total (Weighted) |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Qwen-DiT (matched baseline) | 49.2 | 51.1 | 81.1 | 93.2 | **92.6** | 57.3 | 74.0 | 69.1 |
| **World Tokens (ours)** | **58.7** | **57.1** | **85.6** | **94.0** | 92.5 | **74.3** | **75.6** | **75.3** |

### Released Checkpoints

| Model | Backbone + Adapter + Head | Size (bf16) | Notes |
|---|---|:--:|---|
| **`WorldTokens-2B-LIBERO`** | Qwen3-VL-2B + 0.5B World Adapter ($K=256$) + DiT-B | 6.20 GB | Self-contained deployed weights + bundled processor/config (no separate Qwen3-VL or Cosmos download required) |

Clone the code, then download the [model folder](https://huggingface.co/redherring21/WorldTokens/tree/main/WorldTokens-2B-LIBERO) with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). Run subsequent commands from the Git repository root.

```bash
git clone https://github.com/Autonomous-Agent-Team/WorldTokens.git
cd WorldTokens
hf download redherring21/WorldTokens --include "WorldTokens-2B-LIBERO/*" --local-dir checkpoints
```

The CLI preserves the model subdirectory. Pass that directory, not the Hub repository root, to `--ckpt_path`:

```text
checkpoints/WorldTokens-2B-LIBERO/
├── config.yaml
├── dataset_statistics.json
├── processor/                         # Bundled Qwen3-VL tokenizer & image processor configs
└── checkpoints/
    └── WorldTokens-2B-LIBERO.pt       # Deployed weights (VLM + World Adapter + DiT-B, bf16)
```

---

## Repository Structure

```text
.
├── starVLA/model/
│   ├── framework/WorldTokens.py       # Deployed policy
│   ├── modules/vlm/Qwen3VL.py         # Vision-Language Model
│   ├── modules/world_adapter/         # Learnable Queries → World Tokens
│   └── modules/action_head/           # Flow-matching Action Head
├── deployment/model_server/
│   ├── server_policy.py               # WebSocket policy server
│   └── verify_client.py               # Smoke-test client for server verification
├── examples/
│   ├── LIBERO/                        # Standard LIBERO evaluator & multi-GPU launcher
│   └── LIBERO-Plus/                   # Zero-shot LIBERO-Plus evaluator & portable patch
└── scripts/
    ├── check_checkpoint.py            # CPU pre-flight checkpoint validator
    ├── benchmark_latency.py           # Single-GPU end-to-end latency benchmark
    └── export_release_checkpoint.py   # Utility to strip training-only weights into release format
```

---

## Environment Setup

Because the policy uses modern PyTorch + FlashAttention (Python ≥ 3.10) while the LIBERO / MuJoCo simulator requires Python 3.8, **policy inference and simulation run in two lightweight, isolated environments communicating over local WebSocket**.

### 1. Policy Server Environment (`world_tokens`, Python 3.10)

```bash
conda create -n world_tokens python=3.10 -y
conda activate world_tokens

# 1) Install PyTorch (>=2.5 recommended, matching your CUDA version)
pip install torch torchvision

# 2) Install World Tokens inference dependencies & editable package
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
pip install -e .
```

Tested policy environment (not a lockfile):

| GPU | Python | PyTorch | Transformers | FlashAttention | Diffusers | NumPy | websockets |
|---|---|---|---|---|---|---|---|
| NVIDIA H100 | 3.10.12 | 2.7.0+cu128 | 4.57.0 | 2.7.3 | 0.35.2 | 2.2.6 | 16.0 |

Transformers 4.57.0 was yanked. For new installs, use `>=4.57.1,<4.58.0` as specified in `requirements.txt`.

Verify the checkpoint on CPU (no GPU needed):

```bash
python scripts/check_checkpoint.py checkpoints/WorldTokens-2B-LIBERO
```

### 2. Simulator Environment (`libero`, Python 3.8)

For **standard LIBERO**:

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /path/to/LIBERO

conda create -n libero python=3.8 -y
conda activate libero
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
(cd /path/to/LIBERO && pip install -r requirements.txt && pip install -e .)

# Client-side WebSocket & evaluation utilities
pip install numpy==1.24.4 tyro imageio imageio-ffmpeg opencv-python websockets msgpack omegaconf tqdm scikit-image
```

Standard LIBERO includes its assets and initial states. For **LIBERO-Plus**, reuse the `libero` environment. Install Wand and ImageMagick for Sensor Noise (the upstream wrapper imports Wand even for other categories), then extract [assets.zip](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main) into `libero/libero/`:

```bash
# Debian/Ubuntu
sudo apt-get install libmagickwand-dev unzip
pip install wand
git clone https://github.com/sylvestf/LIBERO-plus.git /path/to/LIBERO-plus
curl -fL https://huggingface.co/datasets/Sylvest/LIBERO-plus/resolve/main/assets.zip -o /path/to/LIBERO-plus/assets.zip
unzip /path/to/LIBERO-plus/assets.zip -d /path/to/LIBERO-plus/libero/libero/
```

Check that `libero/libero/assets/` sits beside `init_files/` (already in the Plus checkout). The Plus launcher sets `LIBERO_CONFIG_PATH` and backs up `benchmark/__init__.py` as `__init__.py.bak` before patching it for portable paths.

---

## Quickstart: Policy Server & Latency Benchmark

### Start the WebSocket Policy Server

The server has **no authentication** and limits incoming messages to **16 MiB**. Keep it on localhost or a trusted private network. Do not expose it to the public internet.

```bash
conda activate world_tokens

python deployment/model_server/server_policy.py \
    --ckpt_path checkpoints/WorldTokens-2B-LIBERO \
    --host 127.0.0.1 \
    --port 10093 \
    --use_bf16 \
    --cuda 0 \
    --seed 42
```

In a second terminal, run the verification client:

```bash
conda activate world_tokens
python deployment/model_server/verify_client.py --host 127.0.0.1 --port 10093
```

### Benchmark Single-GPU Inference Latency

```bash
python scripts/benchmark_latency.py --ckpt_path checkpoints/WorldTokens-2B-LIBERO --cuda 0
```

---

## Reproducing LIBERO & LIBERO-Plus Results

Both evaluation launchers automatically start one policy server per GPU, wait for server readiness, run rollouts, write per-shard `summary.json` and aggregated `summary.txt`, and terminate all background servers cleanly on exit.

Use a **fresh `OUTPUT_ROOT` for each experiment** (defaults: `results/libero` and `results/libero_plus`). To resume, rerun the same command with the same output root. Each job skips completed tasks in `progress.jsonl` only if `run_meta.json` matches the checkpoint, suite/category, seeds, trials, wait steps and task partition. Missing or incompatible metadata with existing progress requires a new output directory.

### Single-GPU example

Run one trial per task on LIBERO-Long. GPU 0 handles both policy inference and EGL rendering. Omit `NUM_TRIALS=1` for the full 50 trials per task.

```bash
GPUS=0 SUITES=libero_10 NUM_TRIALS=1 OUTPUT_ROOT=results/libero_smoke \
LIBERO_HOME=/path/to/LIBERO \
SERVER_PYTHON=/path/to/conda/envs/world_tokens/bin/python \
SIM_PYTHON=/path/to/conda/envs/libero/bin/python \
bash examples/LIBERO/eval_libero.sh
```

### 1. Standard LIBERO Evaluation

Evaluate **LIBERO-Long (`libero_10`)** (500 episodes on official seed `121`; shard across multiple GPUs for fast turnaround — on 8-GPU machines, pass `RENDER_GPUS` to place MuJoCo EGL rendering on separate GPUs from PyTorch policy servers to avoid CUDA/EGL driver contention):

```bash
OUTPUT_ROOT=results/libero_long \
SUITES="libero_10" \
SEEDS="121" \
SHARDS_PER_SUITE=4 \
GPUS="0 1 2 3" \
RENDER_GPUS="4 5 6 7" \
CKPT_PATH=checkpoints/WorldTokens-2B-LIBERO \
LIBERO_HOME=/path/to/LIBERO \
SERVER_PYTHON=/path/to/conda/envs/world_tokens/bin/python \
SIM_PYTHON=/path/to/conda/envs/libero/bin/python \
bash examples/LIBERO/eval_libero.sh
```

Evaluate **all 4 LIBERO suites** (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`):

```bash
OUTPUT_ROOT=results/libero_all \
CKPT_PATH=checkpoints/WorldTokens-2B-LIBERO \
LIBERO_HOME=/path/to/LIBERO \
SERVER_PYTHON=/path/to/conda/envs/world_tokens/bin/python \
SIM_PYTHON=/path/to/conda/envs/libero/bin/python \
bash examples/LIBERO/eval_libero.sh
```

> **Note on Multi-Seed Reproduction & GPU/EGL Isolation:** Table 1 in the paper averages multiple evaluation seeds (500 episodes per seed). With `SEEDS="121 122 123 214"` and `SHARDS_PER_SUITE=1` (4 policy-server GPUs + 4 EGL render GPUs), `WorldTokens-2B-LIBERO` reproduces **97.15% (`1943/2000`)** on LIBERO-Long (`libero_10`: `97.0% / 96.8% / 97.2% / 97.6%`). On headless servers without GPU EGL support, set `MUJOCO_GL=osmesa` to use CPU software rendering.

### 2. Zero-Shot LIBERO-Plus Evaluation

Evaluate a single perturbation dimension—for example **Camera Viewpoints** (1,599 tasks) sharded across 4 parallel lanes (GPUs `0..3` for policy servers + GPUs `4..7` for MuJoCo EGL rendering, with built-in task-level crash-safe resume):

```bash
OUTPUT_ROOT=results/plus_camera \
CATEGORIES="Camera Viewpoints" \
SHARDS_PER_CATEGORY=4 \
GPUS="0 1 2 3" \
RENDER_GPUS="4 5 6 7" \
CKPT_PATH=checkpoints/WorldTokens-2B-LIBERO \
LIBERO_PLUS_HOME=/path/to/LIBERO-plus \
SERVER_PYTHON=/path/to/conda/envs/world_tokens/bin/python \
SIM_PYTHON=/path/to/conda/envs/libero/bin/python \
bash examples/LIBERO-Plus/eval_libero_plus.sh
```

Evaluate **all 7 perturbation dimensions** (10,026 tasks total):

```bash
OUTPUT_ROOT=results/plus_all \
CKPT_PATH=checkpoints/WorldTokens-2B-LIBERO \
LIBERO_PLUS_HOME=/path/to/LIBERO-plus \
SERVER_PYTHON=/path/to/conda/envs/world_tokens/bin/python \
SIM_PYTHON=/path/to/conda/envs/libero/bin/python \
bash examples/LIBERO-Plus/eval_libero_plus.sh
```

> **Statistical Note:** Always read success counts from `results/.../summary.txt` (or `summary.json`) rather than counting saved `.mp4` files—in LIBERO-Plus `Language Instructions`, 26 LLM-paraphrased instructions are text-identical across distinct tasks, whereas `eval_libero.py` tracks exact in-memory episode outcomes and prefixes video filenames with `task<ID>_` to prevent overwrites.

---

## Release Roadmap

- [x] Deployed World Tokens inference architecture & 62 ms WebSocket policy server (zero video-model dependency)
- [x] `WorldTokens-2B-LIBERO` official paper checkpoint & reproducible LIBERO / LIBERO-Plus evaluation suite
- [ ] `WorldTokens-2B-SIMPLER` checkpoint & SimplerEnv evaluation suite
- [ ] Joint video-world-model training pipeline, upgraded Cue-Free Full-Token (`v1.5`) recipe & RoboTwin 2.0 cross-embodiment checkpoints (releasing with Camera-Ready)

---

## License

Original World Tokens code and model contributions are [MIT-licensed](LICENSE). The adapted [NVIDIA Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) action-head code and the [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) base model and processor retain their Apache-2.0 terms. See [third-party notices](THIRD_PARTY_NOTICES.md).

## Acknowledgement

Built upon [starVLA](https://github.com/starVLA/starVLA) and [VLA-JEPA](https://github.com/ginwind/VLA-JEPA), leveraging [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T), and [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5) (training-time world model). We also thank the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) teams for their benchmarks.

## Citation

```bibtex
@inproceedings{tang2027worldtokens,
  title     = {World Tokens: Enhancing Embodied Policies with Training-Time World Modeling},
  author    = {Tang, Qu and Zhuang, Benhui and Yuan, Bo and Yu, Xue and Guo, Longteng and Feng, Junlan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
