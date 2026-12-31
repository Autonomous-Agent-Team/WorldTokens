<h2 align="center">
  World Tokens: Enhancing Embodied Policies with Training-Time World Modeling
</h2>

<p align="center">
  <b>ICLR 2027</b><br>
  Qu Tang, Benhui Zhuang, Bo Yuan, Xue Yu, Longteng Guo, Junlan Feng<br>
  <i>JIUTIAN Research &nbsp;·&nbsp; Zhongguancun Academy</i>
</p>

<p align="center">
  <a href="https://world-tokens.github.io/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page" /></a>
  <a href="https://openreview.net/forum?id=tEwr6dq6X9"><img src="https://img.shields.io/badge/OpenReview-ICLR%202027-8c1b13" alt="OpenReview" /></a>
  <a href="https://huggingface.co/redherring21/WorldTokens"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoint-yellow" alt="Hugging Face" /></a>
  <a href="https://modelscope.cn/models/redherringcn/WorldTokens"><img src="https://img.shields.io/badge/ModelScope-Checkpoint-624aff" alt="ModelScope" /></a>
</p>

<div align="center">
  <img src="assets/world_tokens.png" width="95%" alt="World Tokens Architecture" />
</div>

**World Tokens** transfers physical dynamics supervision from a pretrained video world model into a fast vision-language-action (VLA) policy **without running any video model at test time**. During training, a ~0.5B **World Adapter** maps Qwen3-VL hidden states into $K=256$ **world tokens** that simultaneously serve as the Action Expert's sole visual-language context and the conditioning for a future-video denoiser (given only a coarse edge-map layout cue). At deployment, the entire video branch is removed—running through `Qwen3-VL-2B` → `World Adapter` → `Flow-Matching DiT-B` at **~62 ms per 8-step action chunk** on a single H100 GPU.

This release provides inference and evaluation on **LIBERO** and **LIBERO-Plus** using the self-contained **6.20 GB** `WorldTokens-2B-LIBERO` checkpoint ([Hugging Face](https://huggingface.co/redherring21/WorldTokens/tree/main/WorldTokens-2B-LIBERO) · [ModelScope](https://modelscope.cn/models/redherringcn/WorldTokens/files); no separate Qwen3-VL or Cosmos download required).

---

## Results

### Standard LIBERO

| Method | Embodied PT | Latency (ms) | Spatial | Object | Goal | Long (`libero_10`) | Avg. |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Qwen-DiT (matched baseline) | ✗ | 52 | 97.6 | 98.8 | **98.2** | 92.8 | 96.9 |
| **World Tokens (ours)** | ✗ | 62 | **99.6** | **98.8** | 97.4 | **97.0** | **98.2** |

### Zero-Shot LIBERO-Plus (10,026 Tasks)

Trained **only** on standard LIBERO demonstrations and evaluated zero-shot across all 7 perturbation dimensions:

| Method | Camera | Robot | Language | Light | Background | Noise | Layout | Total |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Qwen-DiT (matched baseline) | 49.2 | 51.1 | 81.1 | 93.2 | **92.6** | 57.3 | 74.0 | 69.1 |
| **World Tokens (ours)** | **58.7** | **57.1** | **85.6** | **94.0** | 92.5 | **74.3** | **75.6** | **75.3** |

---

## Installation

Policy inference (Python 3.10) and LIBERO simulation (Python 3.8) run in two separate environments over local WebSocket.

**1. Policy environment & checkpoint**

```bash
git clone https://github.com/Autonomous-Agent-Team/WorldTokens.git && cd WorldTokens

conda create -n world_tokens python=3.10 -y && conda activate world_tokens
pip install torch torchvision -r requirements.txt
pip install flash-attn --no-build-isolation && pip install -e .

# Download checkpoint from Hugging Face (or ModelScope in CN):
hf download redherring21/WorldTokens --include "WorldTokens-2B-LIBERO/*" --local-dir checkpoints
# modelscope download --model redherringcn/WorldTokens --include "WorldTokens-2B-LIBERO/*" --local_dir checkpoints
```

**2. Simulator environment (`libero`, Python 3.8)**

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /path/to/LIBERO

conda create -n libero python=3.8 -y && conda activate libero
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
(cd /path/to/LIBERO && pip install -r requirements.txt && pip install -e .)
pip install numpy==1.24.4 tyro imageio imageio-ffmpeg opencv-python websockets msgpack omegaconf tqdm scikit-image
```

<details>
<summary>Additional setup for LIBERO-Plus (optional)</summary>

Reuse the `libero` environment, install ImageMagick + `wand`, and extract `assets.zip` into `libero/libero/`:

```bash
sudo apt-get install -y libmagickwand-dev unzip && pip install wand
git clone https://github.com/sylvestf/LIBERO-plus.git /path/to/LIBERO-plus
curl -fL https://huggingface.co/datasets/Sylvest/LIBERO-plus/resolve/main/assets.zip -o /path/to/LIBERO-plus/assets.zip
unzip /path/to/LIBERO-plus/assets.zip -d /path/to/LIBERO-plus/libero/libero/
```

</details>

---

## Evaluation

Each launcher automatically starts and stops the policy server(s) and writes aggregated metrics to `summary.txt` / `summary.json`.

**Standard LIBERO (all 4 suites)**

```bash
LIBERO_HOME=/path/to/LIBERO \
SERVER_PYTHON=/path/to/conda/envs/world_tokens/bin/python \
SIM_PYTHON=/path/to/conda/envs/libero/bin/python \
bash examples/LIBERO/eval_libero.sh
```

**Zero-Shot LIBERO-Plus (all 7 categories)**

```bash
LIBERO_PLUS_HOME=/path/to/LIBERO-plus \
SERVER_PYTHON=/path/to/conda/envs/world_tokens/bin/python \
SIM_PYTHON=/path/to/conda/envs/libero/bin/python \
bash examples/LIBERO-Plus/eval_libero_plus.sh
```

- **Common overrides**: Select subsets via `SUITES="libero_10"` or `CATEGORIES="Camera Viewpoints"`, shard across GPUs via `GPUS="0 1 2 3"` and `SHARDS_PER_SUITE=4` (or `SHARDS_PER_CATEGORY=4`), separate MuJoCo rendering via `RENDER_GPUS="4 5 6 7"`, or fall back to CPU rendering with `MUJOCO_GL=osmesa`. See the header comments in each script for all options.
- **Resume & outputs**: Results default to `results/libero` and `results/libero_plus`; rerun with the same `OUTPUT_ROOT` to resume, or set a new `OUTPUT_ROOT` for a fresh run.
- **Standalone tools**: See `deployment/model_server/server_policy.py` (WebSocket policy server), `scripts/benchmark_latency.py` (latency benchmark; pass `--compile` for compiled-graph H100 latency ~67 ms vs ~113 ms eager), and `scripts/check_checkpoint.py` (CPU checkpoint check).

---

## Release Roadmap

- [x] Deployed World Tokens inference architecture & 62 ms WebSocket policy server
- [x] `WorldTokens-2B-LIBERO` checkpoint & LIBERO / LIBERO-Plus evaluation suite
- [ ] `WorldTokens-2B-SIMPLER` checkpoint & SimplerEnv evaluation suite
- [ ] Joint video-world-model training pipeline, Cue-Free Full-Token (`v1.5`) recipe & RoboTwin 2.0 checkpoints (with Camera-Ready)

---

## Acknowledgement & License

Built upon [starVLA](https://github.com/starVLA/starVLA) and [VLA-JEPA](https://github.com/ginwind/VLA-JEPA), leveraging [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T), and [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5) (training-time world model). We also thank the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) teams.

Original World Tokens code and weights are [MIT-licensed](LICENSE); adapted NVIDIA Isaac-GR00T code and Qwen3-VL components retain their Apache-2.0 terms (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## Citation

```bibtex
@inproceedings{tang2027worldtokens,
  title     = {World Tokens: Enhancing Embodied Policies with Training-Time World Modeling},
  author    = {Tang, Qu and Zhuang, Benhui and Yuan, Bo and Yu, Xue and Guo, Longteng and Feng, Junlan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=tEwr6dq6X9}
}
```
