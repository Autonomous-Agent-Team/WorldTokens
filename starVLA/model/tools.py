"""Framework registry and lightweight checkpoint config reader.

Note: This module intentionally avoids importing ``torch`` so simulator-side
clients (e.g., Python 3.8 LIBERO environments) can read ``config.yaml`` and
``dataset_statistics.json`` without installing PyTorch.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, Tuple, Union

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)
PathLike = Union[str, os.PathLike]


PROCESSOR_FILES = (
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)


def check_processor_files(directory: Path) -> None:
    paths = [directory / name for name in PROCESSOR_FILES]
    missing = [path.name for path in paths if not path.is_file() or not path.stat().st_size]
    if missing:
        raise FileNotFoundError(f"Missing or empty processor files in {directory}: {', '.join(missing)}")
    for path in paths:
        if path.suffix == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except ValueError as exc:
                raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
            if not isinstance(data, dict) or not data:
                raise ValueError(f"Expected a nonempty JSON object in {path}")


class Registry:
    """Minimal name-to-class registry for policy frameworks."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._registry: Dict[str, type] = {}

    def register(self, key: str):
        def decorator(framework_class):
            self._registry[key] = framework_class
            return framework_class

        return decorator

    def __getitem__(self, key: str):
        return self._registry[key]

    def __contains__(self, key: str) -> bool:
        return key in self._registry

    def list(self) -> Dict[str, type]:
        return dict(self._registry)


FRAMEWORK_REGISTRY = Registry("frameworks")


def _ensure_omegaconf_env_resolver() -> None:
    if not OmegaConf.has_resolver("env"):
        OmegaConf.register_new_resolver(
            "env",
            lambda key, default=None: os.environ.get(str(key), default),
        )


def resolve_checkpoint_layout(pretrained_checkpoint: PathLike) -> Tuple[Path, Path, Path, Path]:
    """Resolve ``(checkpoint_pt, run_dir, config_yaml, dataset_statistics_json)``.

    Supports:
      1. ``<run_dir>/checkpoints/<name>.pt`` (standard release/trainer layout)
      2. ``<run_dir>/<name>.pt`` (flat HuggingFace directory layout)
      3. ``<run_dir>`` directory path (auto-discovers the single ``.pt`` file)
    """
    p = Path(pretrained_checkpoint)
    if p.is_dir():
        candidates = sorted((p / "checkpoints").glob("*.pt")) if (p / "checkpoints").is_dir() else []
        if not candidates:
            candidates = sorted(p.glob("*.pt"))
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Expected a `.pt` checkpoint file or a directory containing one `.pt` file; "
                f"found {len(candidates)} in `{p}`."
            )
        checkpoint_pt = candidates[0]
    else:
        checkpoint_pt = p

    if not checkpoint_pt.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint `{checkpoint_pt}` does not exist.")
    if checkpoint_pt.suffix != ".pt":
        raise ValueError(f"Expected a `.pt` checkpoint file, got `{checkpoint_pt}`.")

    if (checkpoint_pt.parent / "config.yaml").is_file():
        run_dir = checkpoint_pt.parent
    else:
        run_dir = checkpoint_pt.parents[1]

    config_yaml = run_dir / "config.yaml"
    dataset_statistics_json = run_dir / "dataset_statistics.json"
    if not config_yaml.is_file():
        raise FileNotFoundError(f"Missing `config.yaml` in `{run_dir}`.")
    if not dataset_statistics_json.is_file():
        raise FileNotFoundError(f"Missing `dataset_statistics.json` in `{run_dir}`.")
    return checkpoint_pt, run_dir, config_yaml, dataset_statistics_json


def read_mode_config(pretrained_checkpoint: PathLike) -> Tuple[dict, dict]:
    """Load ``(config_dict, norm_stats_dict)`` for a checkpoint."""
    checkpoint_pt, _, config_yaml, dataset_statistics_json = resolve_checkpoint_layout(pretrained_checkpoint)
    logger.info("Loading checkpoint config from `%s` (weights: `%s`)", config_yaml, checkpoint_pt)

    _ensure_omegaconf_env_resolver()
    ocfg = OmegaConf.load(str(config_yaml))
    global_cfg = OmegaConf.to_container(ocfg, resolve=True)

    with open(dataset_statistics_json, "r", encoding="utf-8") as f:
        norm_stats = json.load(f)

    return global_cfg, norm_stats
