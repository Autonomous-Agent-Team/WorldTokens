"""Lightweight logging and image utilities for World Tokens deployment."""

from __future__ import annotations

import logging
from typing import Any, List, Tuple, Union


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def resize_images(images: Any, target_size: Tuple[int, int] = (224, 224)) -> Union[Any, List[Any]]:
    """Recursively resize PIL images in a nested list while preserving structure."""
    from PIL import Image

    if isinstance(images, Image.Image):
        return images.resize(target_size)
    if isinstance(images, list):
        return [resize_images(img, target_size) for img in images]
    raise ValueError(f"Unsupported image container type: {type(images)}")
