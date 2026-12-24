"""Framework factory utilities."""

from __future__ import annotations

from starVLA.model.tools import FRAMEWORK_REGISTRY

from .WorldTokens import WorldTokens


def build_framework(cfg, deploy: bool = True):
    """Instantiate a registered World Tokens framework from config."""
    framework_id = cfg.framework.name
    if framework_id not in FRAMEWORK_REGISTRY:
        raise NotImplementedError(f"Framework `{framework_id}` is not registered. Available: {list(FRAMEWORK_REGISTRY.list())}")

    model_cls = FRAMEWORK_REGISTRY[framework_id]
    return model_cls(cfg, deploy=deploy)


__all__ = ["WorldTokens", "build_framework", "FRAMEWORK_REGISTRY"]
