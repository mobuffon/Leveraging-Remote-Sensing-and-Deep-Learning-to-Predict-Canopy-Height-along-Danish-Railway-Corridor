"""Model registry for canopy height prediction models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ModelSpec:
    """
    Specification for a canopy height prediction model.

    Attributes:
        name: Unique identifier, e.g. "baseline_cnn"
        bands: Sentinel-2 bands this model expects (subset of ALL_SENTINEL_BANDS)
        build_fn: Callable that returns the model. Accepts **kwargs (e.g. in_channels, output_dim).
        patch_size_m: Spatial size of input patch in meters.
        framework: "pytorch" or "sklearn"
        description: Human-readable description for logging.
    """

    name: str
    bands: list[str]
    build_fn: Callable[..., Any]
    patch_size_m: float = 320.0
    framework: str = "pytorch"
    description: str = ""

    def __post_init__(self) -> None:
        if self.framework not in ("pytorch", "sklearn"):
            raise ValueError(f"framework must be 'pytorch' or 'sklearn', got {self.framework!r}")


_REGISTRY: dict[str, ModelSpec] = {}


def register(spec: ModelSpec) -> None:
    """
    Register a model specification.

    Args:
        spec: ModelSpec to register.

    Raises:
        ValueError: If a model with the same name is already registered.
    """
    if spec.name in _REGISTRY:
        raise ValueError(f"Model {spec.name!r} is already registered")
    _REGISTRY[spec.name] = spec


def get(name: str) -> ModelSpec:
    """
    Look up a model by name.

    Args:
        name: Model identifier.

    Returns:
        ModelSpec for the model.

    Raises:
        KeyError: If model not found. Error message includes available names.
    """
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise KeyError(f"Model {name!r} not found. Available: {available or '(none)'}")
    return _REGISTRY[name]


def list_models() -> list[str]:
    """Return list of all registered model names."""
    return sorted(_REGISTRY.keys())
