"""Model adapters. GET-compatible exports are kept: load_get, PART_NAMES, INPUT_SHAPES."""
from .base import ModelAdapter, Stage, TensorSpec, validate_recipes  # noqa: F401
from .get import INPUT_SHAPES, PART_NAMES, load_get  # noqa: F401

MODELS = ("get", "gms", "gss")


def build_adapter(model: str, code_root: str, dataset: str, vae_ckpt: str | None = None,
                  ckpt: str | None = None, **kw) -> ModelAdapter:
    """Create an adapter. Imports are lazy so one process only loads one model's source."""
    if model == "get":
        from .get import GETAdapter
        return GETAdapter(code_root, dataset, vae_ckpt, ckpt)
    if model == "gms":
        from .gms import GMSAdapter
        return GMSAdapter(code_root, dataset, vae_ckpt, ckpt)
    if model == "gss":
        from .gss import GSSAdapter
        return GSSAdapter(code_root, dataset, vae_ckpt, ckpt, **kw)
    raise ValueError(f"unknown model {model!r}; choose from {MODELS}")
