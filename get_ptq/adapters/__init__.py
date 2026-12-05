"""Model adapters for the generic multi-stage PTQ pipeline (get_ptq/multistage.py)."""
from .base import StageAdapter  # noqa: F401

MODELS = ("sdseg", "medsegdiff_v2")


def make_adapter(model: str, code_root: str, ckpt: str, config: str | None = None, steps: int = 25,
                 hparams: dict | None = None, use_ema: bool = True):
    if model == "sdseg":
        from .sdseg import SDSegAdapter
        if not config:
            raise ValueError("SDSeg needs --config (the yaml the model was trained with)")
        return SDSegAdapter(code_root, config, ckpt, use_ema=use_ema)
    if model == "medsegdiff_v2":
        from .medsegdiff_v2 import MedSegDiffV2Adapter
        return MedSegDiffV2Adapter(code_root, ckpt, steps=steps, hparams=hparams)
    raise ValueError(f"unknown model {model!r}; choose from {MODELS}")
