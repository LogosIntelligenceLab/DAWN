"""DAWN factory with support for the original experiment configs."""
from starVLA.model.tools import FRAMEWORK_REGISTRY


def build_framework(cfg, **kwargs):
    name = getattr(cfg.framework, "name", None) or getattr(cfg.framework, "framework_py", None)
    if name not in ("DAWN", "QwenI2iRepaOFT"):
        raise ValueError(f"Unsupported policy {name!r}")
    from .DAWN import DAWN
    return DAWN(cfg, **kwargs)
