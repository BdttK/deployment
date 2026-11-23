from __future__ import annotations

__all__ = ["slai_piper_policy"]


def __getattr__(name):
    if name == "slai_piper_policy":
        from importlib import import_module
        return import_module(".slai_piper_policy", __name__)
    raise AttributeError(name)
