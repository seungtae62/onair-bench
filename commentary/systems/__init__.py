"""Baseline system plugins for run.py mode `sys:<name>` (contract: systems/base.py)."""

import importlib
import re

NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,40}")


def load(name):
    """The System class of systems/<name>.py, with System.name set to the module name."""
    if not NAME_RE.fullmatch(name or "") or name in ("base",):
        raise ValueError(f"bad system name {name!r} (lower-case module name under commentary/systems/)")
    try:
        mod = importlib.import_module(f"systems.{name}")
    except ModuleNotFoundError as e:
        if e.name == f"systems.{name}":
            raise ValueError(f"no system plugin commentary/systems/{name}.py") from None
        raise
    from systems.base import System
    cls = getattr(mod, "System", None)
    if not (isinstance(cls, type) and issubclass(cls, System)):
        raise ValueError(f"systems/{name}.py defines no System subclass of systems.base.System")
    cls.name = name
    return cls
