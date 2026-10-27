"""Cloud review G8: the server loads only a native library built by the stamping Makefile rule from the current source
(tools/src_stamp.py), so a stale or hand-copied .so cannot serve uncertified code."""
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def require_current(lib: str) -> None:
    spec = importlib.util.spec_from_file_location("src_stamp", os.path.join(ROOT, "tools", "src_stamp.py"))
    if spec is None or spec.loader is None:
        raise ImportError("tools/src_stamp.py not found")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ok, msg = mod.check(lib)
    if not ok:
        raise RuntimeError(f"{lib}: {msg} - rebuild it with make (the served library must be the stamped build)")
