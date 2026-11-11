"""ctypes binding of the native BPTS engine (build/libcarthage_bpts.so; historical docs/BPTS_NATIVE.md): no PyTorch involved.
Copied 2026-11-01 for X5 L1 from the historical tree's runtime/native_bpts.py (gpu:runtime/native_bpts.py, read-only).

    eng = NativeBpts("models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
    n, stats = eng.stream(prompt_ids, max_new=128, K=3, on_token=lambda t: True)
"""
import ctypes
import os
from typing import Callable, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "build", "libcarthage_bpts.so")
# OpenMP settings for the CPU residual from the machine's tuning entry, else L0 (HWT1b, docs/HWTUNE.md; replaces the
# old hard-coded 6 threads on cores - PREREG_OMP1 / OMP1R measured 10 = all CPUs but one core faster and stall-robust);
# caller-set OMP_* win. OpenMP reads them when the library is loaded, so _load() applies them first - for the
# model being created (entries can be scoped per model, HWT2 item 1); a later model / engine in the same process keeps them.
from runtime.hw import apply_omp, undo_omp  # noqa: E402

_TOKEN_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int32, ctypes.c_void_p)
_lib = None


def _load(model=None):
    global _lib
    if _lib is None:
        added = apply_omp("carthage-bpts", LIB, model)
        try:
            return _load_lib()
        except BaseException:
            undo_omp(added)
            raise
    apply_omp("carthage-bpts", LIB, model)  # already loaded: only the stderr note if another model / engine comes later
    return _lib


def _load_lib():
    global _lib
    if _lib is None:
        from runtime.lib_stamp import require_current
        require_current(LIB)
        _lib = ctypes.CDLL(LIB)
        _lib.cbpts_create.restype = ctypes.c_void_p
        _lib.cbpts_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_double, ctypes.c_char_p, ctypes.c_int]
        _lib.cbpts_destroy.argtypes = [ctypes.c_void_p]
        _lib.cbpts_stream.restype = ctypes.c_int
        _lib.cbpts_stream.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
                                      ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_ulonglong, _TOKEN_CB,
                                      ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_char_p, ctypes.c_int]
        _lib.cbpts_create_slots.restype = ctypes.c_void_p
        _lib.cbpts_create_slots.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                                            ctypes.c_char_p, ctypes.c_int]
        _lib.cbpts_batch_stream.restype = ctypes.c_int
        _lib.cbpts_batch_stream.argtypes = _lib.cbpts_stream.argtypes
        _lib.cbpts_set_stream_layers.restype = ctypes.c_int
        _lib.cbpts_set_stream_layers.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _lib.cbpts_eos.restype = ctypes.c_int
        _lib.cbpts_set_reuse.restype = ctypes.c_int
        _lib.cbpts_set_reuse.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _lib.cbpts_warm.restype = ctypes.c_int
        _lib.cbpts_warm.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_char_p,
                                    ctypes.c_int]
        _lib.cbpts_last_prefill_logits.restype = ctypes.c_int
        _lib.cbpts_last_prefill_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        _lib.cbpts_eos.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        _lib.cbpts_stage_ahead_state.restype = ctypes.c_char_p
        _lib.cbpts_stage_ahead_state.argtypes = []
    return _lib


def stage_ahead_state() -> str:
    """N5 G213 b1: the process's stage-ahead probe state: "unknown", "on", "off: <reason>" or "fatal: <reason>". This
    binding never sets CUDA_MODULE_LOADING / CUDA_MODULE_DATA_LOADING: b1 runs here only when the caller set both to
    EAGER before CUDA initialised in the process (else the engine logs "stage-ahead: off (...)" and runs the old path)."""
    return _load_lib().cbpts_stage_ahead_state().decode()


def available() -> bool:
    return os.path.exists(LIB)


def check_vram(cbin: str, max_len: int, lo_cache_mb: float, stream_layers: int = 0, used_fn=None, cap_fn=None,
               predict_fn=None) -> None:
    """HWT2b-LO budget safety (docs/HWTUNE.md): the engine selects cached layers by NOMINAL bytes (240 = 8 layers - the
    certified semantics, unchanged) but each layer really costs ~34.5 MiB (2 MiB cudaMalloc rounding, +22%). Before the
    engine allocates, predict its real process memory (tools/vram_model_bpts.py, BPTSVRAM PASS: max error 3.9 MiB) and
    refuse - never clamp - when prediction + device memory in use now + the profile margin exceeds the cap (the run's
    declared VRAM_KILL_MB, else the profile policy cap). Refuses only inside the validated envelope (1 slot, max_len
    512-4096, no streamed layers); outside it, or when the model / profile / nvidia-smi is unavailable, one stderr line
    and the engine starts (the CUDA allocator still fails loudly at init on a physical overcommit)."""
    import math
    import subprocess
    import sys
    sys.path.insert(0, os.path.join(ROOT, "tools"))

    def gpu0_used():  # Codex r1 #1: only an unambiguous single, unremapped GPU (the engine uses device 0)
        if os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "0":
            raise RuntimeError("CUDA_VISIBLE_DEVICES remaps the GPU")
        rows = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout.split()
        if len(rows) != 1:
            raise RuntimeError(f"{len(rows)} GPUs")
        return float(rows[0])
    try:
        import hwfacts
        import vram_model_bpts as vm
        pred = (predict_fn or vm.predict)(cbin, max_len, 1, lo_cache_mb)
        cap = float(os.environ["VRAM_KILL_MB"]) if os.environ.get("VRAM_KILL_MB") else (cap_fn or hwfacts.vram_cap_mib)()
        margin = hwfacts.vram_margin_mib()
        used = (used_fn or gpu0_used)()
        if not all(math.isfinite(x) for x in (cap, margin, used, pred["process_mib_exact"])):  # Codex r1 #3
            raise ValueError(f"non-finite input cap {cap} margin {margin} used {used}")
    except Exception as e:  # noqa: BLE001 - a safety check that cannot run never blocks inference
        print(f"bpts vram check: skipped ({e!r})", file=sys.stderr)
        return
    need = pred["process_mib_exact"] + used + margin
    inside = 512 <= max_len <= 4096 and stream_layers == 0
    msg = (f"LO {lo_cache_mb} MB = {pred['cached_layers']} cached layers; predicted {pred['process_mib_exact']:.0f} MiB "
           f"+ {used:.0f} in use + margin {margin:.0f} = {need:.0f} vs cap {cap:.0f} MiB")
    if need > cap and inside:
        raise RuntimeError(f"native BPTS engine: refused, VRAM over the cap: {msg}")
    if need > cap or not inside:
        print(f"bpts vram check: {'OVER CAP, ' if need > cap else ''}outside the validated envelope (1 slot, max_len "
              f"512-4096, no streamed layers) - not enforced: {msg}", file=sys.stderr)


class NativeBpts:
    def __init__(self, cbin: str, max_len: int = 2048, lo_cache_mb: Optional[float] = None, stream_layers: int = 0,
                 slots: int = 1):
        """slots > 1 (X5 P3): independent sequences of max_len each, served by stream_batch() from any number of
        threads in shared verification rounds (continuous batching)."""
        if lo_cache_mb is None:  # the CLI's variable (a served spec sets it from the config of record), else the certified 240
            lo_cache_mb = float(os.environ.get("CARTHAGE_LO_CACHE_MB", 240))  # hw-ok: the CERTIFIED cache (pins numerics); capacity via check_vram
        if slots == 1:  # the validated envelope is 1 slot
            check_vram(cbin, max_len, lo_cache_mb, stream_layers)
        lib = self._lib = _load(cbin)
        err = ctypes.create_string_buffer(512)
        self._h = lib.cbpts_create_slots(cbin.encode(), max_len, lo_cache_mb, slots, stream_layers if slots > 1 else 0, err, 512)
        self.slots = slots
        if not self._h:
            raise RuntimeError(f"native BPTS engine: {err.value.decode()}")
        self.max_len = max_len
        buf = (ctypes.c_int32 * 64)()  # round-2 C10: cbpts_eos truncates at the buffer size (was 8)
        self.eos = set(buf[i] for i in range(lib.cbpts_eos(self._h, buf, 64)))
        self.stream_layers = self.set_stream_layers(stream_layers)

    def set_stream_layers(self, n: int) -> int:
        """PCIe tier: n of the layers whose low planes are not cached in VRAM get them streamed over PCIe during each
        verification pass (complete W4 GEMV on the GPU); the CPU residual covers the rest. Returns the n used."""
        got = self._lib.cbpts_set_stream_layers(self._h, n)
        if got < 0:
            raise RuntimeError("native BPTS engine: set_stream_layers failed")
        self.stream_layers = got
        return got

    def stream(self, ids: List[int], max_new: int, K: int = 3, temperature: float = 0.0, top_p: float = 1.0,
               seed: int = 0, on_token: Callable[[int], bool] = lambda t: True) -> Tuple[int, Dict[str, float]]:
        """Generates up to max_new tokens (greedy + exact speculation with K draft tokens when temperature <= 0),
        calling on_token(token) for each; on_token returns False to stop. Returns (tokens emitted, stats)."""
        if self._h is None:
            raise RuntimeError("engine closed")
        arr = (ctypes.c_int32 * len(ids))(*ids)
        stats = (ctypes.c_double * 10)()
        err = ctypes.create_string_buffer(512)
        failure: List[BaseException] = []

        def cb(tok, _user):
            try:
                return 1 if on_token(int(tok)) else 0
            except BaseException as e:  # never let a Python exception unwind through C++
                failure.append(e)
                return 0
        cfn = _TOKEN_CB(cb)
        fn = self._lib.cbpts_batch_stream if self.slots > 1 else self._lib.cbpts_stream
        n = fn(self._h, arr, len(ids), max_new, K, temperature, top_p, seed, cfn, None, stats, err, 512)
        if failure:
            raise failure[0]
        if n < 0:
            raise RuntimeError(f"native BPTS engine: {err.value.decode()}")
        keys = ("drafted", "accepted", "passes", "prefill_ms", "draft_ms", "verify_ms", "chain_hits", "reused",
                "copy_passes", "copy_accepted")
        return n, {k: stats[i] for i, k in enumerate(keys)}

    def set_reuse(self, on: "bool | int") -> None:
        """X5: reuse the previous prompt's prefilled rows: True / 1 whole 256-row chunks (the AG1-PC rule), 2 the
        class-preserving rule (CR1, research), False / 0 off (the default)."""
        if self._lib.cbpts_set_reuse(self._h, 2 if on == 2 else 1 if on else 0) != 0:
            raise RuntimeError("native BPTS engine: set_reuse failed")

    def warm(self, ids: List[int]) -> int:
        """X5 H03 on 7B: re-prefill ids (the last prompt + its answer) from the aligned reuse boundary so the next
        request reuses them; KV exactly a fresh prefill's. Needs reuse on. Returns the rows reused while warming."""
        arr = (ctypes.c_int32 * len(ids))(*ids)
        err = ctypes.create_string_buffer(512)
        k = self._lib.cbpts_warm(self._h, arr, len(ids), err, 512)
        if k < 0:
            raise RuntimeError(f"native BPTS engine: {err.value.decode()}")
        return k

    def last_prefill_logits(self, vocab: int) -> bytes:
        """TEST ONLY: the fp32 logits of the last stream's prefill (bytes, for bitwise comparison)."""
        out = (ctypes.c_float * vocab)()
        if self._lib.cbpts_last_prefill_logits(self._h, out, vocab) != vocab:
            raise RuntimeError("native BPTS engine: no prefill logits")
        return bytes(out)

    def close(self):
        if self._h is not None:
            self._lib.cbpts_destroy(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
