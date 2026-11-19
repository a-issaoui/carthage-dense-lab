"""ctypes binding of the fast dense engine (build/libcarthage_dense.so, results/step5/PREREG_EC1.md): no PyTorch involved.

    eng = NativeDense("models/cbin/qwen2.5-1.5b-served.cbin")
    n, stats = eng.stream(prompt_ids, max_new=128, stop_ids={151645}, on_token=lambda t: True)
"""
import contextlib
import ctypes
import json
import operator
import os
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.environ.get("CARTHAGE_DENSE_LIB", os.path.join(ROOT, "build", "libcarthage_dense.so"))  # override: mutant tests
# OpenMP settings (MoE CPU experts; unused by dense models) from the machine's tuning entry, else L0 (HWT1b,
# docs/HWTUNE.md); caller-set OMP_* win. OpenMP reads them when the library is loaded, so _load() applies them first - for the
# model being created (entries can be scoped per model, HWT2 item 1); a later model / engine in the same process keeps them.
from runtime.hw import apply_omp, undo_omp  # noqa: E402

_TOKEN_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int32, ctypes.c_void_p)
# P2: cb(token, logprob, top_ids, top_logprobs, ntop, user)
_TOKEN_CB_EX = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int32, ctypes.c_float, ctypes.POINTER(ctypes.c_int32),
                                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_void_p)


class _CSampling(ctypes.Structure):  # native/capi_dense.cpp CSampling
    _fields_ = [("temperature", ctypes.c_float), ("top_p", ctypes.c_float), ("min_p", ctypes.c_float),
                ("repetition_penalty", ctypes.c_float), ("presence_penalty", ctypes.c_float),
                ("frequency_penalty", ctypes.c_float), ("top_k", ctypes.c_int), ("n_bias", ctypes.c_int),
                ("bias_ids", ctypes.POINTER(ctypes.c_int32)), ("bias_vals", ctypes.POINTER(ctypes.c_float)),
                ("seed", ctypes.c_ulonglong)]
_lib = None
_LOAD_LOCK = threading.Lock()  # concurrent first constructors: one loads, the others wait for the configured library
FINISH = {0: "length", 1: "stop", 2: "callback", 3: "context"}
ABI_VERSION = 16
# N35 stage 6 P3: cdense_reuse_stats' fields, in order
REUSE_STATS = ("restores", "reuse_miss", "rows_prefilled", "last_k", "last_rows", "last_chunk", "published", "entries",
               "ledger_bytes", "cap_bytes", "evicted", "refused", "invalidated", "entry_bytes", "grid", "restore_us",
               "ledger_peak", "held_peak", "discarded", "slot_bytes")


def _load(model=None):
    with _LOAD_LOCK:
        if _lib is None:
            added = apply_omp("carthage", LIB, model)
            try:
                return _load_lib()
            except BaseException:
                undo_omp(added)
                raise
        apply_omp("carthage", LIB, model)  # already loaded: only the stderr note if another model / engine comes later
        return _lib


def _load_lib():
    global _lib
    if _lib is None:
        if "CARTHAGE_DENSE_LIB" not in os.environ:  # a mutant-test override is unstamped by design
            from runtime.lib_stamp import require_current
            require_current(LIB)
        # N5 G539: the kernel modules load with the context, not at a first launch, unless a mode is exported; before
        # the library is loaded, so before its first CUDA call. A process that has initialised CUDA already keeps its
        # mode, and a qwen3_5_moe engine refuses a lazy one by name (native/engine_load.cu).
        os.environ.setdefault("CUDA_MODULE_LOADING", "EAGER")
        lib = ctypes.CDLL(LIB)
        lib.cdense_abi_version.restype = ctypes.c_int
        lib.cdense_abi_version.argtypes = []
        if lib.cdense_abi_version() != ABI_VERSION:  # never cache a rejected library (Codex EC1 code r1 #1)
            raise RuntimeError(f"{LIB}: ABI version {lib.cdense_abi_version()} != {ABI_VERSION} (rebuild)")
        lib.cdense_create.restype = ctypes.c_void_p
        lib.cdense_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.cdense_destroy.argtypes = [ctypes.c_void_p]
        lib.cdense_draft_counts.restype = ctypes.c_int
        lib.cdense_draft_counts.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong)]
        lib.cdense_vocab.restype = ctypes.c_int
        lib.cdense_vocab.argtypes = [ctypes.c_void_p]
        lib.cdense_device_cc.restype = ctypes.c_int
        lib.cdense_device_cc.argtypes = []
        lib.cdense_set_reuse.restype = ctypes.c_int
        lib.cdense_set_reuse.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.cdense_reuse_grid.restype = ctypes.c_int
        lib.cdense_reuse_grid.argtypes = [ctypes.c_void_p]
        lib.cdense_reuse_stats.restype = ctypes.c_int
        lib.cdense_reuse_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong), ctypes.c_int]
        lib.cdense_snapshot_list.restype = ctypes.c_int
        lib.cdense_snapshot_list.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                                             ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_longlong),
                                             ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_int, ctypes.c_char_p,
                                             ctypes.c_int]
        lib.cdense_state_digest.restype = ctypes.c_int
        lib.cdense_state_digest.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_char_p,
                                            ctypes.c_int]
        lib.cdense_set_snapshot_cap.restype = ctypes.c_longlong
        lib.cdense_set_snapshot_cap.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
        lib.cdense_snapshot_pin.restype = ctypes.c_int
        lib.cdense_snapshot_pin.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.cdense_set_stop.restype = ctypes.c_int
        lib.cdense_set_stop.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.cdense_warm.restype = ctypes.c_int
        lib.cdense_warm.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_char_p,
                                    ctypes.c_int]
        lib.cdense_set_draft.restype = ctypes.c_int
        lib.cdense_set_draft.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.cdense_set_draft_reuse.restype = ctypes.c_int
        lib.cdense_set_draft_reuse.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.cdense_set_draft_merge.restype = ctypes.c_int
        lib.cdense_set_draft_merge.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.cdense_set_prediction.restype = ctypes.c_int
        lib.cdense_set_prediction.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_char_p,
                                              ctypes.c_int]
        lib.cdense_set_lookup.restype = ctypes.c_int
        lib.cdense_set_lookup.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.cdense_lookup_counts.restype = ctypes.c_int
        lib.cdense_lookup_counts.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong)]
        lib.cdense_lookup_hist.restype = ctypes.c_int
        lib.cdense_lookup_hist.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong)]
        lib.cdense_spec_detail.restype = ctypes.c_int
        lib.cdense_spec_detail.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong), ctypes.c_int]
        lib.cdense_verify_stats.restype = ctypes.c_int
        lib.cdense_verify_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_int]
        lib.cdense_xdet_begin.restype = ctypes.c_int
        lib.cdense_xdet_begin.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.cdense_xdet_read.restype = ctypes.c_int
        lib.cdense_xdet_read.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_int),
                                         ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                         ctypes.c_char_p, ctypes.c_int]
        lib.cdense_debug_generate.restype = ctypes.c_int
        lib.cdense_debug_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
                                              ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
                                              ctypes.c_char_p, ctypes.c_int]
        lib.cdense_prefill_logits.restype = ctypes.c_int
        lib.cdense_prefill_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                                              ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.cdense_stream.restype = ctypes.c_int
        lib.cdense_stream.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
                                      ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_float, ctypes.c_float,
                                      ctypes.c_ulonglong, _TOKEN_CB, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
                                      ctypes.c_char_p, ctypes.c_int]
        lib.cdense_stream_ex.restype = ctypes.c_int
        lib.cdense_stream_ex.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
                                         ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(_CSampling),
                                         ctypes.c_int, _TOKEN_CB_EX, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
                                         ctypes.c_char_p, ctypes.c_int]
        _lib = lib  # published only fully configured: a default c_int restype would truncate the 64-bit handle
    return _lib


def available() -> bool:
    return os.path.exists(LIB)


# EC1 v1 build / GPU lock (results/step5/PREREG_EC1V1.md Amendment 1 #9): 64-row prompt reuse is exact only where the
# exactness suite passed - the library's loaded-code hash + the GPU compute capability recorded by
# tools/ec1v1_validate.py. Anything else (mismatch, missing record, identity unavailable) falls back to 512-row reuse,
# which is exact by construction (identical prefill partition).
VALIDATED = os.path.join(ROOT, "results", "step5", "ec1v1", "validated_identity.json")


def current_identity() -> Dict[str, object]:
    import sys
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import loaded_hash
    return {"lib_loaded_hash": loaded_hash.loaded_hash(LIB), "device_cc": int(_load().cdense_device_cc())}


def effective_reuse(requested: int, identity_fn=current_identity, validated_path: str = VALIDATED) -> Tuple[int, str]:
    """(alignment to use, reason). Only a request for 64 is ever changed, and only downwards to 512."""
    if requested != 64:
        return requested, "as requested"
    try:
        with open(validated_path) as f:
            ok = json.load(f)
        if not isinstance(ok, dict) or not isinstance(ok.get("lib_loaded_hash"), str):  # e.g. [] or a null hash
            raise ValueError(f"malformed record {validated_path}")
        cur = identity_fn()
    except Exception as e:  # unavailable identity or record: never the unvalidated path
        return 512, f"64-row reuse not validated here ({type(e).__name__}: {e}) -> 512"
    if cur.get("lib_loaded_hash") != ok.get("lib_loaded_hash") or cur.get("device_cc") != ok.get("device_cc"):
        return 512, f"64-row reuse validated for {ok.get('lib_loaded_hash', '?')[:12]} / sm_{ok.get('device_cc')}, " \
                    f"this is {str(cur.get('lib_loaded_hash'))[:12]} / sm_{cur.get('device_cc')} -> 512"
    return 64, "validated build + GPU"


_INT32_MAX = 2**31 - 1


# N5 A8 (queues 30 / 31): the recommended lookup policy, one definition for every entry point: adaptive, at most 7 drafts
# (a verify pass is the current token + the drafts: M = K + 1 <= 8 rows, inside the dense CUDA graphs, GRAPH_MAX_ROWS in
# native/engine_internal.h; a 9-row pass runs eager and slower, queue 29), the longest earlier repeat (ngram 0).
# Measured: x2.06 / x1.60 (1.5B / 3B) against S6's -8 / 3 x1.77 / x1.50, outputs identical. The C++ server takes it as
# `--lookup -7 --lookup-ngram 0`; the C ABI keeps lookup off by default (cdense_set_lookup(e, -7, 0) to enable it);
# serving/app.py has no lookup.
RECOMMENDED_LOOKUP = -7
RECOMMENDED_LOOKUP_NGRAM = 0
# N5 G157c (queue 35b, sm_75): beside that lookup, the draft model's fixed K when lookup finds no match (set_draft):
# 3 on the Qwen2.5-3B (held-out x1.380 vs K 4 x1.292; development x1.592 vs x1.515), passes of K + 1 <= 8 rows.
# Measured on one GPU and model pair: G163 turns it into the per-(GPU, model) policy (the 1.5B runs no draft).
RECOMMENDED_DRAFT_K = 3


class NativeDense:
    def __init__(self, cbin: str, max_len: int = 2048):
        # The engine snapshots its launch-policy flags at construction: apply the measured configuration of a known
        # artifact first (caller-set variables win, so explicit A/B runs keep control).
        from runtime.production_config import apply_accepted_environment
        self.launch_env = apply_accepted_environment(cbin)
        if not isinstance(max_len, int) or not 2 <= max_len <= _INT32_MAX:
            raise ValueError("max_len must be an int in [2, 2**31)")
        # One call at a time: the C ABI handle is not thread-safe. Re-entrant so an on_token callback (same thread,
        # inside cdense_stream) reaches _session() and gets an error instead of a deadlock; close() is deferred.
        self._lock = threading.RLock()
        self._busy = False
        self._close_pending = False
        self._h = None
        # S6 off (the C ABI default); a per-request lookup=K matches the longest earlier repeat (ngram 0), the setting
        # measured best on Qwen2.5 (N5 A8, queue 30: K = -7, ngram 0 -> x2.06 / x1.60 vs S6's -8 / 3 x1.77 / x1.50)
        self._lookup, self._lookup_ngram = 0, 0
        self._lib = lib = _load(cbin)
        err = ctypes.create_string_buffer(512)
        self._h = lib.cdense_create(cbin.encode(), max_len, err, 512)
        if not self._h:
            raise RuntimeError(f"native dense engine: {err.value.decode()}")
        self.max_len = max_len
        self.vocab = lib.cdense_vocab(self._h)

    @staticmethod
    def _ids(ids: Iterable[int], what: str):
        """ctypes silently wraps out-of-range ints (2**32 + 5 -> 5, an in-vocabulary token): reject anything that is
        not an int32 here. Vocabulary bounds stay with the C ABI (RuntimeError, the existing contract). Integers only:
        int() would turn 1.9 or "7" into another token."""
        try:
            vals = [operator.index(t) for t in ids]
        except TypeError as e:
            raise ValueError(f"{what}s must be integers ({e})") from None
        for t in vals:
            if not -_INT32_MAX - 1 <= t <= _INT32_MAX:
                raise ValueError(f"{what} {t} is not representable as int32")
        return vals

    @contextlib.contextmanager
    def _session(self):
        with self._lock:
            if self._busy:
                raise RuntimeError("engine busy: NativeDense methods cannot be called from inside on_token "
                                   "(close() there is deferred until the stream returns)")
            if self._h is None:
                raise RuntimeError("engine closed")
            self._busy = True
            try:
                yield
            finally:
                self._busy = False
                if self._close_pending:
                    self._close_now()

    def _call(self, fn: str, *args):
        with self._session():
            return getattr(self._lib, fn)(self._h, *args)

    def draft_counts(self) -> Tuple[int, int, int]:
        """(passes, drafted, accepted) of draft-model speculation since creation (T3: proves the draft ran)."""
        out = (ctypes.c_longlong * 3)()
        if self._call("cdense_draft_counts", out) != 0:
            raise RuntimeError("draft_counts failed")
        return int(out[0]), int(out[1]), int(out[2])

    def stream(self, ids: List[int], max_new: int, stop_ids: Iterable[int] = (), temperature: float = 0.0,
               top_p: float = 1.0, seed: int = 0,
               on_token: Callable[[int], bool] = lambda t: True,
               lookup: Optional[int] = None, prediction: Optional[List[int]] = None) -> Tuple[int, Dict[str, Any]]:
        """Generates up to max_new tokens (greedy = the certified session sequence when temperature <= 0), calling
        on_token(token) for each; on_token returns False to stop. A stop id ends generation and is not passed on.
        lookup (S6, opt-in per request): prompt-lookup drafts for this request only (see set_lookup; None keeps the
        engine's setting). prediction (X5, OpenAI predicted outputs): token ids the output is expected to repeat, used
        only as exact drafts for this request (greedy requests; the tokens are unchanged). Returns (tokens passed to
        on_token, stats)."""
        ids = self._ids(ids, "token id")
        stops = self._ids(stop_ids, "stop id")
        pred = self._ids(prediction, "prediction id") if prediction else []
        parr = (ctypes.c_int32 * max(1, len(pred)))(*pred)
        if not isinstance(max_new, int) or not 0 <= max_new <= self.max_len:
            raise ValueError(f"max_new must be an int in [0, {self.max_len}]")
        arr = (ctypes.c_int32 * len(ids))(*ids)
        sarr = (ctypes.c_int32 * max(1, len(stops)))(*stops)
        stats = (ctypes.c_double * 7)()
        err = ctypes.create_string_buffer(512)
        failure: List[BaseException] = []

        def cb(tok, _user):
            try:
                return 1 if on_token(int(tok)) else 0
            except BaseException as e:  # never let a Python exception unwind through C++
                failure.append(e)
                return 0
        cfn = _TOKEN_CB(cb)
        with self._session():
            prev = None
            if lookup is not None:
                if not isinstance(lookup, int) or isinstance(lookup, bool) or not -16 <= lookup <= 16:
                    raise ValueError(f"lookup must be an int in [-16, 16], got {lookup!r}")
                prev = (self._lookup, self._lookup_ngram)
                self._set_lookup_raw(lookup, self._lookup_ngram)
            try:
                if pred and self._lib.cdense_set_prediction(self._h, parr, len(pred), err, 512) != 0:
                    raise ValueError(f"prediction: {err.value.decode()}")
                n = self._lib.cdense_stream(self._h, arr, len(ids), max_new, sarr, len(stops), temperature, top_p,
                                            seed or 0, cfn, None, stats, err, 512)
            finally:
                if prev is not None:  # per request: the engine's own setting comes back, whatever happened
                    self._set_lookup_raw(*prev)
        if failure:
            raise failure[0]
        if n < 0:
            raise RuntimeError(f"native dense engine: {err.value.decode()}")
        return n, {"prefill_ms": stats[0], "decode_ms": stats[1], "finish": FINISH.get(int(stats[2]), "?"),
                   "emitted": int(stats[3]), "reused": int(stats[4]), "prompt": int(stats[5]),
                   "draft_reused": int(stats[6])}

    def stream_ex(self, ids: List[int], max_new: int, stop_ids: Iterable[int] = (), temperature: float = 0.0,
                  top_p: float = 1.0, top_k: int = 0, min_p: float = 0.0, repetition_penalty: float = 1.0,
                  presence_penalty: float = 0.0, frequency_penalty: float = 0.0,
                  logit_bias: Optional[Dict[int, float]] = None, seed: int = 0, top_logprobs: int = -1,
                  on_token: Callable[[int, float, List[Tuple[int, float]]], bool] = lambda t, lp, top: True
                  ) -> Tuple[int, Dict[str, Any]]:
        """ROADMAP P2: generation with the extended sampling options (native/sampling.h, in its documented order) and
        logprobs. on_token(token, logprob, [(id, logprob)] * top_logprobs) returns False to stop; the logprobs are the
        model's raw distribution (top_logprobs -1: none computed, logprob 0). stream() stays the path (certified, speculation-capable) for temperature / top_p."""
        ids = self._ids(ids, "token id")
        stops = self._ids(stop_ids, "stop id")
        if not isinstance(max_new, int) or not 0 <= max_new <= self.max_len:
            raise ValueError(f"max_new must be an int in [0, {self.max_len}]")
        if not isinstance(top_logprobs, int) or not -1 <= top_logprobs <= 20:
            raise ValueError("top_logprobs must be an int in [-1, 20] (-1: no logprobs)")
        bias = sorted((logit_bias or {}).items())
        b_ids = self._ids([k for k, _ in bias], "logit_bias id")
        if not isinstance(seed, int) or not 0 <= seed < 2**64:
            raise ValueError("seed must be an int in [0, 2**64)")
        bi = (ctypes.c_int32 * max(1, len(b_ids)))(*b_ids)
        bv = (ctypes.c_float * max(1, len(bias)))(*[float(v) for _, v in bias])
        opt = _CSampling(float(temperature), float(top_p), float(min_p), float(repetition_penalty),
                         float(presence_penalty), float(frequency_penalty), int(top_k), len(bias), bi, bv, seed)
        arr = (ctypes.c_int32 * len(ids))(*ids)
        sarr = (ctypes.c_int32 * max(1, len(stops)))(*stops)
        stats = (ctypes.c_double * 7)()
        err = ctypes.create_string_buffer(512)
        failure: List[BaseException] = []

        def cb(tok, lp, tids, tlps, ntop, _user):
            try:
                top = [(int(tids[i]), float(tlps[i])) for i in range(ntop)]
                return 1 if on_token(int(tok), float(lp), top) else 0
            except BaseException as e:  # never let a Python exception unwind through C++
                failure.append(e)
                return 0
        cfn = _TOKEN_CB_EX(cb)
        with self._session():
            n = self._lib.cdense_stream_ex(self._h, arr, len(ids), max_new, sarr, len(stops), ctypes.byref(opt),
                                           top_logprobs, cfn, None, stats, err, 512)
        if failure:
            raise failure[0]
        if n < 0:
            raise RuntimeError(f"native dense engine: {err.value.decode()}")
        return n, {"prefill_ms": stats[0], "decode_ms": stats[1], "finish": FINISH.get(int(stats[2]), "?"),
                   "emitted": int(stats[3]), "reused": int(stats[4]), "prompt": int(stats[5]), "draft_reused": 0}

    def set_reuse(self, align: int, unsafe_tail: bool = False) -> None:
        """EC1 v1 prompt reuse, RAW: 0 off (default, = v0), 64 or 512 - no build / GPU lock (tests, validation).
        unsafe_tail is the TEST-ONLY mutant. Serving uses set_reuse_locked(). On a family with recurrent state any
        nonzero value turns on reuse on the snapshot grid (N35 stage 6 P3, reuse_grid())."""
        if self._call("cdense_set_reuse", int(align), 1 if unsafe_tail else 0) != 0:
            raise ValueError(f"unsupported reuse alignment {align}")

    def reuse_grid(self) -> int:
        """N35 stage 6 P3: the rows of the reuse grid (R on a recurrent family, else the alignment; 0: off)."""
        return int(self._call("cdense_reuse_grid"))

    def reuse_stats(self) -> Dict[str, int]:
        """N35 stage 6 P3: the recurrent reuse counters (REUSE_STATS), cumulative since creation."""
        out = (ctypes.c_longlong * len(REUSE_STATS))()
        if self._call("cdense_reuse_stats", out, len(REUSE_STATS)) < len(REUSE_STATS):
            raise RuntimeError("reuse_stats failed")
        return dict(zip(REUSE_STATS, map(int, out), strict=True))

    def snapshot_list(self) -> List[Tuple[int, str, int, str]]:
        """N35 stage 6 P3: the snapshot store's entries in position order: (position, FNV-1a 64 of the state bytes,
        the state's non-finite floats, FNV-1a 64 of the prefix ids as int32)."""
        err = ctypes.create_string_buffer(512)
        with self._session():  # one session across both calls: no other call can change the store between them
            fn = self._lib.cdense_snapshot_list
            n = fn(self._h, None, None, None, None, 0, err, 512)
            if n < 0:
                raise RuntimeError(f"native dense engine: snapshot_list: {err.value.decode()}")
            pos, fnv = (ctypes.c_int * max(1, n))(), (ctypes.c_ulonglong * max(1, n))()
            bad, idh = (ctypes.c_longlong * max(1, n))(), (ctypes.c_ulonglong * max(1, n))()
            if fn(self._h, pos, fnv, bad, idh, n, err, 512) != n:
                raise RuntimeError(f"native dense engine: snapshot_list: {err.value.decode()}")
        return [(int(pos[i]), f"{fnv[i]:016x}", int(bad[i]), f"{idh[i]:016x}") for i in range(n)]

    def state_digest(self) -> str:
        """N35 stage 6 P3 (N5 G608 d): the slot's full state digest (the committed K / V rows, every DeltaNet layer's
        S and conv window), Engine::kv_digest as hex."""
        out = ctypes.c_ulonglong()
        err = ctypes.create_string_buffer(512)
        if self._call("cdense_state_digest", ctypes.byref(out), err, 512) != 0:
            raise RuntimeError(f"native dense engine: {err.value.decode()}")
        return f"{out.value:016x}"

    def set_snapshot_cap(self, cap_bytes: int) -> int:
        """N35 stage 6 P3: the snapshot store's cap below the derived one, in bytes (< 0: the derived cap alone). A cap
        below the pinned snapshots' bytes is refused (ValueError), the cap unchanged."""
        rc = int(self._call("cdense_set_snapshot_cap", int(cap_bytes)))
        if rc == -2:
            raise ValueError(f"snapshot cap {cap_bytes} B is below the pinned snapshots' bytes: refused, the pins kept")
        return rc

    def set_snapshot_cap_entries(self, entries: int) -> int:
        """The same cap in whole entries, each as the ledger charges it (state + ids + key; tests)."""
        return self.set_snapshot_cap(int(entries) * self.reuse_stats()["slot_bytes"])

    def snapshot_pin(self, rows: int) -> None:
        """N35 stage 6 P3: pin the snapshot at the deepest grid position at or below rows (the frozen prefix)."""
        if self._call("cdense_snapshot_pin", int(rows)) != 0:
            raise RuntimeError("snapshot_pin failed")

    def set_stop_after(self, groups: int) -> None:
        """TEST ONLY (N5 G410): the next prefills stop after this many groups of pieces (-1: off), as a cancel would."""
        if self._call("cdense_set_stop", None, int(groups)) != 0:
            raise ValueError("set_stop failed")

    def set_draft(self, draft_cbin: Optional[str], k: int) -> None:
        """DD1P: attach a draft model (loaded once; None keeps the loaded one) and set K (0 = plain decoding). Greedy
        streams then use exact draft-model speculation (same tokens as plain greedy); sampled streams decode plainly."""
        err = ctypes.create_string_buffer(512)
        if self._call("cdense_set_draft", draft_cbin.encode() if draft_cbin else None, k, err, 512) != 0:
            raise RuntimeError(f"native dense engine: set_draft: {err.value.decode()}")

    def set_lookup(self, k: int, ngram: int = 0) -> None:
        """S6: exact prompt-lookup speculation for greedy streams (same tokens as plain greedy), opt-in. k: 0 off,
        1..16 drafts per pass, -1..-16 adaptive up to |k|; ngram 0 matches the longest earlier repeat (2..16 tokens) of
        the context's suffix (X5 B1), n > 0 the last n-gram. The measured setting is RECOMMENDED_LOOKUP = -7 with
        ngram 0 (N5 A8, queue 30: K <= 7 keeps every verify pass inside the 8-row graphs). With a draft model attached
        too (set_draft), lookup drafts first and the draft model only when lookup finds no match (N5 G157c)."""
        for name, v, lo, hi in (("k", k, -16, 16), ("ngram", ngram, 0, 8)):
            if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
                raise ValueError(f"set_lookup: {name} must be an int in [{lo}, {hi}], got {v!r}")
        with self._session():
            self._set_lookup_raw(k, ngram)

    def _set_lookup_raw(self, k: int, ngram: int) -> None:
        """set_lookup inside an open session (stream's per-request toggle)."""
        err = ctypes.create_string_buffer(512)
        if self._lib.cdense_set_lookup(self._h, int(k), int(ngram), err, 512) != 0:
            raise ValueError(f"native dense engine: set_lookup: {err.value.decode()}")
        self._lookup, self._lookup_ngram = int(k), int(ngram)

    def lookup_counts(self) -> Tuple[int, int, int]:
        """(verify passes, drafted, accepted) of prompt-lookup speculation since creation."""
        out = (ctypes.c_longlong * 3)()
        if self._call("cdense_lookup_counts", out) != 0:
            raise RuntimeError("lookup_counts failed")
        return int(out[0]), int(out[1]), int(out[2])

    def lookup_hist(self) -> Dict[Tuple[int, int], int]:
        """N5 G374: the lookup verify passes since creation as (drafted, accepted) -> count (non-zero entries)."""
        out = (ctypes.c_longlong * 240)()
        if self._call("cdense_lookup_hist", out) != 0:
            raise RuntimeError("lookup_hist failed")
        return {(i // 16 + 1, i % 16): int(n) for i, n in enumerate(out) if n}

    def spec_detail(self) -> Dict[str, int]:
        """N5 E68: the pass structure since creation, beside draft_counts / lookup_counts: plain decode steps, the draft's
        one-row decode steps (M == 1), its catch-up rows and its DC1 merges."""
        out = (ctypes.c_longlong * 4)()
        if self._call("cdense_spec_detail", out, 4) != 4:
            raise RuntimeError("spec_detail failed")
        return dict(zip(("plain_steps", "draft_decode_steps", "draft_catchup_rows", "draft_merges"), map(int, out),
                        strict=True))

    def xdet_begin(self, cap: int = 4096) -> None:
        """N5 E52 (test only): trace every eager prefill pass's stage points as GPU hashes, the path unchanged."""
        err = ctypes.create_string_buffer(512)
        if self._call("cdense_xdet_begin", cap, err, 512) != 0:
            raise RuntimeError(f"xdet_begin: {err.value.decode()}")
        self._xdet_cap = cap

    def xdet_read(self) -> List[Tuple[int, str, str]]:
        """N5 E52: stop the trace; [(layer, stage, hash as 16 hex digits)] in launch order (refuses a truncated trace)."""
        cap = getattr(self, "_xdet_cap", 0)
        hs, ls = (ctypes.c_ulonglong * cap)(), (ctypes.c_int * cap)()
        names, dropped, err = ctypes.create_string_buffer(64 * cap + 1), ctypes.c_int(0), ctypes.create_string_buffer(512)
        n = self._call("cdense_xdet_read", hs, ls, names, len(names), cap, ctypes.byref(dropped), err, 512)
        if n < 0:
            raise RuntimeError(f"xdet_read: {err.value.decode()}")
        if dropped.value or n > cap:
            raise RuntimeError(f"xdet_read: {dropped.value} marks past the cap {cap}: raise it")
        stages = names.value.decode().split("\n") if n else []
        return [(int(ls[i]), stages[i], f"{hs[i]:016x}") for i in range(n)]

    def verify_stats(self) -> Dict[str, int]:
        """N5 G162: the target's verify passes since creation: max_verify_rows (the most rows one pass submitted),
        graph_verify_passes, eager_verify_passes (a pass above GRAPH_MAX_ROWS = 8 rows runs eager). Warm-up excluded."""
        out = (ctypes.c_ulonglong * 3)()
        if self._call("cdense_verify_stats", out, 3) != 3:
            raise RuntimeError("verify_stats failed")
        return dict(zip(("max_verify_rows", "graph_verify_passes", "eager_verify_passes"), map(int, out), strict=True))

    def set_draft_reuse(self, on: bool) -> None:
        """DPR (results/step5/PREREG_DPR.md): keep the draft's KV across requests (rolled back to the longest common
        prefix with the next prompt). Exact: draft numerics never reach the output. Any call drops the kept cache."""
        if self._call("cdense_set_draft_reuse", 1 if on else 0) != 0:
            raise RuntimeError("native dense engine: set_draft_reuse failed")

    def set_draft_merge(self, on: bool) -> None:
        """DC1 (results/step5/PREREG_DC1.md): merge the draft's catch-up into its first step (default on); off = DD1P's
        classic loop. Draft-only: the tokens are the same either way."""
        if self._call("cdense_set_draft_merge", 1 if on else 0) != 0:
            raise RuntimeError("native dense engine: set_draft_merge failed")

    def warm(self, ids: List[int]) -> int:
        """X5 H03 idle-time re-prefill: make ids (the last prompt + its answer) the cached prompt, its KV exactly a fresh
        prefill's, so the next request reuses it. Needs reuse on. Returns the rows reused while warming."""
        ids = self._ids(ids, "token id")
        arr = (ctypes.c_int32 * len(ids))(*ids)
        err = ctypes.create_string_buffer(512)
        with self._session():
            k = self._lib.cdense_warm(self._h, arr, len(ids), err, 512)
        if k < 0:
            raise RuntimeError(f"native dense engine: {err.value.decode()}")
        return k

    def set_reuse_locked(self, requested: int) -> Tuple[int, str]:
        """Serving: the requested alignment through the build / GPU lock (64 -> 512 unless validated here)."""
        align, why = effective_reuse(int(requested))
        self.set_reuse(align)
        return align, why

    def debug_generate(self, ids: List[int], steps: int):
        """TEST ONLY: prepare the prompt exactly as stream() does (reuse included), then `steps` greedy tokens through
        step(). Returns (rows reused, tokens, logits bytes of [steps + 1][vocab] fp32)."""
        ids = self._ids(ids, "token id")
        if not isinstance(steps, int) or not 0 <= steps <= self.max_len:
            raise ValueError(f"steps must be an int in [0, {self.max_len}]")
        arr = (ctypes.c_int32 * len(ids))(*ids)
        toks = (ctypes.c_int32 * max(1, steps))()
        lg = (ctypes.c_float * ((steps + 1) * self.vocab))()
        err = ctypes.create_string_buffer(512)
        with self._session():
            k = self._lib.cdense_debug_generate(self._h, arr, len(ids), steps, toks, lg, err, 512)
        if k < 0:
            raise RuntimeError(f"native dense engine: {err.value.decode()}")
        return k, list(toks)[:steps], bytes(lg)

    def prefill_logits(self, ids: List[int]) -> List[float]:
        """fp32 logits of the token after ids (fresh sequence)."""
        ids = self._ids(ids, "token id")
        arr = (ctypes.c_int32 * len(ids))(*ids)
        out = (ctypes.c_float * self.vocab)()
        err = ctypes.create_string_buffer(512)
        with self._session():
            rc = self._lib.cdense_prefill_logits(self._h, arr, len(ids), out, self.vocab, err, 512)
        if rc < 0:
            raise RuntimeError(f"native dense engine: {err.value.decode()}")
        return list(out)

    def close(self):
        lock = getattr(self, "_lock", None)
        if lock is None:  # constructor failed before the handle existed
            return
        with lock:
            if self._busy:  # called from on_token (or __del__) during a call on this thread: never free mid-call
                self._close_pending = True
                return
            self._close_now()

    def _close_now(self):
        self._close_pending = False
        if self._h is not None:
            self._lib.cdense_destroy(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
