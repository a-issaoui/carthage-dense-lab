"""N5 P5 (the .cbin feature f32_norms): the weight rows a kernel reads as fp16 or as fp32 - the RMSNorm gain, the router
rows, the shared-expert gate row and the RoPE tables (kernels/carthage_wrow.cuh).

  (a) rows fp16 holds exactly: the fp32 instantiation returns the fp16 kernel's bytes (norm, route, gate, RoPE);
  (b) rows fp16 cannot hold (the tiny file's router recipe, tests/q35_tiny.py write_checkpoint: values below fp16's
      smallest subnormal; a random fp32 gain): the extension's output equals the native build's, both within fp32
      tolerance of an fp64 reference;
  (c) RoPE with fp32 tables equals half(half(x * cos) + half(rot * sin)) computed in torch, every writer;
  (d) a shipped family's file rewritten with fp32 rows of the same values gives the fp16 file's oracle bit for bit,
      and the loader refuses a file that mixes the two by the tensor's name.

The native build's kernels run through build/test_q35_f32 (native/test_q35_f32.cu: the engine's own nvcc command line).
GPU: run under the measuring lock."""
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from carthage_cost import moe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "build/test_q35_f32"
EXE = ROOT / "build/carthage-native"
M, K, E, TOPK, S, NH, KVH, D, R, L, NS = 5, 320, 12, 3, 3, 4, 2, 64, 16, 8, 2
EPS = 1e-6
SLOT, POS = [0, 1, 1], [2, 5, 7]
KINDS = ("full", "partial", "norm")


def make_case(exact: bool) -> dict:
    """Seeded inputs. exact: every fp32 row is its fp16 row widened; else the fp32 rows keep their full significand
    and the router / gate rows carry the tiny file's values below fp16's range."""
    g = torch.Generator().manual_seed(35 + exact)
    rnd = lambda *shape, scale=1.0: torch.randn(*shape, generator=g) * scale  # noqa: E731
    c = {"x": rnd(M, K).half(), "gain32": 1 + rnd(K, scale=0.2), "router32": rnd(E, K, scale=0.1),
         "gate32": rnd(K, scale=0.1), "q": rnd(S, NH, D).half(), "k": rnd(S, KVH, D).half(), "v": rnd(S, KVH, D).half()}
    ang = torch.rand(L, D, generator=g) * 6.2831853
    c["cos32"], c["sin32"] = torch.cos(ang), torch.sin(ang)
    c["pcos32"], c["psin32"] = c["cos32"][:, :R].contiguous(), c["sin32"][:, :R].contiguous()
    c["qn32"], c["kn32"] = 1 + rnd(D, scale=0.2), 1 + rnd(D, scale=0.2)
    if not exact:
        c["router32"][0, :8] *= 1e-6
        c["gate32"][:8] *= 1e-6
    for name in [n for n in c if n.endswith("32")]:
        c[name[:-2] + "16"] = c[name].half()
        if exact:
            c[name] = c[name[:-2] + "16"].float()
    return c


def run_native(c: dict, tmp: Path) -> dict:
    """The native build's outputs for the fp16 rows and the fp32 rows: {(rows, name): tensor}."""
    assert DRIVER.is_file(), "build/test_q35_f32 missing (make build/test_q35_f32)"
    order = ["x", "gain16", "gain32", "router16", "router32", "gate16", "gate32", "q", "k", "v", "cos16", "sin16", "cos32",
             "sin32", "pcos16", "psin16", "pcos32", "psin32", "qn16", "kn16", "qn32", "kn32"]
    raw = struct.pack("<11if", M, K, E, TOPK, S, NH, KVH, D, R, L, NS, EPS)
    raw += b"".join(c[n].contiguous().numpy().tobytes() for n in order)
    raw += np.asarray(SLOT, np.int64).tobytes() + np.asarray(POS, np.int64).tobytes()
    (tmp / "case.bin").write_bytes(raw)
    p = subprocess.run([str(DRIVER), str(tmp / "case.bin"), str(tmp / "out.bin")], capture_output=True, text=True,
                       timeout=300)
    assert p.returncode == 0 and "test_q35_f32: ok" in p.stdout, p.stdout[-2000:] + p.stderr[-1000:]
    data, at, out = (tmp / "out.bin").read_bytes(), 0, {}

    def take(key, dtype, *shape):
        nonlocal at
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        out[key] = torch.from_numpy(np.frombuffer(data[at:at + n], dtype=dtype).reshape(shape).copy())
        at += n

    for rows in ("f16", "f32"):
        take((rows, "norm"), np.float16, M, K)
        take((rows, "probs"), np.float32, M, E)
        take((rows, "idx"), np.int32, M, TOPK)
        take((rows, "w"), np.float32, M, TOPK)
        take((rows, "gate"), np.float32, M)
        for kv1 in (0, 1):
            for kind in KINDS:
                take((rows, kind, kv1, "qo"), np.float16, S, NH, D)
                take((rows, kind, kv1, "kc"), np.float16, NS, KVH, L, D)
                take((rows, kind, kv1, "vc"), np.float16, NS, KVH, L, D)
    assert at == len(data)
    return out


def run_extension(c: dict, rows: str) -> dict:
    """The torch extension's outputs (the same .cu files, the extension's nvcc command line)."""
    cq = pytest.importorskip("carthage_qlinear")  # the native build's tests below run without the extension
    assert torch.cuda.is_available(), "needs the GPU (ROADMAP rule 8: fail, never skip)"
    w = "32" if rows == "f32" else "16"
    x = c["x"].cuda()
    probs, idx, wt = cq.moe_route(x, c["router" + w].cuda(), TOPK, False, 1.0)
    return {"norm": cq.rms_norm(x, c["gain" + w].cuda(), EPS).cpu(), "probs": probs.cpu(), "idx": idx.cpu(),
            "w": wt.cpu(), "gate": cq.gate_sigmoid(x, c["gate" + w].cuda()).cpu()}


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    out = {}
    for exact in (True, False):
        c = make_case(exact)
        out[exact] = (c, run_native(c, tmp_path_factory.mktemp("exact" if exact else "wide")))
    # the wide case with a unit fp16 gain: the fp16 kernel's norm output is then half(x * r), the gain's operand
    out["unit"] = run_native({**out[False][0], "gain16": torch.ones(K).half()}, tmp_path_factory.mktemp("unit"))
    return out


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.numpy().tobytes() == b.numpy().tobytes()


# ---- (a) fp16-exact rows: the fp32 instantiation is the fp16 kernel, byte for byte

def test_exact_rows_native_f32_equals_f16_every_kernel(cases):
    _, nat = cases[True]
    names = [key[1:] for key in nat if key[0] == "f16"]
    assert len(names) == 5 + 2 * 3 * 3
    for name in names:
        if name[0] == "partial" and name[2] != "vc":  # the fp32 partial writer carries the head norm, the fp16 one
            continue                                   # (GPT-NeoX) none: test_rope_norm_writer_f32_... holds it
        assert same(nat[("f32", *name)], nat[("f16", *name)]), name


def test_exact_rows_extension_f32_equals_f16_and_native(cases):
    c, nat = cases[True]
    e16, e32 = run_extension(c, "f16"), run_extension(c, "f32")
    for name in ("norm", "probs", "idx", "w", "gate"):
        assert same(e32[name], e16[name]), name
        assert same(e16[name], nat[("f16", name)]), name  # the extension build and the native build agree on fp16 too


def test_the_exact_case_is_not_degenerate(cases):
    c, nat = cases[True]
    assert float(nat[("f16", "norm")].float().abs().max()) > 0.5
    assert len(set(nat[("f16", "idx")].flatten().tolist())) > TOPK  # rows route to different experts
    assert 0.05 < float(nat[("f16", "gate")].min()) and float(nat[("f16", "gate")].max()) < 0.95


# ---- (b) rows fp16 cannot hold: extension == native, both within fp32 tolerance of fp64

def test_wide_rows_are_not_fp16_exact(cases):
    c, _ = cases[False]
    for name in ("gain", "router", "gate", "cos", "qn"):
        assert not torch.equal(c[name + "16"].float(), c[name + "32"]), name
    low = c["router32"][0, :8]  # below fp16's normal range (6.1e-5): fp16 keeps at most a subnormal step of them
    assert float(low.abs().max()) < 6.1e-5 and not torch.equal(c["router16"][0, :8].float(), low)


def test_wide_rows_extension_equals_native(cases):
    c, nat = cases[False]
    ext = run_extension(c, "f32")
    for name in ("norm", "probs", "idx", "w", "gate"):
        assert same(ext[name], nat[("f32", name)]), name
    assert not same(nat[("f32", "norm")], nat[("f16", "norm")])  # the fp32 gain is read, not its fp16 rounding
    assert not same(nat[("f32", "probs")], nat[("f16", "probs")])
    assert not same(nat[("f32", "gate")], nat[("f16", "gate")])


def test_wide_rows_within_fp32_tolerance_of_fp64(cases):
    c, nat = cases[False]
    x = c["x"].double()
    # norm: two fp16 roundings (the normalised value, the product), each 2^-11 relative; 6e-8 = fp16's subnormal step
    ref = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS) * c["gain32"].double()
    err = (nat[("f32", "norm")].double() - ref).abs()
    assert bool((err <= ref.abs() * 2 ** -10 + 6e-8).all()), float((err / ref.abs().clamp_min(1e-3)).max())
    # routing: fp32 logits of K = 320 terms, then exp / sum / divide in fp32
    logits = x @ c["router32"].double().T
    probs = torch.softmax(logits, -1)
    assert float((nat[("f32", "probs")].double() - probs).abs().max()) < 2e-6
    top = probs.topk(TOPK, -1)
    assert torch.equal(nat[("f32", "idx")].long(), top.indices)
    assert float((nat[("f32", "w")].double() - top.values).abs().max()) < 2e-6
    gate = torch.sigmoid(x @ c["gate32"].double())
    assert float((nat[("f32", "gate")].double() - gate).abs().max()) < 2e-6


# ---- (b2) rows fp16 cannot hold, against an independent fp32 reference in numpy with the kernel's operation order

def test_wide_gain_equals_the_fp32_reference_bit_for_bit(cases):
    """y = half(float(half(x * r)) * w): one fp32 product, rounded once. half(x * r) is the fp16 kernel's output for a
    unit gain (the reduction is the shipped kernel's, shared by both instantiations)."""
    c, nat = cases[False]
    y1 = cases["unit"][("f16", "norm")].numpy()
    assert float(np.abs(y1).max()) > 0.5
    ref = (y1.astype(np.float32) * c["gain32"].numpy()[None, :]).astype(np.float16)
    assert ref.tobytes() == nat[("f32", "norm")].numpy().tobytes()


def lane_sums(x: np.ndarray, r: np.ndarray, lanes: int) -> np.ndarray:
    """s[lane] = fl(s + fl(x[i] * r[i])) over i = lane, lane + lanes, ...: the kernels' strided fp32 accumulation."""
    s = np.zeros(lanes, np.float32)
    for at in range(0, len(x), lanes):
        n = min(lanes, len(x) - at)
        s[:n] = s[:n] + x[at:at + n].astype(np.float32) * r[at:at + n]
    return s


def logit_ref(x: np.ndarray, r: np.ndarray) -> np.float32:
    s = lane_sums(x, r, 32)  # moe_logits_kernel: one warp, then the xor-shuffle tree
    for o in (16, 8, 4, 2, 1):
        s = s + s[np.arange(32) ^ o]
    return s[0]


def gate_logit_ref(x: np.ndarray, g: np.ndarray) -> np.float32:
    s = lane_sums(x, g, 256)  # gate_sigmoid_kernel: 256 threads, then the halving tree
    for o in (128, 64, 32, 16, 8, 4, 2, 1):
        s[:o] = s[:o] + s[o:2 * o]
    return s[0]


EXP_TOL = 2.4e-7  # the kernels' exp / divide after the logit (__expf, not numpy's): two fp32 steps at 1.0


def test_wide_router_and_gate_equal_the_ordered_fp32_reference(cases):
    """The logits in the kernels' order and fp32 operations (no fused multiply-add), in numpy. The kernels return them
    only through exp and a division, so the comparison is exact on the routed experts and EXP_TOL on the values."""
    c, nat = cases[False]
    x, router, gate = c["x"].numpy(), c["router32"].numpy(), c["gate32"].numpy()
    lg = np.array([[logit_ref(x[m], router[e]) for e in range(E)] for m in range(M)], np.float32)
    ex = np.exp(lg - lg.max(-1, keepdims=True), dtype=np.float32)
    probs = ex / np.cumsum(ex, -1, dtype=np.float32)[:, -1:]  # the serial sum
    assert float(np.abs(nat[("f32", "probs")].numpy() - probs).max()) <= EXP_TOL
    top = np.argsort(-probs, -1, kind="stable")[:, :TOPK]
    assert np.array_equal(nat[("f32", "idx")].numpy(), top)
    assert float(np.abs(nat[("f32", "w")].numpy() - np.take_along_axis(probs, top, -1)).max()) <= EXP_TOL
    gl = np.array([gate_logit_ref(x[m], gate) for m in range(M)], np.float32)
    ref = np.float32(1) / (np.float32(1) + np.exp(-gl, dtype=np.float32))
    assert float(np.abs(nat[("f32", "gate")].numpy() - ref).max()) <= EXP_TOL
    # the order matters at this tolerance's scale: the same logits summed serially differ in their last bits
    serial = np.array([[np.cumsum(x[m].astype(np.float32) * router[e], dtype=np.float32)[-1] for e in range(E)]
                       for m in range(M)], np.float32)
    assert not np.array_equal(serial, lg)


# ---- (c) RoPE with fp32 tables: half(half(x * cos) + half(rot * sin)), every writer

def rope_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos: list, width: int) -> torch.Tensor:
    """x [S, heads, D] fp16, tables [L, width] fp32: the first `width` values of each head rotate in the half layout."""
    h = width // 2
    xr = x[..., :width].float()
    rot = torch.cat([-xr[..., h:], xr[..., :h]], -1)
    c, s = cos[pos][:, None, :], sin[pos][:, None, :]
    y = ((xr * c).half().float() + (rot * s).half().float()).half()  # one fp32 product each, the sum exact in fp32
    return torch.cat([y, x[..., width:]], -1)


def cache_ref(rows: torch.Tensor, kv1: int) -> torch.Tensor:
    """rows [S, KVH, D] placed at (slot, head, pos) of [NS, KVH, L, D]; KV1 stores dim d at (d % 32) * (D / 32) + d / 32."""
    out = torch.zeros(NS, KVH, L, D, dtype=torch.float16)
    col = [(d & 31) * (D >> 5) + (d >> 5) if kv1 else d for d in range(D)]
    for s in range(S):
        out[SLOT[s], :, POS[s], col] = rows[s]
    return out


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("kv1", [0, 1])
def test_rope_f32_tables_equal_the_torch_formula(cases, exact, kv1):
    c, nat = cases[exact]
    cos, sin = c["cos32"], c["sin32"]
    assert same(nat[("f32", "full", kv1, "qo")], rope_ref(c["q"], cos, sin, POS, D))
    assert same(nat[("f32", "full", kv1, "kc")], cache_ref(rope_ref(c["k"], cos, sin, POS, D), kv1))
    assert same(nat[("f32", "full", kv1, "vc")], cache_ref(c["v"], kv1))
    if not exact:
        assert not same(nat[("f32", "full", kv1, "qo")], nat[("f16", "full", kv1, "qo")])  # the fp32 tables are read


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("kv1", [0, 1])
def test_rope_norm_writer_f32_equals_unfused_norm_then_rope(cases, exact, kv1):
    """The per-head q / k norm folded into the writer (F2c), fp32 gains and tables: the extension's unfused fp32-gain
    norm over each head row, then the torch formula, at the full width and over the first R values of a head
    (rope.partial_norm, the qwen3_5_moe writer; an fp32 partial writer without the norm has no family and no launcher)."""
    c, nat = cases[exact]
    cq = pytest.importorskip("carthage_qlinear")
    norm = lambda x, gain: cq.rms_norm(x.cuda().reshape(-1, D).contiguous(), gain.cuda(), EPS).cpu().reshape(x.shape)  # noqa: E731
    qn, kn = norm(c["q"], c["qn32"]), norm(c["k"], c["kn32"])
    assert same(nat[("f32", "norm", kv1, "qo")], rope_ref(qn, c["cos32"], c["sin32"], POS, D))
    assert same(nat[("f32", "norm", kv1, "kc")], cache_ref(rope_ref(kn, c["cos32"], c["sin32"], POS, D), kv1))
    assert same(nat[("f32", "norm", kv1, "vc")], cache_ref(c["v"], kv1))
    assert same(nat[("f32", "partial", kv1, "qo")], rope_ref(qn, c["pcos32"], c["psin32"], POS, R))
    assert same(nat[("f32", "partial", kv1, "kc")], cache_ref(rope_ref(kn, c["pcos32"], c["psin32"], POS, R), kv1))
    assert same(nat[("f32", "partial", kv1, "vc")], cache_ref(c["v"], kv1))
    assert not same(nat[("f32", "partial", kv1, "qo")], nat[("f32", "norm", kv1, "qo")])  # R < D is read


# ---- (d) a shipped family's file with fp32 rows: the fp16 file's oracle, bit for bit

ROWS = (".in_norm", ".post_norm", ".q_norm", ".k_norm", ".router", ".sh_router")


def is_row(name: str) -> bool:
    return name in ("final_norm", "rope_cos", "rope_sin") or name.endswith(ROWS)


def rewrite_f32(src: Path, dst: Path, only=None, requires=True, extra_rope_rows=0, extra=None) -> list:
    """`src` with its weight rows (all, or the names in `only`) stored fp32 with the same values; the header requires
    f32_norms. extra_rope_rows: the tables grow by rows the engine must not read (NaN). extra: {name: fp32 array},
    tensors added at the end. Returns the rows converted."""
    data = src.read_bytes()
    assert data[:8] == b"CBIN0001"
    (n,) = struct.unpack("<Q", data[8:16])
    head = json.loads(data[16:16 + n])
    base = 16 + n + (-(16 + n) % 256)
    blobs, at, done = [], 0, []
    for name, t in sorted(head["tensors"].items(), key=lambda kv: kv[1]["offset"]):
        raw = data[base + t["offset"]:base + t["offset"] + t["nbytes"]]
        if is_row(name) and (only is None or name in only):
            assert t["dtype"] == "f16", name
            a = np.frombuffer(raw, np.float16).astype(np.float32).reshape(t["shape"])
            if extra_rope_rows and name in ("rope_cos", "rope_sin"):
                a = np.concatenate([a, np.full((extra_rope_rows, a.shape[1]), np.nan, np.float32)])
            raw, t["dtype"], t["shape"] = a.tobytes(), "f32", list(a.shape)
            done.append(name)
        t["offset"], t["nbytes"] = at, len(raw)
        blobs.append(raw + b"\0" * (-len(raw) % 256))
        at += len(blobs[-1])
    for name, a in (extra or {}).items():
        raw = np.asarray(a, np.float32).tobytes()
        head["tensors"][name] = {"dtype": "f32", "shape": list(a.shape), "offset": at, "nbytes": len(raw)}
        blobs.append(raw + b"\0" * (-len(raw) % 256))
        at += len(blobs[-1])
    head.pop("blob_sha256", None)  # the payload changed; the checksum is optional
    if requires:
        head["requires"] = ["f32_norms"]
    hj = json.dumps(head).encode()
    dst.write_bytes(b"CBIN0001" + struct.pack("<Q", len(hj)) + hj + b"\0" * (-(16 + len(hj)) % 256) + b"".join(blobs))
    return done


def native_test(cbin: Path, ref: str, **env) -> subprocess.CompletedProcess:
    keep = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    return subprocess.run([str(EXE), "test", str(cbin), ref], capture_output=True, text=True, timeout=900,
                          env={**keep, **env})


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    """{arch: (fp16 .cbin, oracle reference)} for a dense family, per-head q / k norms + a router, and a gated shared
    expert."""
    assert EXE.is_file(), "native build missing (make native)"
    tmp = tmp_path_factory.mktemp("shipped")
    run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT, timeout=900)  # noqa: E731
    out = {}
    for arch in ("llama", "qwen3_moe", "qwen2_moe"):
        r = run("tools/make_tiny.py", arch, "--out-dir", str(tmp))
        assert r.returncode == 0, r.stderr[-2000:]
        cbin, ref, common = tmp / (arch + ".cbin"), str(tmp / (arch + "_ref")), ["--bits", "4", "--max-len", "1024"]
        r = run("tools/convert.py", str(tmp / arch), str(cbin), *common)
        assert r.returncode == 0, r.stderr[-2000:]
        r = run("tools/make_oracle.py", str(tmp / arch), ref, "--no-graph", *common)
        assert r.returncode == 0, r.stderr[-2000:]
        out[arch] = (cbin, ref)
    return out


MOE_ENV = {"CARTHAGE_EXPERT_GPU_MB": "1000"}  # the oracle's placement: every expert in VRAM


@pytest.mark.parametrize("arch", ["llama", "qwen3_moe", "qwen2_moe"])
def test_shipped_family_with_f32_rows_is_bit_exact(shipped, tmp_path, arch):
    cbin, ref = shipped[arch]
    p = native_test(cbin, ref, **MOE_ENV)  # the fp16 file itself: the fused norm + quantiser paths, unchanged
    assert p.returncode == 0 and "all cases bit-exact" in p.stdout, p.stdout[-2000:] + p.stderr[-1000:]
    done = rewrite_f32(cbin, tmp_path / "f32.cbin")
    want = {"llama": {"final_norm", "rope_cos", "layers.0.in_norm", "layers.0.post_norm"},
            "qwen3_moe": {"layers.0.q_norm", "layers.0.k_norm", "layers.1.router"},
            "qwen2_moe": {"layers.0.router", "layers.0.sh_router"}}[arch]
    assert want <= set(done), sorted(want - set(done))
    p = native_test(tmp_path / "f32.cbin", ref, **MOE_ENV)
    assert p.returncode == 0 and "all cases bit-exact" in p.stdout, p.stdout[-2000:] + p.stderr[-1000:]


def header(path: Path) -> dict:
    data = path.read_bytes()
    return json.loads(data[16:16 + struct.unpack("<Q", data[8:16])[0]])


def test_only_max_len_table_rows_are_uploaded(shipped, tmp_path):
    """The file's tables hold more rows than max_len (the model's native length): only max_len rows go to the device.
    The engine's weight arena, as decodebench prints it (0.1 MiB), is the cost model's (tools/carthage_cost/moe.py
    allocations) with the cut and not without it, and the file still gives the oracle's tokens."""
    cbin, ref = shipped["qwen3_moe"]
    extra = 8192  # x 64 x 4 B x 2 tables = 4 MiB that must not be uploaded
    rewrite_f32(cbin, tmp_path / "long.cbin", extra_rope_rows=extra)
    p = native_test(tmp_path / "long.cbin", ref, **MOE_ENV)  # max_len 1024 (the command's default)
    assert p.returncode == 0 and "all cases bit-exact" in p.stdout, p.stdout[-2000:] + p.stderr[-1000:]
    keep = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    p = subprocess.run([str(EXE), "decodebench", str(tmp_path / "long.cbin"), "40", "8", "1"], capture_output=True,
                       text=True, timeout=900, env=keep)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-1000:]
    got = json.loads(p.stdout.strip().splitlines()[-1])["weights_mb"]
    h, max_len = header(tmp_path / "long.cbin"), 40 + 8 + 8  # decodebench: context + tokens + 8
    assert h["tensors"]["rope_cos"]["shape"] == [1024 + extra, 64]
    cut, whole = (moe.allocations(h, max_len, rope_whole=w)["arena"][0] for w in (False, True))
    assert whole - cut == 2 * (1024 + extra - max_len) * 64 * 4  # every table size here is a multiple of 256 B
    assert got == round(cut / 2 ** 20, 1) != round(whole / 2 ** 20, 1), (got, cut, whole)


NO_DEVICE = {"CUDA_VISIBLE_DEVICES": ""}  # a refusal below is read from the header: it never reaches a device call


def refused(cbin: Path, ref: str, needle: str, **env) -> None:
    p = native_test(cbin, ref, **NO_DEVICE, **env)
    assert p.returncode != 0 and needle in p.stdout + p.stderr, p.stdout[-2000:] + p.stderr[-1000:]


def test_mixed_rows_refused_by_name_without_a_device(shipped, tmp_path):
    cbin, ref = shipped["llama"]
    rewrite_f32(cbin, tmp_path / "mixed.cbin", only={"layers.1.post_norm"})
    p = native_test(tmp_path / "mixed.cbin", ref, **NO_DEVICE)
    assert p.returncode != 0
    assert "layers.0.in_norm: dtype f16, but requires lists 'f32_norms' (every weight row is f32)" in p.stdout + p.stderr or \
        "final_norm: dtype f16, but requires lists 'f32_norms' (every weight row is f32)" in p.stdout + p.stderr
    rewrite_f32(cbin, tmp_path / "unlisted.cbin", only={"layers.1.post_norm"}, requires=False)
    refused(tmp_path / "unlisted.cbin", ref, "layers.1.post_norm: dtype f32, but requires does not list 'f32_norms'")


def test_what_f32_rows_do_not_cover_is_refused_without_a_device(shipped, tmp_path):
    cbin, ref = shipped["llama"]
    f32 = tmp_path / "f32.cbin"
    rewrite_f32(cbin, f32)
    refused(f32, ref, "f32 RoPE tables (f32_norms): max_len 2048 exceeds the 1024 stored rows", CARTHAGE_MAX_LEN="2048")
    for knob in ({"CARTHAGE_KV8": "1"}, {"CARTHAGE_KV8V": "1"}, {"CARTHAGE_KV8_SIM": "k"}):
        refused(f32, ref, "f32 weight rows (f32_norms): the INT8 KV caches are not implemented", **knob)
    table = np.zeros((1024, 64), np.float32)
    rewrite_f32(cbin, tmp_path / "local.cbin", extra={"rope_cos_local": table, "rope_sin_local": table})
    refused(tmp_path / "local.cbin", ref, "or a second (local) table: not implemented")
    rewrite_f32(cbin, tmp_path / "out.cbin", extra={"layers.0.attn_out_norm": np.ones(256, np.float32)})
    refused(tmp_path / "out.cbin", ref, "layers.0.attn_out_norm: f32 output norms (f32_norms) are not implemented")
    p = native_test(f32, ref, **NO_DEVICE)  # the file itself passes every header check: the device is what is missing
    assert p.returncode != 0 and "f32" not in p.stdout + p.stderr, p.stdout[-2000:] + p.stderr[-1000:]


def test_the_launch_plan_counts_fp32_gain_rows(shipped, tmp_path):
    """Engine::launch_plan names each launch's weight bytes: a gain row is hidden x 4 B in a f32_norms file."""
    cbin, _ = shipped["llama"]
    rewrite_f32(cbin, tmp_path / "f32.cbin")
    keep = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    norms = {}
    for name, path in (("f16", cbin), ("f32", tmp_path / "f32.cbin")):
        p = subprocess.run([str(EXE), "plan", str(path), "1"], capture_output=True, text=True, timeout=900,
                           env={**keep, "CARTHAGE_FUSE_NQ": "0"})  # the unfused norm on both: its only weight is the gain
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-1000:]
        norms[name] = [x["weight_bytes"] for x in json.loads(p.stdout)["launches"] if "rms_norm_kernel" in x["kernel"]]
    assert norms["f16"] == [256 * 2] * 7 and norms["f32"] == [256 * 4] * 7  # 3 layers x (in, post) + the final norm
