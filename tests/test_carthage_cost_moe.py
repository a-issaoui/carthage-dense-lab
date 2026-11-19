"""tools/carthage_cost/moe.py (N5 G354): the MoE cost / VRAM model's formulas against a synthetic header with
Qwen3-Coder-30B-A3B's shape, and its constants against the engine's source. CPU only."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from carthage_cost import moe  # noqa: E402

L, E, K, H, I, G = 48, 128, 8, 2048, 768, 64
RAW = 2_506_752  # 3 x 768 x 2048 / 2 + scales (2 x 768 x 32 + 2048 x 12) x 2 bytes, symmetric offsets dropped


def hdr(slot_bytes: int = 2_654_208, tied: bool = False) -> dict:
    return {
        "config": {"num_experts": E, "experts_per_tok": K, "hidden": H, "heads": 32, "kv_heads": 4,
                   "head_dim": 128, "v_head_dim": 128, "vocab": 151936, "intermediate": 0, "logits_div": 1.0,
                   "tied_embeddings": tied,
                   "moe": {"slot_bytes": slot_bytes, "inter": I, "group": G, "layers": [True] * L}},
        "tensors": {"embed.qweight": {"nbytes": 151936 * H, "shape": [151936, H]},
                    "embed.scales": {"nbytes": 151936 * 32 * 2, "shape": [32, 151936]},
                    "layers.0.experts": {"nbytes": E * slot_bytes, "shape": [E * slot_bytes]},
                    "layers.0.router": {"nbytes": E * H * 2, "shape": [E, H]},
                    "head.qweight": {"nbytes": 100 * MIB + 3, "shape": [1]}},
        "linears": {"embed": {"bits": 8, "group": 64, "n": 151936, "k": H}},
    }


MIB = 2**20


def test_the_engines_constants_are_read_from_its_source():
    assert (moe.MOE_ROWS, moe.GRAPH_MAX_ROWS, moe.BATCH_MIN, moe.RING_N) == (16, 8, 48, 32)
    assert (moe.KV8_GROUP, moe.DT1R_MAX_ROWS, moe.ARGMAX_P, moe.ATT_WARPS) == (32, 16, 64, 8)
    with pytest.raises(RuntimeError):
        moe._const("native/engine.h", r"no_such_member_ = (\d+);")


def test_expert_bytes_mirror_the_cpu_layout():
    assert moe.expert_raw_bytes(H, I, G) == RAW
    assert moe.expert_raw_bytes(H, I, G, symmetric=False) == RAW + 147_456  # the offsets, as large as the scales
    assert moe.expert_raw_bytes(H, I, 128) == 2_433_024  # half the scales
    assert moe.expert_raw_bytes(64, 64, 64) == -(-(3 * 2048 + 3 * 128) // 256) * 256  # rounded up to 256


def test_decode_reads_k_experts_per_layer_from_host_memory():
    s = moe.shape(hdr())
    d = moe.decode_token(s)
    assert d["dram"] == L * K * RAW == 962_592_768
    assert d["vram"] == L * E * H * 2  # the router only
    assert (d["d2h"], d["h2d"], d["launches"], d["syncs"]) == (L * 4160, L * 8192, L * 5, L)


def test_resident_experts_move_bytes_from_host_memory_to_vram():
    s = moe.shape(hdr())
    cold, warm = moe.decode_token(s), moe.decode_token(s, hit=0.75)
    assert warm["dram"] == cold["dram"] // 4
    assert warm["dram"] + warm["vram"] == cold["dram"] + cold["vram"]  # the same bytes, another medium
    assert warm["launches"] - cold["launches"] == L * 6 and warm["syncs"] == 2 * L
    assert warm["d2h"] - cold["d2h"] == L * K * H * 4
    part = moe.decode_token(s, hit=0.2, ne1_layers=10)  # NE1's launches only on layers with a resident block
    assert part["launches"] - cold["launches"] == 60
    for hit, n1 in ((0.75, 10), (0.1, L + 1), (0.1, 0), (-0.1, L)):  # no hit without a resident layer
        with pytest.raises(ValueError):
            moe.decode_token(s, hit=hit, ne1_layers=n1)
    assert moe.seconds(warm, fixed=True) < moe.seconds(cold, fixed=True)
    # the resident experts run on the GPU while the CPU runs the others: the longer of the two, not their sum
    both = dict(warm, launches=0, syncs=0, d2h=0, h2d=0)
    router = L * E * H * 2 / (moe.rate("vram_gbs") * 1e9)
    assert moe.seconds(both) == pytest.approx(router + max(warm["dram"] / (moe.rate("dram_gbs") * 1e9),
                                                           warm["overlap"] / (moe.rate("vram_gbs") * 1e9)))


def test_the_batched_prefill_copies_every_expert_whatever_the_routing():
    s = moe.shape(hdr())
    a, b = moe.prefill_pass(s, 512, touched=128), moe.prefill_pass(s, 512, touched=40)
    assert a["path"] == b["path"] == "batch"
    assert a["pcie"] == b["pcie"] == L * E * RAW + L * 2 * 512 * K * 4  # 15.4 GB + the row lists
    assert a["vram"] - b["vram"] == L * 88 * (RAW + 2 * 2_654_208)
    assert moe.prefill_pass(s, 512, touched=0)["vram"] == L * 512 * E * H * 2  # the router's reads
    assert a["launches"] == L * (4 + 14 * 128) and b["launches"] == L * (4 + 14 * 40)
    assert moe.prefill_pass(s, 192, touched=8)["launches"] == L * (4 + 17 * 8)  # 192 rows each: 128 + 64, two launches
    skew = [129] + [31] * 125 + [46, 46]  # 128 experts, 4,096 picks: one expert over a 128-row tile
    assert moe.prefill_pass(s, 512, counts=skew)["launches"] == a["launches"] + L * 3
    with pytest.raises(ValueError):
        moe.prefill_pass(s, 512, counts=[129] * 3)
    assert [moe.qlinear_launches(n) for n in (1, 64, 128, 129, 192, 193, 256)] == [1, 1, 1, 2, 2, 1, 1]
    assert a["stream"] == L * E * RAW  # copied while the experts compute: the longer of the two counts
    c = moe.prefill_pass(s, 512, touched=128, resident=716)  # G359: the NE1 cache's blocks are read there
    assert a["stream"] - c["stream"] == a["pcie"] - c["pcie"] == 716 * RAW and c["vram"] == a["vram"]
    with pytest.raises(ValueError):
        moe.prefill_pass(s, 512, resident=L * E + 1)
    quiet = dict(a, launches=0, syncs=0)
    assert moe.seconds(quiet) == pytest.approx(
        max(a["vram"] / (moe.rate("vram_gbs") * 1e9) + a["macs"] / moe.rate("gpu_macs"),
            a["stream"] / (moe.rate("pcie_gbs") * 1e9))
        + 2 * (a["pcie"] - a["stream"]) / (moe.rate("pcie_gbs") * 1e9))
    assert moe.prefill_pass(s, 48)["path"] == "batch" and moe.prefill_pass(s, 47)["path"] == "cpu"


def test_short_passes_run_on_the_cpu_in_16_row_sub_chunks():
    s = moe.shape(hdr())
    p = moe.prefill_pass(s, 47)
    assert p["syncs"] == L * 3 and p["pcie"] == 0 and p["launches"] == L * (3 * 3 + 1)
    assert p["dram"] == L * (128 + 128 + 120) * RAW  # the bound per sub-chunk: 16, 16 and 15 rows x 8 experts
    assert moe.prefill_pass(s, 17)["dram"] == L * (128 + 8) * RAW
    assert moe.prefill_pass(s, 16, touched=20)["dram"] == L * 20 * RAW
    assert moe.prefill_pass(s, 17, touched=16)["dram"] == L * (16 + 8) * RAW  # the last row cannot touch more than k
    one, d = moe.prefill_pass(s, 1), moe.decode_token(s)  # a one-row pass is the decode path
    assert one["path"] == "decode" and all(one[key] == d[key] for key in d)


def test_allocations_follow_the_loader():
    h = hdr()
    a = moe.allocations(h, 8192)
    assert a["arena"] == [E * H * 2 + (100 * MIB + 3 + 253)]  # experts and the host embedding stay out; 256-aligned
    assert moe.allocations(hdr(tied=True), 8192)["arena"][0] > a["arena"][0] + 151936 * H  # a tied table stays in VRAM
    assert len(a["kv"]) == 2 * L and set(a["kv"]) == {8192 * 4 * 128 * 2}
    v = moe.allocations(h, 8192, kv="kv8v")["kv"]
    assert len(v) == 3 * L and sum(v) == L * 8192 * 512 * 3 + L * 8192 * 16 * 2  # a scale per 32 values
    assert a["moe"][-3:] == [32 * RAW, 2_654_208, 2_654_208] and a["experts"] == []
    assert list(a) == ["arena", "experts", "kv", "scratch", "moe", "tail"]  # the loader's order (NE1 before the KV cache)
    assert moe.allocations(h, 8192, ne1_blocks=100)["experts"][0] == 100 * RAW
    tiny = hdr()
    tiny["config"].update(hidden=64, num_experts=1, experts_per_tok=1)
    tiny["config"]["moe"].update(inter=64, layers=[True])
    assert min(moe.allocations(tiny, 8, ne1_blocks=1)["experts"]) == 256  # ne1_setup allocates at least 256 bytes
    g = moe.allocations(h, 8192, gpu_layers=2)
    assert g["experts"] == [2 * E * 2_654_208] and 32 * RAW in g["moe"]
    assert 32 * RAW not in moe.allocations(h, 8192, gpu_layers=L)["moe"]  # every layer in VRAM: no ring
    with pytest.raises(ValueError):
        moe.allocations(h, 8192, ne1_blocks=1, gpu_layers=1)
    soft = hdr()
    soft["config"]["final_softcap"] = 30.0
    assert 8 * 2 * 151936 * 4 in moe.allocations(soft, 8192)["scratch"]  # the fp32 logits copy
    wide = hdr()
    wide["linears"]["layers.0.sh_gate"] = {"n": 4096, "k": H}
    assert moe.allocations(wide, 8192)["scratch"].count(512 * 4096 * 2) == 3 + 3  # qp_, q_, att_ and g_, u_, m_ at the shared width
    assert 512 * (H // 4) * 4 in a["scratch"] and 512 * 32 * 2 in a["scratch"]  # the host embedding's staged rows
    assert a["tail"] == [32 * 8 * 130 * 4, 32 * 4, 16 * 32 * 8 * 130 * 4, 16 * 4 * 4]  # AS1, then DT1
    assert 512 * 4096 * 2 in a["scratch"]  # q / att rows: 32 heads x 128
    assert 8 * 2 * 151936 * 2 in a["scratch"]  # logits_
    assert a["scratch"].count(64 * 64 * 4) == 2  # am_pv_, am_pi_: 64 rows x ARGMAX_P


def test_vram_groups_add_up_and_ne1_fit_respects_the_cap(monkeypatch):
    monkeypatch.setattr(moe, "context", lambda: (50.0, "test"))
    h = hdr()
    base = moe.vram_mib(moe.allocations(h, 8192))
    assert base["total"] == pytest.approx(sum(v for k, v in base.items() if k != "total"))
    assert base["kv"] == L * 2 * 8.0  # 8 MiB per K / V allocation: each its own 2 MiB-rounded region
    n = moe.ne1_fit(h, 8192, cap_mib=4096.0, margin_mib=64.0)
    assert 0 < n < L * E
    fits = moe.vram_mib(moe.allocations(h, 8192, ne1_blocks=n))["total"]
    over = moe.vram_mib(moe.allocations(h, 8192, ne1_blocks=n + 1))["total"]
    assert fits + 64.0 <= 4096.0 < over + 64.0 + 2.0  # the next block crosses the cap (2 MiB rounding)
    with pytest.raises(moe.FitRefused, match="the load must stop"):  # the engine alone above the cap less the margin
        moe.ne1_fit(h, 8192, cap_mib=base["total"])
    assert moe.ne1_fit(h, 8192, cap_mib=4096.0, kv="kv8v") > n  # a smaller cache leaves room for more experts



def test_the_elastic_kv_gives_its_unused_positions_to_the_cache():
    """N5 G380 b: at the full context the cache is the fitted one; each step the KV does not cover is expert blocks."""
    h = hdr()
    raw = moe.shape(h)["raw"]
    pos = L * 2 * h["config"]["kv_heads"] * h["config"]["head_dim"] * 2
    assert moe.elastic_blocks(h, 8192, 740, 8192) in (739, 740)
    by_cap = [moe.elastic_blocks(h, 8192, 740, cap) for cap in range(1024, 8193, 1024)]
    assert by_cap == sorted(by_cap, reverse=True)
    for cap, n in zip(range(1024, 8193, 1024), by_cap, strict=True):
        assert abs(n - (740 + pos * (8192 - cap) / raw)) <= 1  # the KV's bytes below max_len, in blocks
    assert moe.elastic_blocks(h, 8192, L * E - 1, 1024) == L * E  # never more than every expert
    assert moe.elastic_blocks(h, 8192, 0, 1024) == 0 and moe.elastic_blocks(h, 8192, L * E, 1024) == L * E  # fixed
    assert moe.elastic_blocks(h, 256, 6, 256, step=48) <= 6 < moe.elastic_blocks(h, 256, 6, 96, step=48)
    for bad in ((8192, 1000, 1024), (8192, 512, 1024), (8192, 9216, 1024), (1024, 1024, 1024)):
        with pytest.raises(ValueError):
            moe.elastic_blocks(h, bad[0], 740, bad[1], step=bad[2])


def test_bad_inputs_are_refused():
    with pytest.raises(SystemExit):
        moe.shape({"config": {"hidden": 8}})
    with pytest.raises(ValueError):
        moe.decode_token(moe.shape(hdr()), hit=1.5)
    for max_len, gpu_layers, ne1_blocks in ((0, 0, 0), (8, L + 1, 0), (8, 0, L * E + 1)):
        with pytest.raises(ValueError):
            moe.allocations(hdr(), max_len, gpu_layers=gpu_layers, ne1_blocks=ne1_blocks)
    with pytest.raises(ValueError):
        moe.allocations(hdr(), 8, kv="fp17")
    for slots, rows, argmax_parts, dt1_parts in ((0, 512, 1, 8), (1, 0, 1, 8), (1, 512, 0, 8), (1, 512, 1, -1)):
        with pytest.raises(ValueError):
            moe.allocations(hdr(), 8, slots=slots, rows=rows, argmax_parts=argmax_parts, dt1_parts=dt1_parts)
    s = moe.shape(hdr())
    for rows, touched in ((0, None), (-1, None), (48, -1), (48, E + 1), (2, 17), (40, 129)):
        with pytest.raises(ValueError):
            moe.prefill_pass(s, rows, touched)


def test_the_cli_reports_the_fitted_cache_and_labels_its_rates(tmp_path, monkeypatch, capsys):
    import json
    import struct
    f = tmp_path / "m.cbin"
    body = json.dumps(hdr()).encode()
    f.write_bytes(b"CBIN0001" + struct.pack("<Q", len(body)) + body)
    monkeypatch.setattr(moe, "context", lambda: (50.0, "test"))
    monkeypatch.setattr(moe, "symmetric_experts", lambda path, h: True)
    monkeypatch.setattr(moe, "usable_vram_mib", lambda: 4096.0)  # the default cap: what the device reports
    monkeypatch.setattr(sys, "argv", ["moe", str(f), "--hit", "0.02"])
    moe.main()
    out = json.loads(capsys.readouterr().out)
    n = out["ne1_blocks_fit"]
    assert n > 0 and out["vram_mib"]["experts"] == pytest.approx(n * RAW / MIB, abs=6.0)  # + the table and the 16-row scratch (5.2 MiB)
    assert out["vram_mib"]["total"] + 64.0 <= 4096.0 and out["cap_mib"] == 4096.0 and out["shape"]["symmetric"]
    assert out["rates"]["pcie_gbs"][1].startswith("measured") and out["rates"]["launch_us"][1].startswith("estimate")
    assert set(out["labels"]) == set(out) - {"labels"}  # every section says measured / calc / estimate
    assert all(any(w in v for w in ("measured", "calc", "estimate", "label")) for v in out["labels"].values())
    assert out["decode"]["launches"] == L * 5 + -(-n // E) * 6  # NE1's launches only on the layers it fills
    # the batched pass skips the cache's blocks in NE1 mode whatever the decode hit share; all-CPU streams every expert
    passes = []
    for extra in (["--ne1"], []):
        monkeypatch.setattr(sys, "argv", ["moe", str(f), *extra])
        moe.main()
        passes.append(json.loads(capsys.readouterr().out)["prefill_512"])
    assert passes[0] == out["prefill_512"] != passes[1]


def test_the_cli_refuses_a_hit_share_its_fitted_cache_cannot_give(tmp_path, monkeypatch):
    import json
    import struct
    f = tmp_path / "m.cbin"
    body = json.dumps(hdr()).encode()
    f.write_bytes(b"CBIN0001" + struct.pack("<Q", len(body)) + body)
    monkeypatch.setattr(moe, "context", lambda: (50.0, "test"))
    monkeypatch.setattr(moe, "symmetric_experts", lambda path, h: True)
    monkeypatch.setattr(moe, "usable_vram_mib", lambda: 4096.0)
    for argv in (["--hit", "0.5"], ["--hit", "0.5", "--cap-mib", "1"], ["--placement-layers", "49"]):
        monkeypatch.setattr(sys, "argv", ["moe", str(f), *argv])
        with pytest.raises(ValueError):
            moe.main()


def test_symmetric_experts_follows_the_loaders_rule(tmp_path):
    """Offsets == -8 * scale on every expert and projection, read from the blobs (engine_load.cu); one offset off -> not."""
    import json
    import struct

    import numpy as np
    hid, inter, g, n_e = 128, 64, 64, 2
    n_gu, n_d = hid // g * inter, inter // g * hid
    sizes = [16, 2 * n_gu, 2 * n_gu, 16, 2 * n_gu, 2 * n_gu, 16, 2 * n_d, 2 * n_d]  # (qweight, scales, offsets) x 3
    offs = [sum(sizes[:i]) for i in range(9)]
    slot = sum(sizes)
    rng = np.random.default_rng(354)
    ex = np.zeros((n_e, slot), dtype=np.uint8)
    for e in range(n_e):
        for p3, n in enumerate((n_gu, n_gu, n_d)):
            sc = rng.uniform(0.01, 1.0, n).astype(np.float16)
            ex[e, offs[3 * p3 + 1]:offs[3 * p3 + 1] + 2 * n] = sc.view(np.uint8)
            ex[e, offs[3 * p3 + 2]:offs[3 * p3 + 2] + 2 * n] = (-8.0 * sc.astype(np.float32)).astype(np.float16).view(np.uint8)
    h = {"config": {"hidden": hid, "moe": {"slot_bytes": slot, "inter": inter, "group": g, "offs": offs,
                                           "layers": [False, True]}},
         "tensors": {"layers.1.experts": {"offset": 256, "nbytes": ex.size, "shape": [n_e, slot]}}}
    body = json.dumps(h).encode()

    def write(blob):
        f = tmp_path / "m.cbin"
        head = b"CBIN0001" + struct.pack("<Q", len(body)) + body
        f.write_bytes(head + b"\0" * (-len(head) % 256) + b"\xff" * 256 + blob.tobytes())
        return str(f)

    assert moe.symmetric_experts(write(ex), h)
    bad = ex.copy()
    bad[1, offs[8] + 2 * n_d - 1] ^= 0x01  # the last offset of the last expert's down projection
    assert not moe.symmetric_experts(write(bad), h)


def test_the_default_cap_is_what_the_device_reports(monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, '{"devices": [{"vram_bytes": 3904372736}]}', ""))
    assert moe.usable_vram_mib() == pytest.approx(3723.5, abs=0.1)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "no device"))
    with pytest.raises(SystemExit, match="cudaprops"):
        moe.usable_vram_mib()


def test_a_streamed_pass_takes_the_longer_of_its_stream_and_its_launches():
    """The host launches while the expert stream copies (the 30B's 512-row pass: 2.44 s measured = its 15.4 GB stream)."""
    b = {"vram": 0, "stream": int(6.32e9), "pcie": int(6.32e9), "launches": 1000, "syncs": 0}
    assert moe.seconds(b) == pytest.approx(1.0)
    assert moe.seconds(dict(b, launches=1_000_000)) == pytest.approx(1_000_000 * moe.rate("launch_us") * 1e-6)
    assert moe.seconds(dict(b, stream=0, pcie=0)) == pytest.approx(1000 * moe.rate("launch_us") * 1e-6)


def test_a_batched_pass_counts_its_multiply_accumulates():
    """Per row the projections, its k experts and the router; the attention over the rows before each row."""
    s = moe.shape(hdr())
    lin = 2 * H * 32 * 128 + 2 * H * 4 * 128 + K * 3 * I * H + E * H
    a = moe.prefill_pass(s, 512)
    assert a["macs"] == L * 512 * lin + L * 2 * 32 * 128 * (512 * 513 // 2)
    b = moe.prefill_pass(s, 512, pos=1024)
    assert b["macs"] - a["macs"] == L * 2 * 32 * 128 * 512 * 1024
    assert "macs" not in moe.prefill_pass(s, 16)  # the CPU sub-chunk path: its experts are DRAM bytes
    with pytest.raises(ValueError):
        moe.prefill_pass(s, 512, pos=-1)


def test_large_passes_are_bound_by_the_gpus_work_not_the_stream():
    """Queue n32d on the 30B (4,096 tokens): 20.58 / 13.19 / 10.85 / 9.56 s at 512 / 1,024 / 2,048 / 4,096 rows per pass."""
    s = moe.shape(hdr(slot_bytes=2_506_752), symmetric=False)
    measured = {512: 20.5837, 1024: 13.1858, 2048: 10.8487, 4096: 9.5553}
    for rows, m in measured.items():
        t = sum(moe.seconds(moe.prefill_pass(s, rows, pos=p)) for p in range(0, 4096, rows))
        assert abs(t / m - 1) < 0.10, (rows, t, m)
    one = moe.prefill_pass(s, 512)
    assert moe.seconds(one) == pytest.approx(one["stream"] / (moe.rate("pcie_gbs") * 1e9), rel=0.01)  # still its stream


def test_a_group_of_passes_streams_and_converts_the_experts_once():
    """G366 d: the pieces of a group keep their own work; the stream and each expert's conversion are paid once."""
    s = moe.shape(hdr())
    a, b = moe.prefill_pass(s, 512), moe.prefill_pass(s, 99, pos=512)
    g = moe.prefill_group(s, [(512, 0), (99, 512)])
    assert g["stream"] == a["stream"] and g["pcie"] == a["pcie"] + b["pcie"] - b["stream"]
    assert g["macs"] == a["macs"] + b["macs"]
    again = min(E, 99 * K)  # the experts the smaller piece touches: converted by the other piece already
    assert g["launches"] == a["launches"] + b["launches"] - L * 3 * again
    assert moe.seconds(g) < moe.seconds(a) + moe.seconds(b)
    one = moe.prefill_group(s, [(512, 0)])
    assert {k: v for k, v in one.items() if k != "path"} == {k: v for k, v in a.items() if k != "path"}
    for bad in ([], [(512, 0), (47, 512)]):
        with pytest.raises(ValueError):
            moe.prefill_group(s, bad)


def test_each_further_piece_of_a_group_has_its_own_buffers():
    """engine.h Piece: x, h, y, the expert sum, the buckets, the row metadata and the gathered embedding columns."""
    h = hdr()
    one, three = moe.allocations(h, 8192, share=1), moe.allocations(h, 8192, share=3)
    R, e = 512, h["linears"]["embed"]
    piece = 3 * R * H * 2 + R * H * 4 + 2 * R * K * 4 + 3 * R * 8 + R * (e["k"] // 4) * 4 + R * (e["k"] // e["group"]) * 2
    assert sum(three["moe"]) - sum(one["moe"]) == 2 * piece
    assert moe.allocations(h, 8192) == three  # the engine's default share
    assert all(three[g] == one[g] for g in one if g != "moe")
    for bad in (0, 65):  # the loader's bounds (CARTHAGE_MOE_SHARE must be 1..64)
        with pytest.raises(ValueError):
            moe.allocations(h, 8192, share=bad)
    assert sum(moe.allocations(h, 8192, share=64)["moe"]) - sum(one["moe"]) == 63 * piece
    neox = dict(h, config=dict(h["config"], model_type="gpt_neox"))  # the loader keeps a NeoX model at one piece
    assert moe.allocations(neox, 8192) == moe.allocations(neox, 8192, share=1)


# ---- the qwen3_5_moe family (N5 G523, stage 4 P1): Gated DeltaNet layers beside gated attention, experts on every layer
KAT = Path("/models/carthage-archive/cbin-kat-dev/kat-dev.cbin")
CODER_30B = Path("/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin")
L35, E35, I35, HD35, ROT, TROWS = 8, 16, 128, 256, 64, 1024  # layers (6 DeltaNet + 2 attention), experts, table rows
KH, VH, DK, DV, CONV = 4, 8, 32, 32, 4
QKV, Z = 2 * KH * DK + VH * DV, VH * DV


def hdr35() -> dict:
    """A small header of the family's shape, as tools/convert_q35.py writes it: f32 routers, norms and RoPE tables,
    experts stored in the CPU layout with their offsets."""
    raw = moe.expert_raw_bytes(H, I35, G, symmetric=False)
    types = (["deltanet"] * 3 + ["attention"]) * (L35 // 4)
    t = {"embed.qweight": {"nbytes": 1000 * H, "dtype": "i32", "shape": [H // 4, 1000]},
         "embed.scales": {"nbytes": 1000 * (H // G) * 2, "dtype": "f16", "shape": [H // G, 1000]},
         "lm_head.qweight": {"nbytes": 1000 * H // 2, "dtype": "i32", "shape": [H // 8, 1000]},
         "rope_cos": {"nbytes": TROWS * ROT * 4, "dtype": "f32", "shape": [TROWS, ROT]},
         "rope_sin": {"nbytes": TROWS * ROT * 4, "dtype": "f32", "shape": [TROWS, ROT]}}
    for i, kind in enumerate(types):
        t[f"layers.{i}.router"] = {"nbytes": E35 * H * 4, "dtype": "f32", "shape": [E35, H]}
        t[f"layers.{i}.experts"] = {"nbytes": E35 * raw, "dtype": "u8", "shape": [E35, raw]}
        name = "dn_qkv" if kind == "deltanet" else "q"
        t[f"layers.{i}.{name}.qweight"] = {"nbytes": 4096, "dtype": "i32", "shape": [1, 1024]}
    return {
        "config": {"model_type": "qwen3_5_moe", "num_experts": E35, "experts_per_tok": 4, "hidden": H, "heads": 16,
                   "kv_heads": 2, "head_dim": HD35, "v_head_dim": 0, "vocab": 1000, "intermediate": I35,
                   "logits_div": 1.0, "tied_embeddings": False, "rotary_dim": ROT, "layer_types": types,
                   "dn_key_heads": KH, "dn_value_heads": VH, "dn_key_dim": DK, "dn_value_dim": DV, "dn_conv": CONV,
                   "moe": {"slot_bytes": raw, "inter": I35, "group": G, "layers": [True] * L35, "layout": "cpu",
                           "symmetric": False}},
        "tensors": t, "linears": {"embed": {"bits": 8, "group": G, "n": 1000, "k": H}},
    }


def test_the_family_shape_comes_from_the_header():
    s = moe.shape(hdr35())
    assert (s["attn_layers"], s["dn_layers"], s["dn_qkv"], s["dn_z"]) == (2, 6, QKV, Z)
    assert s["dn_state"] == [VH * DK * DV * 4, QKV * (CONV - 1) * 4]  # S [VH, DK, DV] and the conv window, fp32
    assert s["raw"] == s["slot_bytes"] == moe.expert_raw_bytes(H, I35, G, symmetric=False)  # the header states its layout
    assert s["router"] == E35 * H * 4  # the file stores f32 routers
    old = moe.shape(hdr())  # a header without layer types: every layer is attention, fp16 routers
    assert (old["attn_layers"], old["dn_layers"], old["router"], old["raw"]) == (L, 0, E * H * 2, RAW)
    bad = hdr35()
    bad["config"]["layer_types"][0] = "mamba"
    with pytest.raises(SystemExit, match="layer type"):
        moe.shape(bad)


def test_the_family_allocations_follow_its_layer_types():
    h = hdr35()
    a = moe.allocations(h, 256, rows=16)
    assert list(a) == ["arena", "experts", "kv", "state", "scratch", "dn_scratch", "moe", "tail"]
    assert len(a["kv"]) == 2 * 2 and set(a["kv"]) == {256 * 2 * HD35 * 2}  # K and V on the attention layers only
    assert a["state"] == [VH * DK * DV * 4, QKV * (CONV - 1) * 4] * 6  # per DeltaNet layer
    assert moe.allocations(h, 256, rows=16, slots=3)["state"] == [3 * VH * DK * DV * 4, 3 * QKV * (CONV - 1) * 4] * 6
    # projections fp16, the conv output, both gates and the step's output fp32, the gated norm's output fp16
    assert a["dn_scratch"] == [16 * QKV * 2, 16 * QKV * 4, 16 * Z * 2, 16 * VH * 4, 16 * VH * 4, 16 * Z * 4, 16 * Z * 2]
    assert sum(moe.allocations(h, 256, rows=64)["dn_scratch"]) == 4 * sum(a["dn_scratch"])
    # the arena: f32 routers, the RoPE tables cut to max_len rows, no experts, no host embedding
    other = 256 * (-(-1000 * H // 2 // 256)) + L35 * 4096
    assert a["arena"] == [other + L35 * E35 * H * 4 + 2 * 256 * ROT * 4]
    whole = moe.allocations(h, 256, rows=16, rope_whole=True)  # the whole table: what the loader's cut saves
    assert whole["arena"][0] - a["arena"][0] == 2 * (TROWS - 256) * ROT * 4
    assert all(whole[g] == a[g] for g in a if g != "arena")
    assert moe.allocations(h, TROWS, rows=16)["arena"] == moe.allocations(h, TROWS, rows=16, rope_whole=True)["arena"]
    with pytest.raises(ValueError, match="RoPE"):
        moe.allocations(h, TROWS + 1)  # the table has no row for that position
    assert a["tail"] == [16 * 8 * 258 * 4, 16 * 4]  # AS1's scratch only (G613: head_dim 256 rows); no DT1 class at 256
    with pytest.raises(ValueError, match="kv8v"):
        moe.allocations(h, 256, kv="kv8v")  # the loader refuses the INT8 cache outside head_dim 64 / 128
    assert moe.allocations(h, 256, ne1_blocks=5)["experts"][0] == 5 * h["config"]["moe"]["slot_bytes"]


def test_the_elastic_kv_of_the_family_counts_its_attention_layers():
    h = hdr35()
    raw, pos = moe.shape(h)["raw"], 2 * 2 * 2 * HD35 * 2  # two attention layers, K and V
    for cap in (512, 768):
        assert abs(moe.elastic_blocks(h, 1024, 40, cap, step=256) - (40 + pos * (1024 - cap) / raw)) <= 1


def test_a_family_token_reads_its_weights_its_state_and_its_kv():
    h = hdr35()
    s = moe.shape(h)
    k = s["k"]
    d0, d = moe.decode_token(s), moe.decode_token(s, pos=100)
    assert d["vram"] == L35 * E35 * H * 4  # f32 routers
    # every token: the non-expert weights but the routers (already above), the embedding and the RoPE tables (one
    # row each); the DeltaNet state read and written; K and V of every cached position
    weights = 256 * (-(-1000 * H // 2 // 256)) + L35 * 4096
    state = 6 * (VH * DK * DV * 4 + QKV * (CONV - 1) * 4)
    assert d0["resident"] == weights + 2 * state
    assert d["resident"] - d0["resident"] == 100 * 2 * 2 * 2 * HD35 * 2
    # launches: the MoE's five per layer, then per mixer, per layer two unfused norms and the mixer's residual add,
    # embedding, final norm, the head's quantiser and GEMV, argmax's two (N35 P11: 24 per layer + 6 with a gated
    # shared expert, traced on the tiny model)
    mixers = 6 * moe.MIXER_LAUNCHES["deltanet"] + 2 * moe.MIXER_LAUNCHES["attention"]
    # a DeltaNet mixer by row count: the qkv | z pair up to 16 rows, the two projections apart above (and the
    # projections' second launch for a ragged last tile past 128 rows)
    assert moe.GEMV_MAXM == 16 and moe.deltanet_launches() == moe.MIXER_LAUNCHES["deltanet"]
    assert [moe.deltanet_launches(n) for n in (1, 16, 17, 20, 128, 160, 256)] == [8, 8, 9, 9, 9, 12, 9]
    # an attention mixer: q | k | v in one launch for one row, q | k and v up to 16 rows, the three apart above
    assert moe.attention_launches() == moe.MIXER_LAUNCHES["attention"]
    assert [moe.attention_launches(n) for n in (1, 2, 16, 17, 20, 128, 160)] == [8, 9, 9, 10, 10, 10, 15]
    # q and k of different bits or groups: no shared launch up to 16 rows (three); a v that cannot join q | k at one
    # row: the pair and v (two); above 16 rows the three are apart whatever they are
    assert [moe.attention_launches(n, qk_alike=False) for n in (1, 2, 16, 17, 160)] == [10, 10, 10, 10, 15]
    assert [moe.attention_launches(n, v_joins=False) for n in (1, 2, 16, 17)] == [9, 9, 9, 10]
    # one attention launch at every context: each two-pass decode entry is closed to the gated layers; AS1 (G613) is
    # open to them and is one launch (its last block per head merges)
    table = {e["id"]: e for e in json.loads((ROOT / "research/n5/dispatch.json").read_text())["entries"]}
    for split in ("attn.fp16.o19", "attn.fp16.dt1", "attn.fp16.dt1r"):
        assert "!cfg_.attn_gate" in table[split]["engine_predicate"], split
    assert "merge_kernel" not in table["attn.fp16.as1"]["kernel"]
    assert "gated_attention" in table["attn.fp16.as1"]["engine_predicate"]
    assert "attn.fp16.o19" not in table["mixer.attention"]["kernel"]
    assert d["mixer_launches"] == mixers + 3 * L35 + 6 and d["launches"] == L35 * 5 + d["mixer_launches"]
    # a 20-row pass below the batched path: two sub-chunks of the MoE block, the mixers at 20 rows, no argmax
    p20 = moe.prefill_pass(s, 20)
    assert p20["mixer_launches"] == 6 * 9 + 2 * 10 + 3 * L35 + 4
    assert p20["launches"] == 2 * (L35 * 3 + moe.shared_launches(s)) + L35 + p20["mixer_launches"]
    assert "mixer_launches" not in moe.prefill_pass(moe.shape(hdr()), 20)  # the 30B's record is unchanged
    assert (d["dram"], d["syncs"], d["h2d"]) == (L35 * k * s["raw"], L35, L35 * H * 4)
    warm = moe.decode_token(s, hit=0.5, pos=100)
    assert warm["launches"] - d["launches"] == L35 * 6 and warm["resident"] == d["resident"]
    quiet = dict(d, launches=0, syncs=0, d2h=0, h2d=0, dram=0)
    # the K / V of the 100 positions (part of resident) at the decode attention's measured rate (G604)
    assert d["kv"] == 100 * 2 * 2 * 2 * HD35 * 2 and d0["kv"] == 0
    assert moe.seconds(quiet) == pytest.approx((d["vram"] + d["resident"] - d["kv"]) / (moe.rate("vram_gbs") * 1e9)
                                               + d["kv"] / (moe.rate("attn_decode_gbs") * 1e9))
    assert "resident" not in moe.decode_token(moe.shape(hdr()))  # the 30B's are inside fixed_ms: its record is unchanged
    with pytest.raises(ValueError):
        moe.decode_token(s, pos=-1)


@pytest.mark.skipif(not KAT.exists(), reason="the KAT .cbin is not on this host")
def test_kat_vram_groups_and_fitted_cache_from_the_real_header(monkeypatch):
    """Stage 4 plan, section 4.2 (context 24,576, one slot, 16 rows, cap 3,600 MiB): from the header alone."""
    monkeypatch.setattr(moe, "context", lambda: (53.9, "fallback-constant"))
    h = moe.header(str(KAT))
    lin, c = h["linears"], h["config"]
    assert (len(c["layer_types"]), c["layer_types"].count("attention")) == (40, 10)
    assert [i for i, t in enumerate(c["layer_types"]) if t == "attention"] == list(range(3, 40, 4))
    w8 = {n for n, v in lin.items() if v["bits"] == 8}
    assert w8 == {"embed"} | {f"layers.{i}.v" for i in range(3, 40, 4)}  # embedding and attention v at W8, no offsets
    assert all((v["bits"], v["group"], v["has_offsets"]) == ((8, 128, False) if n in w8 else (4, 128, True))
               for n, v in lin.items())
    assert not moe.symmetric_experts(str(KAT), h) and moe.shape(h)["raw"] == 1_671_168
    a = moe.allocations(h, 24576, rows=16)
    assert a["arena"][0] / MIB == pytest.approx(1086.1, abs=0.05)
    assert moe.allocations(h, 24576, rows=16, rope_whole=True)["arena"][0] - a["arena"][0] == 2 * 8192 * 64 * 4
    assert sum(a["kv"]) == 480 * MIB and len(a["kv"]) == 20
    assert sum(a["state"]) == 65_863_680 and sum(a["dn_scratch"]) < 2 * MIB
    assert sum(t["nbytes"] for n, t in h["tensors"].items() if n.endswith(".router")) == 40 * 256 * 2048 * 4
    n = moe.ne1_fit(h, 24576, cap_mib=3600.0, rows=16)
    assert n == 1116  # the plan restates 1,114: the difference is the DT1 scratch the loader does not allocate here
    v = moe.vram_mib(moe.allocations(h, 24576, rows=16, ne1_blocks=n))
    assert v["total"] + 64.0 <= 3600.0 < moe.vram_mib(moe.allocations(h, 24576, rows=16, ne1_blocks=n + 2))["total"] + 64.0
    d = moe.decode_token(moe.shape(h), hit=0.4326, pos=4096)
    assert d["dram"] == round((1 - 0.4326) * 534_773_760) and d["vram"] - d["overlap"] == 83_886_080
    # 1,138,870,784 B of weights less the routers and the two cut RoPE tables, the state twice, 20,480 B per position
    assert d["resident"] == 1_138_870_784 - 83_886_080 - 2 * 24576 * 64 * 4 + 2 * 65_863_680 + 4096 * 20_480


@pytest.mark.skipif(not CODER_30B.exists(), reason="the 30B .cbin is not on this host")
def test_the_30b_header_gives_its_previous_numbers(monkeypatch):
    """Golden, recorded before the family was added: a shipped model's figures do not move."""
    monkeypatch.setattr(moe, "context", lambda: (53.9, "fallback-constant"))
    h = moe.header(str(CODER_30B))
    a = moe.allocations(h, 8192)
    assert {g: (len(v), sum(v)) for g, v in a.items()} == {
        "arena": (1, 827_105_280), "experts": (0, 0), "kv": (96, 805_306_368), "scratch": (22, 48_310_528),
        "moe": (34, 116_093_440), "tail": (4, 2_263_424)}
    assert moe.vram_mib(a)["total"] == pytest.approx(1781.9)
    assert (moe.ne1_fit(h, 8192, 3600.0), moe.ne1_fit(h, 24576, 3600.0, rows=16)) == (755, 124)
    assert moe.elastic_blocks(h, 8192, 700, 4096) == 865
    d = moe.decode_token(moe.shape(h), 0.3)
    assert d == {"dram": 653_996_851, "vram": 305_450_189, "overlap": 280_284_365, "d2h": 3_345_408, "h2d": 393_216,
                 "launches": 528, "syncs": 96}
    assert moe.seconds(d, fixed=True) == pytest.approx(0.047087895296928736)
    assert moe.seconds(moe.prefill_pass(moe.shape(h), 512)) == pytest.approx(2.3667266430379748)


def test_the_shared_expert_adds_its_launches_and_the_host_blocks_are_whole_huge_pages():
    """N35 P9: a layer with a shared expert launches 7 more per decoded token (8 when gated); the 30B has none and
    its record is unchanged. The CPU experts' pinned host blocks: per layer, E experts rounded up to 2 MiB."""
    h = hdr()
    plain = moe.decode_token(moe.shape(h))
    assert moe.shared_launches(moe.shape(h)) == 0 and plain["launches"] == L * 5
    for li in range(3):
        h["tensors"][f"layers.{li}.sh_down.qweight"] = {"nbytes": 256, "shape": [1]}
        h["tensors"][f"layers.{li}.sh_down.scales"] = {"nbytes": 256, "shape": [1]}
    h["tensors"]["layers.0.sh_router"] = {"nbytes": H * 4, "shape": [H]}
    s = moe.shape(h)
    assert (s["shared"], s["shared_gated"], moe.shared_launches(s)) == (3, 1, 3 * 7 + 1)
    assert moe.decode_token(s)["launches"] == plain["launches"] + 22
    assert moe.host_expert_bytes(s) == L * 153 * 2 * MIB  # 128 x 2,506,752 B = 153 huge pages exactly
    assert moe.host_expert_bytes(dict(s, raw=RAW + 256)) == L * 154 * 2 * MIB  # one page more for 32,768 B more
    assert moe.host_expert_bytes(s, gpu_layers=8) == (L - 8) * 153 * 2 * MIB
    kat = dict(s, layers=40, E=256, raw=1_671_168)  # the real file's header (build/cbin_header): 204 huge pages a layer
    assert moe.host_expert_bytes(kat) == 40 * 256 * 1_671_168 == 17_112_760_320
