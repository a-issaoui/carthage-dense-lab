"""tools/carthage_cost/moe.py (N5 G354): the MoE cost / VRAM model's formulas against a synthetic header with
Qwen3-Coder-30B-A3B's shape, and its constants against the engine's source. CPU only."""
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
    assert moe.ne1_fit(h, 8192, cap_mib=base["total"]) == 0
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
