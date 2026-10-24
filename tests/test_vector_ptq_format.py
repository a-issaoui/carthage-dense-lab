import numpy as np
import pytest
import torch

from research.vector_ptq.vector_format import VectorArtifact, pack_indices, read, unpack_indices, write
from research.vector_ptq.vector_quant import fit_artifact


@pytest.mark.parametrize("bits,count", [(6, 1), (6, 257), (8, 513)])
def test_index_pack_roundtrip(bits, count):
    rng = np.random.default_rng(20261024)
    q = rng.integers(0, 1 << bits, size=count, dtype=np.uint8)
    assert np.array_equal(unpack_indices(pack_indices(q, bits), count, bits), q)


@pytest.mark.parametrize("entries,d,scheme,group", [
    (64, 4, "sym_g64", 64),
    (256, 4, "sym_g128", 128),
    (64, 8, "affine_g128", 128),
])
def test_artifact_is_deterministic_and_exact(tmp_path, entries, d, scheme, group):
    rng = np.random.default_rng(7)
    n, k = 3, 256
    art = VectorArtifact(
        rng.integers(0, entries, size=(n, k // d), dtype=np.uint8),
        rng.normal(size=(entries, d)).astype(np.float16),
        rng.uniform(0.01, 0.2, size=(n, k // group)).astype(np.float16),
        None if not scheme.startswith("affine") else rng.normal(size=(n, k // group)).astype(np.float16),
        group,
        scheme,
    )
    p1, p2 = tmp_path / "a.vptq", tmp_path / "b.vptq"
    m1, m2 = write(str(p1), art), write(str(p2), art)
    assert p1.read_bytes() == p2.read_bytes()
    loaded = read(str(p1))
    assert m1 == m2
    assert np.array_equal(loaded.indices, art.indices)
    assert np.array_equal(loaded.codebook, art.codebook)
    assert np.array_equal(loaded.scales, art.scales)
    assert (loaded.offsets is None) == (art.offsets is None)
    assert torch.equal(loaded.dequantize(), torch.from_numpy(loaded.dequantize_numpy()))


def test_corrupt_artifact_rejected(tmp_path):
    p = tmp_path / "bad.vptq"
    p.write_bytes(b"bad")
    with pytest.raises(ValueError):
        read(str(p))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA fitter determinism test")
def test_fitter_is_deterministic_after_fixed_order_centroid_reduction(tmp_path):
    gen = torch.Generator(device="cpu").manual_seed(20261024)
    W = torch.randn(12, 128, generator=gen).cuda()
    h = (torch.rand(128, generator=gen) + 0.1).cuda()
    a, ma = fit_artifact(W, h, 4, 64, "sym_g64", row_group_batch=8)
    b, mb = fit_artifact(W, h, 4, 64, "sym_g64", row_group_batch=8)
    pa, pb = tmp_path / "a.vptq", tmp_path / "b.vptq"
    write(str(pa), a)
    write(str(pb), b)
    assert pa.read_bytes() == pb.read_bytes()
    assert ma["calibration_weighted_sse"] == mb["calibration_weighted_sse"]
