# N35 G614 (b): the chunk-parallel DeltaNet step for prefill

`kernels/carthage_deltanet.cu` `dn_chunk_kernel` replaces `dn_step_kernel`'s serial walk over a prefill pass's whole
chunks of an absolute grid of CH positions (dispatch.json `mixer.deltanet.chunked`, numerics tier reassociation). The
derivation is in the kernel's comment. Decode, verify, batches of slots and passes of at most 16 rows or shorter than CH keep
`dn_step_kernel`.

## Prediction (written before the timed run)

Per chunk of CH = 32 rows and one block (a value head and a tile of 32 state columns, KAT's DK = 128) [calc]:

| Part | MACs | Note |
|---|---|---|
| k . s0 and q . s0 | 2 x 32 x 128 x 32 = 262,144 | per column, partial sums over 8 key parts |
| Gram triangles k k^T, q k^T | 528 x 2 x 128 = 135,168 | recomputed by each of a head's 4 tiles |
| forward substitution | 496 x 32 = 15,872 | one thread per column (serial over the 32 rows) |
| reads | 528 x 32 = 16,896 | |
| the state | 32 x 128 x 32 = 131,072 | |
| **total** | **561,152** | 128 blocks: 71.8 M MACs per chunk and layer, 4.49 MFLOP per row and layer |

The serial step does 3 x 128 x 128 x 32 = 1.57 M MACs (3.15 MFLOP) per row and layer: the chunked form does 1.43 x
the arithmetic, in parallel over a chunk's rows instead of one dependent chain per row.

Bytes per 512-row pass and layer [calc]: the conv output c (512 x 32 KB = 16 MB) read, the reads (8 MB) written, the
state (2 MB) read and written: 28 MB, 0.2 ms at 140 GB/s. The arithmetic at the GTX 1650's FP32 peak (896 lanes x
1.665 GHz x 2 = 2.98 TFLOP/s) is 0.77 ms. One block per SM fits (46.8 KB of the 64 KB of shared memory: 8 warps per
SM, latency-bound) and 128 blocks on 14 SMs take 10 waves for 9.1 (x 1.09). Estimate: 25% of peak, 3.4 ms per pass
and layer, about 6.6 us per row and layer (the serial step: 35.82 us [measured, G605]).

| Rows | Serial step, 30 layers [measured rate, G605] | Chunked, 30 layers [estimate] |
|---|---|---|
| 4,031 | 4.33 s | 0.80 s |
| 24,447 | 26.3 s | 4.9 s |

TTFT at 24,447 rows: 209 s less about 21 s [estimate]. The tiny fixture's shape (4 value heads, DV 64: 8 blocks) is
latency-bound in both kernels; the threshold check is one chunk (M = CH): the chunked kernel must not be slower than CH
serial rows there.

## Measured (2026-11-18, GTX 1650, nsys kernel time, one DeltaNet layer)

    python3 tools/measuring_lock.py run -- nsys profile --trace=cuda -o <rep> \
        python3 research/n5/results/n35/dnchunk/dn_chunk_timing.py {tiny|kat} {4031|24447} sched
    # and {16|32} thresh; then nsys stats --report cuda_gpu_kern_sum <rep>.nsys-rep; ncu: --kernel-name
    # regex:dn_chunk_kernel --launch-count 2 on "kat 512 sched"

The driver (`dn_chunk_timing.py`) ran the engine's prefill pieces (512-row passes at multiples of 512) through the extension's `dn_step` on
fixture data in each layer's shape: the serial kernel, the chunked kernel at 32 and at 16. It used no model file. The
load average was 2.3 to 3.1, and other agents' jobs were waiting on the lock.

| Shape, rows | dn_step_kernel | chunked, CH 32 | chunked, CH 16 | Per row and layer, serial / CH 16 |
|---|---|---|---|---|
| KAT (16 / 32 heads, 128 / 128), 4,031 | 158.6 ms | 60.2 ms | 40.6 ms | 39.3 / 10.1 us |
| KAT, 24,447 | 872.1 ms | 331.8 ms | 225.3 ms | 35.67 / 9.22 us |
| tiny (2 / 4 heads, 32 / 64), 4,031 | 11.98 ms | 4.18 ms | 3.03 ms | 2.97 / 0.75 us |
| tiny, 24,447 | 69.8 ms | 24.1 ms | 17.5 ms | 2.85 / 0.72 us |

The serial row at 24,447 rows, 35.67 us, reproduces G605's 35.82 us [measured on the real file].

KAT, all 30 DeltaNet layers [measured rate x 30]:

| Rows | Serial | Chunked (CH 16) | Saved |
|---|---|---|---|
| 4,031 | 4.76 s | 1.22 s | 3.5 s |
| 24,447 | 26.2 s | 6.76 s | 19.4 s |

On the real file, TTFT at 24,447 rows would go from 209 s to about 190 s, and at 4,031 rows from 21.3 s to about
18 s [estimate]. This has not been measured on the real file.

**Threshold.** One chunk, 50 launches each:

| Shape | M | Serial | Chunked |
|---|---|---|---|
| KAT | 16 | 736 us | 220 us |
| KAT | 32 | 1,440 us | 565 us (CH 32) |
| tiny | 16 | 45.5 us | 14.5 us |
| tiny | 32 | 87.7 us | 35.8 us (CH 32) |

The chunked kernel is faster from the first whole chunk on. The selection threshold is therefore the chunk length
itself, and no tuned number is involved. There is a second bound, for correctness: a pass of at most 16 rows is the
engine's row class (GEMV_MAXM). In that class every kernel is row-wise and a row equals decode-only (G432, which T1 and
arm A of tests/test_q35_prefill.py check). Such a pass keeps the serial step: a 16-row pass at CH 16 holds a whole
chunk, and the first test run caught it.

**Chunk length.** `dn_chunk_rows` takes the length with more resident blocks per SM (the CUDA occupancy API), and the
longer one on a tie. On this GPU that is 16 for both shapes, and the measurement agrees: 9.22 against 13.57 us per row
at KAT's shape.

## Prediction against measurement: a model bug, explained

The predicted 6.6 us per row and layer was measured at 9.22 us (+40%). The model priced the arithmetic at 25% of
the FP32 peak, but the kernel is bound by the shared-memory pipe, not by its FMAs. ncu on KAT's shape, one 512-row
pass (ncu holds the SM clock at 1.52 GHz):

| | CH 32 | CH 16 |
|---|---|---|
| Duration | 7.86 ms | 5.46 ms |
| L1/TEX (shared) throughput | 80.3% | 91.4% |
| Shared wavefronts | 61.0 M | 46.7 M |
| Wavefronts per second | 7.8e9 | 8.6e9 |
| Theoretical / achieved occupancy | 25% / 25% (shared memory: one 46.8 KB block per SM) | 50% / 48% (registers: 128 per thread) |
| Top stall | short scoreboard (shared loads), 43% of cycles | |

Both lengths run at 8 to 9e9 shared wavefronts per second (about 0.4 per SM cycle), so the recalibrated model of
this kernel is **shared wavefronts / 8.6e9 per second**: 46.7 M wavefronts give 5.4 ms per 512-row pass at ncu's
clock (5.46 measured), and 91,200 wavefronts per row give 10.6 us per row and layer (9.22 measured by nsys at the
GPU's own boost clock: within 15%).

Each k / q element that a thread loads from shared memory feeds one state column (4 FMAs per 16-byte load). The four
column groups of a warp re-read the same row. The lever is a register tile of several columns per thread, so that
one load feeds several columns (a register candidate, below). The arithmetic bound alone is 2.3 GFLOP per pass, 0.77 ms
at peak.
