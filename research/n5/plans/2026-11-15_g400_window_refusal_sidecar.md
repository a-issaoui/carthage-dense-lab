# G400: a clean refusal past the longest window, and the RoPE sidecar found next to the model (2026-11-15)

## Finding
Queue n32y's probe: the 30B at --max-len 32768 dies in `cudaMalloc(&k, kvn * k_elem): out of memory` inside the engine
constructor (native/engine_load.cu, the fixed KV loop), and the RoPE sidecar that sits next to the cbin has to be
named by hand in CARTHAGE_ROPE_TABLE.

## Change (native/engine_load.cu only; admission, no kernel, no new device allocation)
1. Before the fixed KV loop the constructor computes the bytes that loop allocates (layers x (K + V + the INT8 scales),
   the same expressions as the loop) and reads cudaMemGetInfo. If they exceed the free device memory it throws
   `max_len N: the KV cache needs X MiB and Y MiB of device memory are free; at most W positions fit` with
   W = floor(max_len x free / need) (the cache is linear in max_len). W is an upper bound (the activations come after),
   and the text says "at most". The server prints the engine's error in its refusal line as it does today.
2. When max_len exceeds the stored RoPE rows and CARTHAGE_ROPE_TABLE is not set, the candidates are the files
   `STEM.rope*.bin` in the cbin's directory (STEM = the cbin's name without .cbin), in name order; each goes through
   the existing checks (magic, head_dim, the stored row count, rows >= max_len, the stored rows bit-equal), the first
   that passes is used and named on stderr. None: today's refusal. With the variable set nothing changes (the list
   given is the only one tried).

## Decided against: `--max-len auto`
The register's first plan had the engine pick the window. The longest window that fits is not the best one: every
1,024 positions take 40 expert blocks from the cache, and at the device's limit the cache is empty (every expert
on the CPU). The window is therefore a measured choice per GPU and model (24,576 on this one: queues n32y and n32z,
no measurable cost on E2E-2), recorded in the harness and stated in docs/CLAUDE_CODE.md; deriving it needs a cost
model of decode speed against cached blocks at long context, which is a separate row if a second GPU needs it.

## Prediction [calc]
- Bytes moved, FLOPs, launches per token: unchanged (no kernel or dispatch change). One cudaMemGetInfo at load.
- VRAM: unchanged; the sidecar's rows on the device are the same as with the variable (max_len rows of cos and sin).
- Numerics: byte_identical. The found sidecar passes the same bit-equality check as a named one; the tokens with the
  found file equal the tokens with the same file named.
- The 30B at 32,768: refusal text with W near 27,000-30,000 [estimate: 3,072 MiB needed, about 2,700 MiB free at
  that point], instead of the CUDA error.

## Tests first
- tests/test_dense_rope_sidecar.py: (a) a copy (symlink) of the 0.6B cbin in a directory without a sidecar is still
  refused at max_len 8192; (b) with `STEM.rope8192.bin` next to it, max_len 8192 loads without the variable and its
  prefill logits equal the named-sidecar engine's bit for bit; (c) a sidecar that fails the checks next to the cbin
  (too short) is skipped and the refusal is today's; (d) the variable set to a missing file is still refused even
  though a good file sits next to the cbin.
- The KV refusal: the 0.6B at max_len 40,960 with CARTHAGE_KV8V=0 (fp16 K and V: 4.4 GiB on a 4 GiB device) raises
  the new text; the number W it names loads (rounded down to 1,024) or is refused by a later allocation with a
  different message - the test asserts only the text and that W < 40,960.
- Tier 1: the sidecar and MoE test areas, the sanitizer smoke; no timed A/B (no decode path changed) beyond the
  spec's standard row.

## Risk
A model directory holding an unrelated `STEM.rope*.bin`: it must pass the bit-equality check on the stored rows and
the dimension checks, the same guard as a named file. Tests that expected the refusal while a sidecar sits next to the
shipped cbin (models/cbin/qwen3-0.6b-gptq-had.rope40960.bin exists) move to a directory without one.

## Plan review (Codex, 2026-11-15; the panel is unreachable)
- Taken: the found-against-named comparison runs past the stored rows (5,000 tokens on a 4,096-row table); a failing
  candidate first and a passing one second is a test case; the lookup uses the path as given (a symlinked model is
  looked up where the link is, tested); the KV refusal test skips on a device that holds the cache; the byte count
  is formed in double after the existing size_t overflow check on rows x width.
- Not taken, with the reason: (1) refusing when two files next to the model pass - a file that passes the stored-row
  check but differs beyond it is as possible for a named file, the order is by name and the file used is printed;
  (4) turning a later allocation failure of the loop into the same text - cudaMemGetInfo is a snapshot, but GPU work
  is serialized under the measuring lock, and the raw CUDA error stays as the fallback.
