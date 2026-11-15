# N5: dispatch and cost model

**Scope and priority (2026-11-16):** the cost model covers the MoE path as well as dense models (tools/carthage_cost/moe.py).
The priority is Claude Code on Carthage, served by Qwen3-Coder-30B-A3B (G402); the judge is E2E-2, successful hidden-test
tasks per hour of agent wall time (G371, G382). A term is kept only if it is derived from the hardware and the model
config or measured (H3). The MoE host-DRAM term is priced first (G330, G362).

Stages (agreed with the user, 2026-11-03):
- **N5.1 dispatch audit (this file):** every kernel-selection decision, machine-readable and tested. Read-only: no
  kernel changes, no GPU profiling.
- **N5.2 cost annotation:** on tools/ir's nodes. FLOPs and DRAM / L2 / PCIe bytes are analytical; the launch and sync
  terms and the efficiency factors are calibrated from ncu / nsys on this GPU only, and labelled so.
- **N5.3 validation:** predict existing measurements (decode, prefill; 0.6B / 1.5B / 3B / 7B; the 30B MoE; several
  lengths) within 10-15% before ranking anything. The MoE launch and sync terms (6 us, 20 us) are estimates until one
  nsys capture of a served token (G381 (3)).
- **N5.4 plan ranking:** enumeration with dominance pruning and the exactness tier as a constraint. Byte-identical
  candidates are eligible by default; reassociation and precision changes need their gates. A solver (CP-SAT / MILP)
  only once per-layer decisions push the space past ~10^5 plans.

The model ranks; a paired measurement decides.

## N5.1 result (2026-11-03)
**The table:** research/n5/dispatch.json (format carthage-dispatch/1), 137 entries:
- 29 attention / RoPE;
- 43 linear / norm / head / embedding;
- 65 control (graphs, chunking, step functions, speculation, reuse, MoE, the 7B BPTS engine).

Each entry records:
- the call-site predicate and the launcher's own refusals (file:line), the selected kernel, the knob and its default,
  and the fallback;
- the numerics class against the path it replaces: 40 reference, 77 byte-identical, 14 reassociation, 6 precision;
- for each shipped model, whether it takes the path and in which band.

The shipped models are:
- the Qwen3-0.6B recommended artifact, with its accepted flags + KV8V auto;
- Qwen2.5-1.5B / 3B M0, on engine defaults;
- the Qwen2.5-7B BPTS engine.

**Method:** three read-only passes (attention; linear; control), merged. Every predicate is quoted from the code. Each
entry carries verbatim code anchors (610 in all); the high / medium findings below marked "verified" were re-read by
the lead against the code.

**Coverage: 100%, enforced (user, 2026-11-03: "make it cover 100% ... so we don't miss anything").**
After the three passes, coverage was measured rather than assumed. The table named only 60 of the 112 CUDA kernels in
the source (54%). The gaps were:
- 23 unconditional helper kernels (10 of the 7B's, 13 general);
- 19 kernels of code no engine links (the old dp4a extension, W3);
- 9 MoE kernels (frozen scope);
- one fallback (argmax_kernel).

The table (its size is whatever tests/test_dispatch_table.py counts: one case per entry plus the schema and coverage
checks) holds:
- every kernel has an entry;
- the memory transfers have 13 entries (by engine function: load, staging, logits, argmax, PCIe streaming, the CPU
  residual, draft chains, multi-slot rounds, MoE);
- the CPU stages of a request have 10 entries (tokenizer, chat template, request parsing, the dense engine loop, VRAM
  admission, sampling, prompt reuse, the 7B scheduler and CPU residual).

Coverage is checked three ways:
- **static, kernels:** every `__global__` kernel in kernels/ and native/ is named by an entry (112 / 112);
- **static, transfers:** every cudaMemcpy* / cudaMemset* in the engines lies in a function a transfer entry names;
- **runtime:** every kernel that launches in the nsys traces of the shipped models (prefill, long decode, lookup
  speculation, sampling; the 7B at K = 0 and K = 3) is named by an entry, and every memory operation is classified.

A new kernel, transfer or launch therefore fails a test until it is modelled. Not covered by tests: host CPU time
inside the listed stages (the N5.2 cost model times them from traces), clocks and thermals.

**Tests:**
- **tests/test_dispatch_table.py (CPU, one case per entry plus the schema and coverage checks):**
  - every anchor still exists in its file, so editing a dispatch condition fails until the table is updated;
  - the schema;
  - the N1 defect class: PA2 accepts every G <= 64.
- **tests/test_dispatch_kernels.py (GPU, nsys):** for each shipped model, the attention kernels that actually launch in
  a 512-row-chunk prefill and in one-row decode past position 1,024, including those that must not. The 1.5B must not
  launch PA1. The 7B row records today's PA1 prefill (finding 1); it changes with the engine.

## Findings, ranked by expected value (36 in total; the low ones are in the JSON)
| # | finding | models | numerics of the fix | status |
|---|---|---|---|---|
| 1 | **7B prefill attention is always PA1**: native/engine_bpts.cu:1003 calls launch_prefill_attention only. PA2's plain-layout variant exists and, after N1, accepts G = 7. On the 1.5B, PA2 cost 0.38x PA1's time at 16k. | 7B | reassociation (PA2's tier 2): the 7B quality gate + K3 == K0 | verified; candidate |
| 2 | **FP16 one-row decode reads each KV byte G times**: kv1_quant (< 1,024) and AS1 (>= 1,024) run one block per QUERY head; the grouped DT1 reader was wired only into the INT8 path (until N5 A1: fp16 DT1 opt-in, CARTHAGE_DT1F, decode x1.92 / x1.96 at 32k, research/n5/FIXES.md A1). Its fp16 benchmark (DT1 ties AS1) was at G = 2 only. Loads per token at 32k: 1.5B 5.6 GB, 3B 9.7 GB. **Measured (N1 queue 02b, research/n1/PLAN.md section 4):** decode time is linear in the context with a KV slope of 0.562 G (1.5B) / 0.566 G (3B) times the single-read cost; it is why Carthage loses decode to llama.cpp from 16k (3B) / 32k (1.5B). **Correction (queue 06):** O19, which loads each row once, still costs 0.41 G, so the cost is per-(row, head) work, not mainly re-reads; ncu in N1 queue 08. | 1.5B (G 6), 3B (G 8) | reassociation (DT1 is tier 2 by its header): long-context decode NLL; DT1R on verify rows so speculation stays exact | **fixed opt-in (A1, queue 13); default with release r2** |
| 3 | **FP16 verify / multi-row passes read each KV row G x M times**: no DT1R / O18b analogue on the fp16 cache. Verify cost is the measured limit of the shipped lookup speculation. | 1.5B, 3B | reassociation | **fixed opt-in with A1 (A2: DT1R rows)** |
| 4 | **0.6B LM head idles half of each GEMV block**: W4 g256, K = 1,024, so 4 groups for 8 k-slice warps (kernels/carthage_qlinear.cu:491). The head is ~24% of the bytes read per token. | 0.6B | byte-identical with KS = 4 (except -0.0 + 0.0 -> +0.0: argmax-neutral) | verified (code); cost unmeasured |
| 5 | **Dense CUDA graphs stop at 8 rows**: lookup / prediction verify (up to 16 rows), a draft with K = 8, and 9-16 slots run eager. ROADMAP S5(b). | all dense | byte-identical | known |
| 6 | **7B verify sharing (O18b) only up to 4 rows of one slot**: multi-user rounds, K >= 4 and adaptive copy drafts re-read the prefix per row; the batched draft uses the old per-head kernel (337 us / layer at 3k); multi-slot rounds copy full logits to the host. | 7B (P3 batching) | O18b byte-identical | likely |
| 7 | **Host-side embedding is off for dense models**: exact, and frees ~233 MB (1.5B) / ~311 MB (3B) of VRAM, about 8k more positions of KV for N1. | 1.5B, 3B | byte-identical | candidate for N1 |
| 8 | **Narrow multi-row GEMVs are under-occupied**: the 2-blocks-per-SM rule only applies at M <= 2. At 3-16 rows the 1.5B / 3B v projection (N = 256) runs on 4 blocks over 14 SMs. | 1.5B, 3B verify | byte-identical (launch shape) | likely |
| 9 | **Evidence gaps**: two exactness claims cite tests that are not in this repo. native/capi_dense.cpp:210 cites tests/test_dense_draft.py (the dense draft model is Python-API only, not served). kernels/carthage_attention.cu:512 cites tests/test_o18b_ref (O18b is default on in the 7B; its K3 == K0 tests cover it end to end). Also, the TRI1 test covers only the 0.6B shape. | dense draft, 7B | - | verified |

The known N1 fix (PA2 for G = 6) is recorded as entry attn.fp16.pa2, not as a finding.

**What the audit does not say:** costs. Findings 4 and 6-8 are unmeasured (2 and 3 were measured and fixed opt-in by A1 / A2; each finding's status is in dispatch.json). N5.2 / N5.3 attach and validate the costs;
the candidates then get paired A/B measurements and their tier's gates.
