# N5 G208 stage 1, Q0a: the baseline freeze (2026-11-11)

Q0a comes from research/n5/plans/2026-11-11_g208_stage1_design.md: Q0, I.6, R9, Codex round 4 #4 and round 5 #2.
It was run before any engine change, on git b0ef5f7 (branch research/n31-g168-default-r3).

The only source change is `native/bpts_main.cpp`, which gains a new `ppllong` mode (+64 lines). Nothing changed in
`engine_bpts.*`, `bpts.cu`, the kernels or `capi_bpts.cpp`. Every hash in every later G208 gate record must match the
ones below. The full list is in `SHA256SUMS` (every file in this directory except itself) and in `expected.json`.

Hardware and toolchain: GTX 1650 4,096 MiB, driver 610.57.04, nvcc 13.2.51 (sm_75), g++ 14.3.1, transformers 4.56.2.
Labels: every number below is [measured] unless marked otherwise.

## Binaries (in build/, not here: 26 MB each)

| file | sha256 | sha256, nvcc tmpxft tags masked (`norm_hash.py`) | what |
|---|---|---|---|
| build/carthage-bpts-g208base | 78b0c6edcbfcd37e6ecd67f54e1a2311c787f39faeee606c3cf49f4411bccbe1 | 467b491ac0160141c2d7fd7a9c13bb0d126747c835411fd0b41564ccaa33735d | pristine binary, `make -B build/carthage-bpts` at b0ef5f7 |
| build/libcarthage_bpts-g208base.so | 1aad56535571158e0c8168bdbbf90f66ce166f13d88c946985c4513d04837c1c | 187b507533a1881a45e85451f5d07ba4910385e8ba5f04ddcbe94656fb29a75a | pristine library, same build (unchanged by Q0a) |
| build/carthage-bpts-g208meas | ed1005fa0451ee9d66638f5ba2adaddb50f1cdd7496b3a237bfc8ab768da5be8 | d31a5da5d5b258d7ee982e936067acc89eba335f570fabb513ef1dda6fa0333a | measurement-only binary: the pristine tree + `ppllong` |

- **Build reproducibility.** Two `make -B` builds of the same tree give different raw sha256s. They differ only in
  nvcc's `tmpxft_<8 hex>` temporary-file tags: 48 bytes on carthage-bpts. With the tags masked, the hashes are equal
  for both carthage-bpts and the .so. A raw hash identifies one build; the masked hash identifies the sources.
- **Device code.** The `.nv_fatbin` section (all device code) of meas is byte-identical to base's
  (sha256 361236ef0d874f46c17964dca81d128975c6564b93d41ade22ebaf5e311b9f89). Only host `.text` / `.rodata` differ.
- **Build inputs.** `pristine_carthage-bpts.srcstamp`, `pristine_libcarthage_bpts.so.srcstamp` and
  `meas_carthage-bpts.srcstamp` hold the per-source sha256s, the compilers and the make flags (tools/src_stamp.py).
  `build_pristine.log` and `build_meas.log` hold the exact compile lines (-Werror, zero warnings).

## Inputs

| sha256 | file |
|---|---|
| 3faddb795ad5aea9d66edecd0bb087bb62f388e1cf623b56f7858ff14285a523 | models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin (the served file; matches research/n5/models.sha256) |
| ac7b6129cad9b4dbe27ecb92bc558181e56937663d05d79248aab38b1c338348 | models/cbin/qwen2.5-7b-bpts-gptq-had.rope10240.bin (the -ao-mse-gh.rope10240.bin symlink's target) |
| 42d1293cf18fc673035a2fd7ebce9928dbf8ce6a635a4a398add283720a10421 | models/cbin/qwen2.5-7b-bpts-gptq-had.rope8192.bin |
| ca765963768b5a43ffeb2c1bb062cb6028386164f3fe26e41b173004efacff27 | models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.draftvocab.bin (not used by these runs: CARTHAGE_DRAFT_VOCAB_N unset) |
| 999e4053bac19f6b028e6615fbb8a9f29c6b6ebc1f91a7da9e5c7f401fb784e7 | models/wikitext2-test.qwen25.i32 (the ppl input, and the session prompts) |
| bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a | data/wikitext2-test.raw |
| ef301bfb8c669e9718e6d26ef6ab97e8d4ae8d2fa4a732b9e8c3bf93bcaa3f5c | data/carthage-source-eval.raw |
| ebe8f8ed7bb2f416123b04e3dcd374eb1ef62b67e04a613653e33872904510b4 | research/x5/results/l1_specplain_prompts.json |
| 980237f914949e35afd80a458cc131248b5a7f058db241809e9334c6ee9c8b5c | reports/baselines/gsm8k_D_ids.json |
| bcbdbf44b3ff8918a1f3a87f161c3232c6ffd404874ecf41a4b537f57cf2d6cf | reports/baselines/gsm8k_C_ids.json |

### Long-context windows (`items/`, made by `make_items.py W 16`)

- **Tokenizer.** Qwen2.5 (models/hf/Qwen2.5-1.5B-Instruct). tools/longctx_gate.py's own items are Qwen3 ids.
- **Windows.** The same corpora and rule as longctx_gate: consecutive, non-overlapping windows from the start of each
  corpus, 16 per corpus.
- **Check.** The wt2 ids equal models/wikitext2-test.qwen25.i32 over its first 4,096 tokens.

| sha256 | file |
|---|---|
| 4c651d7084d6d9debd36ebfd0504cb0cae96a8b1cc8ad0db34717bd46c66c550 | items/items_wt2_10240.txt |
| 8382ae8caf770d6815e9beec98820b33ba112123cf37d06d2e4febe4a24579ce | items/items_src_10240.txt |
| 2c686c0a16e04df33deaac640e9560216694d74c9d5a59ba3cc9b56135ad9bc6 | items/items_wt2_12288.txt (for the 12,288 oracle; not run here) |
| 1138286964dc266af85fcff8d952c550348e8e01be161204d3a8de3bffb06bbf | items/items_src_12288.txt (same) |
| 602be4d1301c01a2ea6d83f82fbabdc3b8f9b011c21be84468791dafb99db420 / e2ab0d946a11eafdaa72dff5253ce72fa4759a947faaa300175ef4a66b3c5e73 | items/items_10240.json / items_12288.json (manifests) |

## Commands and environment

Every GPU process ran under `python3 tools/measuring_lock.py run --`, driven by `q0a_queue.sh`. Each step left one
stamp in `queue.log`: time, git, load average and the binary hashes.

| step | command | environment |
|---|---|---|
| `q0a_queue.sh eq`, specplain | `BIN specplain MODEL l1_specplain_prompts.json 128 3` | served: LO_CACHE_MB 240, DRAFT_TAU 0.4, OMP ACTIVE / 10 |
| `eq`, sessions | `q0a_session.py BIN K 10240 OUT`, K = 3 and 0 | LO_CACHE_MB 0, DRAFT_TAU 0.4, OMP ACTIVE / 10, GATE_DIGEST 1, ROPE_TABLE rope10240 |
| `eq`, ppl | `BIN ppl MODEL models/wikitext2-test.qwen25.i32 20` | LO_CACHE_MB 0, OMP ACTIVE / 10 |
| `dry` | `meas ppllong MODEL items/dry_wt2_1.txt 10240 512` | as the sessions |
| `long C A B`, 6 parts | `meas ppllong MODEL <lines A..B of items_C_10240.txt> 10240 512` | as the sessions |

Then `assemble.py` writes `expected.json`, `ppllong_fp16_w10240.json` and `SHA256SUMS`.

## Equality: pristine (base) vs measurement-only (meas)

Every check is identical:

| check | base | meas |
|---|---|---|
| specplain, 11 prompts x 128, K3, LO 240 | PASS, every case `== plain: yes` | the same output, byte for byte (only the POWER line's binary name differs) |
| session K3, 10,240, LO 0: tokens + cumulative logits fnv64 | 600: 6ebd856757d0efed, 5,000: 9ac1d442f4ab1c3c, 9,900: 9b1aaa01c2ddff11 | identical |
| session K0, same | 600: 1a64cfda124ba4c2, 5,000: 9a42e822a206b6ba, 9,900: aeda64eb164ee388 | identical |
| tokens sha256 (K3 == K0 in both binaries) | 7843819dcd1636fa / 3d294979f35f7a8c / 0167facc35dc4579 | identical |
| device used after load (nvidia-smi) / process / peak (K3) / process at end | 3,568 / 3,558 / 3,572 / 3,562 MiB | identical |
| ppl, 20 chunks, LO 0 (and every per-chunk running value) | 7.4867 (5,100 scored tokens) | identical |

- The after-load figure, 3,568 MiB, reproduces the X5 measurement (3,567.8 MiB at 10,240, LO 0).
- ppllong's own cudaMemGetInfo line gives 3,567.8 MiB after load, and 3,567.8 MiB after every window.

## Baseline outputs (the expected values for later gates)

- **fp16 rollback (I.6).** The session digests and tokens above at 600 / 5,000 / 9,900 (`session_k{3,0}_base.json`),
  and 3,568 MiB after load at 10,240 / LO 0 / 1 slot.
- **Long-context fp16 reference at W = 10,240** (`ppllong_fp16_w10240.json`, in longctx_gate's record format).
  - Setup: 16 windows per corpus, each prefilled to 9,728, its last 512 tokens scored in 32 passes of 16 verify rows.
    The scored tokens sit at positions 9,728-10,239.
  - Mean NLL: **wt2 1.74266, src 0.87792** nats / token. The per-window means are in expected.json.
  - No non-finite logit (ppllong fails the run on one).
  - Window wt2[0] run twice (the dry run and part 1) gives the same NLL and argmax, value for value.
  - Per window: prefill 63-65 s, scoring 16-17 s.
- **ppl, 20 chunks at LO 0:** 7.4867. This is an equality probe, not the 583-chunk gate baseline.

## Deviations from the design, and what is not done

1. **GSM8K.** No new mode was added. bench/baselines/run.py already runs the 7B (engine `carthage-bpts-q25-7b`,
   adapter_bpts: a `carthage-bpts session`).
   - Its cfg env is merged into the base env (run.py: "adds / overrides keys, never drops"), so a KV8V run is
     `'{"env": {"CARTHAGE_BPTS_KV": "kv8v"}}'` (or the env needed).
   - run.json records `carthage_bin_sha256`.
   - The design's `tools/gsm8k_eval.py --bpts` is therefore not needed. gsm8k_eval.py drives carthage-native only.
2. **Long-context reference: W = 10,240, not 12,288.** The design's oracle needs the cap lifted, which is not done in a
   short shared-GPU run. Scored positions are 9,728-10,239, not above 10,240.
   - The 12,288 windows are frozen in `items/` for that run.
   - The run is fp16 with max_len 12,288 at LO 0: ~3,680 MiB after load [calc, design G.2], on an exclusive GPU.
3. **Not run (each longer than a short run):**
   - The 583-chunk ppl baseline: ~10.5 s per chunk at LO 0 [measured], so ~100 min.
   - GSM8K D at LO 0: ~100 min. The existing D runs are at LO 240, and LO changes the numerics (bpts_main.cpp's
     LO comment).
   - The fp16 digests at the cap-dependent sizes, which need the 12,288-capable reference.
4. **Measured VRAM is nvidia-smi, not driver-level.** The design's round-5 #1 driver-level peak (nsys
   --cuda-memory-usage) belongs to Q5, not Q0a.

## Codex review of the harness (codex_q0a.txt), 2026-11-11
5 findings: 4 accepted and fixed in native/bpts_main.cpp (checked strtol arguments, ids in [0, V), trailing junk on a line
refused, a read error fails the run); 1 declined (print NLL with %.17g: the NLL comes from float32 logits, 9 significant
digits carry it, and the frozen reference uses %.9g). The fixed binary `build/carthage-bpts-g208meas2` (sha256 15cd212eb2f924d7892f4164dd8baf8ddb3306973115d18a1fd3e5bc51f5b04b)
reproduces `ppllong_dry.jsonl` byte for byte [measured] and refuses a window with trailing junk, an id outside the vocab
and a negative W. The references above were produced by `carthage-bpts-g208meas` (ed1005fa...); the checks only reject
input, so they stay valid.
