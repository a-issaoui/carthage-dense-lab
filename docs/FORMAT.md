# The .cbin model format (version 1)

The file the native runtime loads (`native/engine_load.cu`), written by `tools/convert.py` and the quantisation tools.
This page states what a reader may rely on and what the loader refuses; `tests/test_loader_fuzz.py` (ROADMAP V3)
checks the refusals by mutating the production artifact.

## Layout

| Bytes | Content |
| --- | --- |
| 0-7 | magic `CBIN0001` |
| 8-15 | header length `L`, uint64 little-endian |
| 16 .. 16+L | UTF-8 JSON header |
| .. next multiple of 256 | zero padding |
| rest | the blob region: tensors, each at a 256-byte-aligned offset |

All multi-byte values in the header prefix and the blob are little-endian. `L` must be at most the file size minus 16.

## Header

```
{"format": 1, "source": "...", "config": {...},
 "linears": {name: {"bits", "group", "n", "k", "has_offsets", "has_bias"}},
 "tensors": {name: {"offset", "nbytes", "dtype", "shape"}},
 "blob_sha256": "<64 hex>", "requires": [],      (both optional)
 ...optional provenance blocks (ir, recipe_*), ignored by the runtime}
```

- **`format`**: required, the number 1. Any other value or a missing field is refused. A layout change bumps it,
  so an old reader refuses a new file instead of misreading it.
- **`config`**: model geometry and architecture options. The loader requires positive integer dimensions,
  `hidden` and `intermediate` multiples of 64, `heads % kv_heads == 0`, a supported `head_dim` (32, 64, 96, 128,
  160, 192 or 256), a supported `model_type`, and finite float options. When `windows` is present it has one entry per layer. `moe_layers`, `bos_token_id` and `eos_token_ids` are
  for the Python side and are only compared, never used as an index.
- **`blob_sha256`** (optional): the SHA-256, lowercase hex, of every byte from the start of the blob region to the end
  of the file. The loader checks only its form (a malformed value is refused); `carthage-native verify FILE` (no GPU,
  no Python) and `python3 tools/cbin_checksum.py verify FILE` recompute it: exit 0 match, 1 mismatch, 2 absent. It is
  not checked on the serving start path (hashing a 0.6B file takes about a second). Every writer seals its output
  with `tools/cbin_checksum.py`'s `seal()`, which recomputes it from the bytes on disk, so a header copied from a base
  file never carries the base's checksum. Files written before this field existed have none and are reported
  unverified, not rejected.
- **`requires`** (optional): a list of named features a reader must implement to read the file correctly. A reader
  refuses by name every listed entry it does not implement (`unsupported required feature 'x'`); an empty list or no
  key loads. The engine implements `f32_norms` (fp32 RMSNorm gains, router and gate rows and RoPE tables: all of the
  file's, or none) and nothing else beyond the baseline this page describes. A writer that adds a feature an old reader would
  silently misread lists it here; a feature an old reader can ignore goes in an optional key, which readers ignore.
- **`tensors`**: `offset` is relative to the start of the blob region.
- **`linears`**: one entry per quantised matrix (`n` outputs, `k` inputs). Its tensors are
  `{name}.qweight`, `.scales`, and optionally `.offsets`, `.bias` and (W5 / W6) `.qhigh`.

## Rules the loader enforces

| Rule | Refusal |
| --- | --- |
| magic, header length within the file, blob region within the file | `not a .cbin v1 file`, `truncated .cbin header / file` |
| every tensor inside the blob, offset 256-byte aligned | `lies outside the file`, `not 256-byte aligned` |
| dtype is one of `f16`, `f32`, `i32`, `u8`, `i8` | `unsupported dtype` |
| shape is a non-empty list of positive integers whose product times the dtype size equals `nbytes` | `shape x dtype is not nbytes` |
| no two tensors overlap | `tensors overlap` |
| linear: bits 4, 5, 6 or 8; group a positive multiple of 64 dividing `k`; W4 / W5 / W6 `n % 4 == 0`; qhigh present exactly for W5 / W6 | per-linear messages |
| linear tensor sizes: qweight `k / 8 * n * bits` bytes (W5 / W6 store 4 bits there plus qhigh), scales and offsets `k / group * n * 2`, bias `n * 2` | `bytes, expected` |
| linear tensor dtypes: qweight and qhigh `i32`, scales, offsets and bias `f16` | `dtype must be` |
| every model matrix has the shape the config implies (q / k / v / o / gate / up / down, embed, lm_head) | `shape NxK, expected` |
| norms and RoPE tables present with the config's sizes and dtype | `missing or invalid size/dtype` |
| MoE / MLA / router tensors consistent with the config (frozen paths) | per-feature messages |

The JSON reader (`native/json.h`) caps nesting at 64, rejects duplicate keys and malformed `\u` escapes, and reads
integers exactly (a 1.5 or a value outside int range is an error, not a truncation).

## Golden file and compatibility tests

`tests/golden/v1/qwen3-tiny.cbin` (310 KB) is a tiny seeded Qwen3-style model (vocab 512, hidden 128, 2 layers,
head_dim 64; random weights) written by `tools/make_golden.py` through `tools/convert.py` (W4 g64, W8 V) and
`tools/make_hb_cbin.py` (W6 tied head, the qhigh layout). `expected.json` records the file's SHA-256 and what the
native reader computes on it (llscore lines with logits digests, 16 greedy steps for 4 users with the logits digest)
under the defaults, the recommended launch flags and the INT8-V cache, per GPU architecture. `tests/test_format_golden.py`
checks that

- today's reader reproduces those outputs bit-exactly on the committed file (old file, new reader);
- today's writers rebuild the committed bytes exactly (a writer change that alters format-1 bytes fails here: bump the
  format or re-record with a written reason);
- the checksum tools agree and catch one changed bit; an unknown optional key is ignored; `requires` entries and a
  malformed checksum are refused.

A new format revision adds `tests/golden/v2/` and keeps v1, so the v2 reader is still tested on v1 files. The outputs
are recorded on the GTX 1650 (sm_75); another architecture needs its own recorded row (ROADMAP H).
