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
 ...optional provenance blocks (ir, recipe_*), ignored by the runtime}
```

- **`format`**: required, the number 1. Any other value or a missing field is refused. A layout change bumps it,
  so an old reader refuses a new file instead of misreading it.
- **`config`**: model geometry and architecture options. The loader requires positive integer dimensions,
  `hidden` and `intermediate` multiples of 64, `heads % kv_heads == 0`, a supported `head_dim` (32, 64, 96, 128,
  160, 192 or 256), a supported `model_type`, and finite float options. When `windows` is present it has one entry per layer. `moe_layers`, `bos_token_id` and `eos_token_ids` are
  for the Python side and are only compared, never used as an index.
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

## Not in version 1 (ROADMAP V3, open)

- **Payload checksum**: nothing detects a weight byte that changed inside a well-formed file. Planned: a
  `"blob_sha256"` header field checked at load time (or by a separate verify command, so the multi-second hash is off
  the serving start path).
- **Mandatory-feature list**: features are inferred from the config and tensor names. Planned: a `"requires"` list
  the reader checks against what it implements, so an unknown feature is refused by name.
- **Golden files and compatibility tests**: a small committed file per format revision, with old-reader / new-writer
  tests. The fuzzer covers corruption, not compatibility.
