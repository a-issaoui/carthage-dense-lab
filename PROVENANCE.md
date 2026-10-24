# Source provenance

The standalone W4A8 engine was copied from the read-only Carthage production
tree at `/home/anarchy/Dev/gpu` on 2026-10-19.

- Production Git commit: `4aaea771d3366907cb60cf1dce81a3c0c7827627`
- Production description at import: `carthage-gtx1650-v1-1190-g4aaea771-dirty`
- Imported execution path: native dense runtime, C ABI, W4/W8 DP4A kernels,
  attention/norm/fusion kernels, model converter, GPTQ tools, and correctness
  tests.
- Deliberately excluded: model weights, compiled artifacts, historical result
  archives, server/RAG code, BPTS, and the local W3 research implementation.

The source repository was read only during this import. Local changes from this
point belong to this standalone repository.

## Standalone changes

- Replaced the production monorepo Makefile with a dense-runtime-only build.
- Added standalone documentation, dependency metadata, and source-boundary
  tests.
- Added `kernels/carthage_norm.cu` to the `carthage_qlinear` Python extension.
  The monorepo `setup.py` omitted it, which left `launch_rms_norm` undefined in
  a clean standalone import. The native executable already linked this kernel.
- Imported the production versions of `tools/make_tiny.py`,
  `tools/make_oracle.py`, and `tools/serving_env.py` after the full standalone
  suite exposed them as undeclared test/runtime dependencies. They were copied
  read-only from the same production tree and then made standalone-safe (the
  oracle generator has deterministic built-in prompts when the monorepo's
  WikiText file is absent).
- Added stage-by-stage FP16 and activation-quantization tracing, deterministic
  trace comparison, hardened CBIN semantic validation, checked profiling/dump
  I/O, and a debug-launch native binary. These are local audit additions and
  are not claimed to match the production tree byte-for-byte.

All 82 copied source/configuration files other than this explicit `setup.py`
link fix matched their production counterparts byte for byte at verification.
