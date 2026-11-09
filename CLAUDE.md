# Carthage: project rules for agents

## Fundamental rule: the model is built side by side with the engine (user, 2026-11-03)
Every change to the engine (kernels, dispatch, memory, scheduling) ships with its model and its trace:
1. **Predict:** before changing code, write the expected effect, labelled [calc]:
   - bytes moved (DRAM / L2 / PCIe), FLOPs, launches and syncs, and the roofline ceiling;
   - VRAM;
   - the numerics tier: byte_identical / reassociation / precision.
2. **Dispatch:** a new or changed kernel-selection condition updates `research/n5/dispatch.json` (entry, numerics class,
   anchors) in the same commit.
   - `tests/test_dispatch_table.py` fails on any unrecorded change.
   - `tests/test_dispatch_kernels.py` checks which kernels actually launch.
3. **Memory:** a new device allocation updates the VRAM model:
   - the 7B: `tools/vram_model_bpts.py`;
   - dense: the post-load admission measures it.
4. **Trace:** measure with nsys / ncu or a paired A/B, and record predicted vs measured, labelled [measured].
5. **Close the loop:** a prediction off by more than 15% is a model bug. Explain it and recalibrate before claiming the
   result.

An optimization is not done without both its prediction and its measurement.

## Every issue is registered (user, 2026-11-03)
Every issue found, however small, goes into `research/n5/FIXES.md` with its planned fix, prediction, tier, gates and
size, in the same commit that records it. That includes findings, silent slow paths, missing tests, harness bugs and doc drift,
and anything to optimise, edit, delete or add later (user, 2026-11-04). Write it down the moment it is found, before
continuing the current task: a note in a log, a commit message or a report does not count.
A row leaves only with its evidence. Reports say plainly what is fixed, planned or open. The cost model and its stages are in
`research/n5/README.md`.

## Decisions, modularity, tracing (user, 2026-11-04)
- **Evidence decides, not the user.** A technical choice is settled by:
  1. a measurement;
  2. failing that, the published literature;
  3. failing that, the AI panel.

  The evidence is recorded with the decision. Nothing technical is parked "awaiting the user". Permissions outside
  the repo and the standing rules below are not technical choices.
- **One algorithm, one implementation.** The engine is built from shared blocks: norm, quantiser, GEMV / GEMM,
  attention, RoPE, argmax / sampling, graph capture, KV layout. Engines, models and paths compose them, and
  dispatch.json selects among them. A second copy of the same math is a register row (FIXES H) with a plan to merge it.
- **Dynamic, never imposed.** Every threshold, tile, part count, chunk, cap, thread count and row limit is one of:
  - derived from the hardware (cudaprops) and the model config through the cost model;
  - measured per GPU and model (hwtune / autotune, with its A/B);
  - a stated correctness bound.

  Anything else is a register row (FIXES H3). The objective is max performance and max quality under the gates. A
  choice that changes numerics depends only on stable inputs (GPU, model, config: recorded), never on transient
  state, so the same host and config give the same tokens.
- **Test and benchmark wisely: combine, never waste (said twice).** Before any GPU run, list every pending question
  that needs the GPU (gates, A/Bs, traces, the noise floor, predictions to check) and fold them into the same queue or
  run. Order steps so the cheap fail-fast checks come first. Never re-measure a result still valid on the same
  binaries. Never stop a queue whose results the next change does not invalidate. CPU tests, builds and reviews run
  while the GPU does accuracy-only work. During timed GPU rows the host stays quiet: no builds, test suites or other
  CPU-heavy work. Each queue logs the load average in its stamps, so a disturbed row is visible (N5 G40).
- **Trace every step and inside it.** Coarse levels are always on:
  - queue step;
  - run (TTFT, tok/s, peak VRAM);
  - per-token split.

  Each has its prediction. A miss drills down a level (layer -> kernel via nsys -> ncu) until the level where it
  starts is found and explained. Traces are kept with the results.

## The AI panel for this project (user, 2026-11-09)
Exactly three providers: `mcp__ai-chat__ask_all_ai` with `providers=["chatgpt", "deepseek", "gemini"]` and
`provider_options={"deepseek": {"reasoning_effort": "high", "web_search": "on"}}` (DeepSeek with DeepThink and search; its
site has no model switch since 2026-11-09). Gemini takes no option: its driver's default is 4 Argon at thinking level Medium (~/Dev/ai-mcp/gemini.py).
ChatGPT: GPT-5.6 Sol, its only model. Never the full ten-provider board. Design questions and plan outlines only, never
secrets or private data.

## The engineering workflow (user, 2026-11-09: 'faster, perfect code, less context, deterministic, a senior team')
Every engine change: design -> review of the plan (the panel, or `codex-review --plan`) -> tests written first ->
implement -> `tools/tier1.py <spec>` (build, lint, the affected tests, the sanitizer smoke and the interleaved timed A/B
in one deterministic run, one JSON verdict) -> an independent Codex review, rounds until clean -> commit.
- Preflight: no GPU run longer than ~10 minutes until its tool passes its unit tests and a dry run on the real inputs.
- Read large files and logs through subagents; keep the main context for decisions. The register: `python3 tools/fixes_index.py [PATTERN]` (one line per row, ~25 KB) and `--row ID` for one row, never the whole 460 KB file.
- Workers: Codex (`codex exec --sandbox workspace-write --output-schema`, the ChatGPT plan) takes bounded CPU-only tasks
  in its own git worktree; its sandbox keeps .git read-only, so the orchestrator verifies and commits. GPU work stays
  serialized through the measuring lock.
- Antigravity (`agy`) is never automated: its FAQ and Terms (section 6) forbid third-party tools driving a consumer login.

## Standing rules (unchanged)
- Exact greedy decoding.
- No training.
- Numerics changes only through their tier's gates.
- GPU work is serialized through `tools/measuring_lock.py` and the research queues.
  A queue script creates its results directory and writes its own logs; a chain never redirects into a directory
  the queue creates (N5 E2: queue 03 did not start).
- Codex review on non-trivial changes: each change as soon as it is written, and always before the validation queue
  (an idle GPU for a review costs less than a redo; 2026-11-04: a review during queue 14 forced queue 15).
- Decode is held to an 85-90% bandwidth floor on every model and context (FIXES D12, ROADMAP section 0).
- The full suite on the exact tree before a merge.
- **One active branch** at a time, cut from master and merged by PR when its gates pass. Afterwards the branch is
  deleted locally and on GitHub. Any other branch found is a finding.
- Label every number measured / calculated / estimate.
