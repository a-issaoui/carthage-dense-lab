# Stage 7: the next dry row on KAT, through the harness's own `--engine kat`

The preflight (this directory, `summary.json`, `findings.json`) ran KAT as `--engine 30b` behind `kat_server.sh`. The
harness now has a first-class KAT engine (N5 G621 a) and the search-arm fixes of G622 a, b, c, so the next dry row
runs with no wrapper and no tracked file changed. Nothing below has run on the GPU yet.

## Before it can start

1. **G621 b, the engine's expert-cache fit.** The server must admit KAT at its default fit under the 3,600 MiB cap. The
   harness sets no `CARTHAGE_EXPERT_GPU_MB` / `CARTHAGE_NE1` and drops any inherited one (`e2e1.KAT_ENV` is the whole
   KAT environment: `CARTHAGE_Q35_LAYOUT=1`, `VRAM_KILL_MB=3600`). On a build without that fix the post-load
   admission refuses, as in `refused_startup.log`: an infrastructure failure, rerun once, then the row is invalid.
2. **G621 c, the server's `--thinking off`.** `config.json` has `server.thinking` = `off`, so the harness passes
   `--thinking off`. `e2e1.start_server` first runs the binary's `--help` and needs an option line starting
   `--thinking` (positive evidence only; its argument parser exits before touching a model or a device), and refuses
   by name otherwise. The build of 2026-11-19 04:22 has no `--help` [measured: it answers `unknown option --help`], so
   today the command below stops there with "has no --thinking flag (...)" and starts nothing: the server change of
   G621 c must add the flag and list it on `--help`. Setting `server.thinking` to `client` instead runs with the
   model's thinking on (Claude Code sends thinking adaptive): not comparable with the llama.cpp reference rows.
3. The build: `build/carthage-server` of the checkout the row runs from (a worktree has none: give the main
   checkout's binary as `E2E1_SERVER`, never a wrapper script, which is refused). Once it answers, its running image
   (`/proc/<pid>/exe`) must be that file by path and bytes, or it is stopped and the row refused. The record names and
   hashes that binary.
4. The host checks of `chain.sh`: at least 19 GiB of available RAM and 20 GB free under /var/tmp.

## The command (from the repository root, under the measuring lock)

    E=research/n5/results/n36/evolve
    P=research/n5/results/n35/e2e_preflight
    V=nohdr,run,short,terse   # the KAT reference rows' variant (n34/qd/e2e2_kat_k6.json), as in the preflight
    python3 tools/measuring_lock.py run -- python3 $E/evolve.py run --arm baseline --engine kat --set dry \
        --variant $V --config $E/config.json --work /var/tmp/carthage-e2e/kat_base_dry --out $P/kat_base_dry.json
    python3 tools/measuring_lock.py run -- python3 $E/evolve.py run --arm evolve --engine kat --set dry \
        --variant $V --config $E/config.json --work /var/tmp/carthage-e2e/kat_search_dry --out $P/kat_search_dry.json
    # CPU only, after both rows: the hidden tests, once per row
    python3 $E/evolve.py score --row /var/tmp/carthage-e2e/kat_base_dry $P/kat_base_dry.json \
        --row /var/tmp/carthage-e2e/kat_search_dry $P/kat_search_dry.json

The work directories must not exist yet. `--set dry` runs dryparity, drynegate and drytriple only (the 32 tasks stay
untouched; the config's `frozen` is false, which `--set dry` allows).

## What the row checks, against the preflight

| Item | Preflight (as `--engine 30b` + wrapper) | Expected with `--engine kat` |
|---|---|---|
| server start | refused at the auto fit; ran on an explicit 1,674 MB budget (fixed KV) | starts at the default fit (G621 b); `manifest.binary` is carthage-server, not the wrapper |
| model identity | the 30B file's hash (wrong file) | `manifest.model.sha256` = `4c4535b4...b8d3b5`, the converter's blob digest of kat-dev.cbin [measured, read from its header], `digest.source` names it; the first row verifies the blob against it once (18.8 GB read, cached as verified), later rows read the cache |
| thinking | on (adaptive -> enable_thinking) | off (`--thinking off`), record `thinking: off` |
| dryparity, search arm | picked c2, which added 21 lines to the shipped test: failed by the scorer | c2 rejected ("test_dryparity_mod.py was edited"), never the final |
| plan turn | 1 of 3 edited the tree and gave no PLAN lines | the client's plan mode with Read only, on a read-only tree: no edit anywhere; `plan_turn.read_only` true; whether KAT then gives PLAN lines is to be seen |
| baseline after a first pass | drytriple: a second session thought for ~400 s and was cut | dryparity (a shipped test): no second session after a pass (`rules.stop_at_first_shipped_pass`); drytriple and drynegate ship no test, so their attempts run as before |

GPU time [estimate, from the preflight's measured 1,612 s chain for probe + baseline + search on the same three
tasks]: about 25 to 35 min for both rows; the stop at the first pass should shorten the baseline. A prediction off by
more than 15% is to be explained before the 32-task row.
