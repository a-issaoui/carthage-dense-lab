# tools/codex_task.py - Codex as a bounded CPU-only worker (CLAUDE.md 'The engineering workflow')

Goal: delegate a bounded implementation task to Codex in its own git worktree while the orchestrator (Claude) keeps
working; Codex never commits or merges; the orchestrator verifies independently and decides.

Usage: `python3 tools/codex_task.py TASK.json [--dry-run]` -> prints one JSON result; exit 0 iff Codex finished and
reported "completed".

Task (all keys required unless marked):
```
{"task_id": "g192-cache",                        # slug; branch agent/<id>, worktree ~/.cache/carthage-codex/<id>/wt
 "objective": "...",                             # what to do
 "constraints": ["..."],                          # hard rules (e.g. do not change numerics)
 "acceptance_criteria": ["..."],                  # what Codex must check before reporting
 "files_allowed": ["kernels/carthage_qlinear.cu", "tests/"],   # required (fail-closed): paths / dirs Codex may modify
 "base": "HEAD",                                  # optional: the commit to branch from
 "timeout_s": 3600}                               # optional
```
Steps: validate (slug, non-empty lists of strings, no existing branch / worktree) -> `git worktree add -b agent/<id>
~/.cache/carthage-codex/<id>/wt <base OID>` (outside the checkout) -> run `codex exec -C <worktree> --sandbox workspace-write --ignore-user-config -m <model>
-c model_reasoning_effort=high --json --output-schema <schema> -o <result> -` with the prompt on stdin (model and effort
read once from ~/.codex/config.toml so the user's MCP servers / approval settings do not apply; network off by default;
.git read-only in the sandbox so Codex cannot commit) -> collect: Codex's schema report (status, summary, changed_files,
tests_run, known_issues), the JSONL events (turn.completed / turn.failed, usage), `git -C wt status --porcelain` and the
full diff (saved to ~/.cache/carthage-codex/<id>/diff.patch) -> check: every changed path inside files_allowed (else status
"out_of_scope") -> print the result JSON. GPU work is forbidden in the prompt (the GPU belongs to the measuring lock).
The orchestrator then reviews the diff, runs tier1 / tests itself, and commits or discards (`git worktree remove`,
`git branch -D`) - the tool never merges.
