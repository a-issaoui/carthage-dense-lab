# Target-greedy causal proposer screen

This directory contains offline data and results for the Phase C
EAGLE-3-style chain proposer. It is not an official EAGLE-3 reproduction.

Only directories ending in `_decode` or `_docsNN` use schema
`carthage.target_greedy_feature_dump.v2`: genuine S=1 target-greedy states whose
tokens are checked against a fresh graph-backed production run. The older
`cal_wt2`, `cal_source`, `eval_wt2`, and `eval_source` directories use the
invalidated S=16 replay prototype and must not be used for acceptance claims.

The measured acceptance result is `results/chain_docs80_v32k_w512_e5.json`.
Its original speed estimate used the then-hidden context-300 profiler default;
`results/chain_docs80_v32k_w512_e5_ctx128_recalc.json` binds the same acceptance
to the corrected measured context-128 verifier cost.
`results/chain_docs80_v32k_w512_e5_per_document.json` records a
saved-checkpoint rerun grouped by held-out document, avoiding a false IID
interpretation of correlated rollout positions. See
`../../../reports/PHASE_C_SPECULATIVE_QTIP_REPORT_20261021.md` for methods,
commands, gates, and interpretation.
