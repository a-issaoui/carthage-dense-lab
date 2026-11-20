# Literature pass 2 (2026-11-20 afternoon). Numbers [reported] unless marked.
## F4 misread requirement
- Pre-code clause checklist (REA-Coder 2604.16198 Qwen3-Coder APPS 16.00->66.67, 16x tokens, public tests; Specine 2509.01313; muFiX 2309.16120) -> candidate R8.
- Properties / expected values predicted without the code, executed by the harness (PGS 2506.18315: valid property 87% vs correct code 63%; Qwen3-30B LiveCodeBench 52.2->65.1) -> candidate R9.
- Masked-clause recovery from the code in a fresh context (REA-Coder stage 2) -> R10. RE2 re-read at the tail (2309.06275) -> R11.
- Negative: self-generated tests after the code (2501.12793, Qwen2.5-Coder-7B declines); voting (2506.11021: residual errors are misreadings).
- Taxonomy: 2607.09510 decisive error at median step 7 of 27; specification neglect 14.9%.
## A-E
- A: hermes-agent dedups identical (name, canonical args) calls in one message, first wins. llama.cpp parallel_tool_calls false = grammar allows one call.
  T0 [measured, mine]: llama.cpp KAT row (n34/qa, 26/32) has 400 calls in 189 tool replies, 140 multi-call: one-call-per-reply is NOT llama.cpp's edge. Dup in reply: llama 1, ours combined_r1 1, t2_free 0; llama nohdr row 35 (22/32).
  Tokens per reply: llama 47,491/219 = 217; ours combined_r1 67,584/265 = 255; t2_free 74,636/245 = 305.
- B: Qwen Code loop-protection: remind at 3 identical consecutive calls, stop at 5; wording "has been called N times in a row with identical arguments, so its result will not change. Use the result you already have, or change the approach."; key on (tool,args,result); exempt after a state-changing call (little-coder). Notice-only guards are ignored (hermes #512).
- C: 2609.35381: naming the callable alternative in the error text 45% -> 84-88% recovery; deleting the unusable step 82%.
- D: two-sided turn wording (continue rule + bounded exits); no ablation found for stop criteria.
- E: official template facts saved at the session scratchpad (not kept); method: golden render token-ID diff against llama.cpp /tokenize.
- Decode penalties: 2607.09791 repetition penalty 1.3 drops schema-valid JSON 97% -> 23%: not pursued.
