# T2 literature read-out: code evolution loop and discovery system (2026-11-18)

Scope: primary sources read through isearch. Every number below is [measured] by the cited source unless marked
otherwise. "Abstract only" means the full text was not read. [unverified] marks a claim not confirmed in a primary source.
"Equal-compute control" asks whether the gain was compared against a simpler baseline at the same budget.

## 1. Evolutionary program search

| Source | Year | URL | Evaluator | Measured result | Equal-compute control | Relevance |
|---|---|---|---|---|---|---|
| FunSearch (Romera-Paredes et al., Nature) | 2023 | https://www.nature.com/articles/s41586-023-06924-6 | Automatic `evaluate` function on a set of inputs; wrong or timed-out programs discarded | Cap set n=8 of size 512; capacity lower bound 2.2202; better online bin-packing heuristics. About 10^6 LLM samples per run, 15 samplers + 150 CPU evaluators, several runs needed. Model: Codey (PaLM 2 family), chosen for speed over quality; results "not too sensitive" to the LLM. Only one short function inside a fixed skeleton is evolved. Islands; the worst half is wiped periodically and reseeded from the best; clusters by score signature inside an island | Partial: ablations in Methods/Supplement, not read. Per-run success rate [unverified] | Shows the pattern works with a modest model when evaluation is fast and exact; the sample count (10^6) is out of reach for us (30 tok/s) |
| AlphaEvolve (Novikov et al.) | 2025 | https://arxiv.org/abs/2506.13131 | Automatic, user-written; evaluation cascade (cheap stages first); LLM feedback only for properties hard to code (e.g. simplicity) | 4x4 complex matrix multiplication in 48 multiplications; over 50 math problems: about 75% matched the best known, about 20% improved; scheduling heuristic recovering 0.7% of fleet compute; kernel tiling heuristic, 23% average kernel speedup. "Thousands of LLM samples suffice" versus millions for FunSearch; whole files, any language; Gemini Flash + Pro ensemble; MAP-Elites + islands. The 32% FlashAttention figure is [unverified] | Yes, internal only: ablations (no evolution, no context, no meta-prompt, no full-file, small LLM only) each lose significantly on 2 tasks, 3 seeds | Its authors state it benefits from frontier models, unlike FunSearch; evaluation cascade is the design to copy |
| Zhang et al., "Understanding the importance of evolutionary search in automated heuristic design with LLMs" (PPSN) | 2024 | https://arxiv.org/abs/2407.10873 | Automatic objective on 4 heuristic-design problems (admissible set, online bin packing, TSP, ...) | FunSearch, EoH, ReEvo and a plain (1+1) loop; 9 LLMs, 5 runs, 10,000 evaluations each. LLM sampling without search is insufficient even at 10,000 queries; CodeLlama-7B with (1+1) search beats standalone GPT-4 / Claude 3 Opus; larger or code-tuned LLMs are not reliably better; no method is consistently best and (1+1) is competitive | Yes | The strongest evidence for our case: a small local model plus search plus an automatic evaluator works, and elaborate island designs are not clearly needed |
| ShinkaEvolve | 2025 | https://arxiv.org/abs/2509.19349 | Automatic numerical objective | New circle-packing best with 150 evaluations; agent scaffolds in 75 generations; a MoE load-balancing loss in 30 iterations. Frontier API ensembles with bandit model selection and novelty rejection. Stated limit: needs a well-defined numerical objective and a human task specification | Partial (versus other frameworks) | Sample-efficient design, open source; no small or local model results |
| OpenEvolve (README) | 2025 | https://github.com/algorithmicsuperintelligence/openevolve | Automatic, user-written | MAP-Elites + islands, any OpenAI-compatible endpoint (so a local model can be used), seeded. Claims of 2-3x Metal kernel speedups and circle packing n=26 in about 460 generations are self-reported [unverified]. No primary-source numbers with a small local model were found | No | The usable open implementation; its behaviour with a ~35B local model is unmeasured in the literature |
| "Let the Barbarians In" (ADRS, systems performance research) | 2025 | https://arxiv.org/abs/2512.14806 | Automatic, mostly simulators | OpenEvolve, ShinkaEvolve and GEPA at default settings, capped at 100 iterations, GPT-5 and Gemini 3 Pro, 3 repeats: OpenEvolve best in 9 of 20 cases, ShinkaEvolve 8, GEPA 6. Most case studies took a few hours and tens of dollars. Solutions matched or beat published human designs in several cases. Stated lessons: "generated solutions are only as strong as their evaluators"; feedback granularity must not induce overfitting; faithful cheap simulators are the hard part | Yes between frameworks (equal iterations); no versus plain repeated prompting | Systems heuristics at 100 iterations is our scale; frontier models only |
| "Even with AI, Bijection Discovery is Still Hard" | 2025 | https://arxiv.org/abs/2511.20987 | Automatic | OpenEvolve on research-level combinatorial bijections: novel ones remain hard, a human in the loop was required | No | Caution on open-ended mathematical discovery |
| Record-Remix-Replay (GPU kernel optimisation) | 2026 | https://arxiv.org/abs/2604.11109 | Automatic: recorded kernel inputs replayed, post-execution device state compared for correctness, time measured | LLM evolutionary search plus Bayesian optimisation over source, passes and launch parameters. The stated bottleneck of LLM evolution on GPU kernels is evaluation cost and timing noise (reruns needed). Record-replay makes it nearly an order of magnitude faster than OpenEvolve and gives better speedups. Uses gpt-5 / gpt-5-mini | Yes versus OpenEvolve and versus Bayesian optimisation alone | Direct precedent for the "own engine kernel" domain: isolate the kernel, replay recorded inputs, compare output state |
| CacheCraft (KV-cache eviction policies by program evolution) | 2026 | https://arxiv.org/abs/2608.14555 | Automatic (trace-driven), abstract only | Evolved eviction policies; details unread [unverified] | Unknown | Precedent for evolving an inference-engine policy against traces |

## 2. Execution-based selection and repair

| Source | Year | URL | Evaluator | Measured result | Equal-compute control | Relevance |
|---|---|---|---|---|---|---|
| AlphaCode (Li et al.) | 2022 | https://arxiv.org/abs/2203.07814 | Example tests filter, then clustering by behaviour on model-generated inputs; hidden tests score | CodeContests validation, solve rate with 10 submissions from 1k / 10k / 100k / 1M samples: 41B model 16.9 / 23.9 / 28.2 / 31.8%; with clustering 21.0 / 26.2 / 31.8 / 34.2%. Example tests remove about 99% of samples; about 10% of problems have no sample passing them. Solve rate is log-linear in samples. Diversity came from two languages, randomised tags and ratings in the prompt, and high temperature | No | Each 10x in samples buys only a few points; prompt metadata is a diversity source that needs no sampling |
| CodeT (Chen et al.) | 2022 | https://arxiv.org/abs/2207.10397 | Model-written tests, dual execution agreement | HumanEval pass@1: code-davinci-002 47.0 -> 65.8; cushman 33.5 -> 44.5; davinci-001 39.0 -> 50.2. 100 code samples and 100 test samples per problem. Weaker models write less accurate and more "toxic" tests (pass a wrong solution, fail the right one) and gain less | No | Model-written tests help as an agreement signal, less so with weaker models |
| MBR-exec (Shi et al.) | 2022 | https://arxiv.org/abs/2204.11454 | Agreement of execution results on a few inputs; abstract only | Beats selection methods that do not execute | No | Agreement on outputs needs no test oracle |
| LEVER (Ni et al.) | 2023 | https://arxiv.org/abs/2302.08468 | Trained verifier over execution results; abstract only | +4.6 to +10.9 points with code-davinci-002 | No | Needs training; out of scope |
| Self-Debugging (Chen et al.) | 2023 | https://arxiv.org/abs/2304.05128 | Unit tests where available; abstract only | +2-3% without tests (Spider), up to +12% with unit tests; "match or outperform" baselines generating over 10x candidates | Partial, as claimed in the abstract | Repair is worth most when real test feedback exists |
| Reflexion (Shinn et al.) | 2023 | https://arxiv.org/abs/2303.11366 | Self-written tests drive the loop; hidden tests score | HumanEval pass@1 91% versus 80% for GPT-4. Self-written tests passed wrong solutions in 1.4% of HumanEval cases and 16.3% on MBPP, where Reflexion fell below the baseline | No | A self-test false-pass rate of 16% is enough to erase the gain |
| Olausson et al., "Is Self-Repair a Silver Bullet for Code Generation?" (ICLR) | 2024 | https://arxiv.org/abs/2306.09896 | Oracle unit tests | Equal token budget. GPT-4 on APPS: 10 initial programs with 1 repair each = 1.05x the no-repair baseline; 2 initial with 10 repairs each = 0.97x. Largest gains: Code Llama 13B on HumanEval up to 10%, GPT-4 on APPS up to 8%, GPT-3.5 up to 3%. The limit is feedback quality: a stronger model's or a human's diagnosis helps much more | Yes | Breadth first, at most one repair round; repair only with concrete execution feedback |
| B4 (Chen et al.) | 2024 | https://arxiv.org/abs/2409.08692 | Model-written ("plausible") tests; abstract only | Existing selection heuristics on plausible tests are limited; up to 50% relative gain over the strongest heuristic | No | Selection with unreliable tests is itself an open problem |
| S* (Li et al.) | 2025 | https://arxiv.org/abs/2502.14382 | Execution on adaptively generated distinguishing inputs; abstract only | A 3B model with S* beats GPT-4o-mini; GPT-4o-mini with S* beats o1-preview by 3.7% on LiveCodeBench | No | Small models gain the most from execution-grounded selection |
| Large Language Monkeys (Brown et al.) | 2024 | https://arxiv.org/abs/2407.21787 | Benchmark tests (oracle coverage) | SWE-bench Lite, DeepSeek-Coder-V2: 15.9% with 1 sample -> 56% with 250 (coverage, i.e. an oracle picks). Five samples of the cheaper model beat one sample of GPT-4o or Claude 3.5 Sonnet at under a third of the cost. Without an automatic verifier, voting and reward models plateau at a few hundred samples. 11.3% of SWE-bench Lite problems have flaky tests | Yes (cost-matched across models) | Coverage grows with samples; the selector decides how much is realised; flaky tests must be found first |

## 3. Agentic software engineering

| Source | Year | URL | Evaluator | Measured result | Equal-compute control | Relevance |
|---|---|---|---|---|---|---|
| Agentless (Xia et al.) | 2024 | https://arxiv.org/abs/2407.01489 | Existing regression tests, then model-written reproduction tests, then majority vote | SWE-bench Lite 96 of 300 (32.0%) at 0.70 USD per issue; 40 patches per issue (1 greedy + 9 sampled for each of 4 location sets). Greedy only: 80. Selection: majority vote 77 -> + regression tests 81 -> + reproduction tests 96; oracle over all patches 126. Gains flatten near 40 samples | Partial (same pipeline, varying selection and sample count) | Our closest analogue: +20% relative over greedy from candidates plus test selection, with 24% of the oracle still unrealised |
| CodeMonkeys (Ehrlich et al.) | 2025 | https://arxiv.org/abs/2501.14723 | Model-written tests vote, then a model picks among the top 3 | SWE-bench Verified, 10 candidates per issue: oracle 69.8%, random pick 45.8%, selected 57.4%. Model selection without the test filter is worse than test voting alone. About 2300 USD in total | Partial | Selection recovers about half of the gap between random and oracle |
| SWE-Search (Antoniades et al.) | 2024 | https://arxiv.org/abs/2410.20285 | LLM value function (73% accurate) and LLM debate discriminator (84%) | 23% relative improvement over the base agent across 5 models including Qwen2.5-72B and Llama-3.1-70B; up to 100 search iterations | No | Tree search helps open models too, but the budget is not matched and the evaluator is an LLM |
| Trae Agent | 2025 | https://arxiv.org/abs/2507.23370 | Deduplication and regression tests prune, then a selector agent | With 10 candidates the oracle is 20.8% above the average single candidate; pruning by regression tests adds 3.7-3.9% to LLM-judge selectors; 5.8-14.6% over four selection baselines. The 75.2% SWE-bench Verified headline is from the abstract | No | Regression-test pruning before any model judgment is consistently positive |
| "Wisdom and Delusion of LLM Ensembles" | 2025 | https://arxiv.org/abs/2510.21513 | Benchmark tests; abstract only | Ensemble oracle up to 83% above the best single model; consensus voting falls into a "popularity trap"; diversity-based selection realises up to 95% of the potential, even with two models | No | Majority voting among similar candidates selects the common mistake |

## 4. Diversity and idea generation

| Source | Year | URL | Evaluator | Measured result | Equal-compute control | Relevance |
|---|---|---|---|---|---|---|
| PlanSearch (Wang et al.) | 2024 | https://arxiv.org/abs/2409.03733 | Hidden tests; diversity scored by an LLM judge | Observations -> combinations of observations -> plan -> pseudocode -> code. LiveCodeBench, Claude 3.5 Sonnet: pass@200 77.0% versus 60.6% for repeated sampling (pass@1 41.4%). pass@1 can be slightly lower than the baseline. Given a plan, the solve rate polarises towards 0% or 100%: the idea explains most of the variance. All runs at temperature 0.9 | No: matched per attempt, not per token | Idea-level diversity gives distinct solutions; the method was not tested under greedy decoding [unverified for our setting] |
| Si et al., "Can LLMs Generate Novel Research Ideas?" | 2024 | https://arxiv.org/abs/2409.04109 | Over 100 human experts, blind | LLM ideas rated more novel (p<0.05) and slightly less feasible. Of 4000 generated ideas about 200 were unique (5%). The best LLM judge agreed with humans 53.3% (humans with each other 56.1%) | n/a | Idea generation saturates quickly; LLM judges are near chance |
| Si et al., "The Ideation-Execution Gap" | 2025 | https://arxiv.org/abs/2506.20803 | 43 experts executing the ideas, over 100 h each | After execution, scores of LLM ideas dropped significantly more than human ideas on every metric; rankings flipped | n/a | An idea's rating before execution does not predict its result |
| Beel et al., evaluation of The AI Scientist | 2025 | https://arxiv.org/abs/2502.14297 | Human audit | Novelty checks poor (a known technique labelled novel); 42% of experiments failed on coding errors | n/a | LLM novelty self-assessment is unreliable |
| Gupta and Pruthi (ACL) | 2025 | https://arxiv.org/abs/2502.16487 | 13 human experts | 24% of 50 LLM research documents were plagiarised or heavily borrowed; automatic detectors inadequate | n/a | "Novel" output may be recall |
| "LLMs can Realize Combinatorial Creativity" | 2024 | https://arxiv.org/abs/2412.14141 | Text similarity to later real papers (OAG-Bench); abstract only | +7-10% similarity over baselines | No | Not validated by an executed, non-LLM evaluator. No conceptual-blending pipeline with such validation was found |

## What this implies

1. **Expected gain for the coding loop: about +10% to +25% relative over the single greedy answer, if selection uses real
   tests** [estimate from measured results]. Agentless: 80 -> 96 of 300 (+20%). CodeMonkeys: 45.8% random -> 57.4%
   selected, oracle 69.8%. Expect to realise about half of what the candidates contain. None of these used a ~35B local
   model under greedy decoding, so the figure is an extrapolation.
2. **The selector, not the generator, sets the ceiling.** Coverage keeps rising with candidates (15.9% -> 56% at 250,
   oracle), but without an executable check voting plateaus, and consensus picks the common mistake. Spend effort on
   the checks before spending tokens on candidates.
3. **At equal budget, breadth beats deep repair.** Olausson: 10 programs with 1 repair each gave 1.05x, 2 programs with
   10 repairs each gave 0.97x. Plan: several candidates, at most one repair round, and only when there is a concrete
   compiler or test failure to feed back.
4. **Best diversification under greedy decoding: vary the idea, not the wording** [estimate; no source tested greedy].
   PlanSearch shows the plan determines the outcome and that distinct plans give distinct programs; AlphaCode used
   prompt metadata (language, tags) for diversity. So: generate a short list of observations, form explicit distinct
   approaches from their combinations, and write one candidate per approach. Check that candidates really differ
   (by behaviour on inputs, not by text) and drop duplicates.
5. **Model-written tests are a vote, never an oracle.** Reflexion: self-tests passed wrong code in 16.3% of MBPP cases
   and the method fell below its baseline. CodeT: weaker models write worse tests. Order of trust: compiler and linter,
   then existing regression tests, then a model-written reproduction test that must fail on the original tree, then
   agreement between candidates' outputs.
6. **Check the test suite for flakiness before trusting it.** 11.3% of SWE-bench Lite problems had flaky tests. Run
   the visible tests twice on the unmodified tree and exclude unstable ones.
7. **Candidate counts: 4 to 10 per task for the loop.** Agentless flattened near 40; CodeMonkeys and Trae used 10;
   AlphaCode gained only a few points per 10x. At 30 tok/s, 5 candidates of about 1,000 tokens cost about 3 minutes per
   task [calc], 40 would cost over 20 minutes for little more.
8. **For discovery, budget hundreds to low thousands of evaluations, and start with the simplest loop.** A 7B local
   model with a plain (1+1) loop beat standalone GPT-4 at 10,000 evaluations, and no elaborate method was consistently
   better (Zhang et al.). ShinkaEvolve and the systems case studies worked at 100-150 evaluations, but with frontier
   models. FunSearch's 10^6 samples is out of reach: at 30 tok/s and about 300 tokens per candidate, 1,000 candidates
   take about 3 hours of generation [calc].
9. **Evaluation must be cheap, deterministic and hard to game.** AlphaEvolve's cascade (cheap checks first), the
   systems paper's "only as strong as their evaluators", and the GPU-kernel work's finding that evaluation cost and
   timing noise are the bottleneck all point the same way. Keep a held-out evaluation set the loop never sees.
10. **No LLM as judge of novelty or idea quality.** LLM judges agreed with experts 53% of the time, 95% of generated
    ideas were duplicates, 24% of "novel" documents were borrowed, and ratings before execution did not survive
    execution. I found no combinatorial-creativity pipeline validated by an executed, non-LLM evaluator.
11. **Ranked first domains for the discovery system** (by evaluator strength on one laptop CPU + 4 GB GPU):
    1. *Engine heuristics and policies scored on recorded traces, on the CPU* (expert-cache eviction, scheduling,
       dispatch thresholds). Deterministic, seconds per evaluation, no GPU contention with the generating model, and
       a win is directly useful. Precedents: the systems case studies and the cache-eviction work. Weakness: a trace
       simulator has to be built and shown to predict the real engine.
    2. *A classic heuristic-design benchmark* (online bin packing, as in FunSearch and Zhang et al.). The evaluator is
       exact and takes seconds, and published small-model baselines exist, so it calibrates the loop itself. Weakness:
       no value to the project beyond calibration.
    3. *A GPU kernel or heuristic of our own engine under the existing correctness gates and a timing benchmark.*
       Honest judgment: highest value and it has precedent (AlphaEvolve's kernel heuristic, the record-replay kernel
       work), but it is the weakest evaluator of the three today. Timing on a 4 GB laptop GPU is noisy and needs
       repeats; the generating model occupies the same GPU, so generation and timing cannot overlap; a build plus the
       gates costs minutes per candidate, which limits a run to tens or low hundreds of candidates; and published
       successes used frontier models. It becomes viable once a single kernel can be replayed in isolation on recorded
       inputs with a byte-compare, as the record-replay work does.
12. **Run the calibration domain first, then the trace domain, and put the kernel domain behind a replay harness.**
    What is still unmeasured anywhere in the literature I read: OpenEvolve-style search with a ~35B local model, and
    plan-level diversification under greedy decoding. Both need our own A/B against the single-greedy baseline at
    equal token budget.
