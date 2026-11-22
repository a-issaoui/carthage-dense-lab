### DEEPSEEK  ⏱ 96.2s  ⚙ reasoning_effort=high, web_search=on
Summary judgement

Your v1 result is already in line with the published evidence: a pre-session requirement list is a real lever, especially for a weaker model. The problem is not the idea; it is that v1's list is a free-generation artefact with no separation between what the source says, what the model infers, and what the model invents. v2's quote grounding is the right direction, but as you have observed, substring grounding alone is necessary and not sufficient: it catches some fabrications but not misinterpretation, paraphrase, or current-behaviour-as-requirement. The stronger design is to make the harness—not the model—own decomposition, coverage, and the distinction between "stated", "test-derived", and "hypothesis". Below I answer each question concretely, with what is known and what I would change.-
10
-
11
-

1. Is quote-grounding with a mechanical substring check the right precision mechanism?

Partly. It is a useful floor, not a sufficient filter. Published pipelines that use quote grounding report high verbatim-substring rates—90–93% in a large trait-extraction pipeline—but the same work explicitly separates quote exists from quote supports the value: substring verification grounds hop 2 (is the evidence quote in the substrate?) but not hop 3 (does the quote actually entail the extracted claim?). The gtrex/citation-gate literature says the same thing: "grounding is necessary, not sufficient"; a two-stage pattern is a verbatim gate over a normalised form, followed by a semantic support check for quotes that pass. Your observation that the model attached a real quote to the current buggy behaviour is exactly the failure this literature predicts: a quote can be real and still be evidence for the wrong proposition.-
10
-
11
-

What breaks mechanical substring grounding, in your setting:

Paraphrase and split sentences. The source says "returns an empty list when the input is empty"; the model writes "empty input → []" with a quote that is not contiguous. A strict substring check drops a correct line; a lenient one admits paraphrase and loses the precision guarantee. The citation-matching literature grades matches rather than answering yes/no—exact contiguous, interleaved, partial token order—precisely because contiguous matching is too brittle.-
190

Doctest and example blocks. A docstring may contain >>> f([]) []. That is a specification-by-example, but it is not a sentence. A substring gate either accepts the whole example as one quote or rejects it because the model normalises it. You need a separate example extraction path, not a prose-quote path.

Tables in READMEs. A table row is a set of cells, not a sentence. A line like "negative → raises ValueError" may be a correct reading of a table but not a substring of any single source sentence. Substring grounding will drop it unless the harness reconstructs a row-to-prose representation.

Current-code-as-requirement. You already saw this when code was allowed as a source. Even with code excluded, a comment like # TODO: this is wrong or # current behaviour: returns None can be quoted and turned into a requirement. The quote exists; the proposition is "the code does X", not "the code must do X". This is the same pathology the Defects4J work measures: conditioning on buggy code raises misguided tests from 16.46 to 137.69 and cuts bug-revealing tests roughly threefold.-
221

A stronger still-mechanical check. Use a two-gate pipeline and keep both gates mechanical:

Normalised verbatim gate. Normalise case, smart quotes, dashes, and whitespace, then require the quote to be a contiguous substring of the prose source. This is the gate used by citation checkers. If it fails, do not immediately drop the line: route it to a "paraphrase" bin.

Token-containment / ordered-overlap gate for the paraphrase bin. Require that a high fraction of content tokens in the model's line appear in the source in order, with a bounded edit distance. This is the "interleaved / partial" grading used in quote-matching systems. It is still mechanical and cheap. Lines that pass gate 1 or gate 2 are marked grounded; the rest are marked ungrounded.-
190

Source-type tagging. Every grounded line carries the kind of source span it came from: docstring-prose, comment-prose, readme-prose, test-name, error-string, type-signature. This is not semantic judgement; it is metadata. It lets you mechanically forbid code and current-behaviour spans from entering the requirement list.

Contradiction check against shipped tests. If a candidate line contradicts the shipped test's assertions, flag it mechanically by symbol matching (function name, exception type, expected value). Do not let the extractor's line silently override a test. This is a cheap harness-side sanity check, not an LLM judge.

What you should not do is add an LLM judge to decide whether a quote supports a line. That reintroduces the very model you are trying to constrain, and the published evidence says the support step is where these pipelines fail. Keep the support check mechanical or defer it to the session (the coder can be asked to run a one-line experiment against a hypothesis, with the tool result as evidence).-
10

2. How to raise recall from 72% without re-admitting invention

The 72% recall is the central number. The published work most relevant here is REA-Coder, which forces the model to build a question–answer checklist from the problem statement using 13 requirement dimensions before writing code, and reports large gains on weaker models (Qwen3-Coder 9.67% → 52% on xCodeEval). The important design lesson is not the model prompt; it is that the checklist is structured by dimensions (edge cases, invariants, global constraints, etc.) rather than free-form lines. A free-form "list up to 14 behaviours" prompt has no coverage guarantee. A dimension grid does.-
85

What the evidence supports, in order of strength:

(a) Harness-side sentence and clause decomposition, then one focused question per unit — strongest recall lever. The atomic-claim literature uses rule-based sentence splitting plus compound-sentence decomposition as the deterministic primary extractor, with the LLM used only for augmentation or fallback. The same pattern appears in formal-spec inference from tests: the LLM is given a constrained observation (interface, inputs, outputs) rather than the whole repository. For your setting: split docstrings, comments, and README prose into sentences mechanically; split coordinated clauses ("returns X and raises Y on Z") into separate units; then ask the model one question per unit—"what behaviour does this sentence require?"—with the quote already supplied by the harness. This flips the direction of grounding: the model no longer chooses what to quote; it must answer for a unit that already exists. False lines become harder because there is a fixed source sentence behind every output, and missing lines become measurable because every source unit must be answered.-
18
-
93

(b) Coverage check: every source sentence must be cited by at least one line, or re-ask for that sentence. This is the natural complement to (a). It is mechanical: maintain a set of source-unit IDs, require the model to output the ID for each behaviour, and compute coverage. Units with no citation are re-asked with a focused prompt. This is directly analogous to the exposure audit and recoverability checks in SLUMP, which verify that scored components are recoverable from the visible interaction. The recall improvement is bounded by whether the source units actually contain the requirements; it will not recover implied requirements (see Q3), but it will recover stated ones reliably.-
167

(c) Multiple complementary prompts merged by union + grounding. This is cheap and has indirect support: REA-Coder's 13 dimensions are effectively complementary prompts, and the ablation shows removing dimensions (e.g. "Purpose") drops performance by over 12%. The risk is that union of free generations re-admits invention. The mitigation is that every prompt in the union must output a source quote (or a source-unit ID), and the merge is union of grounded lines only. You can also use N different prompts under greedy decoding as your "sample N lists": vary the dimension emphasis (edge cases first vs. types/exceptions first vs. ordering/ties first) rather than sampling the same prompt.-
85

(d) "Every function" coverage via signatures. For multi-function tasks, a signature list is a mechanical source of function-level coverage. The backfilled-spec literature explicitly names method signatures and test scenarios as sources for extracting behaviours. Use the signature list as a checklist: every function must have at least one behaviour line, or the harness re-asks for that function.-
32

What not to do. Do not rely on a single free-form prompt with a hint list of edge cases. Your observation that the hint list caused the model to write the current buggy behaviour as a requirement is exactly the failure mode: a hint list is a retrieval cue, not a constraint, and it can cue the model to assert what the code currently does. If you use hints, attach them to source units ("for this sentence, consider whether it states an empty-input case") rather than as a global word list.-
221

Published systems that do this. REA-Coder (question checklist, pre-generation); SLUMP/ProjectGuard (external semantic and structural project state maintained across the session); the atomic-claim extractors used in fact verification (deterministic sentence split + compound decomposition, LLM fallback). The evidence for a pure "coverage re-ask" loop in code generation is thinner; it is an extrapolation from these systems, but it is a low-cost, mechanical extrapolation.-
18
-
85
-
167

3. Can implied requirements be recovered without inventing wrong ones?

Not reliably from prose alone. You can recover candidates mechanically from artefacts that encode behaviour, and you must mark them as hypotheses, not facts. The published work is clear on both sides.

Sources that actually encode implied behaviour:

Shipped tests. Tests are executable specifications of at least the cases they cover. The formal-spec-from-tests work shows that LLMs can infer candidate specifications from test code and dynamic traces alone, observing only interface, inputs, and outputs, with bounded model checking as a local validator. In your setting you cannot run code during extraction, but you can read tests mechanically: extract test function names, assertions, expected exception types, and literal expected values. Those are behavioural facts, not prose.-
92
-
93

Type signatures. Parameter and return types constrain the contract (e.g. Iterable[T] -> list[tuple] implies a one-pass iterator is acceptable and the output is a list of tuples). The backfilled-spec work treats signatures as a source of functional requirements.-
32

Call sites. Call sites show how the function is used, which is weaker than a contract but often reveals iterator-vs-list assumptions. Mechanical extraction of argument shapes (literal list, generator expression, variable) is possible without a full type system.

Doctest examples. These are input–output pairs stated in the documentation. They are not prose requirements, but they are mechanical evidence. Extract them as a separate example category.

Error-message strings. A literal error message in the code or tests can state an exception type or a condition, but it can also state the current (buggy) message. Treat it as test-derived only if it appears in a test assertion, never from the implementation.

The critical distinction. The evidence says conditioning on buggy code causes the model to assert the bug. So implied requirements must never be extracted from the implementation body. A model-written behavioural docstring with the code removed recovers part of the gap—misguided tests fall from 137.69 to 113.00 and effective tests rise from 104.15 to 186.77—but it is still well short of the correct-code baseline (16.46 misguided, 304.08 effective). That is the ceiling for this technique: partial recovery, not full recovery.-
221

What to give the coder. Give implied requirements as experiments, not as facts. For example: HYPOTHESIS: f accepts a one-pass iterator. CHECK: call f(iter([1,2])) and record whether it returns [(1,2)] or consumes it. The session has Bash; the coder can run the experiment and the tool result becomes evidence. This matches the planned ledger/end-gate design: an implied entry should not be a requirement until it has tool-result evidence. It also avoids the most harmful failure: an invented implied line that the coder follows into a wrong implementation.

What is not recoverable mechanically. Semantic intent that is not encoded in a test, signature, call site, or example (e.g. "the result should be stable across runs"). Do not pretend to recover it. Mark it UNVERIFIED — no mechanical source and either omit it or present it as a question to be resolved during the session. The SLUMP result is relevant here: specification that is not written down is exactly what long-horizon agents lose. If it is not in an artefact, a pre-session extractor cannot ground it.-
167

4. Format: behaviours, quoted sentences, executable checks, or questions?

The published evidence favours a structured checklist of short, single-action items for small models, and executable checks for verification. The small-model prompting literature is blunt: a 30B-class model "executes checklists reliably; it plans multi-step strategies unreliably"; it fails by weighting all prompt content equally, so short imperatives and one idea per line are load-bearing. Format-level contracts—an evidence column that forces a tool call per claim—are followed more reliably than "please verify" instructions.-
210

Concretely, for your coder:

Give behaviours, not quoted source sentences, as the primary list. A quoted docstring sentence is often long, compound, and passive; it is exactly the kind of prose that a small model weights diffusely. A behaviour line should be a short imperative or a declarative check: empty input -> return []; unknown name -> raise KeyError; ties -> preserve input order. The quote is provenance metadata, not the payload. The payload must be short enough for a small model to act on.

Attach executable checks where the source gives a value. Doctest examples and literal expected values should become one-line checks the coder must run: assert f([]) == []. The test-driven literature supports this: TDFlow frames repair as a test-resolution task and gets 88.8% on SWE-bench Lite with human-written tests, with the primary bottleneck being reproduction-test generation. SpecGuardBench, however, warns that agents tend to write checks that mirror the reference implementation rather than the specification, and fewer than 63% of tasks get a faithful harness. So executable checks are powerful but must be derived from the specification side (quotes, tests, examples), not from the current code.-
124
-
171

Use questions only in the extraction phase, not the implementation phase. Questions are a good way to force the extractor model to commit to an interpretation (REA-Coder's question checklist), but a question in the coder's prompt is an invitation to deliberate, which a small model does poorly. Convert answers to behaviours before the session.-
85

What is least harmful when wrong. A wrong behaviour line is harmful because the coder follows it (you observed this). A wrong quoted sentence is less harmful if the coder treats it as evidence to check rather than a command, but a small model may still follow it. A wrong executable check is the least harmful if it is clearly marked CANDIDATE CHECK — verify against specification before trusting: a failing check is a signal to investigate, not a mandate to change code. The safest format for anything uncertain is a hypothesis with a check, not a flat requirement.

Recommended payload shape: each entry has behaviour (short), source_kind (docstring / readme / test / signature / comment), quote (provenance), confidence (stated / test-derived / hypothesis), and optionally check (one-line assertion). The coder sees the behaviour and the check; the provenance stays in the ledger. This follows the registry-bound pattern: typed schema + per-row evidence quote + confidence label, with low-confidence rows dropped.-
10

5. Generalising across languages: language-agnostic prose/code separation

A small table of comment syntaxes plus tree-sitter is the sane answer. A fully language-agnostic parser is not realistic at this budget. The evidence from tooling is that tree-sitter grammars surface comments as comment nodes across languages, and docstrings as string expressions that can be identified by structural position (module, class, function scope) rather than by text. A tree-sitter query can extract comment nodes and docstring nodes for Python, JS/TS, Go, Rust, Java, and C++ with a modest per-language query set. This is exactly what comment-extraction tools do: collect comment nodes across supported grammars, distinguish doc comments from ordinary comments, and treat Python docstrings as expression_statement strings.-
59
-
61
-
62

What tree-sitter does not solve: Markdown READMEs, issue text, test names, and error strings. Those are not code-grammar problems. For READMEs, a Markdown parser plus a sentence splitter is enough; the prose/code boundary in a README is fenced code blocks and inline code, which are mechanically detectable. For test names, a lightweight per-language regex over the test framework's naming convention is sufficient; it does not require a full parser. For error strings, extract string literals only from test files, never from implementation files.

Recommended pipeline:

Tree-sitter (or a small per-language query table) for comment and docstring nodes. Six languages is a small table: #, //, /* */, ///, /** */, """...""". This is not a per-task hack; it is a per-language syntax fact, and it is stable.

Markdown parser for READMEs, with fenced-code and inline-code exclusion.

Sentence splitter over the extracted prose. This is language-dependent at the margins (abbreviations, decimal points), but a conservative splitter with a small abbreviation list is adequate. The atomic-claim work uses rule-based sentence splitting as the deterministic primary step precisely because it is cheap and predictable.-
18

Source-kind tagging so that every span carries docstring, comment, readme, test-name, or error-string.

Do not attempt a language-agnostic "prose vs code" classifier trained on text. It will be less predictable than a grammar query and harder to audit. The tree-sitter route is also what production tools use for exactly this separation.-
57

6. Output-format robustness for a small model: constrained decoding vs tolerant parser

Use grammar-constrained decoding for the structural envelope, and a tolerant parser for the semantics inside each field. Do not expect constrained decoding to fix content errors. The controlled benchmark evidence is unambiguous: constrained decoding eliminates structural failures (schema validity rises from 78.6–92.9% to 100% across five small models), but content accuracy reveals a persistent semantic gap, and constrained decoding "does not reliably improve semantic accuracy and may even degrade performance for smaller models or complex grammars". The reach of constrained decoding ends exactly where schema conformance ends.-
134
-
140

What this means for your extractor:

Constrain the envelope: a JSON array of objects with fields behaviour, source_kind, quote, confidence. This eliminates the format drift you observed (numbered or not, 2 or 3 fields, ellipses). The structural failure disappears.

Do not constrain the quote field to a closed vocabulary or a regex that forces a full sentence. That would make paraphrase impossible and push the model toward verbatim copies, which you already observed is a problem. Let the quote field be free text; the mechanical gate checks it afterwards.

Constrain confidence to an enum (stated, test-derived, hypothesis). This is a bounded choice, which the small-model prompting guidance recommends: "bounded choices only".-
210

Keep a tolerant parser as a fallback for the semantic content. If the model produces a behaviour line that is slightly ungrammatical, do not reject it at decode time; normalise it afterwards. The expensive failure is not malformed JSON, it is a well-formed but wrong line.

A concrete grammar design: use a JSON schema with behaviour (string, min length 1), source_kind (enum), quote (string, min length 1), confidence (enum), and optional check (string). This gives you structural validity without constraining the content. The grammar can also enforce one object per source unit if you pass unit IDs; that is a structural constraint that directly supports the coverage check from Q2.

What grammar will not fix: the model writing the current buggy behaviour as a requirement with a real quote. That is a semantic error, and the evidence says constrained decoding is CD-resistant for exactly this class of failure. It must be caught by source-kind tagging and the contradiction check, not by the grammar.-
140

7. What I would change first, in priority order (roughly one day)

Priority 1 — Add source-kind tagging and a hard prohibition on code/current-behaviour spans. This is the smallest change with the largest precision gain. Every grounded line carries docstring-prose, comment-prose, readme-prose, test-name, error-string, or type-signature. Mechanically reject implementation-code, comment-that-describes-current-behaviour (e.g. a comment containing "currently", "for now", "TODO"), and error-string-from-implementation. This directly addresses the failure you observed and is supported by the Defects4J result that buggy code steers the model into asserting the bug. Effort: a few hours. Risk: low. Expected gain: removes the most harmful false lines.-
221

Priority 2 — Replace the free-form "write 14 lines" prompt with harness-side sentence decomposition plus one focused question per unit, and a coverage re-ask. This is the main recall lever. The atomic-claim literature supports deterministic sentence split as the primary extractor, and REA-Coder's dimension checklist is evidence that structured coverage beats free-form generation. Effort: most of the day. Risk: medium (the sentence splitter will have edge cases). Expected gain: raises stated-requirement recall above 72%, and makes missing lines measurable.-
18
-
85

Priority 3 — Switch the output envelope to grammar-constrained JSON, with source_kind and confidence enums. This is cheap and removes the format drift you are currently fighting. The constrained-decoding literature says it will not fix semantics, but it will make the structural pipeline deterministic. Effort: 1–2 hours if your server supports it. Risk: low. Expected gain: eliminates malformed output and makes the mechanical gates simpler.-
140

Priority 4 — Add a mechanical cross-check against shipped tests: flag contradictions, do not silently override. If a behaviour line contradicts a test assertion (same function, different expected value or exception), mark it CONFLICT — test says X, extractor says Y and let the coder resolve it during the session. This is a cheap harness-side check and prevents the extractor from erasing a passing test. Effort: 1–2 hours. Risk: low. Expected gain: avoids a class of regressions like the one you observed.

Priority 5 — Add implied-requirement extraction only as hypotheses, with a mandatory check field. Extract from signatures, call sites, and test assertions, mark confidence: hypothesis, and require a one-line experiment. Do not put hypotheses into the coder's list as flat requirements. The evidence says implied recovery is partial at best, so do not let it dominate the list. Effort: 1–2 hours. Risk: medium (hypotheses can mislead if not clearly marked). Expected gain: recovers a fraction of the 1-of-8 implied requirements without the invention penalty.-
221

What published systems do this, and what they measured:

REA-Coder — pre-generation question–answer checklist across 13 requirement dimensions; Qwen3-Coder 9.67% → 52% Pass@1 on xCodeEval, 26–30% average improvement on CodeContests. Directly supports the structured-checklist approach.-
85

Requirements-first SRS prompting — seven LLMs; generated SRS treated as an execution checklist; improves robustness, maintainability, usability, explainability, and reduces hallucinations. Supports the "list as checklist" format.-
142

SLUMP / ProjectGuard — specification disclosed progressively across a long session; single-shot control outperforms emergent specification on 16/20 papers; ProjectGuard maintains external semantic and structural state and recovers 90% of the aggregate faithfulness gap. Supports the planned external ledger and end gate.-
167

TDFlow — test-driven workflow; 88.8% SWE-bench Lite with human tests; primary bottleneck is reproduction-test generation. Supports test-derived checks, but warns that test generation is the hard part.-
124

SpecGuardBench — agents construct faithful validation harnesses for <63% of tasks; they tend to mirror the reference implementation rather than the specification. A warning that test-derived checks must be grounded in the specification side, not the implementation.-
171

Defects4J spec-from-buggy-code study — conditioning on buggy code raises misguided tests from 16.46 to 137.69 and cuts effective tests from 304.08 to 104.15; a model-written docstring recovers part but not all of the gap. Direct evidence for excluding code from requirement extraction.-
221

Constrained-decoding benchmarks (StructureBench, Chavan et al.) — CD eliminates structural failures but leaves a scale-dependent semantic gap and may degrade on small models/complex grammars. Direct evidence for using CD only on the envelope.-
134
-
140

The one thing I would not do in one day: add an LLM judge to decide whether a quote supports a line. It reintroduces the model as the arbiter of its own extraction, and the evidence says the support step is where grounded pipelines fail. Keep the gates mechanical; defer semantic resolution to the session, where the coder has tools and tool results can become evidence.-
10

_conversation_id: 26421102-a716-4e95-b90f-1adecd66825e_