### CHATGPT  ⏱ 145.8s
Final review: Requirement Extractor v3 → v4

Verdict: REVISE. The direction is correct, but I would not ship v3 unchanged. Its biggest weakness is that it measures whether the extractor answered every source unit, not whether it recovered every required behaviour.

Your experiments establish three important facts:

Requirement recovery is a real bottleneck. Human requirement lists raised unstable-task performance from 3–4/10 to 9/10.

Extraction already helps. The v1 full-set results improved from 25–26/32 to 27–28/32, despite imperfect recall.

False requirements are particularly expensive. You have direct evidence of a previously passing task regressing in both rows because the model invented an incorrect requirement.

The priority is therefore not maximum extraction recall. It is high-precision recovery of missing behavioural obligations without introducing plausible but unsupported instructions.

I recommend a fourth version with three defining changes:

The harness owns source selection, unit IDs, provenance, and output structure.

The model extracts behaviours, but the harness does not mistake lexical overlap or source coverage for semantic correctness.

The coder receives a compact requirement checklist, while the later end gate checks each requirement independently rather than accepting a passing shipped test as proof.

A key architectural change: a source sentence is evidence for a requirement, not necessarily one requirement itself. One sentence may contain five obligations; five sentences may repeat the same obligation.

1. Attack on v3
Critical failures

v3 decision

	

Failure mode

	

Replacement




Every unit must be answered

	

Uk: - satisfies coverage even when a requirement was missed

	

Track unit disposition and extracted obligations separately




Broad collection of ordinary comments

	

TODOs, historical notes, speculative descriptions and stale comments become requirements

	

Source trust classes; exclude implementation-state commentary




Split coordinated clauses mechanically

	

Breaks condition–outcome relationships and exception qualifications

	

Split conservatively; keep conditional clauses together




Relevance from lexical overlap

	

Misses renamed functions, helpers, inheritance and indirect requirements

	

Exact-symbol anchors, file proximity, bounded references




Low-overlap lines kept as paraphrases

	

The most dangerous unsupported claims can survive

	

Quarantine low-confidence lines; never silently promote them




Shipped tests as requirement sources

	

Bug-preserving assertions can outrank the task's intended behaviour

	

Test assertions are weak evidence, not authoritative requirements




All behaviours appended as one list

	

Duplicates and weak entries dilute important constraints

	

Compact prioritized requirements, bounded by tokens




Tool-result evidence for every entry

	

A test can pass without exercising its purported requirement

	

Require requirement-specific checks and detect vacuous evidence

The test-source issue is especially dangerous. A shipped test might assert f(0) == 1, while the issue explicitly says this is a bug and requires f(0) == 0. Treating the old assertion as a requirement reproduces the defect.

The proposed CONFLICT marker is useful only as internal metadata. Do not present both conflicting claims to the coder as equally valid.

Published evidence

Your observations are consistent with several independently documented limitations:

Lost in the Middle (Liu et al., TACL 2024) found that models often recover information less reliably when it appears in the middle of long contexts. This supports short, selected source packs and strategically placed requirements—not a specific 14-line limit. 
ACL Anthology

On the Risk of Coding Before Testing (2026) investigates how generated code can bias subsequently generated tests. This supports extracting intended behaviour before exposure to buggy implementation, though it does not directly validate your proposed pipeline. 
arXiv

The Constraint Tax (2026) reports that hard schema constraints improved output validity while reducing answer accuracy in the evaluated small models. This supports constraining the output envelope without assuming that parseability improves semantic correctness. Its tested models are much smaller than your 30B MoE, so the quantitative results do not transfer directly. 
arXiv

None of these papers establishes that your final extractor will outperform v1. Your task-level ablations remain the decisive evidence.

2. Repository selection: what the harness should collect

I would use a bounded, task-anchored source pack, not a scan of every repository document.

Source priority

Priority

	

Source

	

Treatment




P0

	

Current user request / supplied issue acceptance criteria

	

Highest authority




P1

	

Target function docstring and explicit contract comments

	

Primary intended behaviour




P2

	

Relevant README/API documentation sections

	

Contract, unless superseded




P3

	

Directly referenced public API docstrings

	

Additional requirements




P4

	

Relevant examples, doctests

	

Concrete examples, with provenance




P5

	

Shipped test names/assertions

	

Checks or corroboration, not unconditional contract




Excluded

	

Implementation bodies, logs, historical explanations, generated boilerplate

	

Not requirement sources

Signatures are context, not evidence of behaviour beyond explicitly declared interfaces. Even Optional[T], nullable types, and default parameters do not establish a complete runtime contract.

Proposed initial budgets

STARTING LIMITS — TO BE MEASURED, NOT CLAIMED AS OPTIMAL

Source units

32
Hard cap per extraction

Input source pack

~3k
Model tokens, excluding instructions

Coder requirements

14
Initial soft cap

Extractor calls

1–2
Second only for targeted recovery

Selection algorithm:

Include every explicit requirement from the task itself, subject to the context limit. If this alone exceeds the budget, mark overflow rather than quietly discard it.

Identify target files and symbols from exact paths, identifiers, qualified names and recognizable function references in the request.

Include the target docstring and its nearby contract comments in full if possible.

Follow explicit documentation references and, at most, one level of clearly identifiable public API relationships.

Select README sections by headings, exact symbols, path mentions and lexical matches.

Add test examples only when they mention the target symbol or its directly named API.

Deduplicate identical passages while preserving multiple provenance references.

Do not build a true call graph in v4. Reliable cross-language call graphs require real parsers and symbol resolution. Regex-derived call graphs will introduce false edges, particularly in JS/TS, C++, Java and dynamic Python.

For large repositories, stop at the budget and report excluded candidate counts. This is a selection failure, not successful extraction.

For non-English text, retain the original sentences and avoid English-only token filters. Benchmark accuracy separately by language. For generated documentation, source-map to the original document when available; otherwise downgrade its authority.

3. Step A: unit construction

Do not split every sentence aggressively. The unit must preserve the relationship between condition, action, result and exception.

For example:

Source sentence

For empty input return zero, but for negative values raise ValueError and preserve input order otherwise.

Bad decomposition

U1: For empty input return zero

U2: For negative values

U3: Raise ValueError

U4: Preserve input order otherwise

Safer decomposition

U1: For empty input return zero.

U2: For negative values raise ValueError.

U3: Otherwise preserve input order.

The difference matters: detaching an exception type from its triggering condition can create a false requirement.

Mechanical splitter — v4

Use these rules, in order:

Preserve fenced code, inline code, string literals, quoted text and parenthesized expressions as protected spans.

Split explicit list items and bullet boundaries first.

Split ordinary sentences only at terminal punctuation outside protected spans.

Split semicolons only if both sides look independently predicative (both have a verb or recognizable contract pattern).

Do not split on and, or, but, if, when, or unless in v4.

Retain original byte offsets and the full source sentence for every unit.

Preserve heading and symbol scope as metadata, not as extracted behaviour.

Cut the coordinated-clause splitter for now. The model can output multiple behaviours from one unit; there is no requirement that one unit equal one behaviour.

A long multi-condition sentence may yield several entries with the same source ID. That is acceptable.

For comment extraction, use the six-language syntax table, but be conservative:

Language

	

Preferred documentation sources

	

Important pitfalls




Python

	

Module, class and function docstrings

	

Triple-quoted strings are not always docstrings




JS/TS

	

JSDoc and API comments

	

Template literals, regex literals, overloads




Go

	

Declaration doc comments

	

Package comments, generated files




Rust

	

///, //!, doc attributes

	

#[doc = ...], macro expansion




Java

	

Javadoc

	

Annotations, overloads, inherited contracts




C++

	

Doxygen, documentation comments

	

Macros, overloads, declarations vs definitions

A comment-syntax table is sufficient for a conservative extractor, not for reliable whole-repository structural analysis. Without parsers, use declaration adjacency and exact symbol matching only when unambiguous. If association is uncertain, retain the source as unassigned context rather than attaching it to the nearest function.

Use a Markdown parser for headings, lists and fences. Preserve negation, quantifiers, exception names, signs, numeric literals and ordering words exactly.

4. Step B: exact extractor prompt

I would replace the open-ended Uk: prose format with a small tab-separated record protocol.

The harness already knows every unit, so the model should not have to reproduce the unit text or quote it.

Use a deliberately narrow vocabulary of output types:

REQ — an intended required behaviour

NONE — context or a description of the existing fault, without an independently stated desired behaviour

UNCLEAR — a possible requirement whose intended meaning cannot be determined

The distinction between NONE and UNCLEAR is important. A statement such as "the current function returns None" is not a requirement; "should it return None?" is unresolved.

Exact prompt
Plain text

Extract required behavior from the source units.

The code is buggy. Describe intended behavior, not current behavior.

Rules:
1. Read every unit.
2. Handle units in order.
3. Output one REQ for each distinct required behavior.
4. Use multiple REQ lines when one unit requires several behaviors.
5. Include behaviors that may already work.
6. Preserve conditions, values, exceptions, order, and tie rules.
7. Use only facts supported by the unit and its supplied context.
8. Do not invent edge cases or expected results.
9. Do not use implementation code as evidence.
10. For a description of the present bug, output NONE unless it explicitly states the intended result.
11. For context or titles, output NONE.
12. For ambiguous intended behavior, output UNCLEAR.
13. Keep each REQ short. Maximum 24 words.
14. Do not suggest fixes, algorithms, or code changes.

Output exactly these tab-separated records:

UNIT<TAB>ID<TAB>TYPE<TAB>TEXT

TYPE is REQ, NONE, or UNCLEAR.
For NONE, leave TEXT empty.
For UNCLEAR, state the ambiguity.
Use the given unit ID.
Do not output headings, explanations, or markdown.

Examples:

Source:
U1: Empty input returns zero.
U2: Currently negative numbers return zero, which is wrong.
U3: Negative numbers must raise ValueError.
U4: This module processes user input.
U5: Results are sorted ascending; ties retain input order.

Output:
UNIT	U1	REQ	Empty input returns zero.
UNIT	U2	NONE	
UNIT	U3	REQ	Negative numbers raise ValueError.
UNIT	U4	NONE	
UNIT	U5	REQ	Results are sorted ascending.
UNIT	U5	REQ	Equal values retain their input order.

SOURCE UNITS:
{HARNESS_INSERTS_NUMBERED_UNITS}


{HARNESS_INSERTS_NUMBERED_UNITS} is a harness substitution, not a request for the model to discover units.

The prompt intentionally includes no generic edge-case list. Your measurements show that such hints cause the extractor to turn plausible cases, including buggy current behaviour, into supposed requirements.

One qualification: the U2 example does not mean a bug report cannot specify requirements. For example, "currently returns zero, but must raise ValueError" is an explicit requirement and should produce a REQ.

More reliable output variant

If model-runtime grammar constraints are already available and cheap, constrain only the record structure: ID, enum and text boundaries.

Otherwise, a tolerant TSV parser is enough. Accept blank trailing fields, repeated IDs and varying whitespace. Reject unknown IDs and unknown record types.

Do not spend another generation simply fixing malformed output. Parse as much as possible, then use the second generation on missing substance.

5. Step C: what mechanical validation can actually prove

The principal limitation is that a lexical filter cannot establish semantic entailment.

Consider:

Source: Negative inputs raise ValueError.

Generated requirement: Negative inputs return ValueError.

All the important content words overlap, but the requirement is false.

Another example:

Source: Results must not be reordered.

Generated requirement: Results must be reordered.

The lexical similarity is nearly perfect. The semantics are opposite.

Therefore lexical checks should act as anomaly detectors, not truth certificates.

(a) Overlap rule

Use normalized content-token recall:

𝐶
=
∣
𝑇
o
u
t
p
u
t
∩
𝑇
s
o
u
r
c
e
∣
∣
𝑇
o
u
t
p
u
t
∣
C=
∣T
output
	​

∣
∣T
output
	​

∩T
source
	​

∣
	​


Count token occurrences, not merely unique words. Normalize Unicode and case, but retain operators, numeric signs and domain identifiers. Exclude a conservative list of function words, with exceptions for negation and condition markers.

Suggested starting policy:

Result

	

Mechanical action




𝐶
≥
0.65
C≥0.65

	

No lexical anomaly flag




0.35
≤
𝐶
<
0.65
0.35≤C<0.65

	

Mark REVIEW




𝐶
<
0.35
C<0.35

	

Quarantine the line




New numeric literal, exception type or comparator

	

Quarantine unless explicitly supported




Missing or changed negation, condition or quantifier

	

Mark REVIEW or quarantine

These thresholds are untested heuristics, not published or measured operating points. Calibrate against your human labels using a precision–recall curve.

Do not apply the same overlap rule blindly to non-English text, identifiers and symbolic assertions. A faithful paraphrase may have low overlap; an incorrect copy may have perfect overlap.

In the first implementation I would actually disable overlap-based rejection and log the scores only, except for clearly fabricated literals and exact structured mismatches. That avoids accidentally deleting the paraphrases needed to reach your recall target.

(b) Structured literal checks

Mechanically check:

Numeric values, including sign, hexadecimal forms and decimals

Exact quoted string values

Explicit exception names

Literal boolean and null-like values

Named enum values

Comparison operators in structured examples

Ordering direction where unambiguous

A new literal is not always wrong—the model may legitimately convert an expression into its result—but that conversion cannot be trusted without a mechanical evaluator.

For v4, I would avoid evaluating arbitrary expressions. Accept only a tiny safe literal grammar (for example, integers, booleans, literal strings and direct expected equality). Anything more complex stays as source text.

(c) Contradiction detection against tests

Without ASTs, parsers or execution, robust cross-language contradiction detection is not achievable.

Start with exact, restricted patterns:

Plain text
assert f(0) == 1
assertEqual(f(0), 1)
assert_eq!(f(0), 1)

Normalize only clearly recognizable direct-call equality assertions. This can catch some Python, JS/TS, Go, Rust, Java and C++ patterns, but will not reliably parse each language's general assertion syntax.

Compare normalized call, operator and literal expected value. Flag conflicting expected values on matching normalized calls.

Do not attempt general logical inference:

expect(x).toThrow(...)

Go's err != nil checks

Java's assertThrows

C++ exception macros

Property-based tests

Assertions involving helpers or intermediate variables

These are valid tests but exceed the safe scope of a regex-only validator.

Authority rule: If the issue or explicit contract conflicts with a shipped test, the contract wins for extraction. Record that the test may need updating. Do not let stale tests silently overturn the task.

(d) Checks I would keep versus cut

Keep: ID validation, record parsing, source provenance, exact literal anomalies, duplicate detection, extraction completeness metrics.

Keep: Narrow conflicts between identical concrete calls and their expected results.

Cut: General natural-language contradiction classification.

Cut: Automatic rejection from a universal token-overlap threshold.

Cut: Automatic "correctness certification" from quotes or tests.

The mechanical filter should explicitly acknowledge that its accepted records are source-associated, not semantically verified.

6. Step D: exact coder payload

Your human-list result suggests the small model benefits from a concise, externally maintained contract. Preserve that.

I would include a source unit ID, but not the full source sentence, for ordinary requirements.

The ID enables the end gate to locate evidence without wasting the coder's context on repeated prose. Include a short source excerpt only for disputed or ambiguous requirements that are actually surfaced.

Recommended payload
Plain text

REQUIRED BEHAVIOR CHECKLIST

Implement all requirements below, including cases not
covered by the shipped tests. A passing existing test
does not mean the task is complete.

Target: normalize_values

[R01] Empty input returns [].
[R02] Negative inputs raise ValueError.
[R03] Preserve input order for equal values.
[R04] Unknown names raise KeyError.
[R05] Input values are not modified.

Explicit examples:
[E01] normalize_values([]) == []
[E02] normalize_values([-1]) raises ValueError

Before finishing, verify each requirement against
the final code. Report any requirement you could
not verify.

Do not replace explicit requirements with behavior
observed in the original buggy implementation.


The behaviours here are illustrative, not claims about any specific repository.

What should be shown?

Payload choice

	

Recommendation




Behaviour only

	

Good baseline




Behaviour + short stable ID

	

Preferred




Behaviour + full original sentence

	

No, except selected disputes




Behaviour + implementation hint

	

No




Behaviour + runnable source-grounded example

	

Yes, in a separate section




Behaviour + confidence score

	

No; confidence is not calibrated




Behaviour + source category

	

Usually no; keep it server-side

I would avoid the phrase "all of them" from v3. The extractor's 72% stated recall does not justify claiming completeness.

How many lines?

There is no defensible universal point where a small model starts ignoring requirements. Your observation of one ignored line proves noncompliance is possible even with a short list; it does not identify a threshold.

Start with:

14 short behavioural lines as a soft cap.

4 explicit examples as a separate optional budget.

Approximately 350–500 tokens total for the injected checklist.

Do not silently truncate required behaviours to meet 14 lines. Deduplicate and compress first. If the contract still exceeds the budget, mark overflow, preserve the highest-authority explicit requirements, and trigger a second bounded group or an in-session retrieval mechanism. Count omitted requirements in evaluation.

Ordering: function group → explicit requirement priority → source order.

Within a function, put conditions and their outcomes together. Preserve dependencies. Do not automatically put shipped-test failures first; the tests are potentially incomplete or wrong. For a 32k model, keep the checklist near the end of the initial prompt, after repository context if the client permits.

7. Is there a better use of the second generation?

Yes. The strongest candidate is targeted omission recovery, followed by an end-of-session verification gate.

I would not use two independent full-list generations as the default.

Ranked by expected gain

Rankings are engineering predictions for your measured bottleneck, not experimentally established effect sizes.

Rank

	

Intervention

	

Expected value

	

Why




1

	

Extract once, then use the second generation to recover unresolved units and missing obligations

	

High

	

Directly targets your 72% recall problem




2

	

Re-present specific unchecked requirements at the end of the session

	

High

	

Directly targets premature stopping and ignored lines




3

	

Generate concrete source-grounded checks alongside the requirements

	

Medium–high

	

Makes specified examples actionable




4

	

Generate the checklist inside the coding session

	

Uncertain

	

May improve attention, but contaminates extraction with code and consumes client context




5

	

Produce two independent lists and union them

	

Low–medium

	

Likely raises recall and false-positive risk




6

	

Generate tests instead of behavioural requirements

	

Low as a replacement

	

Test code introduces language-specific syntax and potentially incorrect oracles

The first two interventions should be tested separately.

Important: Your setting already has an unmodified client. If a server-held gate can intercept session completion, that is potentially more valuable than spending another 10–20 seconds on an extractor whose output the coder sometimes ignores.

But the gate must not merely ask the model to attest that every line is satisfied.

Targeted second-generation prompt

Use the second call only if there are uncovered, unclear, overflowed or low-confidence source units.

Plain text

Review these source units for missed required behaviors.

The first pass produced the listed requirements.
Find only additional explicit behaviors it missed.

Rules:
1. Do not repeat existing requirements.
2. Do not invent edge cases.
3. Do not use current code behavior as the contract.
4. Preserve conditions, exceptions, values, and ordering.
5. Output REQ only when the source states the behavior.
6. Otherwise output NONE or UNCLEAR.
7. Follow the same tab-separated record format.

SOURCE UNITS:
{SELECTED_UNITS}

ALREADY EXTRACTED:
{EXISTING_REQUIREMENTS}


A critical change from v3: do not re-ask only missing IDs. A unit can be answered yet have three missing behaviours. Select units with weak or suspiciously incomplete extraction too.

Without a semantic judge, heuristics for this include conjunction count, explicit multiple conditions, number of recognizable assertions/examples and whether the model emitted NONE for a unit containing strong contract language.

Do not treat these as proof of omissions.

Evidence for the ranking

The long-context results mentioned earlier support re-presenting important information, but do not establish that a repeated checklist improves coding-agent correctness. That must be measured locally. 
ACL Anthology

Research on specification-based test generation also reports that buggy implementation context can misguide generated tests, supporting your source-isolation decision rather than replacing extraction with unconstrained test generation. 
DOI

The most compelling evidence remains your own result: the human checklist produced near-ceiling performance in the unstable subset. The natural next experiment is to improve checklist fidelity and determine whether late reminders close the remaining compliance gap.

8. FINAL VERSION — implementable specification

Call this v4: Source-Anchored Requirement Ledger.

The design has two distinct phases: immediate extraction and a separately gated coding-session extension.

Phase I — implement today

Freeze evaluation and define cost accounting.

Preserve v1 and the no-extractor baseline. Record exact task IDs, seeds or deterministic settings, model configuration, prompt tokens, generated tokens, elapsed time and final hidden-test outcomes.

Measure: paired task-level pass changes, regressions, wall-clock overhead and total tokens. Do not evaluate only the 10 unstable tasks.

Build a bounded source collector.

Prioritize task text, target docstrings, explicit contracts, relevant README sections and concrete examples. Keep tests separate. Exclude implementation bodies, historical commentary and untrusted generated boilerplate.

Start at 32 units and approximately 3k source tokens. Preserve source offsets and discarded-candidate counts.

Measure: human requirement source coverage before any model call. This is the collector's recall ceiling.

Split conservatively.

Segment headings, bullets and sentences. Preserve condition–outcome pairs. No general and/or/but splitting. Give units stable IDs and source-authority metadata.

Measure: incorrect splits, lost conditions and cases where one required clause was omitted during segmentation.

Generate requirements once.

Use the exact Step B prompt and the REQ/NONE/UNCLEAR record format. Allow multiple REQ lines per source unit. Include signatures only for context.

Measure: stated-requirement recall, false behavioural lines, context-to-requirement conversion errors and malformed records.

Apply conservative mechanical validation.

Reject malformed IDs and unsupported structured literals. Deduplicate equivalent exact or near-exact strings only when their conditions and outcomes match. Quarantine ambiguous or conflicting claims.

Do not reject ordinary paraphrases merely for low lexical overlap.

Measure: false requirements removed, correct requirements removed, and downstream regressions caused by accepted false requirements.

Run one optional omission-recovery generation.

Supply only selected units and their existing extracted requirements. Look for additional explicitly stated behaviours. Do not solicit implied requirements.

Trigger it only when heuristics or unit overflow indicate likely missing obligations; also evaluate a forced-second-pass variant to measure the heuristic's missed opportunities.

Measure: incremental correct requirements, incremental false requirements, pass-rate change and additional seconds.

Assemble the coder payload.

Group by function, use stable requirement IDs, preserve explicit conditions and exception types, and place concrete source-grounded examples separately.

Soft-cap at 14 behavioural lines; log any contract overflow. No unsupported behaviour, implementation advice or invented tests.

Measure: requirement retention after compression, payload tokens and ignored-requirement frequency.

Run paired end-to-end evaluation.

Compare at minimum no extractor, v1, v4 single pass and v4 with omission recovery. Hold all other agent behaviour constant.

Measure: hidden-test pass rate, previously passing-task regression rate, requirement recall and false-line rate, with paired per-task outcomes.

Phase II — server-held completion ledger

Do not make this a prerequisite for the first v4 evaluation. It is a separate intervention and must have its own ablation.

Create a server-side requirement ledger.

Each entry stores an ID, source location, normalized behavioural statement, provenance, optional executable check, status and evidence references.

Suggested status values: UNVERIFIED, VERIFIED, CONFLICT, UNRESOLVED.

A source-grounded example is evidence only when executed against the final code and its actual result matches the expected result.

Intercept completion and identify unchecked obligations.

The gate should evaluate whether evidence is relevant and fresh, not whether the model merely says "verified."

A passing full test suite does not automatically verify every requirement. For non-executable properties, allow explicit inspection evidence, but classify it separately from execution evidence.

Resume with one unverified requirement at a time, preferring requirements with concrete expected outcomes.

Enforce a bounded repair budget.

Allow a fixed number of additional turns or tool calls. Stop on repeated identical failures, no progress or an unresolved specification conflict.

Return unresolved entries transparently. Do not force the agent to invent a fix or fabricate verification merely to satisfy the gate.

Measure: rescued premature stops, additional successful tasks, unnecessary repairs, tool-call count and wall-clock cost.

A ledger entry should look like this
JSON

{
  "id": "R03",
  "symbol": "normalize_values",
  "behavior": "Equal values retain input order.",
  "source_units": ["U07"],
  "authority": "docstring",
  "status": "UNVERIFIED",
  "evidence": [],
  "conflicts": []
}


A line should only become VERIFIED when the evidence actually addresses the obligation. A generic passing test suite is not sufficient for a tie-ordering requirement unless that suite is known to exercise tie ordering.

One unavoidable limitation: without a semantic verifier, arbitrary textual code-inspection evidence cannot be mechanically proven to establish the behaviour. Do not label it as equivalent to a successful requirement-specific execution.

9. Evaluation gates and experiment order

Your proposed evaluation is reasonable, but I would change the decision gates.

T0 — extraction quality

Your original bar of 80% stated recall and at most one false line per task is too permissive as a sufficient release gate.

At most one false line per task allows up to 32 false instructions across your 32-task set. Your experiments already show that a single false line can produce a regression.

Use these initial targets:

Metric

	

Target




Explicit requirement recall

	

≥80%, aspirational ≥90%




Implied requirement recall

	

Report only; not an optimization target yet




False behavioural lines

	

≤0.25 per task on average




Tasks with at least one false line

	

≤10%




Collector source coverage

	

≥95% of relevant explicit requirements




Critical fabricated literal/exception

	

Zero accepted in evaluation




Correct requirements lost by filtering

	

Report individually




Extraction latency

	

Measure p50/p95; target ≤30 s incremental

These are proposed engineering acceptance thresholds, not statistically validated limits. For example, a 10% false-line incidence on a 10-task subset is too few observations to support a reliable population estimate.

Most important metric: distinguish unsupported requirements emitted by the extractor from unsupported requirements actually delivered to the coder. Only the latter can directly cause downstream failures.

T1 — 11 targeted tasks

Run the following paired configurations:

Configuration

	

Purpose




A. No extractor

	

Baseline




B. v1

	

Existing measured approach




C. v4 single pass

	

Test source discipline and decomposition




D. v4 + omission recovery

	

Test incremental recall




E. v4 + completion reminder

	

Test coder compliance

For E, keep the extraction identical to C. Otherwise, you cannot attribute the improvement to the reminder.

Do not interpret one or two extra passes as strong evidence. Eleven tasks are useful for killing a design, not for establishing a small improvement.

T2 — full 32-task set, twice

Compare paired pass/fail outcomes, not just totals. A 28/32 result can conceal different regressions and recoveries from another 28/32 result.

Report:

Net newly passing tasks

Previously passing tasks that regress

Explicit requirements recovered

Correctly extracted but ignored requirements

Requirement hallucinations causing wrong implementation

Incremental wall-clock time per successful task

Use task-level paired bootstrap intervals for differences, with uncertainty interpreted cautiously at 
𝑛
=
32
n=32.

T3 — sealed held-out evaluation

Run once after freezing collector, prompts, thresholds, source budgets and ledger policy.

Do not change thresholds based on the held-out results and then treat the same held-out run as an unbiased final evaluation.

Decision rule

Ship v4 over v1 only if it improves paired downstream outcomes without a material increase in previously passing-task regressions.

Improved extraction recall by itself is insufficient. A 90%-recall extractor that invents behaviour and reduces hidden-test performance is worse than v1.

10. What I would cut

For the implementation you can build today, I would explicitly remove:

Coordinated-clause splitting.

General call-graph construction.

Low-overlap paraphrase rejection.

General contradiction detection against tests.

Automatic promotion of shipped assertions to requirements.

Automatic generation of executable tests not grounded in explicit examples.

Implied-behaviour extraction.

Multiple independently sampled full lists and their union.

Full source sentences repeated in the coder payload.

Requirement confidence scores that have not been calibrated.

I would also defer generic tool-evidence verification until after the extractor's benefit is measured. Start the completion gate with exact runnable examples and targeted checks; then extend it carefully.

Final priority

P0 — Prevent false requirements

Provenance separation, exclusion of buggy implementation evidence, explicit source authority and conservative filtering.

P1 — Recover more stated obligations

Bounded source collection, multi-behaviour extraction per unit and targeted omission recovery.

P2 — Prevent premature completion

Requirement-specific evidence and bounded repair turns, evaluated separately.

Final recommendation: Implement v4 as a high-precision, source-anchored extractor with conservative mechanical validation. Do not spend the first iteration on sophisticated semantic filtering. Your strongest next experiment is whether targeted omission recovery improves over v1 without introducing new false requirements.

Then test the completion gate independently. Your ceiling experiment suggests that supplying correct requirements can solve much of the problem; the remaining question is how reliably the coder acts on each one. The gate addresses that second failure mode, which further extraction alone cannot fix.

_conversation_id: 6b031a76-0ea0-83e9-a562-542e64573dd4_