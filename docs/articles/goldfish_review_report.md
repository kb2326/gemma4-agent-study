# Review closed after round 3 (owner decision, 2026-11-23)

The owner chose not to run further rounds. All round-3 fixes were applied as **Draft 4** (final). Status: halted
after 3 rounds, not formally converged (rounds need two consecutive clean results). Open items: none known; every
Blocker and Major from rounds 1-3 was fixed or contested with a cited record. Findings shrank each round
(round 1: 9 Blockers, 14 Majors; round 2: 2 Blockers, 12 Majors; round 3: 1 contested Blocker, about 10 Majors,
mostly precision). Before publishing: fill the links, remove the internal note, run `tools/check_public.py`.

---

# Goldfish Annotated Review Report — Round 3 (Draft 3)

**Reviewers:** comprehension, style, zoom_out (all completed). Round 1-2 fixes held. **Result: not clean** (1 Blocker,
contested; about 10 distinct Majors). Fewer and smaller findings than round 2; most are precision and missing steps.

## Blocker
### [R3-1] [`zoom_out`; `comprehension` raised it as a Major] — "a 10-point gain would be missed about two times in three" untraceable
*   ***AI Suggestion:*** CONTEST (traceability) + small fix (clarity)
*   ***Justification:*** Plan lines 137-138 (amendment A2): "with one 30-task run, only effects of about +10 pp or more are detectable, and then only about a third of the time." The style reviewer confirmed this trace. Clarity fix from comprehension: add why a real 3-bug gain is often missed (noise scatters the observed net below 3).

## Majors (all PROPOSE FIX)
- **R3-2 Speed check on training bugs** [all three]: it was designed that way (design 6.2a: a safety gate before the solves test); the broken set did not cause it. Rewrite; keep the broken set in Limits only.
- **R3-3 Intro overstates "picking, not reaching"; "finding" means two things** [all three]: hedge ("seems to be"); use one fixed pair: "can sometimes write a correct fix" vs "can tell which fix is correct"; say best-of-N was never tested.
- **R3-4 "No bigger model to learn from" vs the 2,000-transcript team** [zoom_out, style]: "no bigger Gemma model; an outside teacher would have meant sending competition data to an outside service, which the hosts had not cleared".
- **R3-5 Keep rule missing** [zoom_out]: add "a change could also be kept if it removed the specific failure it targeted without losing solves".
- **R3-6 "Safer and faster"** [zoom_out, style]: the longer clock made each bug slower; say "removed specific failures and a slowdown, without a measurable gain in bugs fixed".
- **R3-7 Leaderboard context attribution** [style, comprehension]: attribute to public re-runs of a public notebook's setup (knowledge wrap §5); "probably mostly luck"; "my scores".
- **R3-8 Two "58"s** [comprehension]: say at first mention the 58 leftover practice bugs are a different set, and point to Limits.
- **R3-9 "Never one paired test"** [comprehension]: the real caveats are stacking, selection on the same 30 bugs, and single runs; say those instead.
- **R3-10 Warning logic** [comprehension]: the warning shows only in the last 10 calls; with 100 calls the clock ran out first.
- **R3-11 Fine-tuning means learning from transcripts; loops after budget; one attempt per bug** [comprehension]: one sentence each (harness stop checks run only on plain-text replies, so S1 kept re-submitting; one attempt is how the harness grades, with the 12-hour budget).

## Nits (cheap ones fixed)
"effective" back in (with the model card source); "a word or part of a word" for tokens; "held-out" only;
"attempts" for the 103 S1 transcripts; 240 s per command; "failed and never edited"; ratio stated as 53% vs about
15%; "any simple search method"; "no measurable difference (3 vs 5)"; "Google's training recipe" vs "sampling
settings"; strengths sentence split; "did not train on" (masked, not skipped); drop "actually"/"far too"; thinking-off
forum topic 760014 added to sources; "models under 10 billion parameters"; "passed its pre-registered tests";
"open-weight"; define kit and serving software; why E11 was tried; "first write was a scratch file"; tool-error
totals over 8 bugs; the other team's 114 is its own task set; SWE-bench Verified described and not compared directly;
only change 1 checked on held-out bugs. Crash wording: held-out crash counts are not recorded, so say "0 in the next
two practice runs" (plan lines 195, 227). Untested alternative cause (thinking text in the loss) added; the format
check's three renderer fixes mentioned.

---

# Goldfish Annotated Review Report — Round 2 (Draft 2)

**Reviewers:** comprehension, style, zoom_out (all completed). Reading list now also has the S1v2 design doc and
`docs/articles/sources.md`. **Round 1 fixes held:** no reviewer re-raised a round-1 finding as unfixed.
**Result:** not clean (2 Blockers from style; zoom_out and comprehension found none). Merged: 2 Blockers, 12 Majors,
about 15 Nits. Suggestions: 1 CONTEST (partial), 13 PROPOSE FIX, cheap Nits fixed, 0 ESCALATE.

## Blockers

### [R2-1] [`style`; also `zoom_out` M1, `comprehension` M7] - Blocker — "practice scores run about 3× the leaderboard, which fits the hidden bugs being harder"
*   ***AI Suggestion:*** CONTEST (the number) + PROPOSE FIX (the explanation)
*   ***Justification:*** "About 3×" is in the record (plan line 279: "Practice overestimates the leaderboard about 3x", for the baseline's 11-12/30 vs 0.12), so it is traceable. But the explanation is one of several: practice bugs were pre-filtered to fair ones, and the settings were tuned on them.
*   ***Proposed Edit:*** "Practice scores ran about 3 times the leaderboard. Possible reasons: the practice bugs were pre-checked to run fairly, the settings were tuned on them, and the leaderboard bugs may be harder." Limits section: the final big-model setup was chosen on the same 30 bugs it scored 16 on; "the leaderboard bugs may differ".

### [R2-2] [`style`; also `comprehension` nit] - Blocker — "about 4 billion effective" not traceable
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:*** drop "effective" ("about 4 billion"), and add Google's Gemma 4 model card as a source in `sources.md`.

## Majors (all PROPOSE FIX)

- **R2-3 Selection and power limits** [zoom_out]: Limits: the final setup was chosen and scored on the same 30 bugs (no held-out check of the final config); a 30-bug run misses even a 10-point gain about two times in three.
- **R2-4 Leaderboard context** [zoom_out]: the most-run public setup averages 0.17 over 10 draws, and the 0.22 tie is mostly luck (knowledge wrap §5); our 0.13-0.18 sits at that real average.
- **R2-5 "Telling it the right files … barely improved"** [zoom_out, style]: "no measurable difference (13-14 of 30 vs 13)".
- **R2-6 Stacked gain vs the noise rule** [all three]: explain that 11-12 → 16 compares single runs on different days, never one paired test, so it stays provisional.
- **R2-7 10.2 vs 12.4 s per step** [style]: say part of the gap is run-to-run variation; only the 14% generation slowdown was measured directly.
- **R2-8 Tokens, context window, thinking budget undefined** [style, comprehension]: one sentence in the setup.
- **R2-9 Adapter checks opaque; "layers" wrong** [all three]: "258 adapted weight blocks"; "shifted the model's word choices about 180 times more than random run-to-run variation".
- **R2-10 One word for LoRA** [style]: use "adapter", defined once as the LoRA; three adapters were trained in total.
- **R2-11 "Run" means two things** [style]: "attempt" for one bug, "run" for a 30-bug experiment.
- **R2-12 Where the bug sets come from** [comprehension]: one sentence on the 129 public practice bugs split 30 / 41 / 58; rename the broken set "the 58 leftover practice bugs".
- **R2-13 72-84% wording; "other teams reported the same outcome"** [comprehension, zoom_out, style]: "72 to 84% of its 'ready' verdicts were wrong"; "Other teams also found no gain from fine-tuning, even with far more data".
- **R2-14 "Every verdict comes with a mechanism"** [style]: "Each verdict is checked against the transcripts" (the S1v2 cause is unknown).

## Nits (cheap ones fixed)
Crashes "1 and 4 per run → 0, and none on 41 held-out bugs"; "most likely the longer clock"; why 28 calls helps (the
harness warns only with ≥ 20 calls); "20 held-out tasks where it wrote a scratch file"; S1 data = 103 public 31B runs
from a community kit on unrelated projects; why the speed check used training bugs (the fresh set was broken);
"two strengths" explained; "didn't train on turns whose tool call failed"; drop "falling training loss" or define it;
"usually wrote the wrong fix"; own test passed, hidden tests failed; drop the restated-symptom cause; name SWE-bench
Verified and the ~20% bar; one sentence on why the big model wasn't fine-tuned; "within 1%" once; shorter title with
a subtitle; "fine-tuning on matched data" instead of "done properly"; mention S4 (Google's sampling, tied); "no later
change beat either one". DECLINE: show a McNemar result (the noise rule is what the article reports; the test is
named for credibility).

**Records (outside the target):** plan duplicate correction removed (done). `docs/knowledge-wrap.md` still says
"6 failures" (plan's exact column: 10 of 25) and "include_thoughts false turns thinking off" (plan: thoughts kept per
step, stripped from history). Fix both.

---

# Goldfish Annotated Review Report — Round 1

**Target:** `docs/articles/medium-draft.md` (full file)
**Reviewers:** comprehension, style, zoom_out (all completed). **Standard:** `docs/articles/article-standard.md`.
**Reading list given to reviewers:** `docs/knowledge-wrap.md`, the experiment plan.

Findings from the three reviewers are deduplicated below (the reviewer list shows who raised each).
Totals: 9 Blockers, 14 Majors, 6 Nits after merging. Suggestions: 21 PROPOSE FIX, 2 ESCALATE, 0 CONTEST, 2 DECLINE.

## ESCALATE (the facts exist, but outside the files the reviewers were given)

### [Issue 1] [`zoom_out`, `style`, `comprehension`] - Severity: Blocker
*   **Affected Scope:** Lines 97-98 (S1v2 paragraph)
*   **Discrepancy Description:** "within 1% of the real input length" and "about ₹217 (under $3)" are untraceable; the knowledge wrap gives only a ₹300-1,000 estimate.
*   **Rationale:** Standard §2: untraceable numbers are blockers.
*   ***AI Suggestion:*** ESCALATE
*   ***Justification:*** Both are recorded in `docs/superpowers/specs/2026-11-15-s1v2-lora-design.md` (gate D1: rendered prompt within 1% of the trace's prompt tokens; "Training result ... cost ₹217"), which was not in the reading list. No change to the article; add that file to the reading list for round 2.
*   ***Proposed Edit:*** none (reading-list change only).

### [Issue 2] [all three] - Severity: Blocker
*   **Affected Scope:** Lines 110-113, 122-123, 126-127 (other teams, the 0.29 score, 13 vs 26, 72-84%)
*   **Discrepancy Description:** Other-team figures not in the records: 2,000 transcripts; 1,800+ trials and the quote; 0.29 was a scoring bug; 13 per run / 26 across five tries; checker agents wrong 72-84% of the time.
*   **Rationale:** Untraceable; and the standard requires others' results to be attributed.
*   ***AI Suggestion:*** ESCALATE + small fix
*   ***Justification:*** All six come from public Kaggle forum posts read on 2026-11-21 (topics 751596, 760014, 760126). They are real but were never written into the records. Fix: add a `docs/articles/sources.md` with each claim, its forum link and quote (also useful to readers), attribute each in the text ("one team reported…") with a link, and add the sources file to round 2's reading list. Drop the two that have no source at all ("most teams use the largest model", "small enough for a laptop").
*   ***Proposed Edit:*** attribution phrasing + links in lines 110-113, 122-127; delete the two unsourced phrases at lines 31-32.

## PROPOSE FIX — Blockers

### [Issue 3] [`zoom_out`] - Severity: Blocker
*   **Affected Scope:** Lines 104-105, 139-140 (S1v2 "learned the big model's pace"; lesson 4)
*   **Discrepancy Description:** The adapter wrote ~933-941 output tokens per step; the 31B teacher writes ~254-341 (plan E8 study, E10); plain E4B 478-512. The student wrote ~3× more than the teacher, so "copied its pace/length" is contradicted. Tool errors (66/372 vs 11) and repeats (38/393 vs 12) also rose.
*   **Rationale:** Causal claim contradicted by the records' own numbers; it is the headline lesson.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** Verified in the plan (lines 1188, 1253, 1775-1779). Keep the measured facts (2.2× slower per step, 1.8× more text than plain E4B, 6/8 limit endings at both strengths, tool errors up); state the mechanism as unknown with candidate explanations (longer, error-prone steps; 15 training bugs), and rewrite lesson 4 as "small-data fine-tuning can make a small model slower and less reliable, even when the format is exact". The same wrong claim sits in `docs/knowledge-wrap.md` lesson 7, the plan's S1v2 entry, the S1v2 design doc and the four guides; those need the same correction (outside this target).
*   ***Proposed Edit:*** rewrite lines 98-105 and lesson 4 as above.

### [Issue 4] [all three] - Severity: Blocker
*   **Affected Scope:** Lines 71-72 ("if told to edit early, it edited early")
*   **Discrepancy Description:** Records say the early-edit rule was mostly ignored (E3) and only partly fixed (E3.1). The literal-compliance result was scratch scripts under /tmp: 20 of 20 held-out tasks (C1).
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** Factually wrong example.
*   ***Proposed Edit:*** "Told to put scratch files in a temporary folder, it did so in 20 of 20 tasks. But it didn't fix more bugs: it followed the wording, not the intent."

### [Issue 5] [all three] - Severity: Blocker
*   **Affected Scope:** Lines 56-59 (time budget explanation)
*   **Discrepancy Description:** The "call limit warning" story contradicts the record ("worked mostly through the clock, the warning helping a few"; 4 tasks edited in the warning window). Three numbers changed together (minutes, calls, 120→240 s per command), which is hidden. "13 to 15" is net +1 vs the pooled reference.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:*** "A longer clock with fewer tool calls (8 minutes and 28 calls instead of 4.5 and 100, plus longer per command). Fewer runs were cut off before making any edit (5 of 30 instead of 9-12). Solves didn't change measurably."

### [Issue 6] [all three] - Severity: Blocker
*   **Affected Scope:** Lines 51-66, 91, 94 (big-model "three things that helped"; S2 "worse"; S1 "one more bug")
*   **Discrepancy Description:** Gains of +1/+2 and losses of -2 are inside the article's own 3-of-30 noise rule (line 137) yet described as helped/worse.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** The article must obey its own rule; this is the clash a careful reader catches first.
*   ***Proposed Edit:*** Retitle the section "The big model: what held up (and what it actually changed)": each kept change removed a failure (crashes, cut-offs, freeze risk, slow steps) with no measurable change in solves on its own; over all kept changes, practice solves went from 11-12 to 16 (single runs, so treat as indicative). S2 → "no better (3 vs 5, within noise)"; S1 → "no measurable gain (6 vs 5)".

### [Issue 7] [`style`, `comprehension`] - Severity: Blocker
*   **Affected Scope:** Lines 3-4 (internal note "Every number traces to the plan")
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Proposed Edit:*** Change to "Internal note (remove before publishing): sources are the plan, knowledge wrap, S1v2 design doc and `sources.md`."

## PROPOSE FIX — Majors

### [Issue 8] [`zoom_out`] - Severity: Major — E2 missing
*   **Affected Scope:** Lines 51-66
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** E2 (output cap 16,384 → 8,192) took context crashes 4 → 0, confirmed on held-out; the best-supported change.
*   ***Proposed Edit:*** add it as the first kept change.

### [Issue 9] [all three] - Severity: Major — "8 minutes each" stated as a fixed rule
*   **Affected Scope:** Lines 20-21, 131
*   ***Proposed Edit:*** "with a 12-hour limit for the whole set (I chose 8 minutes per bug)"; line 131 "a single attempt per bug".

### [Issue 10] [`comprehension`, `zoom_out`] - Severity: Major — 58-bug public leaderboard and practice-vs-leaderboard gap unexplained
*   **Affected Scope:** Lines 20, 45, 66
*   ***Proposed Edit:*** one sentence: 58 of the bugs score the public leaderboard (0.17 ≈ 10 of 58), the rest decide the prize; practice scores run about 3× the leaderboard because hidden bugs are harder.

### [Issue 11] [all three] - Severity: Major — undefined terms
*   **Affected Scope:** Lines 11, 27-33, 76, 98, 130
*   ***Proposed Edit:*** define parameters ("31B = 31 billion internal numbers"), fine-tuning, thinking ("private reasoning text it writes before each action"), tool calls, reinforcement learning; use "agent" consistently; "safety check" → "speed check"; LoRA → "a small set of extra trained numbers loaded on top of the unchanged model".

### [Issue 12] [all three] - Severity: Major — E11 "turned thinking off entirely"
*   **Affected Scope:** Lines 76-77
*   ***Justification:*** Plan line 1489: it still thinks every turn; earlier thoughts are stripped from history.
*   ***Proposed Edit:*** "Stripping its earlier reasoning out of its own history (it kept thinking each step, but forgot what it had thought). Solves fell from 16 to 9, the one clear loss."

### [Issue 13] [all three] - Severity: Major — helper agents "did worse / used up the time"
*   **Affected Scope:** Line 73
*   ***Proposed Edit:*** "No better (10-12 vs 13, within noise). In one version the helper used 77% of the time; in the other it took 11 seconds and still didn't help."

### [Issue 14] [`style`] - Severity: Major — "finding the file was never the problem"
*   **Affected Scope:** Lines 74-75
*   ***Proposed Edit:*** "Finding the file wasn't the main limit; writing a correct fix in time was."

### [Issue 15] [all three] - Severity: Major — limitations missing
*   ***Proposed Edit:*** add a short "Limits of this work" section: 30 practice bugs detect only large effects (about +10 points); most settings ran once; practice bugs differ from hidden ones; my test-set mistake.

### [Issue 16] [all three] - Severity: Major — "picking, not reaching" built on different settings
*   **Affected Scope:** Lines 117-127
*   ***Proposed Edit:*** name the five runs (plain, two prompt/helper variants, two thinking settings); say part of the spread may come from the settings, not just chance; "more attempts are unlikely to help" instead of "don't help"; keep the other team's 13 vs 26 (attributed) as supporting evidence; drop "most interesting number".

### [Issue 17] [`zoom_out`, `comprehension`] - Severity: Major — "own tests passed on wrong fixes in 6 failures" conflicts
*   **Affected Scope:** Line 126
*   ***Justification:*** Plan line 1298 (exact column): 10 of 25 failures ended with a clean last test.
*   ***Proposed Edit:*** "In 10 of its 25 failures, the last test it ran had passed."

### [Issue 18] [all three] - Severity: Major — S1/S1v2 data and test set hidden
*   **Affected Scope:** Lines 93-102
*   ***Proposed Edit:*** S1: "including 103 of the big model's own runs on other projects". S1v2: "trained on the big model's successful runs on our 30 practice bugs; the speed check ran on 8 of those same bugs, so solves couldn't be counted; 6 of 8 hit a limit at both strengths".

### [Issue 19] [all three] - Severity: Major — overgeneralised lessons 3 and 4, hype and unverifiable phrases
*   **Affected Scope:** Lines 1, 8, 11-12, 38, 47, 79, 95, 135-138, 152-153
*   ***Proposed Edit:*** title "two dozen experiments"; "five weeks"; drop "every thinking setting I could find", "the few that helped were not the ones I expected", "key to the whole competition", "proudest", "honest attempts", "that saved weeks", "stays exactly as capable", the hiring line, and "everything here is public" → "the code and results go public after 2 December (competition data excepted)". Lesson 3 scoped: "For the big model, prompts changed behaviour, not measured results; the small model ignored an added rule entirely."

### [Issue 20] [`zoom_out`, `style`] - Severity: Major — "every setting on the same 30 bugs", "identical setup several times"
*   **Affected Scope:** Lines 42-45
*   ***Proposed Edit:*** "Most settings were tested on the same 30 practice bugs" and "I ran the identical setup twice" (and cite the leaderboard repeats).

### [Issue 21] [`style`, `comprehension`] - Severity: Major — "often a few lines when the real fix needed forty"
*   **Affected Scope:** Lines 84-87
*   ***Proposed Edit:*** "in 5 of its 25 failures it wrote 1-4 lines where the real fix was 41 to 137"; "a median of two tool calls"; drop "sure of itself".

## Nits

### [Issue 22] [`zoom_out`, `style`] - Nit — 14% measured as decoding speed; E8 "cost nothing" → "nothing measurable"; tool-parser bug
*   ***AI Suggestion:*** PROPOSE FIX (cheap).
### [Issue 23] [`style`] - Nit — units: thinking 4,096 → 8,192 tokens; "didn't even use" → "rarely used"; name McNemar's test; 3 of the 58 bugs passed with no fix
*   ***AI Suggestion:*** PROPOSE FIX (cheap).
### [Issue 24] [`style`] - Nit — title phrase "taught me more than a win would have" is unverifiable
*   ***AI Suggestion:*** DECLINE — a headline opinion, clearly the author's view, not a factual claim.
### [Issue 25] [`style`] - Nit — 8/58 = 0.138, shown as 0.13
*   ***AI Suggestion:*** DECLINE — the article quotes the score exactly as Kaggle displays it; how Kaggle rounds is not known to us, so "about 8 of 58" is avoided and only the displayed value is used.

---

**Outside the target (needs a separate fix):** the "copied the big model's pace" claim (Issue 3) also appears in
`docs/knowledge-wrap.md` lesson 7, the plan's S1v2 entry, `docs/superpowers/specs/2026-11-15-s1v2-lora-design.md`,
`docs/writeup-outline.md` and the four published guides.
