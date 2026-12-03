# Article standard (Medium / LinkedIn write-ups of the Gemma 4 project)

The bar: a general tech reader finds it clear and useful; an ML researcher finds it careful and honest.

## 1. Clear to a non-expert
- Every technical term (LoRA, harness, pre-registration, parameters, thinking budget, leaderboard noise) is explained
  in plain words the first time it appears, or removed.
- Each section makes one point, and a reader can say what it was after one read.
- No step in an argument is skipped; numbers say what they count ("of 30 practice bugs", "of 58 public bugs").
- Sentences are short and concrete; no hype words ("game-changing", "revolutionary"), no filler.

## 2. Claims match the evidence
- Every number matches the project records (`docs/knowledge-wrap.md`,
  `docs/superpowers/specs/2026-10-18-experiment-plan-design.md`). A number that cannot be traced is a blocker.
- Differences inside the measured noise (identical runs flip about 3 of 30 practice bugs; identical submissions move
  1-4 of 58 leaderboard bugs) are described as "no measurable difference", never as better or worse.
- Other teams' and papers' results are attributed as their reports, not presented as our measurements.
- Causal language ("because", "copied its pace") is used only where the records show the mechanism; otherwise it is
  framed as the likely explanation.
- Limitations are stated: small test set (30 bugs), mostly one run per setting, practice bugs differ from hidden ones,
  our own test-set mistake.

## 3. Rules that cannot bend
- No competition data: no bug descriptions, fixes, tests, transcripts or task IDs.
- No claim of novelty the article cannot back; relate findings to others' public results instead.
- The tone is honest about failure without self-deprecation or spin.
