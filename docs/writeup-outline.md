# Write-up outline (draft, updated 2026-11-21 with the final experiments)

Working title: **"What moves a Gemma bug-fixing agent: 25 pre-registered experiments, mostly negative"**

Publish after Dec 2 (see `docs/publishing-plan.md`): Kaggle write-up first, then the GitHub README, Medium and
LinkedIn. Competition data stays private (no task text, patches or transcripts); numbers and mechanisms only.

## 1. The task in one paragraph
- Fixed harness, configuration-only submissions, about 120 hidden bugs, 12 h limit, two prizes.
- What can change: prompt, tools, sampling, budgets, skills, a LoRA adapter.

## 2. How we worked
- A written plan with predictions and pass/fail gates locked before every run; changes proposed, never silent.
- Paired comparison on the same 30 practice bugs; one confirmation on 41 held-out bugs.
- Trace analysis for every run: where time went, which files were edited, why runs ended.
- Noise first: identical runs flip about 3 of 30 bugs; identical zips move 1-4 of 58 on the leaderboard.

## 3. Main track (31B): what worked and what did not
- Kept: shorter output cap (crashes 4 to 0), 8 min / 28 calls budget, no graph tools, no placeholder adapter.
- Rejected, with the reason: prompt rewrites, localizer sub-agents, check-before-submit rule, hiding thoughts.
- The ORACLE result: telling the model the right files barely helped, so the limit was the fix.
- LoRA on 31B: closed on time (36 h per training pass).

## 4. Small-model track (E4B)
- Baseline 5/30, 0.05 public. Fast and wrong.
- Three attempts, all rejected: keep-fixing prompt (ignored), fixer then verifier (worse), LoRA distilled from
  31B (learned to search, stopped fixing, 3x slower; two loops after the tool budget).
- File finding measured on CPU: E4B's own first pick beats grep and BM25 (19/30 vs at most 11/30).
- Google's sampling (S4): leaderboard mean 0.037 over 3 runs, identical to the baseline's 0.037.
- LoRA done properly (S1v2): same projects, exact competition format (prompt within 1% of the scorer's token count),
  Google's recipe, two strengths. Both failed a pre-registered loop check: 6 of 8 runs out of time, 2.2× slower per
  step, about 1.8× more tokens per step than plain E4B (about 3× the 31B teacher's, so not imitation of its length;
  tool errors rose; cause unknown).
- Thinking budget: 8,192 (S5) and off (S6) both 4/30 vs 5/30. The extra room went unused; off was not faster.
- Conclusion: writing the fix is the limit; small-data distillation gives +1 to +3 at best (matches papers), and
  small-data fine-tuning made the small agent slower and less reliable even with an exact format.
- An honest error: our planned 58-bug test set held no fair bug (all broken or test-blind); caught before it decided
  anything.

## 5. Lessons that transfer
- Measure the bottleneck before building for it (ORACLE, ceiling test, shortlist).
- Prompt rules change behaviour literally, not outcomes; structure beats instructions only when the model can
  do the sub-task.
- Small-data distillation can make a small agent slower and less reliable; verify loading, speed and behaviour
  before trusting a falling training loss.
- Leaderboard noise: decide on repeated measurements, not single scores.

## 6. Results table and links
- Every experiment: change, prediction, result, verdict (from the plan's ledger).
- Repo, guides, research notes.

## Selection, not skill (finding added 2026-11-21)
- Across 5 E4B configurations on the same 30 bugs, one run solves 3-5, but 10 distinct bugs are solved at least
  once (fastapi_14786 in 5 of 5 runs, 5 bugs in only 1). Matches Japan Open Data Lab (13 per run, 26 at pass@5).
- So the per-run score is mostly which few bugs land by chance; every in-run selector tried (our S2 verify-fix,
  their critics with 72-84% false "ready" verdicts) failed because E4B's own tests mislead it.
- Caveat to state: the 5 runs are different configurations, not identical repeats, so this is an upper-bound view.

## Publication standard (checklist before anything goes public)
The bar: a reader who knows ML research should see a careful empirical study, not a hobby log.
- **Claim small, prove it fully.** One headline question ("what moves a small fixed-harness coding agent?") and
  3-4 findings, each with its number, its test and its mechanism. No "we tried lots of things" narrative.
- **Statistics on every comparison.** Paired counts (gained/lost), exact McNemar p, 95% CI. State the noise floor
  first (identical runs flip about 3 of 30; identical zips move 1-4 of 58 on the leaderboard), and call anything
  inside it "no detectable effect", never "slightly worse".
- **Pre-registration shown, not claimed.** Link the dated plan commits so readers can check predictions predate
  results. Report predictions that failed alongside those that held.
- **Limitations section, written plainly.** n = 30 practice bugs (power only for large effects); one run per arm
  for most experiments; the hidden set's projects differ from practice; the 58-bug test-set error and how it was
  caught; the local 60-turn cap not applied; loop-check bugs were practice bugs the adapters had not trained on (solves not counted by design; none solved).
- **Place it in the literature.** Compare with SWE-Gym (491 trajectories, 7B 10.6%), SWE-Lego (18k trajectories,
  full fine-tune), the DAgger-for-agents paper, and other teams' public reports. Our result is consistent with
  "data scale dominates; small-data distillation copies style". Cite, do not overclaim novelty.
- **Reproducible.** Fresh public repo (never this one), analysis scripts with tests, a public Kaggle notebook that
  reads competition data from attached input, exact configs per arm, commit hashes in every result.
- **Figures that carry the argument.** Three at most: noise floor vs effect sizes (all arms with CIs); the S1v2
  per-step time and token comparison; solves-per-run vs union across runs.
- **No competition data.** Task IDs and counts only; run `tools/check_public.py`; no bug text, patches, tests or
  transcripts.
- **Independent review before posting.** A fresh reviewer (not the author's session) rates it against the paper
  rubric (novelty, quality, relevance, verifiability, clarity) and we fix what it flags.
- **Tone.** Plain, specific, no hype words; negative results framed as findings ("X does not help, because Y").

## To fill in after Dec 2
- Final leaderboard and private scores (finals: E10 and S0); what top teams reveal. (S3 was dropped; S4, S1v2, S5
  and S6 results are in above, 2026-11-21.)
