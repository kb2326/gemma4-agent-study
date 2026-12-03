# Publishing plan (after the Dec 2 deadline)

Goal: a public, evidence-first record of what harness engineering and LoRA actually did for Gemma 4 coding agents.
It should be useful to other builders and show the work for AI-engineering roles. Style as in the existing
portfolio (kb2326 profile, Calibrated Health Agent): numbers in tables, honest negatives, every claim backed by
code that re-runs.

## Constraints (check before anything goes public)

- **Competition rules, public code sharing:** during the competition, code may be shared publicly only on Kaggle
  (forum or notebooks). GitHub, Medium and LinkedIn therefore go out **after Dec 2, 23:59 UTC**. Before then, only
  the existing paper repo stays public.
- **Data rule 4a:** no task statements, gold patches, transcripts, agent patches or hints. Task IDs and our own
  numbers only. `python tools/check_public.py` must pass on the exact tree that is published.
- **Winner license:** if a submission places, it is licensed under an OSI license (Apache 2.0), with training and
  inference code and a reproducible write-up. Publishing everything under Apache 2.0 from the start covers that.
- **Credit:** the LoRA training data is dmitriigluzdov's verification kit (CC BY 4.0). Credit it wherever the
  adapter is mentioned. Credit other public notebooks we tested (Budget-Fit, the noise analyses) in the README.
- **No secrets:** `.env` and `data/` are git-ignored. Publish a fresh history (below), not the working repo's.

## Timeline

| When | What |
|---|---|
| Dec 2 | Final submissions locked. Freeze the plan document with final results. |
| Dec 3-4 | GitHub public release; Kaggle write-up and public notebook; adapter on Kaggle Models. |
| Dec 5 | Medium deep dive. |
| Dec 6 | LinkedIn post and carousel. Profile README updated. |
| After the private leaderboard | Results update on all four: final rank, small-model rank. |

## 1. GitHub (the receipts)

- **Repo:** a fresh public snapshot of this repository as `kb2326/gemma4-swe-agent` (or a new name), with one
  squashed initial commit made from a `check_public.py`-clean tree. The private working history stays private.
- **README:** the current `README.md` is already in the right shape: pitch, status, results tables per track,
  method, what is not included, layout, reproduce. Add:
  - one architecture figure: harness loop, budgets, tools, adapter slot, and where each experiment changed it;
  - a "decisions" table: E7, E8, E10, E11, L0, S0b, S1, S2, each with its evidence link (plan entry and
    `results.csv`);
  - the final leaderboard and small-model ranks, and links to the Medium article and the Kaggle write-up.
- **Adapter:** no adapter was adopted, so none is published as a model (S1v2 adapters stay private; they were
  trained on competition practice runs).
- **Profile README (`kb2326/kb2326`):** add a project card under "Now / Research" with 2-3 headline numbers, for
  example "E4B: +N bugs from 31B distillation", "16/30 with configuration only", "-14% decode cost found in an
  empty adapter".
- **Learning guide:** optionally publish `guide/tokens-to-agents.html` on `kb2326.github.io` as the companion
  explainer.

## 2. Kaggle

- **Solution write-up** in the competition: approach, what worked and what did not, with the same tables.
- **Public notebook:** the final submission builder, so others can reproduce the zip.
- Paper track: already submitted (Oct 31). No change.

## 3. Medium (one deep dive, ~2,000-2,500 words) — rewritten 2026-11-21 for the final results

Working title: *"I ran 25 pre-registered experiments on a small coding agent. Almost nothing helped, and here's
why."* Alternative: *"Teaching a small model from a big one copies its pace, not its skill."*

Writing rule: a smart reader who has never trained a model must follow every paragraph. Explain each term once in
plain words (LoRA = a small add-on that retrains a model's habits; pre-registered = the pass/fail rule was written
before the run). One idea per section, a number in every section, no hype words.

Outline:
1. **The setup (plain words):** Google gives everyone the same robot (Gemma 4) to fix ~120 hidden Python bugs,
   offline, 8 minutes each. You may only change its settings and add a LoRA.
2. **How I worked:** every test's prediction and pass/fail rule written down first; same 30 bugs for every test;
   noise measured before anything (identical runs flip ~3 of 30). Why this matters: most "wins" on this
   leaderboard were luck.
3. **What helped the big model (31B):** a better time budget; removing tools that could freeze the server;
   removing a do-nothing adapter that slowed every step by 14%. Final: 16/30 practice, 0.17 public.
4. **What did not help:** prompt rewrites (obeyed literally, no more fixes), helper agents (used up the time),
   telling it the right files (it already found them; writing the fix is the hard part).
5. **The small model (E4B): four honest attempts, all failed:** helper agents, two fine-tunes, thinking settings.
   The headline: the properly built fine-tune (exact format, Google's recipe) made each step 2.2× slower because
   it copied the big model's long thinking. Other teams, with up to 2,000 examples, saw the same.
6. **The real limit, one chart:** one run solves ~4 bugs, but across runs it solves 10 at least once. The model
   can do more than it shows; it cannot pick its good attempt. Published research needs thousands of examples,
   reinforcement learning, or many judged attempts to fix that.
7. **Lessons for anyone building agents** (5 bullets: find the bottleneck first; measure noise; small-data
   fine-tuning copies style; prompts change behaviour, not skill; check your test set).
8. **Links:** GitHub, Kaggle write-up, the paper, the learning guide.

Optional second post: *"Fine-tuning a 4B model on Kaggle and a ₹217 rented GPU: what broke and how I caught it."*

## 4. LinkedIn

- **Post (~150-200 words), plain language:** hook ("I spent six weeks trying to make a small AI model fix
  bugs better. Almost nothing worked, and that was the most useful result."), 3 findings with numbers (2.2× slower
  after fine-tuning; 10 bugs solvable vs 4 per run; noise larger than most "wins"), what I learned, links.
  Tag the competition and Gemma.
- **Carousel (6-8 slides):** one finding per slide, each with its number and a one-line "why", in everyday words.
  Last slide links GitHub and Medium.
- Angle for roles: evaluation discipline, agent debugging from traces, LoRA end to end on cheap GPUs.
- Review before posting: one read by someone non-technical (does every sentence make sense?) and the independent
  reviewer pass from `docs/writeup-outline.md`.

## Pre-publish checklist

- [ ] `python tools/check_public.py` passes on the published tree
- [ ] all tests pass from a fresh clone
- [ ] no task text or patches in README, figures or articles
- [ ] every number in the articles traces to `results.csv` and a plan entry
- [ ] credits (kit, public notebooks) present
- [ ] LICENSE (Apache 2.0) added
- [ ] links between GitHub, Kaggle, Medium and LinkedIn all work

## Before making the repo public (added 2026-11-15)

- Git history contains competition data: older versions of `guide/swe-agent-guide.html` (commits up to e9c139f)
  show a real task's bug report, gold patch and test (chapter 02 example, fixed on 2026-11-15). `tools/check_public.py`
  did not catch it because it only scans the current tree for data files.
- So do not flip this repo to public. Publish a fresh repo made from a clean snapshot (or rewrite history), and
  run `tools/check_public.py` plus a search for task IDs next to diff markers before release.
