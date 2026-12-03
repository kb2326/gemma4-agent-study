# Knowledge wrap: Gemma 4 Developer Agent (final state on 2026-11-21)

Everything we learned, in one place. All experiments are finished; only the hand selection of finals (by Dec 2) and
the write-up remain. The plan file
(`docs/superpowers/specs/2026-10-18-experiment-plan-design.md`) holds every locked prediction and raw result; this
document is the readable summary. No competition data appears here (no task text, patches or transcripts).

---

## 1. The competition

- **Task:** Kaggle gives every team the same robot: a Gemma 4 model inside a fixed harness, with tools to run commands,
  read and edit files, and submit a fix. It gets about 120 hidden Python bugs, one at a time. The score is the share
  of bugs whose hidden tests pass after the robot's patch (58 public, about 60 private).
- **What a team may change:** configuration only.
  - The system prompt (`prompts/system.md`).
  - `agent.yaml`: which tools, and sub-agents or workflows (`SequentialAgent`, `LoopAgent`).
  - Sampling: temperature, top_p, top_k, output length, thinking budget.
  - Budgets: minutes, tool calls, seconds per command, turns.
  - Skills (`SKILL.md` plus scripts run inside the sandbox).
  - PEFT LoRA adapters (one base model per submission; each agent may use a different adapter).
- **Models allowed:** Gemma 4 31B, 12B, E4B and E2B, all served 4-bit (w4a16) by vLLM on 4× L4 GPUs, 32,768-token
  context.
- **Prizes:** the main leaderboard, plus $10,000 for the best private score with E2B or E4B. A paper track closed on
  Nov 12 (we submitted on Oct 31).
- **Dates and limits:** 1 submission a day, 2 final selections, team merger by Nov 25, final deadline Dec 2. A
  scoring run over 12 hours scores nothing.

## 2. The data the hosts gave us

- **129 public bugs** in `tasks.jsonl`: fastapi 67, rich 48, requests 13, httpx 1. Each has the bug report, optional
  maintainer hints, the commit before the fix, the real fix (`patch`) and the hidden tests (`test_patch`).
- **Code graphs, embeddings and 3 graph tools** (`get_code_neighbors`, `search_similar_code`, `get_code_subgraph`).
- **The harness itself** (wheels and a detailed README), so we can run and inspect it locally.
- **Hidden set:** "curated under a similar pipeline", very likely the same projects.
- **How we split the 129:** 30 practice bugs (`practice30`), 41 held-out bugs (`heldout41`), 58 never used.
  - The 58 were never used for a reason: our first control run found 55 of them broken in this environment (even
    the real fix fails) and 3 whose tests pass with no fix. All 71 fair bugs are in practice30 and heldout41. We
    forgot this when planning the S1v2 test on "58 unused bugs" (found 2026-11-21).

## 3. How the harness really behaves (from `HARNESS_README.md` and our traces)

- **The first message** contains the bug report, hints, budget lines, environment rules and a list of up to 200
  files and folders. So the model chooses files from a list; it does not guess blind.
- **`submit_patch` is free and ends the run.** If it is never called, the working-tree diff is graded instead.
  If it is called, even with an empty patch, that submitted patch is graded.
- **Edits to tests and test configs** are stripped before grading.
- **The stop check only runs when the model answers in plain text.** A model that keeps calling tools after its
  budget runs until the time limit or 500 turns. That is how S1 looped.
- **History is condensed** after about 14,000 tokens, keeping the last 5 events in full.
- **The "calls remaining" warning** appears only in the last 10 calls, and only when the budget is 20 or more.
- **`include_thoughts: false` strips earlier thinking from the history** (the model still thinks each step but forgets what it thought). That cost the 31B model a lot (E11: 16 to 9).
- **Known risks:**
  - The tool parser can freeze on malformed array arguments (`get_code_subgraph`, `run_skill_script`).
  - LoRA adapters slow decoding (14% measured by us, about 29% reported by another team).
  - Compaction drops tool details.

## 4. How we worked

- **Every experiment had a written prediction and pass/fail gate before it ran.** Changes to a gate were proposed
  to the owner, never made silently.
- **Paired comparisons:** every arm ran the same 30 practice bugs as the reference.
- **Trace analysis of every run** (`analysis/analyze_traces.py`, `compare.py`), then a mechanism, not just a score.
- **Noise first:** identical runs flip about 3 of 30 practice bugs; identical zips move 1-4 of 58 public bugs. One
  score never decides anything.
- **Public evidence treated as hypotheses**, checked against our own data before following.

## 5. Main track (31B): what happened

| Run | One change | Result (of 30) | Verdict and reason |
|---|---|---|---|
| E0 | none (4.5 min, 100 calls) | 11-12 | reference; 3 bugs flip between runs |
| E2 | max output 16,384 → 8,192 | 13; crashes 4 → 0 | **kept**: removes a real failure |
| E1 | thinking budget 4,096 → 2,048 | 12 | not kept: time goes to many ordinary steps |
| E3 / E3.1 | rewritten prompts | 13-15 | not kept: rules obeyed literally, solves flat |
| ORACLE | correct files given as hints | 13-14 | finding the file is not the bottleneck |
| E5 / E5b | localizer sub-agent, then fixer | 10-12 | worse: the helper used the time |
| Held-out 41 | confirmation of E2 / E3.1 / E5b / ORACLE | 14 / 13 / 10 / 12 of 41 | E2 confirmed; others not |
| E7 | 8 min / 28 calls / 240 s per command | 15; LB 0.18 | **kept**: fewer never-edited tasks |
| E8 | graph tools removed | 14; LB 0.17 | **kept**: safer (parser risk) and faster |
| E9 / E9b | finish skill; check before submit | not loaded; 13 | not kept |
| L0 | 31B QLoRA feasibility | 36 h per training pass | closed: too slow on Kaggle |
| E10 | serve without placeholder adapters | 16; LB 0.17, 0.13 | **kept, final 31B agent** |
| E11 | include_thoughts false | 9 | rejected: earlier thinking stripped from history |

**What the leaderboard shows (Nov 15):**
- 1 team is at 0.29 (17 of 58) and 13 at 0.24.
- 96 teams tie at 0.22. Re-runs of public configs show this is mostly lucky draws: the most-run public config
  averages 0.17 over 10 draws.
- Our E7/E8/E10 (0.13-0.18) sit at that real average.

**Why there is no "train it properly" option for 31B:** 31B is the largest Gemma allowed, so there is no bigger
teacher in the family. Training on its own passing runs hurt a 32B model in SWE-Gym (15.3% → 8.7%). Outside teachers
need a huge model or sending competition data to an API, which the hosts have not cleared. The one cheap test left is
E12, Google's sampling on E10, using spare daily submissions only.

## 6. Small-model track (E4B): what happened

| Run | One change | Result (of 30) | Verdict and reason |
|---|---|---|---|
| S0 | E8 settings on E4B | 5; LB 0.05 | baseline: fast (75 s of 480) and wrong |
| S0b | prompt: "do not submit while your test fails" | 5 | ignored entirely |
| S2 | fixer, then a verify-and-fix agent | 3 | worse: sees the failing test, cannot repair it |
| S1 | LoRA distilled from 31B's runs (1,444 turns) | 6 | net +1 (needed +3); learned to search, stopped fixing; 3× slower |
| L1 | CPU: can plain search find the file? | see below | E4B's own first pick is better than plain search |
| S4 | Google's sampling (temperature 1.0, top_k 64) | LB 0.05 / 0.03 / 0.03 | not adopted: mean 0.037 = S0's 0.037 |
| S1v2 | LoRA done properly: 31B's passing runs on our projects, exact format, Google's settings | loop check: 6 of 8 runs hit a limit (both strengths) | **failed**: 2.2× slower per step, out of time |
| S5 | thinking budget 4,096 → 8,192 | 4 | not adopted: net -1; the extra room went unused |
| S6 | thinking off | 4 | not adopted: net -1; not even faster |

**Final E4B pick: S0** (plain E4B with the E8 settings). S1v2, S5 and S6 were the last three tests (2026-11-21).

**Why S1v2 failed (loop check, 8 bugs):** the adapter really loaded and changed outputs, but each step took about
14.5 s instead of 6.5 s and wrote about 1.8× more tokens than plain E4B (and about 3× more than the 31B teacher, so
not imitation of the teacher's length; cause unknown): 6 of 8 runs timed out or ran out of calls (S0: 0). Tool errors also rose (66 and 372 vs 11).

**What we know about E4B:**
- **It rushes.** It edits after a median of 2 calls and uses 16% of its time.
- **It mostly finds the right file.** Its first file read is a gold file in 19 of 30 bugs; plain methods manage at
  most 11 (grep, BM25, files named in the report).
- **It writes the wrong fix.** Of the 19 bugs where it opened the right file first, it solved 4. In 8 it edited
  exactly the right files and was still wrong. In about 10 of 12 checkable failures it changed a different function
  from the real fix. In 5 the real fix was 41-137 lines and E4B wrote 1-4.
- **Its own tests mislead it.** In 10 of 25 failures its last test run was clean while the hidden tests failed (exact `last_test_failed` column, plan S0b entry).
- **Failed edits are common.** 33 of its 55 tool errors were failed edits.

**Why S1 failed (from its traces and the review):**
- **Data from the wrong place:** 103 runs from 52 other projects, none of them fastapi or rich.
- **Mismatched format:** another setup's prompt, 9 tools instead of 6, and a different temperature.
- **Taught too gently:** alpha 8 with rank 16, one pass, learning rate 1e-4.
- **Finishing steps dropped:** turns over 12,288 tokens were removed, and those are where the teacher edits and
  submits.
- **Result:** wrong-file failures fell from 7 to 2, but never-edited bugs rose from 1 to 12, and it looped after its
  budget (1,781 empty re-submits in 5 tasks).

## 7. What outside evidence says

- **Training scale:** with about 100 teacher runs, a 7B student gains 1-3 points (SWE-Gym). Every sub-10B score
  above 20% on SWE-bench Verified used 18,000 or more trajectories.
- **Proven small tricks:** filter repetitive runs, prefer short successful runs, cap runs per task, mask turns that
  caused tool errors, keep thinking text.
- **Self-distillation hurts:** training on the student's own successes did not help in SWE-Gym or for other teams.
- **Other E4B teams:** six prompt variants, verify loops, longer budgets and public LoRAs did not beat noise. No
  public E4B config credibly beats 0.08. The small-model board top is 0.12 (7 of 58).
- **Google's own guidance** (`gemma-trainer` skill and gemma.ai docs):
  - LoRA rank 16-32, alpha 2× rank, learning rate 2e-4, dropout 0.05, about 3 passes.
  - Training length 2,048-8,192 tokens.
  - Build examples with the tokenizer's chat template.
  - Keep thinking between tool calls.
  - Supervised training before any preference training (DPO).
  - Recommended sampling: temperature 1.0, top_p 0.95, top_k 64.

## 8. Lessons that carry over

1. **Find the bottleneck before building for it.** ORACLE on 31B and L1 on E4B both showed the limit was writing the
   fix, not finding the file. That saved weeks of building file-finding help.
2. **Prompt rules change behaviour literally, not outcomes.** Models follow wording but do not get better at the
   underlying skill.
3. **Extra agents only help if the model can do each sub-task.** Splitting work cost time (E5, S2).
4. **Distillation copies the teacher's style, including what the student cannot afford.** S1 learned 31B's long
   exploration without its skill.
5. **Training data must look exactly like the test.** Same projects, same prompt, same tools.
6. **Decide on repeated measurements.** Leaderboard noise is as large as most real improvements.
7. **Even matched data can make a small agent slower and less reliable.** S1v2 fixed every S1 flaw (same projects,
   exact format, Google's settings) and still failed: 2.2× slower per step, 6 of 8 runs hit a limit. Corrected
   2026-11-23 (Goldfish review): it did not copy the teacher's length. It wrote about 935 output tokens per step
   against the 31B teacher's 254-341 and plain E4B's about 500, and its tool errors rose. The cause is unknown
   (likely too little data: 15 bugs). An untested next idea is to leave thinking text out of the loss.
8. **The thinking budget is not a lever for E4B here.** More room (S5) went unused; none (S6) was no faster. Both
   landed at 4/30 against 5/30. A forum report of a large gain from thinking off did not reproduce.
9. **The small model's limit is picking, not reaching.** Across 5 E4B runs on practice30, one run solves 3-5 but 10
    distinct bugs are solved at least once. Without a reliable judge (E4B's own tests mislead it), extra attempts do
    not help. Final research sweep 2026-11-21 (papers + forum): no proven technique fits a 4B model, LoRA, 32K
    context and one attempt per bug; published gains need thousands of trajectories, RL, or 8-26 judged attempts.
10. **Check a test set against the environment controls before using it.** Our "58 unused bugs" had no fair bug in
   them; a 15-second check would have caught it at planning time.

## 9. How it ended (2026-11-21)

- **All experiments are finished.** S1v2, S5 and S6 failed their locked gates; S4 tied S0 on the leaderboard.
- **Final picks (owner selects by hand on Kaggle by Dec 2):** E10 for the main track, S0 for the small-model prize.
  An unselected E4B entry cannot win the small-model prize.
- **Next:** the write-up and a fresh public repo after Dec 2 (`docs/writeup-outline.md`, `docs/publishing-plan.md`);
  paper-track results expected around NeurIPS in early December.

The plan as it stood on 2026-11-15, kept for the record:

1. **S1 done properly (main effort).**
   - Data: the big model's passing runs on our own projects, about 43 passing runs on practice30. E8 and E10 used
     exactly our current setup; E9b differed only in its submit steps. Rebuilt in the exact competition format using
     the harness code.
   - Training: Google's settings, thinking kept, examples up to 8,192 tokens. Run on a rented Jarvislabs GPU (about
     ₹300-1,000).
   - Testing: on the 58 never-used bugs against plain E4B, then the same two safety checks as before, then repeated
     leaderboard submissions.
   - Its design doc and locked predictions come before any money or GPU time is spent.
2. **S0/S4 rotation** on daily submissions until S1 is ready. It costs no GPU hours and uses slots that would
   otherwise go unused.
3. **E12** (Google's sampling on 31B) only in leftover submission slots.
4. **Final picks by Dec 2:** E10 for the main track; the E4B set-up with the best average.
5. **Write-up and publishing after Dec 2:** `docs/writeup-outline.md`, `docs/publishing-plan.md`.

## 10. Where things live

- **Plan and every result:** `docs/superpowers/specs/2026-10-18-experiment-plan-design.md`
- **Research sources:** `docs/research-notes-2026-11-15.md`
- **Learning guides:** `guide/tokens-to-agents.html`, `guide/swe-agent-guide.html`
- **Analysis scripts:** `analysis/` (`analyze_traces.py`, `compare.py`, `shortlist.py`)
- **Notebook builders:** `notebooks/build_notebooks.py`, `training/`
- **Gemma reference docs (local only):** `data/reference/gemma-docs/`
