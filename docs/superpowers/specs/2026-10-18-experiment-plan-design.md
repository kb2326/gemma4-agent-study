# Experiment plan: improving the Gemma 4 agent, one measured change at a time

Date: 2026-10-18. Status: **approved** by the owner on 2026-10-18 (E0 approved and run the same day).

## 1. Intent and why

The owner's measure of success by December is **the skills learned**, ahead of leaderboard rank or the paper.
So this plan optimises for learning a transferable method, the one serious agent teams use:
measure fairly, find out why the agent fails, change one thing, prove it helped.
A better score and paper material should come out of that process, not replace it.

## 2. Goals, non-goals, anti-goals

**Goals**
- Learn how noisy our measurements are, and judge every change against that noise.
- Raise the practice solve rate from the 11/30 baseline through single, explained changes.
- After each experiment, write a short plain-language "what we learned" into the guide.
- Use leaderboard submissions (1/day, no GPU quota) as an independent check on milestones.

**Non-goals (for now)**
- LoRA or any training (phase 2, later, learned from scratch).
- Switching to the 12B model (some 12B scorer submissions currently crash; revisit later).
- Temperature tuning (forum measurements show it is mostly noise).

**Anti-goals (would be a failure even if the score rose)**
- Copying a popular public setup wholesale, so we cannot say which part helped.
- Tricks tuned to FastAPI or Rich: the hidden tasks come from other projects.
- Training on Claude or GPT outputs (not allowed by their terms; staff confirmed the rule applies).
- Trusting a single run's +1 or +2 tasks as a real improvement.

## 3. Where we are

Baseline: official sample agent, Gemma 4 31B, `thinking_budget` 4096 with `include_thoughts: true`,
`max_output_tokens` 16384 (harness default), temperature 0.2, 4.5 min and 100 tool calls per task.
Practice set: `experiments/practice30.json` (30 tasks, all verified fair by the controls run).

- **11/30 solved.** 15 of 19 failures timed out; 7 never edited; 1 crashed on the 32K context.
- Failed tasks: 15.9 s per step vs 8.6 s solved; about 2x the thinking per step; first edit at 120 s vs 61 s.
- Failure groups: big multi-file fixes (6), vague reports and wandering (6), overthinking (3),
  wrong fix (3), trusting old tests (1). Graph tools and the helper agent were never used.
- Details: `experiments/practice30-baseline/findings.md`.
- First leaderboard submission (same config) is pending.

## 4. Evidence behind the plan

| Finding | Source |
|---|---|
| Thinking off: 23/129 solved vs 48-51 on. Budget 2048 = 4096 on accuracy (50 vs 48) | Forum 746250 (community, single runs) |
| Thinking budget maps to vLLM `thinking_token_budget`; `thinking_budget: 0` is the only real off switch; `include_thoughts: true` keeps old thoughts in later prompts | Harness `adk_submission/resolvers/generation.py:359-458`; staff in forum 747914 |
| Prompt + `max_output_tokens` above 32,768 is rejected; with 16384 the task crashes once the prompt passes ~16K; 8192 is the common fix | Harness default `swegemma/config.py:59-67`; forum 744692 |
| A timed-out task's working-tree diff is still graded, **but only if `submit_patch` was never called**; once it is called, the submitted patch is graded, even an empty one (corrected 2026-11-15) | `swegemma/harness/agent_runner.py:1048-1085`; S1 `rich_3772` |
| Hiding thoughts (`include_thoughts: false`) cost accuracy (35/129) | Forum 746250 |
| Helper agent adds little; graph tools unused or bloated (~5,800 chars per answer) | Forum 746250, 748323; our transcripts |
| `edit_file` fails when old_string contains `"""` or backticks; the model then repeats the same call | Forum 748323, 747923 |
| Practice scores predict the leaderboard poorly | Forum 744319 |
| Single SWE-bench runs vary 2.2-6.0 points; use several runs, report spread | ICLR 2026 "On Randomness in Agentic Evals" (arXiv 2602.07150) |
| Do error analysis on real failures first, then fix the most common upstream failure | Hamel Husain / Shreya Shankar evals FAQ; Andrew Ng; Anthropic "Demystifying evals for AI agents" |

## 5. Constraints

- Rules: declarative YAML only; one of the four allowed Gemma 4 models; the scorer fixes the vLLM server
  settings and context compaction (we cannot change them); 12 h for all hidden tasks; 1 submission per day.
- GPU quota: 30 h/week, resets every Saturday (next: 2026-10-24). L4x4 counts double.
  One practice30 run is about 2.2 h, which costs about 4.3 h of quota. About 25 h remain this week,
  so **about 5 practice runs** before Oct 24, then about 6 per week.
- Practice environment: subprocess sandbox in Kaggle notebooks (differs slightly from Docker scoring).

## 6. Method (standard practice, applied to our budget)

1. **Fixed suite.** Every experiment runs exactly `practice30.json`, built from `submission/` via
   `notebooks/build_notebooks.py`, so what we test is what we submit.
2. **One variable per experiment.** A "prompt version" counts as one variable.
3. **Paired comparison.** Compare per task against the reference run: tasks newly solved, tasks newly lost.
4. **Noise yardstick (E0).** Re-run the unchanged baseline once. The number of tasks that flip between
   the two identical runs is our noise band.
5. **Outcome plus transcript metrics.** Besides solved/unsolved, record from `analysis/analyze_traces.py`:
   timeouts, seconds per step, output tokens per step, first-edit time, never-edited count,
   context crashes, repeated calls, tool errors, test runs. These move more reliably than the pass count.
6. **Decision rule** *(my call, settled after review)*.
   - **Reference** = the current adopted config, pooled over its two runs (the original baseline and E0 at first).
     Each task gets a reference score of 0, 0.5 or 1.
   - **Gain** = a task the new variant solves that the reference never solved; **loss** = a task the new
     variant fails that the reference always solved. Tasks the reference solved only once are "flaky" and ignored.
   - **Adopt** if (a) gains minus losses is at least 3, or (b) the targeted metric improves clearly
     (timeouts or seconds per step down by at least 20%) with gains minus losses at least 0.
   - **Otherwise not adopted**, and the next experiment builds on the last adopted config. An inconclusive
     result is not retested by default; the one spare run per week goes to the most promising inconclusive result.
   - An adopted variant's single run becomes part of the new reference; if quota allows, a second run is added later.
7. **Same hardware every run** *(my call)*. The scorer uses the same 4x L4 machines as our practice notebooks
   (official "Upgraded Accelerators" page). Every run's log must show 4 L4 GPUs; any run on different hardware is
   discarded and repeated, because its timing metrics are not comparable.
8. **Leaderboard as second opinion** *(my call)*. Practice results decide adoption; experiments do not wait for
   leaderboard results. Submit after each adopted change. The leaderboard is noisy too (about +/-2 of 58 tasks),
   so only a drop of more than 0.05 from the previous submission triggers an investigation (re-read transcripts,
   consider rolling back). The leaderboard also serves as our held-out test, since hidden tasks come from other projects.
9. ~~**No held-out practice set** *(my call)*. Building one costs quota and most remaining practice tasks are broken in
   the notebook environment.~~ **Corrected 2026-10-19 (audit):** this was false. 41 trustworthy tasks were unused.
   A held-out set now exists (see section 10, amendment A1). Prompts must still stay generic (no FastAPI or Rich specifics).
10. **Write-up.** After each experiment: one short "what we learned" in the guide, results in `experiments/<name>/`.

## 7. Experiment queue

| Id | Change (only this) | Hypothesis | Main metric |
|---|---|---|---|
| E0 | None: repeat the baseline | Measures the noise band | Tasks that flip |
| E1 | `thinking_budget` 4096 -> 2048 | Faster steps, fewer timeouts, no accuracy loss | Timeouts, sec/step |
| E2 | `max_output_tokens` 16384 -> 8192 | No context crashes; caps runaway steps | Context crashes, sec/step |
| E3 | Prompt v2: early edit, short thinking, test your fix, edit safety, old tests may encode the bug, bounded exploration for vague issues | Fewer never-edited and wandering tasks | Never-edited, solved |
| E4 | Remove the unused helper agent only (the main agent keeps its graph tools) | Simpler and faster with no loss | Solved, sec/step |
| E5 | Structure: find-the-code step then fix step (SequentialAgent); same tools as before | Better localisation, fewer wandering tasks | Solved, first-edit time |
| E6 | Graph tools: teach when to use them (rewritten instructions) vs. remove them | Do graph tools help a small model locate code? (paper question) | Solved, files read |

**Order change (owner, 2026-10-18, after E0):** E2 runs before E1. E0 showed 4 context crashes; they are deterministic,
destroy finished work, and would muddy the E1 measurement. Run order: E0 → E2 → E1 → E3 → E4 → E5 → E6.

Each later experiment builds on the adopted winners of the earlier ones.
This week's quota covers E0-E3 plus one spare run; E4-E6 fall in the week of Oct 24.

*(My call, after review.)* Graph tools stay available through E4 and E5 so that E6 can test them cleanly;
they matter for the paper. The sample's placeholder LoRA adapters (rank 4, layer 0 only) stay unchanged in every
experiment so they are not a hidden variable. Removing them is a candidate later speed experiment,
since serving any LoRA costs about 11% decode speed (forum 749191).

## 7b. Amendments after the methodology audit (2026-10-19)

An independent reviewer audited every stage against published standards (SWE-bench task validation, Miller 2024
"Adding Error Bars to Evals", the NeurIPS checklist, Anthropic's agent-eval guidance, SWE-agent's dev/test split,
Blum & Hardt on reusing a holdout). Verdict: the direction (eval-driven, error analysis first, one change at a time,
pre-registered rule) is standard; the statistics and the dev/test separation were not. Amendments:

- **A1 · Held-out test set.** `experiments/heldout30.json`, 30 of the 41 unused trustworthy tasks, drawn by
  `experiments/make_heldout.py` (seed 20261019, stratified 12 fastapi / 18 rich; sha256 of committed file 9f1f4e4a986d5063…; task list is what matters). Never used for
  error analysis or prompt writing. Each adopted milestone version runs on it once. `practice30` is now the dev set.
- **A2 · Statistics.** `analysis/compare.py` (tested in `analysis/test_compare.py`): exact McNemar test and seeded
  task-level bootstrap 95% CI for every comparison, plus a per-task solve-rate matrix. Applied retroactively:
  every comparison so far has p = 1.00 and a CI spanning zero (largest: E3 vs pooled reference +6.7 pp,
  CI [-3.3, +17.8]). Power: with one 30-task run, only effects of about +10 pp or more are detectable, and then only
  about a third of the time. "Not kept" therefore means "not detectably better", not "no effect".
- **A3 · Rule (b) calibrated.** A targeted metric only counts if its change exceeds the spread seen between the two
  identical baseline runs (timeouts 15 vs 11, so a change of at least 5 timeouts), or if the mechanism is
  deterministic and verified (E2: prompt + 16,384 output > 32,768 tokens). E2 stays kept on the second ground.
  The metrics actually used (context crashes for E2, never-edited for E3) are hereby recorded as the targets.
- **A4 · Replicate before claiming.** Spare runs go to replicates of promising results, not to new variants.
  E3.1 (already running when this was agreed) is labelled exploratory.
- **A5 · Analysis fixes.** `seconds` in trace stats is agent-only time (results.csv also includes setup and
  grading); `sec_per_step` now includes the first step; `first_edit_or_end_s` counts never-edited tasks at their end
  time so averages cover all tasks. Every run now saves `run_info.json` (build commit, uncommitted-changes flag, GPUs).
- **A6 · Task validation repeated.** Two more CPU-only control runs (`gemma4-task-controls-r2`, `-r3`) to drop any
  task whose verdict flips (flaky tests), as SWE-bench does.
- **A7 · Leaderboard.** One public score has a 95% CI of about ±0.09 (0.12 → [0.06, 0.23]). It is a sanity check
  with tolerance ±2 SE, not a selection tool; the private leaderboard is the only confirmatory number.
- **A8 · Labels for the paper.** Exploratory: failure taxonomy, solved-vs-unsolved correlations, E1, E3, E3.1,
  reproduce-first behaviour, pooled-reference choices, practice-vs-leaderboard ratio, graph-tool misuse.
  Confirmatory: E2's crash elimination; the final version vs the baseline on the held-out set; E6 if its hypothesis
  is committed before it runs.
- **Open:** publishing transcripts (needed for Verifiability) waits on a check of the competition's data rules;
  the wheelhouse dataset version is not yet pinned.

## 8. Results log

### E0 · repeat of the unchanged baseline (2026-10-18, kernel `gemma4-e0`)

| | Run 1 (`gemma4-practice30`) | E0 (`gemma4-e0`) |
|---|---|---|
| Solved | 11 / 30 | 12 / 30 |
| Timeouts | 15 | 11 |
| Context crashes (32K) | 1 | **4** |
| Avg seconds per task | 237 | 233 |
| Sec/step, solved vs unsolved | 8.6 vs 15.9 | 9.2 vs 17.9 |
| Never edited | 7 | 7 |

- **Noise band: 3 of 30 tasks flipped** (gained `fastapi_11194`, `rich_3043`; lost `rich_4077`), about 10%.
  Net +1 with no change at all, which confirms that a +1 or +2 result means nothing on its own.
- **Reference for E1 onward** (pooled over both runs):
  - always solved (10): fastapi_13537, fastapi_14458, fastapi_14786, fastapi_14794, fastapi_9555, rich_2725, rich_2943, rich_3454, rich_3518, rich_3905
  - flaky, ignored (3): rich_4077, fastapi_11194, rich_3043
  - never solved (17): all others. A gain must come from these; a loss from the always-solved 10.
- **The failure pattern replicated**: unsolved tasks again took about 2x longer per step with about 2x the thinking,
  and the same 7-task "never edited" count. The error analysis is stable, not a one-run artefact.
- **Context crashes rose from 1 to 4.** Each crash threw away a finished task. This strengthens the case for E2.
  Open question for the owner: run E2 (output limit) before E1 (thinking budget), since crashes are deterministic
  and also interfere with measuring E1.
- Files: `experiments/e0/` (results, per-task trace stats, patches).

### E2 · output limit 16,384 → 8,192 (launched 2026-10-18, kernel `gemma4-e2`)

- The only change: `max_output_tokens` in `submission/configs/sampling.yaml` (shared by the main and helper agent).
  Verified by diffing the embedded agent files of the E0 and E2 notebooks: 1 line in 1 of 8 files.
- Target metric: context crashes (reference: 1 and 4). Also watched: timeouts, seconds per step, solved.
- **Result (2026-10-18): KEPT** by rule (b): the targeted metric improved by 100% with net 0 solved.

| | Run 1 | E0 | **E2** |
|---|---|---|---|
| Solved | 11 | 12 | **13** |
| Context crashes (task-ending) | 1 | 4 | **0** |
| Timeouts | 15 | 11 | 15 |
| Empty patch (never edited) | 7 | 7 | 6 |
| Avg / max seconds per task | 237 / 499 | 233 / 276 | 245 / **572** |

- Gains: `rich_3278`. Losses: `rich_2725` (timed out). Net 0. All 3 flaky tasks solved this time (not counted).
- **One helper-agent overflow remains**: on `rich_3472` the analyzer sub-agent was used (first time in any run) and its
  24,577-token prompt + 8,192 output passed 32,768. It failed only that tool call; the task continued and timed out.
- ~~New risk: overrunning the time cap.~~ **Corrected 2026-10-19: false alarm.** The 572 s for `rich_3772` is total time
  including ~300 s of grading (its tests are slow); the agent itself never exceeded ~271 s in any run. Grading time is
  excluded from the 12-hour limit, so no mitigation is needed.
- Graph tools were misused once: the agent searched for the issue number ("3417") instead of a symbol (evidence for E6).
- **New reference for E1** *(my call)*: pool all three runs (Run 1, E0, E2). A crash fix should not change how
  non-crashing tasks behave, and three runs give a firmer split:
  - always solved, 3/3 (9): fastapi_13537, fastapi_14458, fastapi_14786, fastapi_14794, fastapi_9555, rich_2943, rich_3454, rich_3518, rich_3905
  - flaky, 1-2/3 (5): fastapi_11194, rich_2725, rich_3043, rich_3278, rich_4077 (ignored)
  - never solved, 0/3 (16): all others
- Leaderboard: not submitted yet; the first submission is still pending, and Kaggle allows only one pending at a time.
- Files: `experiments/e2/`.

### E1 · thinking budget 4096 → 2048 (launched 2026-10-18 ~20:50, kernel `gemma4-e1`)

- The only change vs. E2: `thinking_budget` in `submission/configs/sampling.yaml` (E2's 8,192 output limit stays).
  Verified by diffing the embedded agent files of the E2 and E1 notebooks: 1 line in 1 of 8 files.
- Target metric: timeouts and seconds per step (reference: 15/11/15 timeouts; ~14-18 s per step on unsolved tasks).
- Judged against the pooled 3-run reference: 9 always, 5 flaky, 16 never.
- **Result (2026-10-18 23:35): NOT KEPT.** Config reverted to `thinking_budget: 4096`; E2 remains the current version.

| | Run 1 | E0 | E2 | **E1** |
|---|---|---|---|---|
| Solved | 11 | 12 | 13 | **12** |
| Timeouts | 15 | 11 | 15 | **15** |
| Context crashes | 1 | 4 | 0 | **0** |
| Mean seconds per step | 9.9 | 10.0 | 10.1 | **9.3** |
| Longest single step (output tokens) | 4,538 | 4,256 | 4,139 | **2,262** |
| Steps over 2,048 tokens | 9 | 11 | 12 | 13 (capped) |

- Gains: `fastapi_9753`, `rich_3777`. Loss: `rich_3454`. Net +1, inside the noise (rule a fails).
- Timeouts unchanged and seconds per step only -7%, below the 20% bar (rule b fails).
- **Why it barely mattered (the lesson):** the cap worked (longest step 4,500 → 2,262 tokens) but only ~2% of steps
  ever exceed 2,048 tokens; 95% are under ~1,000. Time is lost to **many ordinary steps** (~25 steps × ~10 s fills the
  4.5 minutes), not to rare thinking bursts. Our earlier "overthinking" diagnosis was right about the worst cases
  but wrong about where most of the time goes.
- **Consequence for the plan:** the main lever is the **number of steps**, which is E3's target (edit early, stop
  wandering). E1 stays a candidate for the weekly spare run only if E3 leaves time-per-step as the bottleneck.
- Files: `experiments/e1/`.

### E3 · prompt v2 (launched 2026-10-19 ~00:00, kernel `gemma4-e3`)

- The only change vs. E2: `submission/prompts/system.md` replaced by prompt v2 (`experiments/e3/system_v2_draft.md`,
  commit `0a95530`, sha256 6d32dab2…), approved by the owner after two review rounds:
  research on standard practice, then a check against the harness's own injected instructions
  (fixed: final text reply after `submit_patch`; glance at tests while locating; removed FastAPI-specific and
  duplicate rules). `sampling.yaml` settings identical to E2 (only a comment differs).
- Rules and the failure each targets: step budget with first edit by step 8 (never-edited), one tool call per
  step and short thinking (slow steps), run code instead of tracing (overthinking), no re-reading (wandering),
  symbol names for graph tools ("3417" misuse), vague-issue rule (wandering), old tests may encode the bug
  (`rich_3043`), exact wording (`fastapi_14479`), edit-safety rules (failed/repeated edits).
- Judged against E2 as the current version, with the pooled reference (9 always, 5 flaky, 16 never).
  Main metrics: never-edited (E2: 6), timeouts (E2: 15), solved. Rule compliance also checked in traces:
  first-edit time, re-reads, repeated identical calls, tool errors.
- Standard-practice basis: bundled prompt version judged on the same task set, then leave-one-out ablation
  only if it wins (SWE-agent, OpenAI GPT-4.1 guide); see research notes in the conversation record.
- **Result (2026-10-19): INCONCLUSIVE, not adopted by the rule.** Best score so far, but the targeted behaviour moved
  the wrong way.

| | E2 (current) | **E3** |
|---|---|---|
| Solved | 13 | **14** |
| Losses among the 9 always-solved | 1 | **0** |
| Gains among the 16 never-solved | — | 2 (`fastapi_9753`, `rich_3777`; both were also E1's gains) |
| Timeouts | 15 | 14 |
| Tasks with no source change | 6 | **8** |
| First source edit, solved / unsolved tasks | 65 s / 108 s | **97 s / 153 s** |
| Submitted explicitly | 12 | 15 |
| Mean seconds per task | 245 | 224 |

- Rule (a): net +2 < 3. Rule (b): the targeted metric (never-edited) got worse, 6 → 8. Not adopted.
- **Compliance check (the key finding):** the "first edit by step 8" rule was mostly ignored. Prompt v2 pushed Gemma
  toward *reproduce first*: 3 of the 8 empty tasks only wrote `/tmp/repro.py` and never edited source. This helped the
  solvable tasks (more explicit submits, zero losses) but delayed edits on hard ones.
- **Measurement bug fixed:** `analysis/analyze_traces.py` counted `/tmp` scratch files as edits. It now reports source
  edits, scratch writes and agent-only seconds separately; all runs' stats were recomputed.
- Leaderboard: the first submission (official sample + 4.5 min budget) scored **0.12** public, while the same config
  solved 11-12/30 (37-40%) on practice. Practice overestimates the leaderboard about 3x, consistent with harder,
  unseen projects in the hidden set (and with forum reports).
- Files: `experiments/e3/` (results, trace stats, patches, the approved prompt).
- Live prompt reverted to the E2 version after this result (commit `76311af`).

### E3.1 · prompt v2.1 (launched 2026-10-19 ~08:30, kernel `gemma4-e3-1`, this week's spare run)

- Owner's choice for the spare run (over repeating E3 unchanged): fix the observed non-compliance.
- Prompt v2.1 = v2 with exactly two lines changed (`experiments/e3_1/system_v2_1.md`):
  "first edit **to the source code** by step 8; a script in `/tmp` does not count as an edit" and
  "run a one-line `python3 -c` check; no longer reproduction scripts before the first source edit".
- Verified: only `prompts/system.md` differs from E2 (settings identical); embedded prompt equals v2.1.
- Judged against E2 (current version) with the same pooled reference. Main metrics: tasks with no source change
  (E2: 6, E3: 8), first source edit time, solved. Also compared with E3 to see if the fix changed behaviour.
- Leaderboard: owner chose to hold today's submission until E3.1 is in, then submit the best version.
- **Result (2026-10-19): NOT ADOPTED (exploratory).**

| | E2 (current) | E3 | **E3.1** |
|---|---|---|---|
| Solved | 13 | 14 | **15** |
| Gains / losses vs E2 | — | — | 2 / 0 (`rich_2725`, `rich_3506`), McNemar p = 0.50, CI [+0.0, +16.7] pp |
| Gains / losses vs pooled reference (run 1, E0, E2) | — | — | 1 / 0, net +1 |
| Timeouts | 15 | 14 | 12 |
| Tasks with no source change | 6 | 8 | **6** |
| Tasks that wrote `/tmp` scratch files | 0 | 21 | **17** |
| First source edit or end, median | 84 s | 141 s | **125 s** |

- Rule (a): net +1 < 3. Rule (b): the targeted metric (no source change) is back to E2's 6, not better; timeouts
  15 → 12 is below the 5-timeout noise threshold (A3). Not adopted.
- **Compliance:** the two-line fix only partly worked. Scratch-script tasks fell 21 → 17 and empty tasks 8 → 6, but
  Gemma still edits later than with the official prompt (median 125 s vs 84 s). A sentence in the prompt is not
  enough to override its "reproduce first" habit; a structural change (E5, a separate find/fix step) is the better lever.
- **Pattern worth checking:** the two v2-family runs solved 14 and 15; the three E2-style runs solved 11, 12, 13.
  Against the pooled reference E3.1's CI is [+2.2, +18.9] pp, the first one not to cross zero, but this run was
  exploratory and the reference mixes configs. Per A4, this earns a **replicate** next week (confirmatory), not adoption.
- Files: `experiments/e3_1/` (results, trace stats, patches, prompt).

### A6 result · task-check repeats (2026-10-19)

- 128 of 129 tasks gave the same verdict in all three control runs. The one flip, `rich_3782` (broken → trustworthy
  → trustworthy), is in neither the dev set nor the held-out set and stays excluded. No changes to `practice30.json`
  or `heldout30.json`.

### Week of Oct 24 · E5/E6 design runs (spec `2026-10-19-e5-e6-structure-vs-prompt-design.md`, plan `2026-10-23-e5-e6-oracle.md`)

Quota on 2026-10-24: 30 h, 0 used; next reset 2026-10-31 00:00 UTC. Gate G4 passed (pooled split 35/29/21).
Baseline for H1a from G4: first write was a source edit in E2 24 of 24 writing tasks, E3.1 10 of 26.

#### Run 1 · ORACLE (launched 2026-10-24, kernel `gemma4-oracle`, confirmatory for H2)

- Arm: E2 unchanged, plus `hints_text` = gold source files and functions (`experiments/oracle/hints.json`). Practice
  only, never submitted.
- H2 (written before launch): ORACLE solves more than the E2-style pooled mean of 12.
- Scheduling rule: solved ≥ 15 → E6 stays this week; solved ≤ 14 → runs 5-6 become E5/ORACLE runs. One run is
  inside the noise band, so the paper's bottleneck claim needs ORACLE r2.
- Also recorded: `gold_files_edited` (did the patch touch the hinted files), first write kind, timeouts.
- **Result (2026-10-24): 14/30 solved.** vs pooled reference: gains 1, losses 1, net 0; +6.7 pp, 95% CI [-4.4, +17.8].
  vs E2: 14 vs 13, McNemar p = 1.00. Timeouts 14. Run clean (commit a8f5039, harness sha ok, 4 GPUs).
- **Scheduling rule applied: 14 ≤ 14 → E6 is deprioritized this week**; runs 5-6 become E5/ORACLE runs.
- H2: not supported by this run (+2 over the pooled mean, inside the noise). ORACLE r2 is needed for the paper claim.
- **Where failures moved** (unsolved tasks, by patch files): E2 no source edit 6 / wrong files 8 / right files 3 →
  ORACLE 3 / 3 / 10. Knowing the location almost removed "never edited" and "wrong file", but most of those tasks
  then failed on the fix itself or ran out of time (24 of 30 patches touched every gold file; only 14 solved).
  Exploratory reading: at a 4.5-minute budget, localization is not the main bottleneck for E2; fixing correctly in
  time is.

#### Offline gates (2026-10-24)

- G1 passed: `tools/check_submission.py` (competition validator + compiler, google-adk 1.36.1, harness wheels) gives
  OK for `submission/`, `experiments/e5/submission`, `experiments/e6/submission`; a copy with a stray `{foo}` fails.
- G2 passed: `tools/sim_pipeline.py` (real ADK, scripted model) shows the localizer's answer reaches the fixer
  through `{localization?}` and the harness task message reaches the fixer, for E5 and E6. Known cost recorded: one
  continuation nudge re-runs the localizer (2 localizer passes). A copy without `output_key` fails the check.
- G4 passed earlier (35/29/21).
- G3 FAILED by the pre-registered rule (graph hit rate must be at least grep's): `search_similar_code` put all gold
  files in its top 5 for 8 of 30 tasks, grep for 11 of 30 (`experiments/graph_probe/graph_probe.csv`, kernel
  `gemma4-graph-probe` v3; v1 and v2 failed on two notebook bugs, fixed with tests). The two methods are
  complementary: graph-only hits 4, grep-only hits 7, either 15 of 30. Caveat: symbols come from issue text, and
  7 rich issues yield no usable code names (only github.com/CHANGELOG), which handicaps both methods equally.
- Consequence (spec section 5): E6 runs as "graph-first" (E5's localizer tools, prompt requires graph calls before
  any grep). RQ3 restated before launch: does a dedicated graph-first stage make the model use graph tools (H3a),
  and does that change localization accuracy vs E5? H3b is dropped; this probe is reported as the RQ3 evidence that
  graph search loses to grep on these repos, consistent with LocAgent's ablation.
- Prompts approved by the owner 2026-10-24.

#### Run 2 · E5 r1 (launched 2026-10-24, kernel `gemma4-e5`, confirmatory for H1a/H1b)

- Arm: `experiments/e5/submission` (SequentialAgent localizer → fixer; owner-approved prompts; E2 settings).
- H1a (written before launch): among tasks with any file write, the share whose first write is a source edit is at
  least 25 percentage points above E3.1's (10 of 26 = 38%), i.e. at least 63%, in both E5 runs.
- H1b: tasks ending with no source edit are no more than E2's 6, in both E5 runs.
- Also recorded: finder file/function hit rate vs gold, finder share of time, nudges and localizer re-runs, solved,
  timeouts; paired comparisons vs the E2 pooled reference and vs E3.1.
- Stop rules: more than 3 harness-level failures → fix and re-run, not counted; median finder time above half of the
  median agent time → run 4 becomes E5b (revised localizer prompt, committed before launch) instead of E5 r2.
- **Result (2026-10-24): 10/30 solved.** vs pooled reference: gains 0, losses 2, net -2; -6.7 pp, CI [-18.9, +3.3].
  vs E2: 10 vs 13, McNemar p = 0.375. vs E3.1: 10 vs 15, p = 0.062, CI [-30.0, -3.3]. Timeouts 18. Run clean
  (commit 2511c4f, harness sha ok, 4 GPUs). No nudges, no localizer re-runs.
- **Stop rule triggered:** the localizer took a median 177 s of a median 231 s of agent time (77%), with a median of
  11 tool calls despite the prompt's "about 8". So run 4 becomes **E5b**, not E5 r2.
- H1a: 13 of 13 tasks that wrote a file wrote source first (100% ≥ 63%), and no task wrote a scratch file (E3.1: 17).
  Met, but only 13 tasks wrote anything at all, so this is weak support.
- H1b: **failed**: 18 tasks ended with no source edit (E2: 6). The fixer often had no time left.
- Localizer accuracy: named every gold file on 16 of 30 tasks; every gold function on 8 of 28.
- Exploratory reading: the structure enforced exactly what it controls (no edits and no scratch files in stage 1,
  zero `/tmp` scripts), and what was left to the prompt (stage 1's length) was again not followed. Same lesson as
  E3/E3.1, now inside the pipeline.

#### Owner decisions after runs 1-2 (2026-10-24)

- E5b = localizer with **no tools**: it answers in one step from the issue and the workspace file list in the task
  message (Agentless's first stage), so stage 1's length is fixed by structure, not by the prompt. Chosen over a
  stricter prompt ("at most 5 calls"), which E3, E3.1 and E5 suggest Gemma would ignore. Deviation from the stop
  rule's wording ("revised localizer prompt"), recorded here: the revision is structural.
- Runs left this week (about 21 h): run 3 E3.1 r2 (now), run 4 E5b r1, run 5 E5b r2, run 6 ORACLE r2.

#### Run 3 · E3.1 r2 (launched 2026-10-24, kernel `gemma4-e3-1-r2`, confirmatory)

- Arm: `submission/` with `prompts/system.md` = `experiments/e3_1/system_v2_1.md` (identical to E3.1 r1).
- Predictions written before launch: (1) the prompt rule backfires again: first write is a `/tmp` script on at least
  10 of the tasks that write a file (r1: 16 of 26); (2) the v2 family beats the E2 style: E3.1 r2 solves at least
  13 (r1: 15; E2-style runs 11, 12, 13). Pooled over r1 and r2, compared with the pooled E2 reference.
- **Result (2026-10-24): 13/30 solved.** Run clean (commit f133a4e, harness sha ok, 4 GPUs). Timeouts 14.
- Prediction 1 **held**: first write was a `/tmp` script on 14 of 24 writing tasks (r1: 16 of 26). The backfire
  replicates: pooled over both runs, 30 of 50 writing tasks (60%) started with a scratch script, vs 0 of 24 for E2.
- Prediction 2 **held, barely**: 13 ≥ 13. vs pooled reference net +1, +3.3 pp, CI [-5.6, +12.2]; vs E3.1 r1 13 vs
  15, p = 0.625. Pooled v2.1 solves 28 of 60 (47%) vs E2-style 36 of 90 (40%): not distinguishable from noise.

#### Run 4 · E5b r1 (launched 2026-10-24, kernel `gemma4-e5b`, confirmatory for H1a/H1b with E5b r2)

- Arm: `experiments/e5b/submission`: E5 with a tool-less localizer (one reply from the issue and the 3-level
  directory tree in the task message). Fixer unchanged. Prompt approved by the owner 2026-10-24.
- Predictions written before launch: (1) structure fixes stage 1's length: median localizer time at most 60 s;
  (2) H1a: at least 63% of writing tasks write source first; (3) H1b: no more than 6 tasks end with no source edit;
  (4) solved at least E5's 10 (exploratory; compared with the E2 pooled reference and with E3.1 r1+r2).
- Also recorded: localizer file/function hit rate (expected lower than E5's 16/30 because it cannot read code).
- **Result (2026-10-24): 12/30 solved.** Run clean (commit 1a691d7, harness sha ok, 4 GPUs). Timeouts 16.
- Prediction 1 **held**: median localizer time 11 s (E5: 177 s); one task took 168 s after a nudge re-ran it.
- Prediction 2 (H1a) **held**: 22 of 22 writing tasks wrote source first; zero scratch scripts.
- Prediction 3 (H1b) **failed**: 8 tasks ended with no source edit (bar: 6; E5: 18).
- Prediction 4 **held**: 12 ≥ 10. vs pooled reference net -2, 0.0 pp, CI [-12.2, +10.0]; vs E2 12 vs 13, p = 1.00;
  vs E5 12 vs 10, p = 0.688; vs E3.1 r1 12 vs 15, p = 0.25.
- Localizer accuracy, as expected lower than E5: all gold files named on 12 of 30 (E5: 16), functions 5 of 28.
- Fixer's first source edit came a median 116 s after it started.
- Exploratory reading: limiting stage 1 by structure worked exactly (11 s), and kept the behavioural effect
  (100% source-first, 0 scratch), but the score only returned to E2's level. Consistent with ORACLE: better or
  earlier location information does not buy solves at this budget; the fix itself is the bottleneck.

#### Runs 5-6 (launched 2026-10-24; quota before launch: 12.8 h left)

- **Run 5 · E5b r2** (`gemma4-e5b-r2`), same notebook config as run 4. Confirmatory predictions, judged on r2 alone
  and pooled with r1: median localizer time at most 60 s; at least 63% of writing tasks write source first; no more
  than 6 tasks with no source edit (failed in r1 with 8); solved within the E2 pooled range (11-13).
- **Run 6 · ORACLE r2** (`gemma4-oracle-r2`), same as run 1. Prediction for the bottleneck claim (C3): with the
  location given, unsolved tasks are dominated by "right files, wrong fix" (at least half of unsolved, r1: 10 of 16)
  and solved stays within 2 of the E2 pooled mean (r1: 14).
- **Run 5 result (2026-10-24): E5b r2 11/30.** Clean (03a4f80, sha ok, 4 GPUs). Timeouts 17.
  - Localizer median 11 s: **held** (r1: 11 s). Source-first 23 of 23, zero scratch: **held** (pooled 45 of 45).
  - No source edit 7: **failed** (bar 6; r1: 8). H1b fails in both runs, so it is not supported.
  - Solved 11, within 11-13: **held**. vs r1: 11 vs 12, p = 1.00; vs pooled reference net 0, CI [-15.6, +7.8].
  - Localizer named all gold files on 12 of 30 (r1: 12).
- **Run 6 result (2026-10-24): ORACLE r2 13/30.** Sha ok, 4 GPUs; build flag dirty only because of the uncommitted
  e5b_r2 notebook folder (see ledger), code at 03a4f80. Timeouts 14.
  - Solved 13, within 2 of 12: **held**. vs r1: 13 vs 14, p = 1.00; vs pooled reference net +2, CI [-7.8, +15.6].
  - "Right files, wrong fix" at least half of unsolved: **failed narrowly** (8 of 17; needed 8.5). Unsolved split:
    no source edit 8 / wrong files 1 / right files 8.
  - Pooled ORACLE r1+r2: 27 of 60 (45%) vs E2-style 36 of 90 (40%). Unsolved pooled: no source edit 11, wrong
    files 4, right files wrong fix 18. With the location given, only 4 of 33 failures are about the wrong place;
    the rest are wrong fixes or not finishing in time. C3 is restated accordingly (location rarely the failure
    once given; given location does not raise solves detectably).

### CORRECTION 2026-10-24 (independent code review of the measurement code)

The whole-branch review found that `first_write_kind`, `edits` and `patch_overlap` treated any path outside `/tmp`
as source code. Real traces show that the reference agent's first write is usually a reproduction script at the
repository root (`reproduce_issue.py`, `repro.py`), and the E3.1 prompt explicitly says to put scratch scripts in
`/tmp`. So the earlier metric measured where scripts were saved, not whether the agent edited source first.
Fixed (tests first): source = a file inside a package folder that is not a test or repro script; repo-root new
files, tests and `/tmp` are scratch; redirect regex no longer matches `->`/`>=` or quoted code; path-less writes are
ignored; the fixer clock starts when the localizer's last step ends; steps without token metrics are ignored for
compaction. All runs were recomputed. Entries above are kept as written; the corrected numbers below supersede them.

| Arm | Runs | Source-first / writing tasks | No source edit | Unsolved: no edit / wrong files / right files |
|---|---|---|---|---|
| Reference (Run 1, E0, E2) | 3 | 6/23, 8/23, 4/24 = **18/70 (26%)** | 12, 9, 11 | E2: 11 / 3 / 3 |
| E3 (prompt v2) | 1 | 9/25 | 10 | 10 / 2 / 4 |
| E3.1 (prompt v2.1) | 2 | 10/26, 9/24 = **19/50 (38%)** | 6, 10 | r1: 7 / 4 / 4 |
| E5 | 1 | 10/13 | 18 | 18 / 0.5 / 1.5 |
| E5b | 2 | 13/21, 11/23 = **24/44 (55%)** | 12, 12 | 14 / 2 / 2; 13 / 1.5 / 4.5 |
| ORACLE | 2 | 12/27, 10/23 | 6, 8 | 6 / 0 / 10; 9 / 0 / 8 |

- Fisher exact, source-first share: E3.1 vs reference 38% vs 26%, p = 0.17 (not significant); pipeline arms E5+E5b
  vs reference 34/57 (60%) vs 26%, p = 0.0001; E5b alone p = 0.003.
- G4's pooled split (Run 1, E0, E2, E3, E3.1) is 50 / 14 / 21, not 35 / 29 / 21: most failures never edit source.
- Verdict changes:
  - "The E3.1 rule backfired (30 of 50 scratch-first)" is **withdrawn**. The rule moved scratch scripts to `/tmp`
    as instructed and did not significantly change editing order.
  - H1a as pre-registered used the `/tmp` definition written in the spec, and the code matched it; under the
    corrected definition E5 meets the 63% bar (10/13, 77%) and E5b does not (62%, 48%). Reported both ways.
  - H1b's bar "E2: 6" becomes 11 under the corrected definition; E5b (12, 12) is not better than the reference.
  - E5b's "zero scratch scripts" is withdrawn: its fixer still wrote a repro script first on 20 of 44 tasks.
  - ORACLE: wrong-file failures drop to 0 in both runs (reference E2: 3); "never edited" goes from 11 (E2) to 6
    and 9. Solve rate unchanged within noise.
- ORACLE hint caveat: function names come from diff hunk headers, which name the nearest def before a hunk; on
  about 4 tasks the hinted function was wrong (e.g. a nested helper named instead of the enclosing function that changed).
  Files were always right. Future ORACLE hints name files only.
- The localizer timing results (E5 177 s with a prompt limit ignored; E5b 11 s by structure) are unaffected.

### Week of Oct 31 · held-out confirmation (APPROVED by owner 2026-10-24; locked, predictions as below)

- Amendment A9 (approved 2026-10-24): the held-out check uses **41 tasks** = `heldout30.json` (seed 20261019) plus the 11
  trusted tasks never used (FastAPI 4, Rich 7). None of the 41 has been looked at while designing arms. More tasks
  give more power on the one comparison that counts as confirmatory.
- Runs (about 6 h of quota each at 41 tasks; 30 h available): E2, E3.1, E5b, ORACLE on the 41 tasks, back to back in
  that order, plus one spare for a failed run. No other GPU runs that week.
- Predictions (confirmatory; tests named in advance):
  - (Revised after the 2026-10-24 correction; approved 2026-10-24.) C1 (literal compliance): among
    scratch-first tasks, E3.1 puts the script under /tmp in at least 80%, E2 in at most 20% (Fisher p < 0.05).
    The source-first difference E3.1 minus E2 is reported as an estimate with a 95% CI; we make no "no effect"
    claim, because a non-significant test cannot show absence of an effect. C2: E5b's source-first share exceeds E2's (Fisher p < 0.05);
    localizer median at most 60 s.
  - C3: ORACLE solves at most 4 more tasks than E2 (about 10 pp) and, among ORACLE's unsolved tasks, at most 15%
    touched only wrong files. ORACLE hints name files only (no function names).
  - Solve rates for all arms are reported with exact McNemar vs E2 and bootstrap CIs; no solve-rate claim is
    pre-registered (power is too low to promise one).
- Builder work before Oct 31 (no GPU): task-list parameter for arms (`heldout41`), ORACLE hints for the 41 tasks,
  `analysis/paper_tables.py` so every number in the paper is generated from the CSVs, Fisher test in `compare.py`.
- Builder work done 2026-10-31 (tests first): `experiments/heldout41.json` (made by `experiments/make_heldout41.py`;
  FastAPI 16, Rich 25; committed-file sha256 prefix 85640eb6ba3d6e8f (of the committed LF file); all 41 trusted), arms `e2_h41`, `e3_1_h41`,
  `e5b_h41`, `oracle_h41`, files-only hints (`python analysis/gold.py hints heldout41`, git-ignored),
  `compare.fisher_exact`, trace column `first_write_in_tmp`. `paper_tables.py` still to do.

#### Amendment A10 (2026-10-31, after an independent methodology review, BEFORE any held-out data was seen)

Supersedes the C1-C3 wording above where they differ. Analysis code frozen at commit `352a0dd`
(`analysis/heldout_tests.py`, run as `python analysis/heldout_tests.py e2_h41 e3_1_h41 e5b_h41 oracle_h41`).
A dry run on the dev set (practice tasks, not held-out) passes all three tests on both dev replicates.

- **Fixed-sequence testing** C1 then C2 then C3, each at alpha 0.05, stopping at the first failure; later claims
  are reported as not tested.
- **C1, manipulation check** (literal compliance): among scratch-first tasks, E3.1 puts the script under /tmp in at
  least 80% AND E2 in at most 20% AND one-sided Fisher p < 0.05.
- **C2, primary**: per task over all valid tasks, "first file write is a source edit" (a task with no write = 0);
  E5b vs E2, one-sided exact McNemar on discordant tasks, p < 0.05. Sensitivity (must point the same way):
  writers-only one-sided Fisher. Manipulation check: E5b localizer median at most 60 s. Expected power is about
  0.6 at the dev effect size; a null is reported as "not detected", with the estimate and CI, never as "no effect".
- **C3**: the one-sided 95% upper bound (paired bootstrap, 10,000 resamples, seed 20261019) of the ORACLE minus E2
  solve-rate difference is below +15 pp. Scope: file-level location, at this budget. Manipulation check: share of
  ORACLE's unsolved tasks with patch_overlap == none (touched only wrong files).
- **Estimates, no test**: source-first differences E5b minus E3.1 (the ask-vs-enforce comparison in the title),
  E5b minus ORACLE (structure beyond location information) and E3.1 minus E2, each with a 95% bootstrap CI.
- **Harness failures**: a task where any arm's gold patch fails, or that ends in an error other than the session
  timeout, is dropped from every paired comparison.
- **Runs in parallel**: the four arms launch together (amends "back to back in that order"), so all arms run under
  the same conditions. Launch time, GPUs and sec/step are recorded per run.
- **Spare run**: if no run fails, it becomes E5b r2 on the same 41 tasks, a replication; primary tests use r1 only
  and r2 is reported as agreement in direction.
- **Per-repo** source-first counts are reported (FastAPI 16, Rich 25 tasks).
- **Disclosed confounds**: E5b's fixer receives location notes and is told to start by editing those locations, so
  C2 mixes no-edit structure, handed-over location and a prompt instruction (the E5b minus ORACLE estimate
  addresses this); E5b drops the rarely used helper; held-out ORACLE is files-only, unlike dev ORACLE; the fixer
  preamble says the localizer read the code, which is not true for E5b (wording kept so the arm is unchanged); the
  dev reference pool includes Run 1 (16,384 output limit); vLLM sampling is not deterministic (tasks are the unit).

#### Held-out launches (2026-10-31)

- All four notebooks built in one process from commit 61c7f8b (uncommitted changes: none; 41 tasks each).
- 10:41 IST: `gemma4-e2-h41` and `gemma4-e3-1-h41` launched. Kaggle refused the other two ("Maximum batch GPU
  session count of 2 reached"), so `gemma4-e5b-h41` and `gemma4-oracle-h41` launch, from the same built notebooks,
  when the first pair finishes. Deviation from "launch together", recorded here; it only affects time of day.
- 15:12 IST: `gemma4-e5b-h41` and `gemma4-oracle-h41` launched from the same built notebooks. All four runs: built
  from 61c7f8b, no uncommitted changes, 4 x L4, harness check OK, 41/41 tasks, no gold failures, no errors other
  than the session timeout (no task dropped).

#### Held-out results (2026-10-31, confirmatory, as pre-registered in A10)

Run: `python analysis/heldout_tests.py e2_h41 e3_1_h41 e5b_h41 oracle_h41` (analysis code unchanged since 352a0dd).
Output: `experiments/heldout_tests.json`. Solves: E2 14/41, E3.1 13/41, E5b 10/41, ORACLE 12/41.

| Claim | Result | Status |
|---|---|---|
| C1 /tmp compliance | E3.1 20/20 scratch-first under /tmp, E2 0/25; one-sided Fisher p = 3e-13 | **pass** |
| C2 structure raises source-first | E5b 11/41 vs E2 10/41; discordant b = 5, c = 4; one-sided McNemar p = 0.50; writers-only Fisher p = 0.37; localizer median 13.8 s (check met) | **fail** |
| C3 location bound | ORACLE - E2 = -4.9 pp, one-sided upper bound +2.4 pp; ORACLE wrong-files-only share 0.0 | **not tested** (sequence stopped at C2); reported as an estimate only |

Estimates (source-first difference, 95% bootstrap CI): E5b - E3.1 -4.9 pp [-22.0, +12.2]; E5b - ORACLE -2.4 pp
[-14.6, +9.8]; E3.1 - E2 +7.3 pp [-7.3, +22.0]. Per repo (E2 / E3.1 / E5b / ORACLE): FastAPI 4/5/6/7, Rich 6/8/5/5.

Reading: the agent follows a literal instruction (C1). The dev-set finding that a no-tool localizer makes the fixer
start with a source edit (dev: 24/44 writers) was **not replicated** on held-out tasks (11/31 writers); per the
pre-registration this is "not detected", with the estimate and CI above, not "no effect". The localizer did run
fast (manipulation check met), so the arm worked as designed; the fixer still wrote a scratch script first in 20
of 41 tasks. C3 is not claimed. Spare run (E5b r2 on heldout41) is available under A10; launch needs owner approval.
- Owner decision (2026-10-31): spare run **not used**. It could not change the C2 verdict (primary uses r1 only);
  quota is kept. No further runs for the paper; Draft 3 written from these results (`docs/paper/draft.md`, tables
  generated by `analysis/paper_tables.py`).

#### Paper submitted (2026-10-31)

Draft 4 (after an independent review), submitted by the owner as a Kaggle Writeup on the Paper Track:
"Asking vs. Adding a Stage: A Pre-Registered Test on a Gemma 4 Coding Agent". Public code:
https://github.com/kb2326/gemma4-ask-or-enforce ; public notebook recomputing every table and test:
https://www.kaggle.com/code/karthickbalaje/asking-vs-adding-a-stage-reproduce-tables .

### Main competition · E7 budget block (APPROVED by owner 2026-11-04; predictions locked as below)

- Built 2026-11-04 (tests first, `notebooks/test_build.py` all pass; `tools/check_submission.py` OK for
  `experiments/e7/submission`): halves by `experiments/make_halves.py` (A: fastapi 7 / rich 8, B: fastapi 6 /
  rich 9); arms `e7_a`, `e7_b`, `e7_submit` (kernels `gemma4-e7-a`, `gemma4-e7-b`, `gemma4-e7-submit`).
  Trace columns `first_edit_call` and `saw_budget_warning` (M1) added in 9331413, before any result was read.
- Launched 2026-11-04 from commit 81bf1a4 (agent and notebook files clean): `gemma4-e7-submit` (zip) and
  `gemma4-e7-a` (half A, 15 tasks). Quota before launch: 18,972 s left (refresh Nov 7 00:00 UTC).
- Leaderboard: E7 zip (validator OK, 172 KiB) submitted by the owner 2026-11-04 04:23 UTC, ref 57970675.
- Half A finished 2026-11-04 (~2.7 h GPU). Health check only, solves not read: 15/15 rows and patches,
  4×L4, 0 tracebacks, budgets 240 s / 28 / 8 min confirmed in the run's `eval_config.yaml`; 2 budget stops
  (one 8-min wall, one 28-call cap), no harness errors. Saved to `experiments/e7/halfA/` (gitignored).
  ~2.6 h quota left, too little for half B: it runs after the Nov 7 reset.
- Leaderboard result: **0.18** (E2 and baseline 0.12). Below the 0.21 clear-signal bar; same direction as below.
- Half B launched 2026-11-07 13:10 UTC from 421142c (notebook identical to half A except task list and commit),
  finished; same health check: 15/15, 4×L4, 0 tracebacks, 7 budget stops (6 clock, 1 call cap), no harness errors.
  Halves merged into `experiments/e7` (`results.csv`, `trace_stats.csv`, `patches/`) and read for the first time.

**Result (2026-11-08):**
- Solved **15/30** (reference 11 / 12 / 13, mean 12). `compare.py`: gains 1 (fastapi_15589), losses 0, net **+1**,
  5 flaky; solve-rate difference +0.100, bootstrap 95% CI [+0.033, +0.189].
- **P1 holds:** failed-and-never-edited **5** (reference 12 / 9 / 11; prediction ≤ 6).
- **P2 fails:** net +1 < +3. Most of the +3 vs the reference mean comes from flaky tasks, which rule (a) ignores.
- **Decision rule: ADOPT** (P1 holds with net ≥ 0). E7 becomes the base config.
- **Safety: breached on our estimate.** Mean agent time 271 s/task (community 144 s); 129 × (271 + 35) s = 10.9 h,
  over the 10 h line. The real leaderboard run of this config did finish and score, so the hidden-set limit was
  not hit, but the margin is thinner than planned. Any later change that slows the agent must be checked against it.
- M1: 16 tasks saw the warning; 11 reached call 19 without an edit, 4 of them then edited inside the warning
  window (3 solved). Median first edit at call 15 (range 4-32).
- M2: 7 tasks stopped by the 8-min clock (2 within 30 s of it by agent time). Reference: 15-17 of 30 at 4.5 min.
- M3: 2 tasks stopped by the 28-call cap (by harness error; trace call counts include calls after the cap); both
  had made one edit, neither had a usable patch.
- Note: 5 failed tasks edited something but produced no source patch (2 call cap, 1 clock, 2 submitted after
  reverting or editing only scratch files). Candidate for the next fix.
- Reading: the budget mostly worked through the clock (fewer runs cut off before editing), with the warning
  helping a few. Gains are modest and partly within run-to-run noise; next lever is model behaviour (E8, LoRA).

**Change (only this, in `eval_config.yaml`):** `max_time_minutes` 4.5 → 8, `max_tool_calls` 100 → 28,
`timeout_seconds` 120 → 240. Everything else is E2 (31B, official prompt, 9 tools + helper, temp 0.2,
8192 / 4096, include_thoughts true, placeholder adapters).

**Why (evidence before the run):**
- Our traces: in the reference runs 15-17 of 30 tasks run to within 30 s of the 4.5-min cap; 9-12 failed tasks per run
  never edited, and most of them were stopped by the clock while using fewer than 28 calls (free 28-call-cap
  simulation on E0+E2, 2026-11-03). Only 2 of 25 solves needed more than 28 calls.
- Harness code (`data/harness/src/swegemma/tools/base.py:47-56`): the "calls remaining" warning appears only in the
  last 10 calls and never if `max_tool_calls` < 20. At 100 calls our agent effectively never saw it; at 28 it
  appears from call 19. So the cap also adds a budget signal (Budget Tracker, arXiv 2511.17006: agents need to
  know their remaining budget).
- Community: this block is the shared floor of the 0.18-0.24 public entries, bundled with a call-plan prompt that we
  do not adopt here (E8+). Treated as a hypothesis, not as evidence.

**Disclosed bundling:** three numbers change together (session time, call cap, command timeout). Separating them
costs runs we do not have. The mechanism metrics M1-M3 below indicate which part did the work.

**Reference:** the current adopted config pooled over its three runs on practice30 (`practice30-baseline`, `e0`,
`e2`, see the E1 entry). Solved 11 / 12 / 13. Per task: 9 always solved (possible losses), 16 never solved
(possible gains), 5 flaky (ignored). Failed and never edited: 12 / 9 / 11 (32 of 90 runs, 36%).

**Predictions (written before any E7 data exists):**
- **P1 (behaviour, targeted metric):** failed-and-never-edited tasks ≤ 6 of 30. The reference range is 9-12, so
  6 is more than the between-run spread (3) below the lowest reference run (rule (b), calibrated as in A3).
- **P2 (outcome):** gains minus losses ≥ +3 vs the pooled reference (rule (a)).
- **Safety (reported, not a prediction):** mean agent seconds per task and the projected hidden-set time,
  129 × (mean + 35 s setup), must stay under 10 h. Community measurement: 144 s per task for 31B with this block.

**Decision:**
- **Adopt** if P2 holds, or if P1 holds with gains minus losses ≥ 0.
- **Disconfirmed** if failed-and-never-edited ≥ 9 (inside the reference range) and net ≤ +1. Then the budget is not
  the lever on our agent, and the next step goes to model behaviour (E8 tool declaration, then the LoRA pilot) rather than
  more budget tuning.
- **Otherwise inconclusive:** not adopted; reported with the estimate and CI.
- Statistics as A2: exact McNemar vs the pooled reference and bootstrap 95% CI via `analysis/compare.py`. Power is
  low (about +10 pp detectable), so "not adopted" means "not detectably better".

**Mechanism metrics (descriptive, explain why, not whether):**
- M1 budget signal: tasks that reach call 19 without an edit, and the share of those that edit within the warning
  window (calls 19-28).
- M2 clock: tasks ending within 30 s of the 8-min cap (reference: 15-17 within 30 s of 4.5 min).
- M3 call cap: tasks ending at exactly 28 calls, and how many of those had no edit.
- Also as usual: seconds per step, first-edit time, repeated calls, compaction count.

**Runs and quota:**
- Leaderboard: the E7 zip, submitted by the owner the day it is approved. It is a sanity check only. A7 gives
  ±0.09 for one score, so only a move from 0.12 to at least 0.21 counts as a clear signal.
- Practice30 in two halves of 15 tasks, stratified by repo and reference class (always / never / flaky), split by a
  seeded script (`experiments/make_halves.py`, seed 20261104) committed before half A runs.
  - Half A: this week, about 2.4 h wall worst case ≈ 4.8 h quota (5.27 h left).
  - Half B: after the Nov 7 reset.
- **No peeking:** half A is checked only for harness errors and the 4×L4 log. Solves and metrics are not read until
  half B finishes and both halves are merged into one `e7` results folder. Disclosed confound: the halves run on
  different days (vLLM is non-deterministic anyway; tasks are the unit).
- Label: decision experiment on the dev set (exploratory for any paper). The adopted milestone version later runs
  once on heldout41.

**Builder work before launch (tests first, as before):**
- `submission` variant `e7` (`eval_config.yaml` only), checked with `tools/check_submission.py`.
- `experiments/make_halves.py` plus the two half lists.
- Trace columns `first_edit_call` (tool-call index of the first source edit) and `saw_budget_warning`.
- Half-A notebook built from a clean commit (no uncommitted changes, `run_info.json` saved).

### Main competition · L0 LoRA feasibility (APPROVED by owner 2026-11-08; gates locked as below)

**Question:** can we train a LoRA adapter for the competition's 31B model on Kaggle, and serve it in the real
harness without breaking the agent or its time budget? This entry tests the plumbing only. It makes **no claim
about solve rate**; that is the next entry (L1 pilot), with its own locked predictions.

**Why now (evidence):**
- Harness tuning is giving small returns: E7 adopted on P1 with net +1 (15/30, LB 0.18 vs leader 0.29).
- Published work: rejection-sampled agent trajectories are the largest proven lever for ~32B open models on
  SWE tasks (SWE-Gym, SWE-smith, SWE-Lego).
- Our submission ships the placeholder adapters: rank 4, layer 0 only, `lora_B` all zeros, so they add nothing
  (checked 2026-11-04). The adapter slot is our biggest unused lever.
- The harness already serves adapters: `swegemma/cli.py:77-90` registers every folder under `adapters/` with
  vLLM; ranks round up to 1/8/16/32/64/128/...; submission limit 3 GiB (`adk_submission`).

**Training data (fixed for L0/L1):** the 103 native resolved trajectories in the public dmitriigluzdov
"gemma-4-serving-and-lora-verification-kit" (CC BY 4.0, credit required in any write-up).
- Generated by Gemma 4 31B itself in the competition's nine-tool format with the Budget-Fit block (28 calls,
  8 min), i.e. the same budget as our adopted E7. Within our rule: Gemma-made, never Claude-made.
- 103 episodes on 55 tasks from 52 SWE-rebench repositories; 1,766 training steps; 519k supervised tokens;
  per-step context median 13.5k, max 19.8k tokens (3 episodes over 16k).
- Checked 2026-11-08: **0 overlap** with practice30 and heldout41 task IDs; none of fastapi/rich/requests/httpx.
- Not used in L0/L1: the 56 unresolved native attempts (failures) and the Qwen-generated external tiers
  (different model, 40-call budget); they are later ablations at most.
- Known community warning: the kit's own short adaptation lowered loss but solved fewer; icfoer's rank 16 /
  alpha 32 (scale 2.0) looped and scored 0. So L1 starts at scale ≤ 0.5.
- Added after approval (kit update 2026-11-07, `adaptation_evaluation.json`; gates unchanged): the kit author's
  own short LoRA (rank 16, alpha 32 = scale 2.0, lr 1e-4, 30 steps, 412 turns, 8,192 tokens, one A100) cut
  token loss 10-41% yet solved 2/32 mini-eval runs vs 4/32 for the base: verdict NO-GO. Tool-call validity and
  speed were unchanged (≤ 4% slower). Same lesson again: lower loss is not more solves, so L1 must be judged on
  solves, and scale stays ≤ 0.5. Their 30 steps took 65 min on an A100; F2 measures our time on 4×L4.

**F0 result (2026-11-08, CPU): PASS, with two design findings for L1.**
- 103 episodes load; all from configuration `Budget-Fit-0.18`, served on the same `gemma-4-31b-it-qat-w4a16-ct`
  we use (so the data is on-policy for the serving model). 1,766 turns; token-ID lengths consistent 1766/1766;
  loss mask on every turn = prefix -100, completion supervised. 0 task overlap with practice30 + heldout41
  (55 tasks, 52 repos). Declared tools = our 9 tools exactly (our agent also declares the `code_analyzer`
  agent tool). Tools used: run_command 724, read_file 391, edit_file 190, write_file 153, submit_patch 150,
  get_status 10, graph tools 0.
- **Finding 1, prompt and sampling mismatch:** every episode used the Budget-Fit system prompt (one variant;
  "under 8-10 turns", forbids the graph tools) at temperature 0.65, while we serve the official prompt at 0.2.
  L1 must choose and disclose: serve the adapter with the prompt it was trained under, or swap in our prompt
  in the training prefixes (off-policy text). Decided in the L1 entry, before training.
- **Finding 2, imperfect turns:** 34 schema-invalid tool calls and 13 episodes with tool turns after the last
  `submit_patch`. L1 masks or drops those turns so the adapter does not learn them.

**F1/F2 build notes (2026-11-08, before the GPU run; gates unchanged):**
- Base: Kaggle Models `google/gemma-4/Transformers/gemma-4-31b-it-qat-q4_0-unquantized/1` (62.5 GB bf16): the
  QAT-trained weights before quantisation, i.e. the closest trainable twin of the served w4a16 checkpoint.
  The hosts' guidance is to train on unquantised weights and let the scorer attach the adapter to the 4-bit model.
- Turn-by-turn training is required: the saved prompt of turn k+1 does not extend turn k's prompt + completion
  in any of the 103 episodes (the history re-serialises the previous reply), so whole-episode packing would train
  on contexts the model never saw.
- Clean turns after F0 finding 2 and the 16,384 cap: 1,713 (dropped: 34 schema-invalid, 14 after submit,
  5 too long); 14.4 M tokens per pass, 0.49 M supervised.
- Settings: NF4 + double quant, bf16 compute, sdpa, `device_map='balanced'` over 4×L4 (one GPU computes at a
  time), gradient checkpointing, loss only on completion logits (`logits_to_keep`), rank 16 / alpha 8 on the
  language model's attention + MLP projections, paged AdamW 8-bit, lr 1e-4, 20 steps × 4 turns drawn evenly
  across lengths (seed 20261108). "Loss falling" made concrete: mean loss on 8 fixed sampled turns is lower after
  the 20 steps than before. Training stops at 3.5 h wall-clock and projects from what ran.
- **Expectation written before the run:** a rough compute estimate (31B × 14.4 M tokens × ~8 FLOPs per param-token,
  one L4 busy at a time) gives roughly 20-30 h per pass, so **F2's 9 h projection is expected to fail** with this
  simple layout. If it does, the options (owner decides, not changed silently): train on a fixed subset of turns
  (the kit author used 240), or spread the work over all four GPUs at once (FSDP + QLoRA), which is more complex.
- Code: `training/l0_lib.py` (tested), `training/build_l0_notebook.py` (tested), kernel `gemma4-l0-train`
  (internet on for `pip install peft`; not a submission notebook).

**F1/F2 run log (2026-11-08):**
- v1 failed in ~100 s, nothing trained. The model handle `/1` does not exist (only version 2 does), and Kaggle
  dropped it silently. With no competition attached, Kaggle also gave 2×T4 instead of 4×L4.
- Plumbing fixes for v2 (gates unchanged):
  - model `/2`;
  - competition attached (needed for 4×L4);
  - internet off, because Kaggle refuses internet with 4×L4 plus the competition;
  - peft 0.19.1 and accelerate 1.13.0 installed offline from the private dataset `karthickbalaje/gemma4-train-wheels`;
  - a fail-fast assert that the machine has 4×L4.
- **v2 result: F1 PASS, F2 FAIL (out of memory).**
  - F1: the base loaded in 506 s as NF4 on 4×L4, using 3.6 / 4.0 / 4.0 / 5.4 GiB.
    The class is `Gemma4ForConditionalGeneration` (it includes a vision tower).
    LoRA attached to 410 language-model modules, 122 M trainable parameters.
  - Forward passes without gradients worked: the "before" probe loss on 8 turns completed.
  - Every one of the 80 training turns hit out-of-memory during forward + backward. The OOMs were caught, so
    0 turns trained and every step's loss reads 0.
  - The final no-gradient probe then also ran out of memory on GPU 3 (20.7 GiB allocated), so the notebook
    crashed before saving `l0_f1f2.json`. The OOM lengths were lost.
  - Wall time ~36 min.
- Under the locked decision rule this is "F2 fail on memory", which allows **one retry**.
- Notebook defects to fix before that retry (not gate changes):
  - save results after every turn, and record each OOM's length and per-GPU memory;
  - run the retry shortest-first, so the length where memory breaks is measured;
  - check that gradient checkpointing is actually active on this model class.
- **v3 = the one allowed retry (owner approved 2026-11-09).** Changes from v2:
  - sequences ≤ 12,288 tokens (the locked retry option);
  - the 80 sampled turns run shortest-first, and training stops after 4 out-of-memory errors in a row (that is
    the breaking length);
  - results saved after every turn, with each turn's length, time and peak memory per GPU;
  - the memory savers are recorded (checkpointing on which modules, attention backend);
  - `expandable_segments` allocator, and cleanup moved outside the `except` block;
  - probe losses kept per turn, and "loss falling" compares only turns that ran both before and after.
  Gates and training settings are otherwise unchanged. If F2 still fails, LoRA on 31B stops here per the
  decision rule.
- **v3 result (2026-11-09, ~2.3 h wall, ~4.6 h quota): F1 PASS; F2 FAILS ON TIME ONLY.**
  - Data at the 12k cap: 1,444 clean turns (274 more dropped as too long), 10.7 M tokens per pass.
  - **No out-of-memory errors: all 80 turns trained**, lengths 2,949-12,232 tokens. Peak memory on the busiest
    GPU (GPU 3) was 8.8 GiB at 3k tokens and 19.0 GiB at 12.2k tokens, so 16k would not have fit in 22 GB.
  - Memory savers confirmed on: gradient checkpointing (88 modules), sdpa with flash and memory-efficient
    kernels enabled.
  - Probe loss fell on **all 8** fixed turns: mean 0.140 -> 0.106 (-24%). Losses are small to begin with
    (0.04-0.31): the data is Gemma's own output, so the model already predicts it well.
  - Gradients: 410 of 820 LoRA tensors non-zero after step 1, as expected. LoRA `B` starts at zero, so only `B`
    gets a gradient on the first step. All finite; no base weight received a gradient. Adapter saved: 820 tensors,
    467 MiB.
  - Time: about 0.016 s per token (27 s for a 3k turn, 174 s for a 12k turn). **One pass projects to 36.0 h
    against the 9 h gate**, as the pre-run estimate expected (20-30 h).
  - Checks: no_oom yes, loss_finite yes, probe_loss_fell yes, grads_only_in_lora yes, **epoch_fits NO**.
  - Likely cause of the v2 failure (an inference, not a measurement): v2 allowed 16k turns, beyond GPU 3's memory
    on its own, and cleaned up inside the `except` block, where the error still held GPU memory. The first long
    turn could then have poisoned every later one.
  - **Decision needed (owner; the gate is not changed silently):**
    - (a) train on a fixed subset that fits about 9 h: about 360 turns at the measured speed (the kit author
      used 240);
    - (b) FSDP + QLoRA, so all 4 GPUs work at once;
    - (c) stop LoRA here.
    F3-F5 (serving, adapter effect, speed) are still untested; the v3 adapter can be used for them.
- **Owner decision 2026-11-09:** run F3-F5 first with the v3 adapter (20 steps), before choosing (a)/(b)/(c). The
  reason is that serving speed (F5) is the biggest risk: E8 projects 9.94 h against the 10 h line, and another team
  saw +29% task time with an adapter.
- **F3-F5 build (2026-11-09, before the run; gates unchanged, pass lines made concrete):**
  - Notebook `training/build_l0_serve.py` (tested) -> kernel `gemma4-l0-serve`. The trained adapter comes in as a
    kernel source (`gemma4-l0-train` output). The agent is E8 with `main_lora` replaced; today's placeholder is
    also served as `placeholder_lora` for comparison. Same setup, vLLM start and evaluator as the practice runs.
  - Packaging fix (F3 allows one): `adapter_config.json` rewritten to the official placeholders' form (list
    `target_modules` of the 7 projections, `base_model_name_or_path: google/gemma-4-31b-it-qat-w4a16-ct`,
    `inference_mode: true`). Tensor names were checked offline: they follow the placeholders' pattern
    (`base_model.model.model.language_model.layers.N...`), 820 tensors, 410 modules.
  - **F3 pass** = all of:
    - every LoRA module has a matching module in the served w4a16 checkpoint, and [out, in] equals its
      `weight_shape` wherever the checkpoint stores one;
    - harness `discover_adapters` reports rank 16 for `main_lora`;
    - the competition validator and compiler accept the folder;
    - vLLM starts with it and lists `main_lora`;
    - the E8 agent with this adapter runs practice task `fastapi_14786` (E8's quickest solve) with model calls
      and no tool-format error types (ToolNotFound, Validation, JSONDecode, Parse, UnknownTool) and no traceback.
      Solving it is recorded but not required.
  - **F4 pass**: on 20 practice problem statements (fixed order) at temperature 0, effect = mean absolute
    log-prob difference over the no-adapter run's top-5 next tokens (missing tokens count as -30). Pass if
    median effect >= 10 x median drift (two identical no-adapter runs) and >= 0.01.
  - **F5 pass**: mean decode speed (256 tokens, `ignore_eos`, 10 prompts, order alternated) with the trained
    adapter >= 90% of no adapter. Also reported: placeholder vs no adapter (what we ship today) and trained vs
    placeholder.
  - Expected cost: ~30-40 min wall, ~1-1.5 h quota.

**Gates (all must pass; each is pass/fail, written before any GPU work):**
- **F0 data (CPU, no quota):** load the 103 episodes with the kit's loader; tool names and chat template match our
  `agent.yaml` and served template; zero ID overlap re-checked by script; loss masks = completion tokens only.
- **F1 base:** a trainable base loads on Kaggle 4×L4. Preferred: the bf16 `gemma-4-31b-it` from Kaggle Models
  loaded as 4-bit NF4 (QLoRA). Fallback: dequantise the official w4a16 checkpoint (needs ~62 GB of disk/RAM,
  may not fit). Pass: base loaded, peak GPU memory recorded. Also confirm the competition rules allow training
  on the bf16 release while serving on the official w4a16 checkpoint.
- **F2 train:** 20 optimiser steps, rank 16, alpha 8 (scale 0.5), attention + MLP projections, sequences up to
  16,384 tokens, gradient checkpointing. Pass: no out-of-memory, loss finite and falling, gradients non-zero only
  in adapter weights, and projected time for one epoch over all 1,766 steps ≤ 9 h (fits one 12 h session).
- **F3 load:** adapter saved in PEFT format (`adapter_config.json` + `adapter_model.safetensors`); module names
  and shapes match the w4a16 serving model; `tools/check_submission.py` OK; the harness's vLLM starts with it as
  `main_lora` and the agent completes one practice task without tool-format errors.
- **F4 effect:** on 20 fixed prompts at temperature 0, the trained adapter changes next-token log-probabilities
  far beyond the drift between two zero-adapter runs (the kit's probe method). Proves the adapter is live.
- **F5 speed:** with the adapter, mean decode speed on the same prompts drops ≤ 10% vs no adapter. Needed
  because E7's projected hidden-set time is already 10.9 h against our 10 h safety line.

**Decision:**
- **All pass:** write L1 (pilot: train on all 103 episodes, scale sweep 0.25 / 0.5 first, test on practice30 in
  two halves vs E7 as reference, predictions locked before training).
- **F1 or F2 fail on memory/time:** one retry with sequences ≤ 12k tokens or rank 8. If it still fails, LoRA on
  31B is not feasible on Kaggle for us: stop LoRA and return to harness work (fix the 5 "edited but no patch"
  failures, then E8). Reported either way.
- **F3/F4 fail:** fix the packaging once; if the adapter cannot be shown to be live, stop.
- **F5 fail:** try rank 8; if still > 10% slower, L1 must also show the hidden-set time stays under 10 h.

**Quota:** F0 is CPU only. F1-F5 about 2-3 Kaggle GPU sessions, estimated 6-10 h of the ~27 h left before the
Nov 14 reset. The rest is held for a practice run of the "no patch" fix.

**Label:** engineering feasibility, not an experiment. Nothing from L0 is a result about solving.

**Builder work (tests first):** `training/` folder with a data loader and masking test (F0), a Kaggle training
notebook arm (F1-F2), and an adapter-check notebook arm (F3-F5) reusing the harness's serving code. GPU notebooks
are pushed only after the owner approves this entry.

### Main competition · E8 drop the graph tools (APPROVED by owner 2026-11-09; predictions locked as below)

- Built 2026-11-09 (tests first; `notebooks/test_build.py` all pass): arms `e8` (all 30 practice tasks in one
  session) and `e8_submit`.
  `agent.yaml` is the official sample edited at build time (`drop_graph_tools` in `notebooks/build_notebooks.py`), so
  the repo stores no copy of it. The competition compiler (`tools/check_submission.py e8_a`) gives the root agent
  exactly `run_command, read_file, edit_file, write_file, get_status, submit_patch`.
- Launched 2026-11-09 ~08:40 UTC from d5ab1e3 (clean build), kernel `gemma4-e8`, all 30 practice tasks, while L0 v3
  was still running. Kaggle kept every source; the status was QUEUED (probably one 4×L4 session at a time).
- Health check: 30/30 rows and patches, 4×L4, built from d5ab1e3 (clean), 0 tracebacks, budgets 240 s / 28 /
  8 min confirmed, no graph tool anywhere in the log.

**Result (2026-11-09):**
- Solved **14/30** (E7: 15). `compare.py e8 --ref e7`: gains 1 (fastapi_9753), losses 2 (fastapi_11194,
  fastapi_15589), net **-1**; difference -0.033, 95% CI [-0.133, +0.067]. fastapi_15589 was E7's only gain, so
  it looks flaky.
- **P1 holds:** net -1 >= -1.
- **P2 holds:** 0 tasks with 0 LLM calls (no freeze signature), and mean agent time **242.5 s** (E7: 270.6 s).
- **Decision rule: ADOPT.** E8 becomes the base config.
- **Safety improves:** projected hidden-set time 129 x (242.5 + 35) s = **9.94 h**, back under the 10 h line
  (E7: 10.95 h).
- Mechanism: graph calls 0. Clock stops 5 (E7: 7), call-cap stops 1 (E7: 2), 12.4 s per step (E7: 11.3),
  compacted 20 (E7: 24). Failed tasks: never edited 5 (E7: 5), edited but no source patch 3 (E7: 5,
  re-measured with the same code).
- Leaderboard zip (2026-11-11): packaged locally from the E8 run's own `agent/` folder, whose 6 text files match
  `arm_files('e8')` exactly, plus the 2 placeholder adapter weights (170.5 KiB, sha256 502a0612...). The harness
  validator, discovery (31B; main_lora and tool_lora at rank 4) and compiler all pass. A direct upload was rejected
  (HTTP 400): this is a code competition, so submissions come from a notebook's output.
  Re-packaged by kernel `gemma4-e8-submit` v1 (built from 19d07e1); its 6 text files are identical to E8
  (sha256 c309d599...). **Submitted by the owner 2026-11-11, ref 58233209.** **Leaderboard 0.17** (E7: 0.18): one task of 58, inside the
  ±0.09 noise, consistent with practice (14 vs 15).
- Reading: removing the graph tools cost nothing detectable and made the agent ~10% faster. It also removes the
  array-argument freeze risk. For E9 the reference stays E7, as locked; E9's winner is combined with E8 only
  after E9 has its own result.

**Change (only this):** remove `get_code_neighbors`, `search_similar_code`, `get_code_subgraph` and the
`code_analyzer` helper (an `agent_tool` whose only extra tools are those three) from `agent.yaml`. Everything
else is E7 (8 min / 28 calls / 240 s, official prompt, temp 0.2, placeholder adapters). Disclosed bundling: the
helper goes with the tools because it exists only to use them.

**Why (evidence before the run):**
- Safety. Forum 753973 (reproduced by two teams, upstream vLLM fix #41991 not in the scorer's vLLM 0.19.1): the
  gemma4 tool parser can loop forever on a malformed **array** argument, freezing the server so every later task
  scores 0. `get_code_subgraph(nodes: list[str])` is the only array-argument tool in E7. Hypothesis, not evidence:
  this could explain the same zip scoring 0.18 and then 0.01 on the leaderboard.
- Use is low: 19 graph calls across 30 E7 tasks.
- Community: the Budget-Fit configuration (kit, LB 0.18) forbids graph tools. Treated as a hypothesis.

**Reference:** E7 on practice30 (15/30; failed-and-never-edited 5). One run only, so the paired comparison is
weaker than for E7, where three reference runs were pooled.

**Predictions (written before any E8 data exists):**
- **P1 (non-inferiority):** gains minus losses vs E7 ≥ −1. Removing tools that are rarely used should not cost
  solves.
- **P2 (safety):** zero tasks with 0 LLM calls after the first task (the freeze signature), and mean agent time
  ≤ E7's 271 s.

**Decision:**
- **Adopt** if P1 and P2 hold. The gain is removing a run-killing risk, not more solves.
- **Reject** if net ≤ −3 (the tools were doing real work).
- **Otherwise:** report, and decide with the owner.

**Mechanism metrics:** graph calls (expect 0), seconds per step, first-edit call, tool errors, compaction count.

**Runs and quota:** practice30 in **one session** (owner decision 2026-11-09, before any E8 data: a low-risk change
does not need the half-A early warning). About 5.4 h quota. Optional leaderboard zip (owner submits). One score is
±0.09, so it is a sanity check only.

### Main competition · E9 "finish" skill: land the patch (APPROVED by owner 2026-11-09; predictions locked as below)

- Built 2026-11-09 (tests first): arms `e9_a`, `e9_b`, `e9_submit`; skill at
  `experiments/e9/submission/skills/finish-patch/SKILL.md` (ADK needs kebab-case, matching the folder name).
  - The competition compiler loads it: a `SkillToolset` with skill `finish-patch`.
  - Disclosed side effects of declaring any skill (ADK behaviour, not our choice):
    - ADK appends its standard skills instruction (~300 words) to the system prompt;
    - the toolset exposes four tools, `list_skills, load_skill, load_skill_resource, run_skill_script`, even
      though our skill has no scripts.
  - Harness code check: only swegemma's own tools and `run_skill_script` call `check_budget`, so
    `load_skill` / `list_skills` do not count against the 28 calls.
  - New trace columns `skill_loads`, `first_skill_load_call`, `skill_script_calls` (freeze-risk watch) and
    `edited_no_source_patch` (P1). On E7's traces `edited_no_source_patch` among failures = **5**, matching the
    reference count.
- Half A launched 2026-11-09 ~11:00 UTC from d5ab1e3 (clean build), kernel `gemma4-e9-a`. Health check only until
  half B is done and merged (no peeking). Quota before launch: 16.4 h left (reset Nov 14).
- Half A finished. Health check: 15/15 rows and patches, 4×L4, built from d5ab1e3 (clean), 0 tracebacks, 0 tasks
  without model calls, no non-budget errors.
  - Checking that the new feature works at all (a mechanism check, not outcomes): **`load_skill` was called in 0
    of 15 tasks**, and `run_skill_script` 0 times, so the freeze risk stayed at zero.
  - The trace records the agent instruction but not the toolset's request-time skills note, so the trace cannot
    show the note reached the model. ADK appends it per request, and the offline compile showed the
    SkillToolset attached.
  - Likely reading: the official prompt pushes for speed ("under 8-10 turns", "call submit_patch immediately"),
    and Gemma never chose to open an optional skill.
  - Solve outcomes of half A were not read.
- **Owner decision 2026-11-09: half B skipped.** By the rule written before the run ("if the skill is rarely
  loaded, the result is 'not tested'"), **E9 = NOT TESTED: the skill was never loaded.** Running half B would have
  spent ~2.7 h quota to confirm a non-test.
- Finding worth keeping: with the official prompt, Gemma 31B does not open an optional skill on its own. Next
  (needs its own entry and approval): **E9b** with an explicit trigger, either one prompt line ("before
  submit_patch, load the finish-patch skill") or the same checklist placed directly in the prompt.
- F3-F5 (`gemma4-l0-serve`) launched 2026-11-09 ~13:40 UTC from efd7462 in the freed slot.
  - **v1 failed after 59 s** (almost no quota). It assumed an index file (`model.safetensors.index.json`) that the
    served w4a16 checkpoint does not have, and stopped before vLLM.
  - Fix for v2 (plumbing only, pass lines unchanged):
    - read tensor names straight from the checkpoint's `.safetensors` files;
    - the name check and the one-task agent run now record their errors and continue, so vLLM, F4 and F5 still
      run.
  - v2 is built from efd7462 plus this uncommitted change in `training/build_l0_serve.py`. The notebook's
    "uncommitted" flag only covers `notebooks/` and `submission/`, so it does not show this change.

(Called "A2 land-a-patch" in conversation; renamed because A2 is the statistics amendment.)

**Change (only this):**
- Add `skills/finish_patch/SKILL.md`, an **instructions-only** skill with no scripts, so no `run_skill_script`
  and no array arguments. It tells Gemma how to finish:
  1. call `get_status` (free) and confirm `patch_size > 0`;
  2. run `git diff --stat` and confirm the change touches a source file, not only tests or scratch files;
  3. run the failing test or a one-line reproduction;
  4. delete scratch files;
  5. then `submit_patch`.
- Declare it with `skills: [skills/finish_patch]` in `agent.yaml`. The skill's name and description are shown to
  the model, and the body loads only on demand.
- Everything else is E7.

**Why (evidence before the run):**
- E7 had 5 failures that edited something but produced no usable source patch: 2 call cap, 1 clock, and 2 that
  submitted after reverting or after editing only scratch files.
- The course on harness engineering (lectures 9 and 10) and our own L0 lesson: "done" must be checked by a
  concrete step, not felt.
- Skills are a harness feature we have never used, and few public entries use them.
- Honest prior: our paper found that prompt rules get followed literally without moving solves. This tests whether
  an on-demand procedure behaves differently.

**Predictions (written before any E9 data exists):**
- **P1 (targeted):** failed tasks that edited but left no usable source patch ≤ 2 (E7: 5).
- **P2 (outcome):** gains minus losses vs E7 ≥ 0.

**Decision:** adopt if P1 holds and net ≥ 0. Disconfirmed if the targeted count is ≥ 4 and the skill was loaded in
at least half of the tasks that edited (the procedure ran but did not help). If the skill is rarely loaded, the
result is "not tested" rather than "failed".

**Mechanism metrics:**
- share of tasks that call `load_skill`, and at which call;
- whether `load_skill` counts against the 28 calls (checked in the build from the harness code);
- the steps of the procedure actually seen in traces;
- seconds per task.

**Builder work (tests first):**
- a trace column for `load_skill` calls and for "edited but no source patch";
- `tools/check_submission.py` extended to accept `skills/`;
- a local compile of the submission with the harness compiler.

**Order and quota:** L0 retry first (~1.5 h), then E8, then E9, each about 5.4 h, about 12.3 h in total, inside the
~25 h left before the Nov 14 reset. E8 and E9 each change one thing against E7 and are not combined until both
have results.

### Main competition · E9b check before submitting (APPROVED by owner 2026-11-09; predictions locked as below)

- Built 2026-11-09 (tests first): arm `e9b` (+ `e9b_submit`) = E8 + build-time edit `fix_submit_order`. Only
  `prompts/system.md` differs from E8, and only the three steps. Competition compiler OK (same 6 tools as E8).
  New trace column `status_before_submit`.
- Launched 2026-11-11 from 19d07e1 (clean), kernel `gemma4-e9b`. Health check: 30/30, 4×L4, 0 tracebacks, 0 tasks
  without model calls, placeholder adapters served (as in E8).
- **Result (2026-11-11):** solved **13/30** (E8: 14). `compare.py e9b --ref e8`: gains 2 (fastapi_11194,
  fastapi_15589), losses 3 (fastapi_9753, rich_3278, rich_4077), net **-1**; CI [-0.167, +0.100].
  - **P1 fails:** failed tasks that edited but left no source patch = **4** (≤ 1 predicted; E8: 3).
  - **P2 fails:** net -1 < 0.
  - The check did run: `get_status` was called before `submit_patch` in **20 of 25** submitting tasks (E8: 1 of 24).
  - **Decision rule: DISCONFIRMED.** The targeted count is ≥ 3 and the check ran in more than half the tasks.
    Gemma followed the new submit order but it did not turn near-misses into solves. This is consistent with the
    paper's finding: prompt rules are followed literally, and the outcome does not move.
  - Mean agent time 257.7 s, projected 10.49 h, over the 10 h line. Not adopted.

**Why a new entry:** E9 was not tested. Gemma never opened the optional skill (0 of 15 tasks). The same idea goes
straight into the prompt, where it cannot be skipped.

**Evidence found while drafting (before any E9b data):** step 4 of the official prompt is in an impossible
order. It says "1. Call `submit_patch` immediately. 2. Verify `patch_size > 0` and `files_changed > 0`. 3. Output
a short summary". The harness ends the agent loop as soon as a turn finishes with the patch submitted
(HARNESS_README: "the harness immediately breaks out of the agent loop" once a turn finishes with
`patch_submitted == True`; and its advice "Always verify your changes first … and call `submit_patch()` as your
final tool action"), so the check in step 2 can never happen. The prompt asks for a check that runs too late.
The harness also recovers an unsubmitted diff automatically ("Automatic Unsubmitted Patch Recovery"). So
"edited but no source patch" failures come from reverted or scratch-only edits, not from never submitting,
which is what new step 2 targets.

**Change (only this):** in `prompts/system.md`, steps 1-3 of section "4. Immediate Patch Submission" are
replaced, as a build-time edit of the official prompt (the repo stores no copy of it), by:
1. call `get_status` (free) and confirm `patch_size > 0`;
2. run `git status --short` and confirm a source file changed (not only tests or scratch files); if not,
   re-apply the fix in the source file, and never revert a fix to start over;
3. delete scratch files you created, then call `submit_patch` as your last action.

Everything else is **E8** (the adopted base: no graph tools, 8 min / 28 calls / 240 s). No skill and no new tool.
`get_status` and `submit_patch` do not count against the 28 calls.

**Reference:** E8 on practice30 (14/30). Failed tasks with an edit but no source patch: **3** (fastapi_14306,
rich_3472, rich_3777; E7 had 5).

**Predictions (written before any E9b data exists):**
- **P1 (targeted):** failed tasks that edited but left no source patch ≤ 1 (E8: 3).
- **P2 (outcome):** gains minus losses vs E8 ≥ 0.
- **Safety:** mean agent time ≤ E8's 242.5 s + 10% (the extra `get_status` / `git status` steps cost turns).

**Decision:**
- **Adopt** if P1 holds and net ≥ 0.
- **Disconfirmed** if the targeted count is ≥ 3 and `get_status` is called before `submit_patch` in at least
  half of the edited tasks (the check ran but did not help).
- **Otherwise:** report, and decide with the owner.
- Honest prior: our paper found that prompt rules get followed literally without moving solves. This change
  fixes a wrong instruction rather than adding a new rule, which is why it is worth one run.

**Mechanism metrics:** tasks that call `get_status` before `submit_patch`, edited-but-no-source-patch, scratch
files left in the patch, seconds per task.

**Runs and quota:** practice30 in one session (like E8), about 5 h of quota, next week (after the Nov 14 reset)
unless quota is left this week. No peeking: a health check only until the run is complete.

**Builder work (tests first):** a build-time edit `fix_submit_order` of the official prompt (asserts the three
original lines exist exactly once), arm `e9b` = E8 plus this edit; a trace column for `get_status` called before
`submit_patch`.

### Small-model track · S0 Gemma E4B baseline (APPROVED by owner 2026-11-09; predictions locked as below)

- Built 2026-11-09 (tests first): arm `s0` (+ `s0_submit`) = E8 + build-time edit `use_e4b`: model name, no
  adapter line, no `adapters/`. The notebook removes the sample's binary adapters when an arm declares none.
  Model source `google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2` (version 2 checked on Kaggle). Competition
  compiler OK with E4B as the declared model.
- Launched 2026-11-09 ~15:35 UTC from 19d07e1 (clean build), kernel `gemma4-s0`, queued behind F3-F5. E9b was built
  from the same commit; its push was refused by Kaggle ("Maximum batch GPU session count of 2 reached"), so it goes
  in when a slot frees.
- **Result (2026-11-11):** health check OK (30/30, 4×L4, 19d07e1 clean, 0 tracebacks, E4B served, no adapters).
  - Solved **5/30** (E8: 14). `compare.py s0 --ref e8`: 0 gains, 9 losses, difference -0.300, CI [-0.467, -0.133].
  - **Prediction 1 holds** (≤ 8 of 30). **Prediction 2 holds:** 5.9 s per step vs E8 12.4 (48%, ≤ 60%).
  - E4B **quits early instead of running out of budget**: 75 s mean agent time out of 480, 10.6 tool calls out of
    28, 0 clock stops, 0 call-cap stops, all 30 submitted, only 1 failure that never edited.
  - Decision rule: ≥ 3 solved, so **S1 (an E4B LoRA trained on 31B's successful runs) may be drafted.** E4B leaves
    ~85% of its time budget unused, so a budget or persistence lever may also apply to E4B.
- 2026-11-11: both F3-F5 and S0 were still QUEUED after ~41 h. Other teams' leaderboard submissions kept scoring
  through Nov 10-11, so the scoring pool worked while the notebook queue did not. S0 was re-pushed as version 2
  from 19d07e1 (clean) to test whether the old entry was stale; the push was accepted.
  **S0 v2 started RUNNING within ~1 h**, so the old entries were stale. F3-F5 was re-pushed the same way as v3
  (built from 19d07e1, clean, including the v2 fix).
- **F3-F5 result (v3, 2026-11-11, 834 s wall):**
  - **F3 PASS.**
    - All 410 LoRA modules exist in the served w4a16 checkpoint; [out, in] matches `weight_shape` for all 410.
    - Harness discovery: main_lora rank 16. Competition validator and compiler OK.
    - vLLM started with it in 417 s and served `main_lora`.
    - The E8 agent with the trained adapter **solved** fastapi_14786 in 69 s (11 tool calls, 13 model calls). The
      only tool errors were 2 `CommandError` (ordinary failed shell commands), no format errors.
  - **F4 PASS.** Median effect 0.78 vs median drift 0.026 (30x), 20/20 prompts. One drift outlier (4.17 on one
    prompt) shows that no-adapter runs are not fully deterministic even at temperature 0.
  - **F5 FAIL by its locked definition.** Decode speed: no adapter 39.4 tok/s, trained adapter 34.9 (**88.5%**,
    below 90%), today's placeholder 33.9 (**86.2%**).
    - Reading: the trained adapter is **not slower than what we ship** (102.7% of the placeholder). The slowdown
      comes from serving *any* adapter: vLLM's LoRA path costs ~12-14% decode speed even for an empty rank-4
      adapter on one layer.
    - Corollary, untested: **every submission so far, E8 included, decodes ~14% slower than it would with no
      adapter.** Decoding is most of a step's time, and half of E8's failures ran out of budget, so removing the
      placeholder adapters is a candidate lever.
  - Decision rule for an F5 fail, as written: "try rank 8; if still > 10% slower, L1 must also show the hidden-set
    time stays under 10 h". Owner to decide whether the right comparison is no adapter (as locked) or today's
    placeholder. The gate is not changed silently.

**Question:** how does our E8 agent do when the model is `gemma-4-e4b-it-qat-w4a16-ct` instead of 31B? This is
the first measurement for the $10,000 small-model bonus (best E2B or E4B submission, must be one of our two
final picks), and the starting point for a possible "31B teaches E4B" LoRA.

**Why:**
- An outside SFT + LoRA write-up (4B model, 20% to 85% on a structured task) worked because its training answers
  were better than the model's own. Our 31B LoRA data is 31B's own output (starting loss 0.04-0.31), so it has
  little to learn. 31B's successful runs would be better than E4B's own behaviour, the same condition as the
  write-up.
- E4B is small: training should take hours rather than days on Kaggle, and serving speed is unlikely to limit us.
- Forum reports: E4B LoRAs changed style (shorter runs) without clear wins, and the public leaderboard separates
  31B well above E4B. Treated as hypotheses.

**Change:**
- the model name in `agent.yaml` -> `gemma-4-e4b-it-qat-w4a16-ct`;
- `adapter: main_lora` removed, and no `adapters/` folder: the placeholder adapters are shaped for 31B and cannot
  load on E4B;
- everything else is E8 (same prompt, tools and budget), so the only difference is the model.

**Label:** exploratory baseline, not a decision experiment. Nothing is adopted from it.

**Predictions (written before any S0 data exists):**
- E4B solves fewer tasks than E8: **≤ 8 of 30**.
- E4B is faster: mean seconds per model step ≤ 60% of E8's 12.4 s.

**What we do with it:**
- If E4B solves **≥ 3 of 30**, write S1: an E4B LoRA trained on 31B's successful runs. The data would be the
  kit's 103 Gemma-31B runs, plus our own solved practice traces only if the rules allow. Predictions and gates
  would be locked first, and the tokenizer match between 31B and E4B checked before any training.
- If E4B solves **< 3**, the small-model track stops: there is too little to build on in the time left.

**Runs and quota:** practice30 in one session. E4B is faster, so about 2-3 h of quota. Model source
`google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2` (version to be checked before the push).

**Builder work (tests first):**
- a build-time edit `use_e4b` (model name, no adapter line);
- the notebook's agent cell must drop the sample's `adapters/` for this arm;
- the model path lookup must use the declared model;
- `tools/check_submission.py s0` passes;
- check the scorer's vLLM settings for E4B (tensor parallel 4; no extra overrides listed for E4B).

### Analysis · E8 failure study (2026-11-11, CPU only, exploratory; one run, 16 failures)

Done while the Kaggle notebook queue was stuck (~41 h), from `experiments/e8/trace_stats.csv` and `results.csv`.
It is descriptive: the groups are small, it is one run, and harder tasks may simply make the model think more, so
these are correlations, not causes.

| Group (failed tasks) | n | stop | s/step | output tok/step | thinking chars/step | reads | first edit call |
|---|---|---|---|---|---|---|---|
| Never edited | 5 | 4 clock, 1 call cap | 20.3 | 545 | 1,443 | 8.0 | - |
| Edited only at calls 27-30, no source patch | 3 | ended | 5.5 | 133 | 311 | 18.0 | 28.7 |
| Edited, still failed | 8 | 7 ended, 1 clock | 16.0 | 444 | 1,031 | 9.6 | 15.0 |
| (Solved, for comparison) | 14 | | 9.1 | 254 | 591 | 5.2 | 10.6 |

- **Half the failures (8/16) ran out of budget before a usable edit.**
  - 5 never edited. 4 of those were stopped by the 8-minute clock after only 13-15 calls, so they were slow,
    not busy.
  - 3 made their first edit at calls 27-30, at or past the 28-call cap, so no source change landed.
- **Two opposite ways to run out:**
  - Over-thinking: the never-edited tasks wrote 2.4x the thinking per step of solved tasks (1,443 vs 591
    chars) and took 2.2x as long per step.
  - Over-reading: the late-edit tasks were fast per step but read 18 files (solved tasks: 5).
- **Wrong fixes:** of the 8 that edited and failed, 3 changed the wrong files and 5 changed the right files with a
  wrong fix.
- **Testing:** 15 of 16 failures never ran a test; solved tasks ran 0.5 tests on average.
- **Candidate next levers, ranked by evidence:**
  1. Less thinking carried between steps: `include_thoughts: false` (Google's own guidance for Gemma; untested
     by us; it also shrinks the context). E1 tried a smaller thinking budget under the old 4.5-min budget and was
     not kept (net +1), so the thinking budget itself is a weaker candidate.
  2. An earlier edit (a "call plan" prompt, community 0.24 bundles). Untested by us; our paper found prompt
     rules followed only literally.
  3. E9b (already built) targets only the 3 late-edit tasks partly; its check runs after the edit.
  Any of these needs its own plan entry with predictions before it runs.

### Main competition · E10 serve without adapters (APPROVED by owner 2026-11-11; predictions locked as below)

**Change (only this):** remove `adapter: main_lora` from `agent.yaml` and ship no `adapters/` folder. vLLM then
starts without LoRA (`enable_lora` false). Everything else is **E8** (the adopted base). The official placeholder
adapters are rank 4 on layer 0 with zero `B` matrices, so they never changed an output: this removes only their
serving cost.

**Why (evidence before the run):**
- F5 (2026-11-11): decode speed 39.4 tok/s with no adapter vs **33.9 with today's placeholder (86%)**. Serving any
  adapter costs about 14% decode speed.
- E8 failure study: half of the failures (8 of 16) ran out of budget before a usable edit.
- Other teams (secondhand, from their notebook text): the public 0.24 bundle declares no adapter. A team whose 31B
  LoRA timed out removed the `adapter:` line "restoring 100% native vLLM speed".

**Reference:** E8 on practice30 (14/30, 12.4 s per step, 242.5 s per task; out-of-budget failures 8).

**Predictions (written before any E10 data exists):**
- **P1 (mechanism):** mean seconds per model step ≤ 11.2 (≤ 90% of E8's 12.4).
- **P2 (outcome):** gains minus losses vs E8 ≥ 0.
- Reported: out-of-budget failures (never edited, or first edit at call ≥ 27) vs E8's 8, and the projected
  hidden-set time.

**Decision:** adopt if P1 and P2 hold. If P1 holds and net = -1, adopt only for speed and safety, with the owner's
agreement. Disconfirmed if P1 fails (no speed gain, so the F5 measurement did not carry over to real tasks).

**Runs and quota:** practice30 in one session, about 4-5 h of quota. Builder: an edit `no_adapters` (drop the
adapter line and every `adapters/` file; the notebook already removes the sample's binaries when an arm declares
none), arm `e10` + `e10_submit`, tests first.

- Built 2026-11-11 (tests first): only `agent.yaml` differs from E8 (the adapter line), and `adapters/` is gone.
  Competition compiler OK (same 6 tools). Launched 2026-11-11 ~10:05 UTC from 110c67c (clean build), kernel
  `gemma4-e10`, all 30 practice tasks; queued behind E9b. E10 is E8 + one change as locked; stacking applies from E11.
- Health check: 30/30, 4×L4, 110c67c clean, 0 tracebacks, 0 tasks without model calls, vLLM served with no
  adapters (`adapters=[]`).

**Result (2026-11-11):**
- Solved **16/30**, the best on practice30 so far (E8: 14). `compare.py e10 --ref e8`: gains 2 (fastapi_11194,
  rich_3506), **losses 0**, net **+2**; difference +0.067, 95% CI [+0.000, +0.167].
- **P1 holds:** 10.2 s per step (≤ 11.2; E8 12.4). **P2 holds:** net +2 ≥ 0.
- **Decision rule: ADOPT. E10 becomes the 31B base.**
- Out-of-budget failures 5 (E8: 8); clock stops 2 (E8: 5); call-cap stops 0 (E8: 1). Mean agent time 227.4 s,
  so the projected hidden-set time is **9.40 h** (E8: 9.94 h).
- Caveat: seconds per step also moves between runs for other reasons. E9b, which kept the placeholder adapters,
  measured 10.5 s per step because it wrote shorter outputs (284 vs 341 tokens per step). Part of P1 may be run
  noise. The decode-speed gain itself was measured directly in F5 (+16% tokens/s), and E10's gains came with no
  losses.
- Leaderboard: packaged by `gemma4-e10-submit` v1 (built from 9da72f5) on 2026-11-12. The zip holds 4 files,
  identical to E10, with no adapters (3,185 bytes, sha256 60e0649c...). **Submitted by the owner 2026-11-12, ref
  58259457.** **Leaderboard 0.17** (E8 0.17, E7 0.18). Practice moved +2/30; on the public set the difference is
  within one task of 58, and a single draw varies by up to ~6 tasks for identical files (public evidence), so the
  leaderboard can neither confirm nor refute the practice gain.
- Second leaderboard draw of the identical E10 zip, submitted by the owner 2026-11-13, ref 58306145. It uses no GPU
  quota, and repeated draws of identical files give a fairer estimate for the final pick. **Scored 0.13.** The
  identical E10 zip scored 0.17 and 0.13 (10 and 8 of 58, mean ~0.15). That is 4 tasks apart from the same files,
  a direct measurement of leaderboard noise.

### Small-model track · S0b E4B keeps working while its test fails (APPROVED by owner 2026-11-11; predictions locked)

**Why (evidence from S0, CPU analysis of its traces):**
- E4B quits early: 75 s per task on average out of 480, 10.6 tool calls out of 28, all 30 tasks submitted, 0
  budget stops.
- Of its 25 failures, **11 ended with its own last test failing**, so it submitted with a red test and ~6 minutes
  left. In 10 its test passed but the hidden tests failed, and 4 never ran a test.
- (Rough method: the last `pytest`/`unittest` output before the end was searched for failure words. The builder
  makes this an exact, tested trace column before the run.)

**Change (only this):** one block added to the prompt of S0 (E4B, E8 settings):
- if your test still fails, do not submit;
- fix the change and run the test again;
- call `get_status` (free) to see the time and calls left;
- submit only when the test passes, or when fewer than 4 calls or about 60 s remain.

**Reference:** S0 (5/30; last-test-failing failures 11).

**Predictions (written before any S0b data exists):**
- **P1 (targeted):** failed tasks whose last test failed ≤ 5 (S0: 11).
- **P2 (outcome):** gains minus losses vs S0 ≥ +2.
- **Safety:** mean agent time ≤ 240 s (half the budget; S0: 75 s).

**Decision:** adopt as the E4B base if P1 and P2 hold. Disconfirmed if P1 holds but net ≤ 0: E4B keeps working
but cannot fix what it finds, which points to S1 (training) rather than prompting.

**Runs and quota:** practice30 in one session, about 2-3 h of quota (E4B is fast). Builder: an edit
`keep_fixing_while_red` on the official prompt, arm `s0b` (+ `s0b_submit`), and the exact trace column
`last_test_failed`.

- Built 2026-11-14 (tests first): only `prompts/system.md` differs from S0, by one block inserted just before section
  4 of the official prompt. Competition compiler OK (E4B). The exact `last_test_failed` column on S0 confirms the
  reference: **11** of 25 failures (10 clean last test, 4 no test).
- Launched 2026-11-14 ~05:15 UTC from 3e9f5a6 (clean), kernel `gemma4-s0b`. Health check: 30/30, 4×L4, 0
  tracebacks, 0 tasks without model calls, E4B with no adapters.
- **Result (2026-11-14):** solved **5/30** (S0: 5). `compare.py s0b --ref s0`: gains 2 (fastapi_14458, rich_3518),
  losses 2 (rich_3905, rich_4077), net **0**; CI [-0.133, +0.133].
  - **P1 fails:** failed tasks with a red last test = **14** (≤ 5 predicted; S0: 11).
  - **P2 fails:** net 0 < +2. Safety held: 78.4 s mean agent time.
  - **E4B did not change its behaviour:** 78 s vs 75 s per task, 11.2 vs 10.6 tool calls, 1.2 vs 1.1 test runs,
    and `get_status` before submitting in 1 task (S0: 0). It still submits after a failing test.
  - **Decision: not adopted.** The decision rule's disconfirmation case (P1 holds but net ≤ 0) does not apply,
    because P1 failed too. The instruction was simply not followed.
  - Reading, and contrast with E9b: 31B followed a new prompt rule literally (get_status in 20 of 25) without
    gaining; E4B does not follow an added rule at all. For the small model, prompting is not a lever; changing
    its behaviour needs training, which is S1.

### Small-model track · S1 E4B LoRA trained on 31B's successful runs (APPROVED by owner 2026-11-11; gates locked)

**Question:** can a LoRA teach E4B to behave more like 31B (distillation by fine-tuning)? This is the
competition's intended lever ("post-train Gemma 4"), applied where the evidence says it can work.

**Why here and not on 31B:**
- The 31B LoRA data is 31B's own output (starting loss 0.04-0.31), so there is little to learn. For E4B, 31B's
  successful runs are better than its own behaviour, which is the condition under which supervised fine-tuning
  helps (the outside 4B write-up: correct answers it did not produce itself).
- E4B uses ~15% of its time budget, so the ~14% LoRA serving cost (F5) does not matter.
- Training is far cheaper than for 31B. To be measured in S1-F2; rough guess 4-8 h per pass with the L0 pipeline.

**Data:**
- The kit's 103 resolved Gemma-31B runs: CC BY 4.0, same 9 tools, 0 overlap with practice30 and heldout41 (L0 F0).
- The same clean-turn rules as L0 (1,444 turns at a 12k cap), turn by turn.
- No Claude-written data. Our own practice30 traces are excluded (they would contaminate the evaluation).

**Gates before any evaluation (pass/fail, like L0):**
- **S1-F0 (CPU):** E4B and 31B share the same tokenizer and chat template, so the kit's token IDs are valid for
  E4B. Otherwise re-tokenize from the stored text, or stop.
- **S1-F1:** a trainable E4B twin exists on Kaggle (`gemma-4-e4b-it-qat-q4_0-unquantized`) and loads.
- **S1-F2:** 20 steps train with no out-of-memory and falling probe loss; one pass projects ≤ 9 h.
- **S1-F3:** the adapter matches the served E4B w4a16 module names and shapes, and vLLM serves it.

**S1-F0 preliminary (2026-11-14, file listings on Kaggle, no download):**
- `tokenizer.json` is 32,169,626 bytes in the served 31B, the served E4B and the trainable E4B twin;
  `tokenizer_config.json` is 2,741 bytes in both served models (2,742 in the E4B twin). The vocabulary is very
  likely identical, so the kit's token IDs should be valid for E4B.
- `chat_template.jinja` **differs**: 16,934 bytes (31B) vs 16,804 (E4B and its twin).
- Same size is not proof. F0 passes only after a byte or hash comparison of the tokenizer files and a diff of the
  two chat templates. That runs in a CPU-only Kaggle notebook (no GPU quota) with both models attached. If the
  templates differ in how turns, tools or thoughts are rendered, the kit's turns must be re-rendered with the E4B
  template (from the stored text) before training.
- **Owner decision 2026-11-14:** no separate CPU notebook. The S1 training notebook's first cell runs F0 itself: it
  compares the 31B and E4B tokenizer files by hash, records the chat-template difference in its results, and
  **always re-renders the training turns with E4B's own chat template** from the stored conversation text. The
  format then matches what E4B sees when serving, whatever the 130-byte template difference turns out to be.
- **Built 2026-11-14 (tests first), before any S1 run:**
  - `training/s1_lib.py` (tested with a fake tokenizer): `render_prompt` (each stored request through
    `apply_chat_template` with its `messages`, `tools` and `chat_template_kwargs`), `rerender_turn` and
    `rerender_all`, `fidelity`, `template_diff`, `sha256_file`.
  - `training/build_s1_notebook.py`: derived from the L0 v3 notebook, so it keeps the 12k cap, shortest-first
    order, saving after every turn, the memory-saver record and cleanup outside the `except` block. Kernel
    `gemma4-s1-train`. Attached: E4B twin, served E4B, served 31B, the kit, and the wheels.
  - Research finding: every kit turn stores the full original request, so re-rendering in E4B's format is exact.
- **S1-F0 pass line (concrete, before the run):** all of
  - the 3 `tokenizer.json` files are byte-identical (sha256);
  - re-rendering with 31B's own template reproduces the stored prompt text for ≥ 95% of 100 sampled turns. Only
    then is every turn re-rendered with the served E4B template and tokenizer.
  - The single exception: if the templates are identical too, the stored IDs are used as they are.
  - Otherwise S1 stops at F0. The template diff is saved as `s1_template_diff.txt` either way.
- F1 and F2 are as for L0: NF4 load, then 20 steps × 4 turns, rank 16 / alpha 8, lr 1e-4. Pass means no OOM,
  probe loss falls, gradients only in the adapter, and one pass projects to ≤ 9 h.
- **Independence from E11, checked 2026-11-14 before launch.**
  - The kit's runs keep earlier thinking in the history: all 103 episodes have `persisted_reasoning: true`, every
    request has `chat_template_kwargs = {"enable_thinking": true}`, all 12,376 earlier assistant messages carry
    their reasoning, and 1,618 of 1,766 served prompts contain earlier thoughts. That matches
    `include_thoughts: true`.
  - So E11 (a 31B setting) cannot affect the S1 F0-F2 run.
  - **Rule fixed now:** S1's evaluation keeps `include_thoughts: true` (as S0) so serving matches training,
    whatever E11 shows for 31B. If E11 is adopted, it applies to the 31B agent only.
- Launched 2026-11-14 ~06:40 UTC from 187bf32 (clean), kernel `gemma4-s1-train` (gates F0-F2). Kaggle kept all
  sources: E4B twin, served E4B, served 31B, kit, wheels, competition; internet off; 4×L4.
- **v1 result: S1-F0 FAILED as designed and stopped after 97 s** (almost no quota).
  - **Tokenizers byte-identical:** the same sha256 (cc8d3a0c...) for the served 31B, served E4B and E4B twin.
  - **The only template difference:** 31B's template adds an empty thought block
    (`<|channel>thought\n<channel|>`) after `<|turn>model` **only when thinking is off**; E4B's does not. All
    1,766 kit requests have `enable_thinking: true`, and our E4B serving has thinking on (budget 4,096), so this
    branch is never used. The E4B twin's template equals the served E4B template.
  - **Re-rendering not faithful:** `apply_chat_template` on the stored requests reproduced the served prompt in
    only **2 of 100** sampled turns (completions 100/100). vLLM prepares the messages differently from the plain
    template call, so F0 correctly refused to train on re-rendered data.
- **Amendment A-S1-F0 (owner approved 2026-11-14, before any training).** The stored token IDs are exactly what
  was served. F0 passes **with the stored 31B IDs** if:
  - the tokenizers are byte-identical, and
  - both chat templates render every sampled request (100 turns) to identical text, i.e. the templates agree on
    our data.
  - Re-rendering remains a fallback only when shown faithful (≥ 95%). Otherwise S1 stops.
  - The notebook also records whether every request has thinking on. Helper `templates_agree` (tested). v2 runs
    with this rule.
- **v2 result (2026-11-14, kernel `gemma4-s1-train` v2 from 18fdc6c, 1,798 s wall): ALL GATES PASS.**
  - **F0 PASS:**
    - tokenizers identical (sha256);
    - templates agree on **100 of 100** sampled requests;
    - every request has thinking on;
    - training uses the stored 31B IDs.
    - Data: 1,444 clean turns at the 12k cap, 10.7 M tokens per pass, 0 overlap with practice30/heldout41.
  - **F1 PASS:** E4B twin (`Gemma4ForConditionalGeneration`, 42 layers, hidden 2,560) loaded as NF4 in 135 s,
    using 0.0 / 2.0 / 1.3 / 5.4 GiB.
  - **LoRA:** 258 modules, 34.9 M trainable parameters (rank 16, alpha 8).
  - **F2 PASS:**
    - **all 80 turns trained with 0 OOM** (2,720-12,216 tokens; peak 8.4 GiB);
    - probe loss fell on **all 8** turns: mean **0.521 -> 0.387 (-26%)**;
    - gradients non-zero only in the adapter (258/516; `B` only at step 1, as expected);
    - **one pass projects to 7.08 h ≤ 9 h** (about 0.0031 s per token).
  - **The training signal is larger than for 31B:** E4B's starting loss on 31B's runs is 0.16-0.90, against
    0.04-0.31 for 31B on its own runs. E4B has more to learn from 31B, as the S1 rationale predicted.
  - Adapter saved (516 tensors, `base_model.model.model.language_model.layers.N...`).
  - **Next (S1 full):**
    1. one full pass over the 1,444 turns (~7 h wall, ~14 h quota);
    2. F3/F4 serving checks on E4B (names and shapes vs the served E4B w4a16, vLLM serves it, the adapter is live);
    3. practice30 evaluation vs S0 with `include_thoughts: true` (P1: net ≥ +3).
- **Owner decision 2026-11-14:** full focus on the small-model prize; E10 stays as the main-track pick; no held-out
  run for now (it would change no decision; a later one only for the write-up if quota is left).
- **S1 full training built (tests first):** `training/build_s1_full.py`, kernel `gemma4-s1-full`. It is the gate
  notebook with only these checked text edits:
  - all 1,444 kept turns in one fixed shuffled order (seed 20261114), 4 turns per step, i.e. 361 steps;
  - the adapter saved every 50 steps;
  - a wall cap of 10.5 h;
  - outputs named `s1_full_*`.
  - Same F0 rule, model, LoRA (rank 16 / alpha 8) and optimiser (paged AdamW 8-bit, lr 1e-4) as the gate run.

- **S1 evaluation notebook built 2026-11-14 (tests first), while S1 full trains; not pushed yet** (it needs the
  finished `gemma4-s1-full` output). `training/build_s1_eval.py`, kernel `gemma4-s1-eval`, tests
  `training/test_build_s1_eval.py`.
  - Agent = S0's files exactly, plus the line `adapter: main_lora` (where the official sample has it); `adapters/`
    holds only the trained adapter (latest `s1_full_adapter` checkpoint). Thoughts stay on (rule above).
  - The practice cells are S0's own `baseline_cells`, so the scoring path is the same as the baseline.
  - Gates before any task, then a hard stop if either fails:
    - **F3:** packaging as in L0 (list of targets, served model name, inference mode); module names and shapes
      against the served E4B w4a16 weight files; the competition's validator and compiler; vLLM serves `main_lora`.
    - **F4:** as L0 (20 prompts, median effect ≥ 0.01 nats and ≥ 10 × the no-adapter drift).
  - **Packaging rule, written before the run (owner approved 2026-11-14, before the S1 evaluation):** a trained module the served model does not
    have can never be applied. It is dropped from the file only if its B is all zeros (it never trained); any
    dropped module with non-zero B fails F3. Checked on the 20-step gate adapter: 258 modules (not 42 × 7 = 294:
    18 layers share another layer's keys and values, so they have no k/v of their own), **0 with all-zero B**, so
    the rule is expected not to trigger.
  - **Launched 2026-11-14 16:25 UTC:** `gemma4-s1-full` COMPLETE (361 steps, 0 OOM); `gemma4-s1-eval` v1 pushed.
    Metadata pulled back: kernel source `gemma4-s1-full`, model `gemma-4-e4b-it-qat-w4a16-ct/2`, competition
    attached, internet off. Status RUNNING.
  - **Result 2026-11-15: DISCONFIRMED.** F3 pass (258/258 modules kept, 0 pruned, shapes ok, compiler ok, served);
    F4 pass (median effect 4.85 nats vs drift 0.027). practice30: **6/30 vs S0 5/30**, gains fastapi_13537,
    fastapi_14458, rich_3777; losses fastapi_9555, rich_4077; **net +1 → P1 fails** (needs ≥ +3); 95% CI of the
    rate difference [−0.10, +0.17].
    - **P2 fails:** tool errors 55 → 1,125, repeated calls 30 → 2,870; 14 of 30 tasks ended on a harness limit
      (11 session timeouts, 1 LLM-turn limit, 1 tool budget, 1 no submit) vs 0 for S0.
    - **Speed:** mean 281 s per task vs 89 s for S0 (×3.2), setup and grading included (agent only: 271 s vs
      75 s); about 129 × (281 + 35) s ≈ 11.3 h on the hidden set, too close to the 12 h limit to submit even if
      P1 had held.
    - **Mechanism (from traces; corrected 2026-11-15 after a full review):** the adapter copied the 31B kit's
      exploration style: 16 of 30 tasks reach the 28-call cap and 12 never edit a source file (S0: 1). Failures
      moved from "wrong fix" to "no fix": wrong-files-only 7 → 2, all gold files but wrong fix 9 → 4, empty
      source patch 5 → 16. After the cap there are two separate loops, because the harness checks its stop
      conditions only when the model answers in plain text:
      - Loop A (5 tasks): `submit_patch` succeeds with an empty patch and is re-sent 226-469 times (1,781 of the
        1,806 submit calls).
      - Loop B (3 tasks): the same `run_command` is repeated into `BudgetExceeded` 201-390 times.
      The loops cost time, not solves: of the 14 limit-hit tasks only 3 had gold-file edits.
    - **Likely causes in the training set-up (not tested):** turns over 12,288 tokens were dropped whole (279 of
      1,766), which removes mostly late turns where the teacher edits and submits; the kit's prompt, 9-tool block
      and temperature differ from what we serve (official prompt, 6 tools, 0.2).
    - Notes: the training summary reports `last_checkpoint_step: 350` of 361 (the builder saves again after the
      loop, so step 361 is probably included; not checked). F4 passed on medians; 3 of the 20 no-adapter drift
      values were 4.5-5.4 nats, as large as the adapter effect.
    - **Decision (per the plan):** S1 is not adopted. The small-model final pick stays the best untrained E4B
      config (S0, 5/30; leaderboard ref 58338062).

**Evaluation:**
- practice30 vs the E4B base at that point (S0, or S0b if adopted);
- **P1:** gains minus losses ≥ +3;
- **P2:** no rise in schema or format errors;
- scale 0.5 (rank 16, alpha 8), as in L0;
- the known prompt mismatch is disclosed: the kit used the Budget-Fit prompt, ours is the official prompt.

**Decision:** if P1 holds, S1 becomes the small-model final pick (one of our two). Otherwise the small-model pick
is the best untrained E4B config.

**Quota:** about 12-16 h over two weeks (training plus checks plus one evaluation). It reuses
`training/build_l0_notebook.py` and `build_l0_serve.py` with the E4B base swapped in.

### Main competition · E11 drop old thinking from the history (APPROVED by owner 2026-11-11 as the last 31B lever)

**Owner's direction (2026-11-11):** finish the 31B track with E10 and E11, document everything, then move to S0b
and S1. E11 is **stacked**: it is run on top of the base adopted just before it (E8, plus E9b and/or E10 if
adopted). That avoids a separate combination run.

**Change (only this):** `include_thoughts: true` -> `false` in `configs/sampling.yaml`. Gemma still thinks on every
turn (same thinking budget, 4,096); its earlier thoughts are stripped from the conversation history instead of
being carried forward (HARNESS_README, generation constraints).

**Why (evidence before the run):**
- The Gemma model card advises dropping earlier thoughts from multi-turn history.
- E8 failure study: the 5 never-edited failures wrote 2.4x the thinking per step of solved tasks.
- Carried thoughts fill the 32k context: E8 compacted in 20 of 30 tasks.
- Against: Gemma may lose its earlier reasoning and repeat work. E1 (a smaller thinking budget) was not kept.
  Honest prior: a small effect at most.

**Predictions (written before any E11 data exists):**
- **P1 (mechanism):** mean peak context tokens ≤ 85% of the reference run.
- **P2 (outcome):** gains minus losses vs the reference ≥ 0.
- **P3 (targeted):** never-edited failures ≤ the reference count - 2.
- Reported: repeated identical calls (a sign of lost reasoning), compaction count, seconds per step.

**Decision:** adopt if P1 and P2 hold. Disconfirmed if repeated calls rise by ≥ 50% and net < 0.

**Runs and quota:** practice30 in one session, about 4-5 h of quota. Builder: an edit `no_thoughts`, and an arm
stacked on the adopted base, built when that base is known.

- Built 2026-11-11 (tests first) on the adopted base **E10**: arm `e11` (+ `e11_submit`). Only `configs/sampling.yaml`
  differs from E10 (`include_thoughts: false`). Competition compiler OK. **Reference = E10** (16/30). Waiting for the
  Nov 14 quota reset (1.3 h left on Nov 11).
- Launched 2026-11-14 ~05:10 UTC from f8fc59f (clean build), kernel `gemma4-e11`, all 30 practice tasks.
- Health check: 30/30, 4×L4, f8fc59f clean, 0 tracebacks, 0 tasks without model calls, `include_thoughts: false`
  confirmed in the run's own config, no adapters.
- **Result (2026-11-14):** solved **9/30** (E10: 16). `compare.py e11 --ref e10`: **0 gains, 7 losses**
  (fastapi_14794, fastapi_9753, rich_2725, rich_2943, rich_3043, rich_3278, rich_3506), net **-7**;
  difference -0.233, 95% CI [-0.400, -0.100].
  - **P1 fails:** peak context 12,837 tokens vs E10 14,482 (89%, above the 85% line).
  - **P2 fails:** net -7. **P3 fails:** never-edited failures 9 (E10: 2).
  - **Decision rule: DISCONFIRMED.** Repeated identical calls rose from 2.8 to 8.9 per task (+218%, ≥ 50%) with
    net < 0.
  - Mechanism: without its earlier thoughts Gemma loses track of its own reasoning.
    - It repeats calls (×3) and writes more per step (481 vs 307 tokens).
    - It is slower (14.7 vs 10.2 s per step; 309.5 vs 227.4 s per task) and hits the clock more (9 vs 2).
  - The model card's advice to drop old thoughts does not carry over to this harness's multi-turn tool loop.
  - **The 31B track ends with E10 as the final 31B agent** (pending the held-out confirmation).

**After E11:** the 31B track is closed and documented. One held-out confirmation of the final 31B config on
heldout41 (about 7 h), then S0b and S1.

### Small-model track · S2 fix, then a separate verify-and-fix step (APPROVED by owner 2026-11-14; predictions locked)

**Change (only this, on S0 = E4B with E8 settings):** the single agent becomes a `SequentialAgent` of two E4B agents:
1. **fixer:** the official prompt, with a short header saying it must edit but not submit. Tools: run_command,
   read_file, edit_file, write_file, get_status. **No submit_patch**, so it cannot end the session.
2. **verifier:** a short prompt.
   - Run the most relevant test or a one-line reproduction.
   - If it fails, fix the source and re-run.
   - Submit when it passes, or when few calls or little time remain (`get_status` is free).
   - All six tools, including submit_patch.

Same budget (8 min / 28 calls shared), sampling, model and no adapters as S0.

**Why (evidence before the run):**
- S0: E4B uses 75 s of 480 and submitted with its own test failing in 11 of 25 failures.
- S0b: asking it in the prompt changed nothing.
- Verify-and-repair against test feedback is a standard agent pattern (self-debugging, validation before
  submit). The structure enforces the step instead of asking for it.
- Honest prior: our paper's structural stage (E5b) did not replicate on held-out tasks, and small models often
  cannot fix a bug even with the failing test in front of them. This is a bet, not a sure thing.

**Predictions (written before any S2 data exists):**
- **P1 (targeted):** failed tasks whose last test failed ≤ 6 (S0: 11).
- **P2 (outcome):** gains minus losses vs S0 ≥ +2.
- **Safety:** mean agent time ≤ 240 s.

**Decision:** adopt as the E4B structure if P1 and P2 hold, and combine with S1 if S1 is adopted. If P1 holds and
net ≤ 0, the verify step runs but E4B cannot use the feedback: report it and do not adopt.

**Runs and quota:** practice30 in one session, about 2-3 h of quota. Files are our own (the official prompt is
inserted at build time by the marker), arm `s2` (+ `s2_submit`).

**Launched 2026-11-14:** kernel `karthickbalaje/gemma4-s2` v1 (4 × L4, E4B w4a16 model, competition attached,
internet off; metadata pulled back and confirmed). Runs alongside S1 full training. S0 packaging
(`gemma4-s0-submit`) finished; zip checked (E4B, 6 basic tools, no adapters); owner submitted it 2026-11-14 (ref 58338062, "S0 E4B baseline").

**S2 result (2026-11-14, kernel `gemma4-s2` v1, 4,138 s wall): DISCONFIRMED, not adopted.**
- **3/30** vs S0 5/30: gains none, losses `fastapi_9555`, `rich_3905` (both S0 quick solves), **net -2**, 95% CI of
  the solve-rate difference [-0.167, +0.000] (`analysis/compare.py s2 --ref s0`).
- **P1 FAILED, and in the wrong direction:** unsolved tasks whose last test failed **19** (S0: 11; target ≤ 6).
- **P2 FAILED:** net -2 (target ≥ +2). **Safety held:** mean agent time 102 s ≤ 240 s.
- **Mechanism (traces, counts only):** the structure ran as built: both sub-agents acted in all 30 tasks (fixer 7.9
  calls, verifier 3.4 on average). The verifier ran a test in 20 tasks and edited in 11, but submitted without
  running anything in 9. In 7 of the 19 red submissions it had tried a repair. The fixer, knowing a second step
  exists, did not edit at all in 8 tasks. So the enforced step happened, yet E4B could not turn a failing test into
  a fix, and splitting the work cost the quick solves. This matches the honest prior: small models often cannot
  fix a bug even with the failure in front of them.
- **Decision (locked rule):** not adopted; the E4B structure stays S0's single agent. S1 is evaluated on S0 as
  planned; there is no S1+S2 combination.

### Small-model track · review and closing plan (APPROVED by owner 2026-11-15: "the cheap plan" plus preparing L2; S3/S4 predictions locked as below)

**Where we stand.** S0 (plain E4B) is the pick: 5/30 on practice, **0.05 public (3/58, ref 58338062)**. S0b, S2
and S1 are rejected. GPU quota is used up (31.2 h of 30 h) until Saturday 2026-11-21 00:00 UTC; then 30 h, and
30 h more from Nov 28. Dates (rules page): entry and team-merger deadline Nov 25, final submission Dec 2,
1 submission per day, 2 final selections.

**What the review found (our data, 2026-11-15).**
- E4B guesses and rushes. In S0 its first call is `read_file` on a guessed path in 24 of 30 tasks; the first edit
  comes after a median of 2 calls; it searches before editing in 8 of 30. It uses 16% of its time.
- S0 failures (25): wrong files only 7, some gold files 4, all gold files but wrong fix 9, empty source patch 5.
  When it has all the right files it solves 5 of 14.
- 33 of S0's 55 tool errors are failed `edit_file` matches.
- The official prompt still names a tool we removed (`search_similar_code`), but E4B called it once in 30
  tasks. A prompt clean-up is therefore not worth a run (considered and dropped).

**What outside evidence says (single runs unless noted; links in `docs/research-notes-2026-11-15.md`).**
- No public E4B set-up credibly beats 0.08; the small-model board's top is 0.12 (7/58), 2 tasks above 0.08, and
  the same zip reruns 1-4 tasks apart. Public tries that did not beat noise on E4B: six prompt variants,
  verify loops, delayed submit (0.01), longer budgets, public LoRAs (equal or worse, 48% slower).
- Fine-tuning papers: with about 100 teacher trajectories a 7B student gains 1-3 points (SWE-Gym); every
  sub-10B score above 20% used 18,000 or more. S1's +1 is the expected size.
- File finding on this competition's public tasks (public notebook): issue mentions + BM25 put the right file
  first 39% of the time, top-10 76%; E4B choosing among the top 10 reaches 58%.
- The Gemma 4 model card recommends temperature 1.0, top_p 0.95, top_k 64 "across all use cases". We and every
  public config use 0.2 without top_k. Untested on E4B by us.
- Rules: no restriction on training hardware; private copies of the data are allowed, sharing is not.

**Plan.**

| When | Step | GPU |
|---|---|---|
| Nov 15-20 | Records corrected (done). S3 and S4 built and tested (done). L1: measure a plain file shortlist on CPU. Update both guides with S1/S2. | none |
| Nov 21 | **S3** ceiling test and **S4** model-card sampling, both on practice30 | ~2 h each |
| Nov 22-24 | Only if S3 passes: **S5**, a practical file-finding step (design fixed after L1 and S3, own locked entry) | ~2 h per run |
| after any adoption | Confirm once on heldout41 before it becomes the pick | ~3 h |
| Nov 28 - Dec 1 | Buffer. Optional **S6** retrain with corrected data, only with owner go-ahead (about 20 h; expected +0 to +2) | ~20 h |
| Dec 2 | Select finals: E10 (31B) and the best E4B set-up (S0 unless something passed) | none |

**S3 · ceiling test (diagnostic, never submitted).** S0's exact files; each practice task also gets the correct
file names as hints (`experiments/oracle/hints.json`, the file used for the 31B ORACLE). Arm `s3`.
- **Prediction:** 8-9 of 30 (5 now; the 11 file-related failures convert at about the 5-of-14 rate).
- **Reading (locked):** ≥ 8 → file finding is worth one practical attempt (S5). ≤ 6 → fix quality is the limit;
  no file-finding work, S0 stays. 7 → treated as ≤ 6.

**S4 · model-card sampling.** S0 with temperature 1.0, top_p 0.95, top_k 64; nothing else. Arm `s4`.
- **Prediction (honest prior):** no clear change, net between -2 and +2 (31B was flat across temperatures in
  community runs; one public E4B run at 0.6 scored lower).
- **P1 (adopt):** gains minus losses ≥ +3 vs S0. **P2 (safety):** repeated calls and tool errors not more than
  double S0's (30 and 55), mean agent time ≤ 240 s.
- **Decision:** adopt only if P1 and P2 hold, then confirm on heldout41.

**L1 · file-shortlist measurement (CPU only, no quota, exploratory).** On practice30 and heldout41: how often do
plain methods (paths and names in the issue, grep on those names, BM25) put a gold file in the top 1 / top 5?
Compared with E4B's own rate in S0 (all gold files in 14 of 30). This decides whether S5 has anything to deliver.

**Leaderboard days (owner decision 2026-11-15: the goal is the leaderboard result; this replaces "never pick by
public score").**
- Packaging only zips text files, so the packaging notebooks now run on CPU and use no GPU quota. The first
  CPU-packaged submission checks that Kaggle accepts this.
- Daily submissions are used as repeated measurements on the 58 public tasks. One score is noise (an unchanged
  zip moves 1-4 tasks). A set-up is compared only on the mean of at least 3 of its own scores, against the mean
  of at least 3 S0 scores, submitted alternately so that time effects fall on both.
- **S4 on the leaderboard:** adopt only if its mean public score is at least 0.03 (2 tasks) above S0's mean,
  and P2 held on practice30 when that run is available. Otherwise S0 stays.
- Final picks still use averages, never the single best score.
- **Log:** S0 run 1 = 0.05 (ref 58338062, Nov 14). S4 run 1 submitted 2026-11-15 06:11 UTC (ref 58372238),
  packaged on CPU (`gemma4-s4-submit` v1): **0.05** (3/58, same as S0 run 1). CPU packaging is accepted by the
  scorer. S0 run 2 submitted 2026-11-16 05:36 UTC (ref 58417811, same packaged zip as run 1): **0.01** (1/58). The same
  zip moved 3 → 1 task, which is the noise the averaging rule exists for. Means so far: S0 0.03 (2 runs), S4 0.05
  (1 run). S4 run 2 (ref 58460717, 2026-11-17): **0.03**. Means: S0 0.03 (0.05, 0.01), S4 0.04 (0.05, 0.03).
  S0 run 3 (ref 58496121, 2026-11-18): **0.05**. S0 mean over 3 runs: 0.037 (0.05, 0.01, 0.05).
  S4 run 3 (ref 58549934, 2026-11-19): **0.03**. Means over 3 runs each: **S0 0.037** (0.05, 0.01, 0.05) and
  **S4 0.037** (0.05, 0.03, 0.03). S4 fails the locked leaderboard rule (needs S0 mean + 0.03), so it is not
  adopted whatever its practice run shows. **Owner decision 2026-11-20:** the S4 practice30 run is dropped (it
  could only add data, not change the verdict). S5 and S6 stay. Week of Nov 21: S1v2 loop check (about 1.5 h),
  S5 and S6 practice30 (about 5 h), S0-58 and S1v2-58 (about 9 h), about 15.5 of 30 h.

**L2 · file-picking LoRA (preparation only; training needs S3 ≥ 8 and its own locked entry).**
- Data: real bug-fix history (issue text and the files the human fix changed), from public datasets whose
  licence allows use and whose issue text is human-written. No Claude- or GPT-written text. Examples are built
  by a script in our exact format.
- **Exclusion (locked):** no data from the four competition repositories (fastapi, rich, requests, httpx), so
  that no hidden-test fix can enter training.
- Preparation now (no GPU): audit the datasets (licence, origin, size), decide the example format, and write and
  test the builder.

**L1 result (2026-11-15, CPU, `analysis/shortlist.py`; gold = changed library files).**

| Method | practice30 top-1 / top-5 / top-10 | heldout41 top-1 / top-5 / top-10 |
|---|---|---|
| file named in the issue | 4 / 5 / 5 | 4 / 5 / 5 |
| grep for names from the issue | 9 / 11 / 13 | 6 / 16 / 17 |
| BM25 | 5 / 16 / 22 | 9 / 22 / 30 |
| combined | 11 / 15 / 22 | 9 / 20 / 26 |
| **E4B's own first `read_file` (S0)** | **19 / - / -** | - |

- E4B already opens a gold file first in 19 of 30 tasks, better than every plain method's top-1 (at most 11).
- Cross-check with S0's final patches: of the 19 tasks where it opened a gold file first, it solved 4. In 8 more
  its patch touched all gold files and was still wrong. Of the 11 where it opened another file first, it solved
  1 and patched only wrong files in 6.
- **Reading:** file finding limits at most about 11 tasks. At E4B's conversion rate once on the right file (about
  1 in 4 to 1 in 3), perfect file finding is worth roughly +2 to +4 tasks. Writing the fix is the bigger limit.
  S3 measures this directly. A file-picking LoRA would have to beat E4B's own 63% first pick to help at all.
- **Dataset audit for L2 (2026-11-15):** best sources are nebius/SWE-rebench (CC-BY-4.0, real issues; drop
  httpx and rows from SWE-bench test repos) and princeton-nlp/SWE-bench train (MIT upstream; drop
  tiangolo/fastapi); SWE-Gym (MIT, 11 repos, none excluded) for examples with real grep output. Excluded:
  LocAgent data (contains Claude-3.5 runs), SWE-smith and SWE-Flow (synthetic), SweRank (non-commercial).

**Owner decision 2026-11-15: S3 dropped, S4 kept.** L1 already showed E4B opens a gold file first in 19/30 and
still solves only 4 of those, so the ceiling test would mostly confirm what we know. The S4 practice30 run stays
(P2 safety check for S4). Week of Nov 21: S1v2 loop check (about 1.5 h), S4 practice30 (about 2 h), S0-58 and
S1v2-58 (about 9 h).

### Small-model track · S5 more thinking room, and a turn cap for the 58-bug test (APPROVED by owner 2026-11-17; locked)

- **Why S5:** in S0, the step where E4B decides its edit thinks 3,200-4,300 output tokens in 10 of 30 tasks, at the
  4,096 thinking budget. All 10 failed. That is correlation (hard bugs think longer), but it falls exactly on
  E4B's main weakness, the fix. 31B community runs found budgets of 2,048-6,144 flat; E4B is untested.
- **S5 = S0 with:**
  - `thinking_budget` 8,192;
  - `max_output_tokens` 12,288 (largest S0 prompt 17,891 + 12,288 = 30,179 < 32,768).
  - Nothing else changes.
- **Prediction (honest prior):** net -2 to +3 on practice30, a small gain more likely than a loss.
- **P1:** net ≥ +3 vs S0 on practice30. **P2:** tool errors and repeated calls not more than double S0's; mean agent
  time ≤ 1.5 × S0; no context crash (prompt + output limit).
- **Adopt only if** P1 and P2 hold, then leaderboard mean ≥ S0 mean + 0.03 over at least 3 runs.
- **Run:** practice30 on 2026-11-21 (about 2.5 h).
- **Result 2026-11-21: P1 FAILS, P2 holds. S5 not adopted.**
  - Solved 4/30 vs S0 5/30: net **-1** (gained fastapi_9753; lost fastapi_9555, rich_4077). Exact McNemar p = 1.0;
    95% CI for S0 minus S5 [-0.067, +0.167]. Prediction (-2 to +3) held; P1 (≥ +3) did not.
  - P2: tool errors 71 vs 55 (limit 110); repeated calls 43 vs 30 (limit 60); mean time 99.4 s vs 75.2 s
    (limit 112.8 s); no context crash, no limit endings. All within limits.
  - Mean output tokens per step did not rise (466 vs 478): the extra room was rarely used, so the 4,096 budget was
    not what held E4B back.
  - Run took about 1.3 h on one L4 (`gemma4-s5`).
- **Turn cap:** `max_turns: 60` is added to *both* arms of the 58-bug test (S0-58 and S1v2-58) and to the loop check.
  - S0 never used more than 23 steps, so the cap only stops a runaway loop early; S1 ran to 500.
  - It changes one number in the prompt's budget lines ("Max loop iterations"), equally in both arms.
  - The adopted E4B submission keeps the cap.

### Small-model track · S6 thinking off (APPROVED by owner 2026-11-18; locked)

- **Why:** a withdrawn team's report (forum 760014; their own harness with a 5-6 min limit, single runs, best of 9
  rounds) found E4B with thinking off at 16/114, against 10/114 with a 4,096 budget. That is the opposite direction to
  S5's hypothesis. Our S0 evidence (long-thinking edit steps all failed) fits either story: the budget is too small,
  or the long thinking itself is the failure. So both directions are tested on the same practice set.
- **S6 = S0 with `thinking_budget: 0`** (the harness then sets `enable_thinking: false`). `include_thoughts` stays
  `true` and `max_output_tokens` stays 8,192, so only the budget changes. This is not E11: E11 hid earlier thoughts
  with `include_thoughts: false`, which the same report found broke tool-call JSON.
- **Prediction (honest prior):** net -2 to +4 on practice30. Thinking off is faster, so less time pressure; the risk
  is more malformed tool calls.
- **P1:** net ≥ +3 vs S0. **P2:** tool errors (schema and edit) not more than double S0's (55); mean agent time ≤ S0's
  × 1.5.
- **Adopt only if** P1 and P2 hold, then leaderboard mean ≥ S0 mean + 0.03 over at least 3 runs. If both S5 and S6
  pass, the one with the higher practice net goes to the leaderboard first.
- **Run:** practice30 on 2026-11-21 (about 2.5 h). Week total about 18 of 30 h.
- **Result 2026-11-21: P1 FAILS, P2 holds. S6 not adopted.**
  - Solved 4/30 vs S0 5/30: net **-1** (gained fastapi_14794, fastapi_15589; lost fastapi_9555, rich_3454,
    rich_3905). Exact McNemar p = 1.0; 95% CI for S0 minus S6 [-0.100, +0.167]. Prediction (-2 to +4) held.
  - P2: tool errors 67 vs 55 (limit 110); repeated calls 46 vs 30; mean time 76.6 s vs 75.2 s (limit 112.8 s);
    no limit endings. Within limits.
  - Thinking off did not make E4B faster (76.6 s vs 75.2 s) and cut output per step only modestly (413 vs 478 tokens).
    The forum report's 16 vs 10 of 114 did not reproduce on our harness.
  - S5 and S6 move in opposite directions and both land at 4/30, inside run-to-run noise of S0's 5/30: on this
    harness the thinking budget is not a lever for E4B.
- **Small-model track closed 2026-11-21:** S1v2, S5 and S6 all failed their locked gates. **S0 is the final E4B
  pick**; E10 stays the main pick. Quota used this week about 5.5 of 30 h.
- **Finals selected by the owner 2026-11-21, confirmed via the Kaggle API:** E10 no adapters (ref 58259457, public
  0.17, 12 Nov) and S0 E4B baseline (ref 58338062, public 0.05, 14 Nov). Earliest copy of each identical file,
  because ties break by submission date. E7 (0.18) not chosen: within noise, and it keeps the graph tools (parser
  freeze risk) and the placeholder adapter (about 14% slower calls).
- **Final private leaderboard (read 2026-12-03 via the Kaggle API, preliminary):** E10 private **0.15** (public 0.17),
  S0 private **0.05** (public 0.05). Team rank 2,203 of 7,238. Top of board 0.34 (Yurnero: grader exploit, disclosed
  in their 1st-place write-up), then 0.22 for the best ordinary agents. Paper track: no results announced yet.


**Not planned, and why.** More prompt wording (null for us and for others); sub-agents (S2, E5, public reports);
training on E4B's own successes (negative in SWE-Gym and for other teams); skills scripts on the leaderboard
(one team reports 0.00 and the array-argument freeze is unresolved).

### Small-model track · S1v2 E4B LoRA done properly (APPROVED by owner 2026-11-15; the last experiment)

- **Full design, gates and locked predictions:** `docs/superpowers/specs/2026-11-15-s1v2-lora-design.md`.
- **In one line:** train on 31B's 43 passing runs on practice30, in the exact competition format (gate D1), with
  Google's settings. Two strengths (scale 2 and 1), chosen by a loop check. Training on Jarvislabs; testing on the
  58 never-used bugs, then the leaderboard.
- **Adopt only if** P1 (net ≥ +3 of 58), P2 (speed and no loops) and P3 (leaderboard mean ≥ S0 + 0.03) all hold.
- **Run log 2026-11-21:** quota reset to 30 h. Rebuilt from commit 6cc1995 plus the uncommitted plan edits. Build tests pass.
  Pushed `gemma4-s1v2-loop-a` and `-loop-b`; metadata pulled back (adapter dataset, E4B model and competition all
  attached, internet off). Kaggle allows only 2 GPU sessions at once, so S0-58, S5 and S6 wait for free slots.
  - Loop-check yardstick: S0's mean agent time on the 8 bugs is 79.5 s, so the 1.5× limit is 119 s.
  - "Harness-limit ending" means a non-empty `error` in results: session timeout, turn limit, tool budget or no submit.
- **Loop check result (2026-11-21): both adapters FAIL the locked choice rule. S1v2 ends; S0 stays the E4B pick.**

  | 8 bugs | limit endings (rule 0) | mean time (rule ≤ 119 s) | s/step | output tok/step | tool errors | repeated calls |
  |---|---|---|---|---|---|---|
  | S0 | 0 | 79.5 s | 6.5 | 512 | 11 | 12 |
  | S1v2-a (scale 2) | 6 (4 timeout, 2 budget) | 369 s | 14.7 | 933 | 66 | 38 |
  | S1v2-b (scale 1) | 6 (5 timeout, 1 budget) | 371 s | 14.3 | 941 | 372 | 393 |

  - Gates F3 (258 modules served) and F4 (adapter changes outputs) passed for both, so the adapter did load and act.
  - Why it fails: each step takes about 2.2× as long (about 1.8× more output tokens, more thinking), so 8 minutes
    run out at about 30 calls. Not the 500-turn loop of S1 (only b on fastapi_14986 ran long: 359 model calls).
    The adapter copies 31B's longer thinking style, which E4B cannot afford inside the time limit.
  - Even on these training bugs neither adapter solved one (S0 also 0); solves were not counted by design.
  - **Correction 2026-12-03:** the 8 loop-check bugs were *not* training bugs. Checked against
    `data/s1v2/data_report.json`: the adapters trained on 15 practice30 bugs, and none of the 8 is among them (as the
    plan intended: "so they are not training bugs", plans/2026-11-15-s1v2-lora.md). Verdict unchanged.
  - **Correction 2026-11-23 (Goldfish review of the article):** "copies 31B's longer thinking style" above is not
    supported. The 31B teacher writes about 254-341 output tokens per step (E8 study, E10); the adapters wrote 933 and
    941, about 3× more, and tool errors and repeats rose. The verdict stands; the mechanism is unknown.
  - Finding for the record: our eval notebooks pass `max_turns=None` to `EvalConfig`, so the `max_turns: 60` line in
    `eval_config.yaml` was not applied locally (359 model calls above). It does not change the verdict (a turn-limit
    stop is also a limit ending). The leaderboard scorer reads the yaml.
  - **Design error found 2026-11-21 (mine, the builder's):** `unused58` was built as "every task not in practice30
    or heldout41" without checking the controls verdicts. Against `experiments/controls/verdicts.json` it holds
    **0 trustworthy tasks: 55 broken_env, 3 tests_blind**. All 71 trustworthy tasks are already in practice30 and
    heldout41. So the planned 58-bug test could never have measured anything. S0-58 confirms it: gold passes 4/58,
    and its 3 "solves" (fastapi_14077, fastapi_14851, requests_6644) are tests that pass without a real fix. It does
    not change the S1v2 verdict, which the loop check settled first. Lesson: filter any new task set by the controls
    verdicts before use.
  - Consequence: S1v2-58 is not run. S0-58 was pushed before the verdict; Kaggle's API refused to cancel it, so it runs
    as a fresh E4B baseline on 58 unseen bugs (paper evidence only, no decision rides on it). S5 pushed in the free slot;
    S6 follows.


## 9. What is left to the builder

- Notebook mechanics: how variants are built and named (one Kaggle kernel per experiment is fine).
- Whether to set a sampling seed (it does not remove run-to-run variance from the sandbox; optional).
- Exact wording of prompt v2, drafted from the failure findings and reviewed before E3 runs.
- Updating `analysis/analyze_traces.py` to add paired comparison and context-crash counts.
