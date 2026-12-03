# gemma4-agent-study

**Can you make an AI coding agent fix more real bugs just by engineering how it is set up, or by fine-tuning it
cheaply? I tested that for five weeks, with every pass/fail rule written down before each run.**

This is my entry to Google's Kaggle [Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent)
(Sept-Dec 2026, 7,238 teams).

- **Article (plain-language story):** *Engineering an AI coding agent under pre-registered tests* — [Medium link to add]
- **Paper (research track):** *Asking vs. Adding a Stage* — [kb2326/gemma4-ask-or-enforce](https://github.com/kb2326/gemma4-ask-or-enforce)

## The task in one paragraph

Google gave every team the same fixed program (the **harness**) wrapped around a Gemma 4 model. It turns the model
into an **agent** that can read code, run commands, edit files and submit a fix. The agent gets about 120 real Python
bugs it has never seen, one attempt each, offline, within 12 hours in total. Hidden tests decide whether each fix is
right. Teams can't change the harness, only the agent's settings: its instructions, tools, time and tool-call
budgets, how much it "thinks" before acting, and an optional **LoRA adapter** (a small trained add-on that adjusts
the model). I worked with the large model (31B) and the small one (E4B, which had its own prize).

## How I worked

1. **Write the rule first.** Before every experiment, the prediction and the exact pass/fail rule went into the
   [experiment plan](docs/superpowers/specs/2026-10-18-experiment-plan-design.md), committed before the run.
2. **Same test every time.** Most settings ran on the same 30 practice bugs and were compared bug by bug.
3. **Measure the noise first.** Running the identical setup twice changed about 3 of 30 results. So a change had to
   gain at least 3 bugs to count, or remove the specific failure it targeted without losing any.
4. **Read the transcripts.** Every attempt saves a full transcript; scripts in [`analysis/`](analysis/) measure where
   the time went, when the first edit happened, and why each attempt ended.

## What I found

### 1. Almost every change landed inside the noise

![Change in bugs solved for each experiment, against the noise band](docs/articles/img/fig1_noise.png)

Each line is one experiment: how many more (or fewer) of 30 bugs it solved than the run it was compared with. The
grey band is what identical runs do by chance. Only one change clearly moved the result, and it made things worse:
stripping the model's earlier thinking from its history (16 → 9).

The four changes I kept for the big model didn't make it smarter. Each removed a failure or a slowdown:

| Change | What it fixed |
|---|---|
| Shorter maximum response (16,384 → 8,192 tokens) | context-window crashes: 1-4 per run → 0 |
| 8 minutes and 28 tool calls per bug (was 4.5 and 100), 240 s per command | attempts that failed without any edit: 9-12 → 5 |
| Removed the code-graph tools | a known bug that could freeze every remaining task |
| Removed the do-nothing placeholder adapter | it slowed text generation by about 14% (33.9 vs 39.4 tokens/s) |

Together, practice solves went from 11-12 to 16 of 30 (single runs, so promising rather than proven).

### 2. Fine-tuning the small model made it slower, not better

![The trained adapter: seconds and tokens per step](docs/articles/img/fig2_adapter.png)

I trained an adapter for the small model on the big model's successful attempts on our own practice bugs: rebuilt in
the exact format the competition sends the model (within 1% of the real input length), trained only on the model's
own turns, Google's recommended settings, two strengths, about ₹217 (under $3) on a rented A100. Both adapters
loaded and changed the model, then failed a pre-registered speed check: each step took 2.2× longer, and 6 of 8
attempts ran out of time or tool calls (0 for the plain model). It wrote about three times *more* per step than the
big model it learned from, so this wasn't simple imitation; too little data (15 bugs) is the likeliest cause.

Five other small-model attempts also failed to beat the plain model's 5 of 30: a prompt rule (ignored), Google's
sampling settings, a checker helper, an adapter trained on public data, and two thinking settings.

### 3. The small model's limit seems to be choosing, not solving

![Bugs solved per run vs bugs solved at least once](docs/articles/img/fig3_picking.png)

Each run solved only 3-5 bugs, but 10 different bugs were solved at least once across runs. The model can sometimes
write a correct fix; it just can't tell which of its attempts is right (in 10 of its 25 failures, its own last test
had passed). Published work that gets small models further uses thousands of training examples, reinforcement
learning, or many attempts with a separate judge.

## Final result

| Entry | Public leaderboard | Final (hidden bugs) |
|---|---|---|
| Big model (31B), final settings | 0.17 and 0.13 (same file twice) | **0.15** |
| Small model (E4B) | 0.05 | **0.05** |

About 2,200th of 7,238 teams (preliminary). The best ordinary agents scored about 0.22. The winning 0.34 came from
making the grader pass unfixed bugs, as the winners explain in their own write-up, which underlines the main lesson
here: on this task, measuring correctly matters more than any single trick.

## Limits

- 30 practice bugs can only detect large effects; "not kept" means "not detectably better".
- Most settings ran once, and the final setup was chosen on the same 30 bugs it was scored on.
- One mistake of my own: a 58-bug "fresh" test set I planned turned out to contain no usable bugs. It changed no
  decision, and it is recorded in the plan.

## What's in this repository

| Path | What it is |
|---|---|
| [`docs/superpowers/specs/`](docs/superpowers/specs/) | The experiment plan and design docs: every prediction, rule and result, in order |
| [`docs/knowledge-wrap.md`](docs/knowledge-wrap.md) | One-page summary of everything learned |
| [`docs/articles/`](docs/articles/) | The figures above (`make_figures.py`) and sources for other teams' reports |
| `experiments/<run>/results.csv`, `trace_stats.csv` | Per-bug outcomes and transcript measurements for every run |
| [`analysis/`](analysis/) | Transcript measurements and paired statistics (McNemar, bootstrap), with tests |
| [`notebooks/build_notebooks.py`](notebooks/build_notebooks.py) | Builds every Kaggle notebook (`--arm <name>`) |
| [`training/`](training/) | LoRA pipelines: exact-format data builder, trainer, adapter checks |
| [`tools/`](tools/) | Submission validator and the check that no competition data is published |
| [`guide/`](guide/) | Learning guide and field notes (HTML) |

**Not included**, because the competition rules forbid sharing it: bug descriptions, real fixes, tests, agent
transcripts and patches, the official sample submission, and trained adapters. Task IDs appear only next to my own
numbers. `python tools/check_public.py` verifies this.

**Data credit:** one adapter used the public
[serving and LoRA verification kit](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-serving-and-lora-verification-kit)
(CC BY 4.0); the other used Gemma 31B's own successful runs. No training data was written by another AI model.

## Reproducing

1. Join the competition; put its data in `data/agent/` and the harness wheels in `data/harness/` (git-ignored).
2. Offline checks (Python 3.12+): `sh tools/setup_harness_venv.sh`, then the tests in `analysis/`, `notebooks/`, `training/`.
3. Build and run an experiment on Kaggle: `python notebooks/build_notebooks.py --arm e10`, then `kaggle kernels push -p notebooks/e10`.
4. Analyse a run: `python analysis/analyze_traces.py <run>/results`, then `python analysis/compare.py <arm> --ref <arm>`.

## License

Apache 2.0 (see [`LICENSE`](LICENSE)).
