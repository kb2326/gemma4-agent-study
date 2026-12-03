# gemma4-agent-study

**Harness engineering and LoRA fine-tuning for Gemma 4 coding agents, measured with pre-registered experiments.**
My entry to Google's Kaggle [Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent)
(Sept-Dec 2026, 7,238 teams): configure a Gemma 4 agent (prompts, tools, budgets, sampling, skills and LoRA adapters,
inside a fixed harness) that fixes real Python bugs offline, graded by hidden tests.

- **Article:** *Engineering an AI coding agent under pre-registered tests* — [Medium link to add]
- **Paper (research track):** *Asking vs. Adding a Stage* — [kb2326/gemma4-ask-or-enforce](https://github.com/kb2326/gemma4-ask-or-enforce)
- **Every prediction, gate and result, in order:** [`docs/superpowers/specs/2026-10-18-experiment-plan-design.md`](docs/superpowers/specs/2026-10-18-experiment-plan-design.md)
- **Short summary of everything learned:** [`docs/knowledge-wrap.md`](docs/knowledge-wrap.md)

## Result

| Entry | Public leaderboard | Final (private) |
|---|---|---|
| E10: Gemma 4 31B, final harness settings | 0.17, 0.13 (same file twice) | **0.15** |
| S0: Gemma E4B, same settings | 0.05 | **0.05** |

Rank about 2,200 of 7,238 (preliminary). The best ordinary agents scored about 0.22; the winning 0.34 came from
making the grader pass unfixed bugs, as the winners' own write-up explains.

## How every result here was produced

- One change per experiment; the prediction and pass/fail rule committed to the plan *before* the run.
- A fixed 30-bug development set, a 41-bug held-out set used once, and paired bug-by-bug comparisons
  (`analysis/compare.py`: exact McNemar, bootstrap confidence intervals).
- Noise measured first: identical runs differ by about 3 of 30 bugs; identical submissions by 1-4 of 58.
- Trace analysis of every run (`analysis/analyze_traces.py`): where time goes, when the first edit happens, why runs end.

## What held up (31B)

| Change | Effect | Kept because |
|---|---|---|
| Output cap 16,384 → 8,192 tokens | context crashes 1-4 per run → 0 | removed a failure |
| 8 min / 28 calls / 240 s per command | runs failed without any edit 9-12 → 5 | removed a failure |
| Code-graph tools removed | no measurable change in solves | removed a server-freeze risk |
| Placeholder LoRA removed | it had slowed generation by about 14% (33.9 vs 39.4 tok/s) | removed a slowdown |

None changed solves beyond the noise on its own; together, practice solves went from 11-12 to 16 of 30 (single runs).
Not kept: prompt rewrites, helper agents, file hints, thinking budget changes, stripping earlier thinking (16 → 9).

## The small model (E4B)

Six attempts, none beat the plain model (5 of 30): a prompt rule (ignored), Google's sampling (tied on the
leaderboard), a checker helper (3), an adapter on public data (6, 3× slower), thinking settings (4 and 4), and a
second adapter on matched data. That careful one, **S1v2**, trained an adapter on 31B's successful runs in the exact competition format (within 1% of
the real input length, Google's recipe, two strengths, ₹217 on a rented A100). Both strengths failed a pre-registered
speed check: 2.2× slower per step, 6 of 8 attempts out of time or calls.

The likely limit: across five runs on the same 30 bugs, each run solved 3-5, but 10 different bugs were solved at
least once. The model can sometimes write a correct fix, but has no reliable way to tell which attempt is right. Design and results:
[`docs/superpowers/specs/2026-11-15-s1v2-lora-design.md`](docs/superpowers/specs/2026-11-15-s1v2-lora-design.md).

## What is (and is not) in this repository

The competition rules (section 4a) forbid redistributing Competition Data, so this repository holds only my own work.
Not included: task statements, gold patches, tests, graphs, agent transcripts and patches, the official sample
submission, generated notebooks, raw run folders and trained adapters. `python tools/check_public.py` verifies the
tree. Task IDs appear only as identifiers next to my own numbers.

LoRA data credit: S1 used the public
[serving and LoRA verification kit](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-serving-and-lora-verification-kit)
(CC BY 4.0). S1v2 used Gemma 31B's own successful runs. No training data was written by another LLM.

## Layout

| Path | What it is |
|---|---|
| `docs/superpowers/specs/` | The experiment plan and design docs: every prediction, gate, amendment and result |
| `docs/articles/` | The article's figures (`make_figures.py`, `img/`) and the sources for its outside claims |
| `docs/knowledge-wrap.md` | One-page summary of everything learned |
| `experiments/<run>/results.csv`, `trace_stats.csv` | Per-task outcomes and transcript measurements |
| `analysis/` | Transcript measurements and paired statistics, each with tests |
| `notebooks/build_notebooks.py` | Builds every Kaggle notebook (`--arm <name>`) |
| `training/` | LoRA pipelines: gate checks, exact-format data builder (`build_s1v2_data.py`), trainer (`s1v2_train.py`) |
| `tools/` | Submission validator, compiler check, publishability check |
| `guide/` | Learning guide and field notes (HTML) |

## Reproducing

1. Join the competition; put its data in `data/agent/` and the harness wheels in `data/harness/` (git-ignored).
2. Offline checks (Python 3.12+): `sh tools/setup_harness_venv.sh`, then the tests in `analysis/`, `notebooks/`, `training/`.
3. Build and run an arm on Kaggle: `python notebooks/build_notebooks.py --arm e10`, then `kaggle kernels push -p notebooks/e10`.
4. Analyse a run: `python analysis/analyze_traces.py <run>/results`, then `python analysis/compare.py <arm> --ref <arm>`.

## License

Apache 2.0 (see `LICENSE`).
