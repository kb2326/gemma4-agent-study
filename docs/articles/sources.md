# Sources for the article's outside claims (read 2026-11-21 on the Kaggle forum)

Public forum posts of the Gemma 4 Developer Agent competition (https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/<id>).
These are other teams' own reports, not our measurements; the article attributes them as such.

| Claim in the article | Source | What the post says |
|---|---|---|
| A 31B team trained on about 2,000 stronger-model transcripts and still did not beat its prompt-only agent | Topic 751596, opening post (2026-10-22) | "A2: A1 + 2,000 DeepSeek-V4-Flash runs ... (19K trained steps, 5.3M tokens) ... Solved 37. Vs v11 [prompt only, 38]: won 5, lost 6." Also: "Earlier LoRAs on Gemma's own solved runs ... also tied or lost." |
| A small-model team ran over 1,800 trials and withdrew | Topic 760014, opening post (2026-11-18, Japan Open Data Lab) | "After 1,800+ evaluation trials across 9 system generations, we've decided to withdraw". |
| "the base capability just wasn't there yet at this size" | Topic 760014, reply by the same team (2026-11-20) | "our measurements suggested the ceiling wasn't effort or tuning budget; the base capability just wasn't there yet at this size." |
| About 13 solved per run, 26 across five tries (114 tasks, one fixed configuration) | Topic 760014, finding 3 | "solved counts were 14, 14, 15, 11, 13, 14, 11, 12, 11, 14 — mean 12.90 ... Pass@5 reached 26/114 (22.8%)". |
| Checker agents' "ready" verdicts were wrong 72-84% of the time | Topic 760014, finding 4 | "72–84% of our Critic's READY_TO_SUBMIT: YES verdicts were false positives". |
| Their LoRA distillation imported the teacher's long exploration style | Topic 760014, finding 2 | "Small trajectory sets ... import the teacher's long, cautious exploration style, which a 4B model can't afford". (Their interpretation; our own token counts do not show the student copying the teacher's length.) |
| A forum report of a large gain from thinking off (16 vs 10 of 114) | Topic 760014, score progression | "Organizer baseline, E4B think=4096: 10 ... E4B zero-think: 16". |
| Other participants' repeated submissions of the most popular public setup averaged about 0.17 over 10 | Recorded in `docs/knowledge-wrap.md` §5 (public re-runs of the most-run public configuration) | "the most-run public config averages 0.17 over 10 draws". |
| The 0.29 top score was a scoring bug, fixed and rescored | Topic 760126, host reply (2026-11-18) | "We fixed a bug in the metric that was allowing some agents to achieve improperly high scores. We patched the metric ... and rescored the involved submissions." |

Model facts: Google's Gemma 4 model card (ai.google.dev/gemma/docs/core/model_card_4; local copy
`data/reference/gemma-docs/models__gemma-4__model-card.md`): "The 'E' in E2B and E4B stands for 'effective'
parameters", about 4 billion for E4B; 31B has 31 billion. Context window in this competition: 32,768 tokens.

Literature (research sweep 2026-11-21): SWE-Gym (arXiv 2412.21139), R2E-Gym (2504.07164), SWE-Lego (2601.01426),
DAgger for LLM agents (2605.12913). Small models above about 20% on SWE-bench Verified used thousands of
trajectories, reinforcement learning, or 8-26 attempts with a separate judge.
