# Research notes, 2026-11-15: small-model track

Sources behind the "review and closing plan" entry in the experiment plan. Community numbers are mostly single
runs. Forum links are `D/<id>` = `https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/<id>`.

## Competition facts

- Small-model prize: best private score using E2B or E4B, must be one of the two final selections, LoRA allowed
  (D/751104). One submission per day, entry and team-merger deadline Nov 25, final deadline Dec 2 (rules page).
- About 120 hidden tasks, 58 public; a run over 12 h scores nothing (D/743506, D/743063).
- Rules do not restrict training hardware. Data may be used for any purpose but not passed to non-participants
  (rules 2.4.a, 2.4.b). External data must be public and free (2.6.a).
- Trajectories from open-weight models and public trajectory datasets are permitted (D/746046). Datasets made
  by proprietary models: no host answer (D/759238).
- Small-model leaderboard: 2 teams at 0.12, about 20 at 0.10, about 105 at 0.08, most at 0.05-0.06
  (https://www.kaggle.com/code/ryanholbrook/gemma-4-developer-agent-small-model-leaderboard).
- Noise: identical files scored 0.20 down to 0.13 (D/757626); an unchanged E4B zip scored 0.08 then 0.06.

## Public E4B evidence

- Six E4B prompt variants: 3 to 5 of 58, no edit beat noise; 51 of 57 failures were a wrong patch submitted
  early; a public E4B LoRA solved one fewer and ran 48% slower
  (https://www.kaggle.com/code/dheerajpiduru/gemma-4-e4b-what-moved-the-score-and-what-didn-t).
- Budget, thinking and prompt ablations on E4B: 0.01 to 0.08, single runs
  (https://www.kaggle.com/code/kawh1111/g4-e4b-v4).
- Test-loop prompt 0.08 then 0.05; temperature 0.6 0.03; "no submit in the first 3 minutes" 0.01 (D/758969).
- E4B edited the wrong file in 13 of 31 tasks with 31B-style files (D/750974).
- E4B fine-tuning on public trajectories, teacher runs and own successes did not beat base (D/753793, D/750961).
- File shortlist on the public tasks: issue mentions + BM25 right file first 39%, top-10 76%; E4B choosing among
  the top 10 reaches 58% (https://www.kaggle.com/code/prena0808/where-is-the-bug-localization-with-gemma-4-e4b).

## Harness behaviour reported by others

- `include_thoughts: false` turns thinking off (D/745059). Compaction drops tool calls and results (D/754783).
- Array-argument parser freeze with `run_skill_script` (D/753973); skill-only bundles scored 0.00 (D/758547).
- Prompt instruction "first call X" was skipped in 11 of 16 tasks; a SequentialAgent step ran in 47 of 48
  (D/747923). `tool_config` is not in the harness whitelist, so a tool call cannot be forced.

## Official model guidance

- Gemma 4 model card: temperature 1.0, top_p 0.95, top_k 64 "across all use cases"; E4B is 4.5B effective
  parameters (https://ai.google.dev/gemma/docs/core/model_card_4).

## Fine-tuning small models as coding agents

- SWE-Gym: 7B student on 36-172 trajectories, 7.0% to 7.7-9.7% on SWE-bench Lite; capping trajectories per task
  helps; on-policy self-distillation hurt (https://arxiv.org/abs/2412.21139).
- SWE-smith: cap 3 per task; over half of the student's failures hit run limits
  (https://arxiv.org/abs/2504.21798).
- R2E-Gym: thoughts in targets 34.4% vs 30.4% without (32B) (https://arxiv.org/abs/2504.07164).
- SWE-Lego: masking turns that caused tool errors, +2 points on an 8B (https://arxiv.org/abs/2601.01426).
- On-policy expert corrections: removing the repetition filter cost the 7B 6 points
  (https://arxiv.org/abs/2512.14895).
- Sub-10B scores above 20% on SWE-bench Verified all used 18,000 or more trajectories; the one 4B result used
  155k (https://together.ai/blog/coderforge-preview).
- LoRA on code: alpha = 2r and all modules recommended (https://arxiv.org/abs/2405.09673).

## File localization

- BM25 on SWE-bench Lite: Acc@1 38.7, Acc@5 61.7. LocAgent, a 7B LoRA on 768 trajectories: 70.8 / 88.3
  (https://arxiv.org/abs/2503.09089). SweRank 137M embedder: 66.4 / 90.9 (https://arxiv.org/abs/2505.07849).
- Agentless: localize then repair, no agent loop (https://arxiv.org/abs/2407.01489).
- SWE-agent: a lint guard on edits is worth 3 points with GPT-4 Turbo (https://arxiv.org/abs/2405.15793).

## Main track: what is behind the 0.22 tie (read 2026-11-15)

- Leaderboard: 1 team at 0.29 (17/58), 13 at 0.24 (14), 96 at 0.22 (13), more than 80 at 0.20. About 58 of
  the 0.22 teams submitted on Nov 13-14.
- Mostly noise, not one secret bundle. Identical files vary with a standard deviation of about 1.6 tasks. The
  most-run public config averages 10.0/58 (about 0.17) over 10 draws, and the most-voted one scored 0.22 once,
  then 7, 7, 8, 9, 10, 10, 10 (mean about 0.15)
  (https://www.kaggle.com/code/dariushafshar/gemma-4-most-run-public-config-averages-10-58 ,
  https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2/comments).
- The only public "0.24" bundle reran with no score (over 12 h) and 0.15
  (https://www.kaggle.com/code/alexust/one-bundle-three-outcomes-0-24-0-17-no-score).
- Public 31B configs differ from ours mainly in the prompt (call-budget checkpoints such as "edit by call 12",
  edit-failure fallback, targeted tests only) and in setting `max_turns: 80`; sampling is the same. Our E10
  (0.17, 0.13) and E7 (0.18) sit at the population average.
