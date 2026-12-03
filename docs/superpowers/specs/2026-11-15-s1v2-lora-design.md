# S1v2: E4B LoRA trained properly on our own projects (design, 2026-11-15)

Status: APPROVED by owner 2026-11-15 ("proceed", with option A for adapter strength and heldout41 left out).
Predictions in section 7 are locked from this date.

## 1. Intent and why

- **Goal:** the best possible small-model (E4B) entry for the $10,000 prize, and a correct, well-documented example
  of fine-tuning that the owner (learning, job-seeking) can explain and publish.
- **Why now:** S1 (6/30, net +1, rejected) was a sound idea built wrongly. The review, Google's `gemma-trainer`
  skill, the gemma.ai docs and the harness README all point to the same fixes. This is the last experiment; after it
  the work moves to the write-up.
- **Success:** a fair test of "S1 done properly". A gain is hoped for, not promised. A clean negative result with a
  known reason is also a success for the write-up.

## 2. Goals, non-goals, anti-goals

- **Goals:**
  - Train an E4B LoRA on the big model's (31B) passing runs on our own projects, in the exact competition format,
    with Google's recommended settings.
  - Test it fairly against plain E4B (S0) on bugs it has never seen.
  - Submit it to the leaderboard if it passes.
- **Non-goals:** a big-model LoRA; reinforcement learning; outside datasets; preference training (DPO), which is a
  possible later step only if this works.
- **Anti-goals (failure even if it "works"):**
  - Training on bugs we test on.
  - A slower agent that risks the 12-hour scoring limit.
  - Any Claude- or GPT-written training text.
  - Competition data left on a rented machine or published.
  - Money spent before approval.

## 3. What we have (checked 2026-11-15)

- **Teacher runs:** 43 passing 31B runs from E8, E9b and E10 on practice30. These used our current setup: official
  prompt, our 6 tools, 8 min / 28 calls / 240 s, temperature 0.2. E9b differed only in its submit steps.
  - 17 distinct bugs; most have 3 passing runs.
  - 943 model turns in total; 11-34 turns per run (median 21); 9-32 tool calls (median 20).
  - The longest prompt per run is 6.0k-16.7k tokens (median 14.3k). 40 of 43 runs exceed 8,192 tokens and 23
    exceed 14,336 (the harness's history-squeezing threshold).
  - No graph-tool calls.
  - The 31B's reasoning is short (about 244 output tokens per step). It is stored as each step's `message` text,
    and every such step is tagged `extra.event_type = "thinking"`, so it is the thought-channel output.
  - 142 agent steps have no tool call: thinking-only turns, final events and one nudged turn. Some tool calls
    errored.
- **More teacher runs (optional, more bugs):** E2 and E3.1 on heldout41 (14 + 13 passing). These used older budgets
  and prompts, so they need filtering (at most 28 tool calls, no graph tools) and re-rendering.
- **Test bugs:** 58 of the 129 public bugs have never been used: fastapi 38, rich 6, requests 13, httpx 1.
- **Harness code** is local, so the exact first message (`build_agent_prompt`) and tool declarations can be rebuilt.
- **Money and compute:** Jarvislabs ₹850 credit; A100 80 GB at ₹140.94/h; SSH key registered. Kaggle quota is 0
  until Nov 21 00:00 UTC, then 30 h; 30 h more from Nov 28.

## 4. Constraints

- Owner's rules (CLAUDE.md):
  - No Claude-written training data.
  - Never publish competition data.
  - Locked predictions before runs.
  - Commit only when asked.
  - Evaluation on Kaggle.
  - Training on Jarvislabs, with competition data deleted afterwards.
- One base model per submission (E4B), adapter at most 3 GiB, rank at most 128, `.safetensors` only.
- **The served model is `gemma-4-e4b-it-qat-w4a16-ct`** (4-bit weights). Training uses its unquantized QAT twin
  `gemma-4-e4b-it-qat-q4_0-unquantized`, as S1 did. S1 proved this twin's adapters load and act on the served
  model: F3 and F4 passed.
- **Adapter shape:** E4B has 18 layers that share key/value with others, so an adapter has 258 modules, not 294. The
  S1 packaging rule applies: drop a module only if its B matrix is all zeros.
- **12-hour scoring limit:** about 120 tasks. S0 averages about 110 s per task including setup; S1 averaged 281 s.
- **One leaderboard submission per day** for the whole team.

## 5. Approaches considered

| | Data | Test set | Cost | Verdict |
|---|---|---|---|---|
| **A (chosen)** | the existing 31B passing runs on practice30 (optionally plus heldout41) | the 58 unused bugs, then the leaderboard | about ₹200-600 rented + about 9 h Kaggle quota | free data, exact format |
| B | A plus new 31B runs on the 58 unused bugs | practice30 | about 9 h Kaggle quota per extra teacher pass | uses up the only fresh test set and most of the quota |
| C | A, then DPO (31B passing vs E4B failing on the same bug) | as A | about 10 h more | Google's order is SFT first; only if A shows promise |

The owner chose A, with C as an optional follow-up (2026-11-15).

## 6. Design

### 6.1 Training data

- **Source:** the 43 passing runs above.
- **heldout41 runs are left out of this round** (owner, 2026-11-15). They were made under older prompts and budgets,
  so they cannot pass D1. They are a possible second round only if this one shows promise.
- **Filters:**
  - only resolved runs;
  - at most 28 tool calls;
  - no graph tools;
  - at most 3 runs per bug (SWE-smith and SWE-Gym cap runs per task);
  - drop runs with repeated identical calls (the most harmful pattern in the OEC paper).
- **One training sequence per run, loss on the model's good turns.**
  - The tool loop keeps history append-only, and with `include_thoughts: true` the harness sends earlier thoughts
    back (Google: thoughts are kept between tool calls). So one full sequence trains every turn at once.
  - **Target format:** each model turn is its thought (the trace `message`, in Gemma 4's thought-channel markup)
    followed by its tool call. D1 confirms this rendering.
  - **Loss mask (builder's call, from the evidence):** loss only on the model's own tokens. Not on the system
    prompt, the task message or tool results. And not on:
    - turns whose tool call returned an error (SWE-Lego masks these);
    - turns with no tool call;
    - anything after the last `submit_patch` (S1's L1 rule).
    These turns stay in the sequence as context; they just carry no loss.
- **Exact format, checked by numbers:**
  - Rebuild each run's messages: system = the prompt E8/E10 used; first user message from `build_agent_prompt`
    with the E7 budget lines and the 6-tool environment; assistant turns = message plus tool calls; tool results =
    the recorded observations.
  - Render with the E4B tokenizer's chat template and the same tool declarations the harness sends.
  - **Gate D1:** for every step, the rendered prompt length must equal the trace's recorded `prompt_tokens` for that
    step, within 1%. This is the only proof that the training text is what the model saw.
  - The traces were produced by 31B. Its tokenizer and chat template are assumed to be the same family as E4B's.
    D1 is checked with the 31B template, and the sequences are then rendered with the E4B template; any difference
    between the two templates is recorded.
  - If D1 fails because of history squeezing (a drop in `prompt_tokens` between steps), cut the sequence at that
    point. Earlier turns stay; nothing after the squeeze is trained.
  - **E9b runs (13 of 43, builder's call):** D1 is checked with E9b's own prompt (its submit steps differ). Training
    then renders them with S0's prompt, the one that will be served. The difference is only the submit-steps
    block, and E9b's behaviour (check, then submit) fits it.
  - **D1 is a hard stop** for any mismatch that is not explained by one of these two known causes. Fix the
    renderer, or drop the run and record why. Never loosen the 1% limit.
- **Length:** sequences up to 16,384 tokens (the longest run is 16.7k).
  - Google's guide suggests 2,048-8,192 tokens on local consumer GPUs to avoid running out of memory. That is a
    memory limit, not a quality rule, and an A100 80 GB fits 16k for E4B.
  - Cutting at 8k would drop the finishing turns again, which was S1's main mistake.
- **Leakage check:** none of the training bugs may appear in the 58 test bugs.

### 6.2 Training settings (Google's recipe)

| Setting | Value | Source |
|---|---|---|
| Method | LoRA in bf16 on the QAT unquantized twin (no 4-bit needed on 80 GB) | gemma.ai QLoRA and full fine-tune guides |
| Rank / alpha / dropout | 16 / **32 and 16** (two adapters) / 0.05 | gemma-trainer skill says alpha = 2 × rank; see 6.2a |
| Target modules | q, k, v, o, gate, up, down of the language model | S1, which loaded correctly |
| Learning rate | 2e-4, constant, short warmup | gemma.ai QLoRA guide |
| Passes over the data | 3 | gemma.ai QLoRA guide |
| Batch | 1 sequence, gradient accumulation 4 | builder may tune for memory |
| Checkpoints | after each pass, kept | so pass 1, 2 or 3 can be compared |
| Precision | bf16, gradient checkpointing | A100 |

- **Scale (alpha / rank):** S1 used 0.5. Google's recipe gives 2.

### 6.2a Adapter strength: two adapters, then a loop check (owner chose option A, 2026-11-15)

- **Why:** on this competition, two earlier adapters at scale 2 failed. A community rank-16 / alpha-32 adapter looped
  and scored 0. The kit author's own scale-2 LoRA cut loss but solved 2/32 against the base's 4/32 (plan, L0
  section). Both were trained on other projects' data, so the evidence is suggestive, not decisive.
- **What:** in the same rented session, train **S1v2-a** (alpha 32, scale 2) and **S1v2-b** (alpha 16, scale 1).
  Same data, same seed, same everything else.
- **Loop check (Kaggle, before the real test):** run each adapter on the same 8 practice30 bugs. These are training
  bugs, so solves are not counted. Measure only:
  *(Correction 2026-12-03: the 8 bugs are practice30 bugs the adapters did not train on; none of them is among the 15
  training bugs in `data/s1v2/data_report.json`. Solves were still not counted, as locked.)*
  - harness-limit endings (session timeout, turn limit, tool budget, no submit);
  - mean agent time against S0's on the same 8 bugs;
  - repeated identical calls.
- **Locked choice rule:** take the stronger adapter (S1v2-a) only if it has 0 harness-limit endings and mean agent
  time at most 1.5 × S0's on those 8 bugs. Otherwise take S1v2-b if it meets the same rule. If neither does, the
  experiment ends: S0 stays the pick and the result is written up.
- Only the chosen adapter goes to F3/F4 and the 58-bug test.
- **Size of the job:** about 43 sequences × 3 passes × about 12k tokens, roughly 1.5M tokens. That is minutes to an
  hour on an A100, not S1's 7.5 hours. Expected cost: under ₹300 including setup.

### 6.3 Steps on Jarvislabs

1. Build the training file locally (`training/build_s1v2_data.py`) and pass gate D1.
2. Owner confirms, then create one A100 80 GB container. Before creating it, confirm the balance, the template and
   that the model can be downloaded.
3. Upload the training file and script; download the base model from Hugging Face with the owner's token.
4. Start training with `jl run --json`, check the log after about 15 seconds, then every few minutes.
5. Download the adapter checkpoints and the training log.
6. Delete the training data from the machine, then destroy the instance and confirm with `jl list` that nothing is
   still billing.

### 6.4 Testing (Kaggle, from Nov 21)

- **S0-58:** plain E4B (S0 files) on the 58 unused bugs. This is the fresh baseline.
- **S1v2 gates first:** F3 (the adapter loads and is served) and F4 (it changes outputs), reusing
  `training/build_s1_eval.py`, generalised for the arm and the task set. Hard stop if either fails.
- **S1v2-58:** S0 plus `adapter: main_lora`, on the same 58 bugs.
- **Which checkpoint to test (locked, builder's call):** the last pass. With every run used for training, there is
  no validation set to detect over-fitting, so no loss-based rule is used. The pass 1 and pass 2 checkpoints are
  kept for the write-up only.
- **Where training runs:** Jarvislabs. The owner approved it, and CLAUDE.md rule 5 was updated on 2026-11-15.
  Competition rule 2.4.b forbids giving the data to non-participants. A private rented machine used only by us,
  with the data deleted afterwards, is private use, which rule 2.4.a allows.
- If it passes: add to the daily leaderboard rotation with at least 3 submissions.

## 7. Predictions and gates (to be locked on approval)

- **Honest prior:** net change between -2 and +4 bugs out of 58. Small-data distillation gives +1 to +3 points in
  the literature.
- **D1 (data):** all kept steps match recorded prompt lengths within 1%, or are cut as described.
  - **Result, 2026-11-15:**
    - S0's E4B traces: 27/30 pass, 264 turns kept.
    - 31B passing runs: 39/43 pass, 667 turns kept.
    - Passing turns match to within 1 token. The rendered prompt is constantly 1 token short; with a 1% limit,
      the turn-0 prompt (about 3k tokens) passes with about 30 tokens of margin.
  - **Three renderer fixes D1 found:**
    1. The tool descriptions keep their Kaggle indentation; they are copied from the kit, because Python 3.13
       strips docstring indentation.
    2. ADK's identity sentence is appended to the system prompt, and `enable_thinking=True` is set.
    3. Tool-call arguments are passed as dicts, because vLLM parses them before templating.
  - **Dropped (hard-stop rule):** `e10/rich_2725`, `e10/rich_3506`, `e9b/rich_2725`, `e9b/fastapi_15589`.
    - Each jumps by 15-3,600 tokens right after one specific long tool result. The same bugs fail in S0's set
      (`rich_2725`, `rich_3942`, `rich_3506`).
    - Cause not found. Results passed as dicts do not render.
  - **Clean prefix:** a run is trained only up to its first turn without a tool call. After a text-only turn the
    harness strips that thought and adds a nudge, so the history stops being append-only.
- **Training result, 2026-11-15 (Jarvislabs A100 80 GB, machine destroyed afterwards, cost ₹217):**
  - Data: 35 runs from 15 tasks; 446k tokens, 129k of them labelled.
  - Both adapters: 258 modules, 34.9M trainable parameters, 27 optimizer steps (3 epochs), 20 min each, peak
    48.6 GiB.
  - Mean training loss per epoch:
    - `s1v2_a` (alpha 32): 0.338 → 0.241 → 0.165.
    - `s1v2_b` (alpha 16): 0.352 → 0.269 → 0.202.
  - A falling loss on 15 tasks may partly be memorisation; the loop check and the 58-bug test decide.
  - Fix found by the smoke run: transformers 5.20.2 refuses sdpa for Gemma 4's audio tower, so attention is set
    per sub-model (text sdpa).
  - Training data deleted from the machine before it was destroyed.
  - Adapters kept locally in `data/s1v2/adapters/` (all epochs). The epoch-3 adapters were uploaded as private
    Kaggle dataset `karthickbalaje/gemma4-s1v2-adapters`.
- **Loop check result, 2026-11-21: both adapters fail the locked choice rule, so the experiment ends (S0 stays).**
  - s1v2_a: 6/8 limit endings, mean 369 s. s1v2_b: 6/8, mean 371 s. Rule: 0 endings and ≤ 119 s (1.5 × S0's 79.5 s).
  - F3 and F4 passed for both (258 modules served; median effect 5.5 vs drift 0.03), so the adapter acted.
  - Per step: 14.7 / 14.3 s vs S0's 6.5 s; output tokens per step 933 / 941 vs 512. The adapter learned 31B's long
    thinking pace; E4B cannot afford it inside 8 minutes. Tool errors 66 / 372 vs 11.
  - The 58-bug test (6.4) was never run, and could not have worked: `unused58` holds no trustworthy task (55 broken
    environment, 3 tests that pass with no fix; see the experiment plan's S1v2 entry).
  - Untested idea if this is ever reopened: mask the thinking text out of the loss so only actions are learned.
- **F3 / F4 (adapter):** as in S1.
- **P1 (adopt):** gains minus losses ≥ +3 on the 58 bugs.
- **P2 (safety):**
  - mean agent time at most 1.5 × S0's on the same bugs;
  - at most 3 tasks ending on a harness limit (S0: 0);
  - tool errors at most 2 × S0's.
- **P3 (leaderboard):** mean of at least 3 public scores at least 0.03 above S0's mean.
- **Decision:** adopt as the E4B final pick only if P1, P2 and P3 hold. Otherwise S0 (or S4, if it wins its
  rotation) stays the pick.

## 8. Cost and time

- **Jarvislabs:** about ₹300-700 of the ₹850 credit, for two adapters in one session.
- **Kaggle quota (week of Nov 21):**
  - loop check: about 1.5 h (2 adapters × 8 bugs; S0's times on those bugs come from its existing practice30 run);
  - S0-58: about 3.5-4 h;
  - S1v2-58: about 4.5-5 h with the adapter slowdown;
  - total: about 10-11 h of 30.
- **Calendar:**
  - Nov 15-20: build data and scripts, pass D1, train on Jarvislabs.
  - Nov 21-22: both Kaggle runs.
  - Nov 23 onward: leaderboard submissions.

## 9. Left to the builder

- Exact script layout and names; how the tool declarations are extracted from the harness.
- Gradient accumulation, warmup length, logging cadence.
- How the generalised eval notebook is parameterised.
- Whether to use Unsloth or plain TRL + PEFT (Google prefers Unsloth on one GPU). Whichever is used, the saved
  adapter must keep the module names S1's packaging step expects.
