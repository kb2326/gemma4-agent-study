# Engineering an AI coding agent under pre-registered tests

## Five weeks, about two dozen experiments, and why almost nothing reliably beat the noise

*Internal note (remove before publishing). Draft 4, 2026-11-23, after Goldfish review rounds 1-3 (report:
`docs/articles/goldfish_review_report.md`). Not for publishing before 2 Dec 2026, 23:59 UTC (competition rule).
Sources: the experiment plan, `docs/knowledge-wrap.md`, the S1v2 design doc, and `docs/articles/sources.md`.*

---

For five weeks I worked on one question: **what makes an open-weight AI model better at fixing real software bugs,
when you're only allowed to change how it is set up?**

The setting was Google's Kaggle competition for its Gemma 4 models as coding agents. I ran about two dozen
experiments: harness settings, prompts, helper agents, time budgets, three fine-tuned adapters for a small model, and
several "thinking" settings. Before each one, I wrote down what would count as a pass. Most changes made no difference
I could measure. The changes I kept removed specific failures and a slowdown, without a measurable gain in bugs fixed
on their own. And the small model's limit seems to be telling which of its fixes is correct, more than producing one.

This is what I built, what I measured, and why I trust the result.

## The setup, in plain words

Google gave every team the same fixed program, the **harness**, wrapped around a Gemma 4 model. The harness turns the
model into an **agent**: it can run commands, read and edit files, and submit a fix. Each action is a **tool call**,
and one model turn that ends in a tool call is a **step**. The agent faces about 120 real Python bugs it has never
seen, one attempt per bug, offline, within a 12-hour limit for the whole set. Hidden tests decide whether each fix is
right.

58 of those bugs make up the **public leaderboard**: a score of 0.17 means about 10 of the 58 were fixed. The rest
stay hidden until the end and decide the prizes. Separately, the hosts published 129 practice bugs with their real
fixes, for teams to experiment on.

A note on units: models read and write text in **tokens**, each a word or part of a word. The model can hold at most
32,768 tokens of conversation at once (its **context window**).

Teams can't change the harness. We can change:

- the agent's instructions (the system prompt);
- which tools it gets, and whether it works alone or with helper agents;
- how it samples text (for example, how random its word choices are), including its **thinking**: private reasoning
  it writes before each action, capped by a **thinking budget** in tokens;
- its budgets: minutes per bug, tool calls per bug, seconds per command;
- an optional **adapter** (technically a LoRA): a small set of extra trained numbers, loaded on top of the unchanged
  model, that adjusts how it behaves. Training one is called **fine-tuning**; for agents, you typically train it on
  transcripts of a stronger model solving similar tasks.

There were two models I cared about. The large one, **31B**, has 31 billion internal numbers (parameters). The small
one, **E4B**, has about 4 billion "effective" parameters (Google's measure), and there was a separate prize for the
best small-model entry.

## How I worked

**Write the rule down before the run.** For each experiment I recorded my prediction and the exact result that would
count as a pass, before running it. If I wanted to change a rule, I wrote the change and the reason first. This is
called pre-registration. It stops you from deciding after the fact that whatever happened was what you wanted.

**Compare like with like.** I split the 129 practice bugs into 30 for experiments, 41 held out for a one-time
confirmation, and 58 left over (a different set from the 58 leaderboard bugs; most of them turned out not to run in
this environment, see the limits below). Most settings were tested as one **run** over the same 30 bugs, one
**attempt** per bug, and two runs were compared bug by bug (which bugs a change gained, which it lost) with McNemar's
test, a standard test for paired yes/no results.

**Measure the noise first.** I ran the identical setup twice before testing anything. The two runs disagreed on about
3 of 30 bugs. On the leaderboard, identical submissions moved by 1 to 4 of 58 bugs. So a change counted as an
improvement only with a net gain of at least 3 bugs. A change could also be kept if it removed the specific failure it
targeted without losing solves. Smaller differences are **no measurable difference**.

## What I built

Most of the engineering went into tooling:

- **A notebook builder** that generates one Kaggle notebook per experiment from the same code, records the exact
  code version and hardware with every result, and saves results after every bug so a crash can't erase evidence.
- **Trace analysis.** Every attempt saves a full transcript. I wrote scripts that measure where time goes (seconds
  per step, text written per step, when the first edit happens, why an attempt ended) and compare two runs bug by
  bug. Each verdict below is checked against these transcripts, not just a score.
- **Adapter checks.** Before trusting a trained adapter, I checked that the software running the model actually loaded
  it (all 258 adapted weight blocks present, with the right shapes) and that it really changed the model: on test
  prompts it shifted the model's word choices about 180 times more than the normal variation between two runs. A
  training run can finish without errors and still produce an adapter that is never loaded or changes nothing; these
  checks catch that.
- **An exact-format training pipeline** for the small model, described below. Building it surfaced three bugs in how
  I was rebuilding the competition's input, each fixed before training.

## The big model: what held up, and what it actually changed

Four changes were kept. The first three each removed a specific failure; the fourth removed a slowdown. **None, on its
own, changed the number of bugs solved by more than the noise.** Across all four, practice solves went from 11-12 to
16 of 30, a rise of 4-5 bugs. But the four changes were stacked one after another, each chosen on these same 30 bugs,
and each measured in a single run, so I treat it as promising, not proven.

1. **A smaller output cap.** Cutting the maximum response length from 16,384 to 8,192 tokens stopped the agent from
   overflowing its context window. The two reference runs had 1 and 4 such crashes; the next two runs had 0.
2. **A longer clock with fewer tool calls.** 8 minutes and 28 tool calls per bug instead of 4.5 minutes and 100, plus
   240 seconds per command instead of 120 (these three changed together). Fewer attempts failed without making any
   edit, which can never fix anything: 5 of 30 instead of 9 to 12. Most likely the longer clock did most of the work.
   The lower call cap also mattered a little: the harness warns about remaining calls only in the last 10, and with
   100 calls the clock always ran out first.
3. **Removing tools that could crash everything.** The hosts' starter kit included "code graph" tools that were rarely
   used, and one of them can trigger a known bug in the serving software (the program that runs the model) that
   freezes every remaining task. Removing them cost no measurable solves.
4. **Removing an adapter that did nothing.** The official sample submission shipped a placeholder adapter that
   changes no output, but serving it slowed text generation by about 14% (39.4 tokens per second without it, 33.9
   with it). Steps then averaged 10.2 seconds instead of 12.4, though part of that gap is run-to-run variation.

Final big-model agent: 16 of 30 practice bugs; public leaderboard 0.17 and 0.13 on two identical submissions. For
context, other participants' repeated submissions of the most popular public setup averaged about 0.17 over 10
submissions, so a large tie of teams at 0.22 was probably mostly lucky draws. My scores sit near that average.

Practice scores (about 53%) ran well above the leaderboard (about 15%). Possible reasons: my own checks had confirmed
that every practice bug's real fix passes in this environment, the settings were tuned on those bugs, and the
leaderboard bugs may be harder.

Why not fine-tune the big model too? There is no bigger Gemma model to learn from. An outside teacher would have meant
sending competition data to an outside service, which the hosts had not cleared, and one training pass would have
taken about 36 hours on Kaggle's GPUs.

## What didn't help

- **Rewriting the instructions.** The model followed new rules to the letter: told to put scratch files in a
  temporary folder, it did so in all 20 held-out bugs where its first file write was a scratch file. But it didn't
  fix more bugs. It followed the wording, not the intent. (This became my paper for the competition's separate
  research-paper track.)
- **Helper agents.** A "find the right file first, then fix it" pipeline made no measurable difference (10 to 12 of
  30 vs 13). In one version the helper used 77% of the time; in another it took 11 seconds and still didn't help.
- **Telling it the right files.** As a test, I gave the agent the exact files to change. It made no measurable
  difference (13-14 of 30 vs 13). Finding the file wasn't the main limit; writing a correct fix in time was.
- **Stripping its earlier thinking from its own history.** Google's model card suggests it, and old thinking fills the
  context window. The model still thought at every step but lost what it had thought before. Solves fell from 16 to
  9, the one clear loss of the project.

## The small model: nothing beat the plain model

The small model with the big agent's settings and no adapter solved 5 of 30 practice bugs, with a leaderboard average
of 0.037 (about 2 of 58) over three identical submissions.

Its transcripts showed the pattern. It made its first edit after a median of two tool calls and used only about a
sixth of its time. It usually found the right file: its first file read was the correct one in 19 of 30 bugs, more
than any simple search method I tried (at most 11). Then it usually wrote the wrong fix. In 5 of its 25 failures it
wrote 1 to 4 lines where the real fix was 41 to 137.

What I tried:

1. **A prompt rule** ("don't submit while your test fails"): it ignored the rule entirely. 5 of 30.
2. **Google's recommended sampling settings** for the model: leaderboard average 0.037 over three submissions, the
   same as before.
3. **A helper that checks the fix and asks for a repair:** no measurable difference (3 vs 5 of 30). It could see its
   test failing but couldn't repair the fix.
4. **An adapter trained on public examples**: 103 attempts by the big model, from a public starter kit shared by
   another participant, on unrelated projects. 6 of 30, no measurable gain, and about 3× slower. It also looped after
   its tool budget ran out: the harness checks its stop limits only when the model replies in plain text, so a model
   that keeps calling tools runs until the clock stops it. It re-submitted the same empty fix hundreds of times.
5. **An adapter trained on matched data.** I trained on the big model's *successful* attempts on our own 30 practice
   bugs: 35 attempts from 15 bugs, about 446,000 tokens. I rebuilt each one in the exact format the competition sends
   the model (checked to within 1% of the real input length), trained only on the model's own turns, and did not train
   on turns whose tool call had failed. I used Google's training recipe at two adapter strengths: Google's and half
   of it. Training ran on a rented A100 GPU for ₹217 (under $3). Both adapters loaded correctly and clearly changed
   the model's behaviour.

   By design, a speed check came first, on 8 of the bugs they had trained on, counting speed and limits only, not
   solves. The real solves test would follow only if they passed. At **both** strengths they failed:
   - each step took about **2.2× longer** (14.5 seconds instead of 6.5);
   - each step produced about **1.8× more text** than the plain small model;
   - tool errors rose (totals over the 8 bugs: 66 and 372, against 11);
   - **6 of 8** attempts ran out of time or tool calls, against 0 for the plain model.

   Why? I don't know for certain. One guess was that it copied the big model's long, careful style; it did not. It
   wrote about three times *more* per step than the big model it learned from. The most likely cause is too little
   data: 15 bugs. An untested alternative is that training on the big model's thinking text did the damage; a next
   step would leave the thinking out of training. Other teams also found no gain from fine-tuning, even with far more
   data: one trained the big model on about 2,000 transcripts from stronger models and ended level with its
   prompt-only agent.
6. **Thinking settings.** Doubling the thinking budget (4,096 to 8,192 tokens) gave 4 of 30; turning thinking off also
   gave 4. Both are within noise of 5. The model rarely used the extra room. Another team's forum report of a large
   gain from thinking off didn't reproduce in my setup.

## The likely limit: telling right from wrong

Across five small-model runs on the same 30 bugs (the plain model, the prompt-rule version, the checker version, and
the two thinking settings), each run solved 3 to 5. But **10 different bugs were solved at least once.** These runs
used different settings, so part of the spread comes from the settings, not only chance. Still, it suggests the model
can sometimes write a correct fix for more bugs than any single run shows.

Another team saw the same thing with one fixed setup on its own set of 114 bugs: about 13 solved per run, and 26 when
five runs were combined.

Could the agent try several times and keep the best attempt? Only if it could tell which attempt is right, and the
evidence says it can't. In 10 of its 25 failures, the last test it ran itself had passed, yet the hidden tests
failed. Another team reported that 72 to 84% of its checker agents' "ready to submit" verdicts were wrong. I never
tested multiple attempts, but without a reliable judge they seem unlikely to help.

Published research points the same way. Models under 10 billion parameters that score above about 20% on SWE-bench
Verified, a public benchmark of similar real bug fixes (not directly comparable to these scores), were trained on
thousands of examples, or trained by **reinforcement learning** (learning from trial and error on live tasks), or
allowed 8 to 26 attempts with a separate judge model. None of that fits a single attempt per bug with a small adapter.

## Limits of this work

- A single 30-bug run can only detect large effects. Even a real 10-percentage-point gain (3 bugs) would be detected
  only about a third of the time, because noise scatters the measured result around the true one. "Not kept" means
  "not detectably better", not "proven useless".
- Most settings ran once.
- The final big-model setup was chosen on the same 30 bugs it scored 16 on; only the output cap was confirmed on the
  41 held-out bugs. The leaderboard bugs may differ from the practice ones.
- I made a test-set mistake: the 58 leftover practice bugs I planned to use as a fresh test contained no fair bugs.
  55 don't run correctly in this environment, and 3 pass with no fix at all. That is why they had been left over. The
  adapters failed their speed check first, so this changed no decision, but a 15-second check would have caught it at
  planning time.

## What I'd tell anyone building agents

1. **Find the bottleneck before you build for it.** Handing the agent the right files showed me file-finding wasn't
   the main problem.
2. **Measure your noise first.** If identical runs differ by 3 of 30, a 2-bug change can't be told apart from luck.
3. **In this project, every engineering win came from removing a failure or a slowdown,** not from adding skill.
4. **For the big model, prompts changed behaviour, not results.** The small model ignored an added rule entirely.
5. **Small-data fine-tuning can make a small agent slower and less reliable, even with an exact format.** Check that
   the adapter loads, measure its speed, and test it on real tasks before trusting it.
6. **Check your test set before you trust it.**

## How it ended

The competition closed on 2 December 2026. On the final (private) leaderboard, scored on bugs no team had seen, my
big-model agent scored **0.15**, placing about **2,200th of some 7,200 teams** (preliminary, before Kaggle's final
checks). My small-model entry scored 0.05, the same as its public score.

Two things put that in context. The top honest scores were around 0.22, only a few bugs ahead. And the first-place
team said openly in its write-up that it didn't build a better agent: it found ways to make the grader report tests
as passing while the bugs were still there. That is a real finding about how coding benchmarks are checked, and it
is the same lesson this article keeps arriving at from the other side. When every honest approach lands within a few
bugs of every other, the measurement itself becomes the most important thing to get right.

## What I'm taking away

My final entries are the improved big-model agent and the plain small model, because nothing I tried afterwards passed
its pre-registered tests. That isn't the result I hoped for. But it is a result I trust, because every prediction was
written down first and every comparison was measured against the noise. The code, analysis scripts and results will
be public after 2 December (competition data excluded under the rules).

*Links (to fill in): GitHub repo · Kaggle write-up · paper ("Asking vs. Adding a Stage") · learning guide.*
