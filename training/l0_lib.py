"""Pure helpers for the L0 LoRA feasibility notebook (no torch, so they test on CPU).

The notebook embeds this file verbatim. Plan entry: docs/superpowers/specs/2026-10-18-experiment-plan-design.md,
"Main competition · L0 LoRA feasibility".
"""

import random

GOOD_FINISH = ('tool_calls', 'stop')


def select_turns(episodes, max_len):
    """Turns fit for supervised training, plus a count of why the others were dropped.

    Dropped (F0 finding 2): turns with schema-invalid tool calls, turns after the last submit_patch,
    turns that did not end normally, and turns longer than max_len tokens (prompt + completion)."""
    kept, dropped = [], {'schema_violation': 0, 'bad_finish': 0, 'too_long': 0, 'after_submit': 0}
    for ep in episodes:
        # the kit stores these as [{'turn': 16, 'tools': ['get_status']}, ...]
        after = {x['turn'] if isinstance(x, dict) else x
                 for x in ep['native_recovery_flags'].get('tool_turns_after_last_submit') or []}
        for t in ep['sft_examples']:
            if t['turn'] in after:
                dropped['after_submit'] += 1
            elif t.get('native_tool_schema_violations'):
                dropped['schema_violation'] += 1
            elif t['finish_reason'] not in GOOD_FINISH:
                dropped['bad_finish'] += 1
            elif len(t['prompt_token_ids']) + len(t['completion_token_ids']) > max_len:
                dropped['too_long'] += 1
            else:
                kept.append(t)
    return kept, dropped


def completion_targets(turn):
    """(input_ids, logits_to_keep, targets) for one turn.

    The model only needs logits for the completion: with logits_to_keep = C + 1 the kept logits cover the
    last C + 1 positions, and the first C of them predict the C completion tokens. This avoids building a
    full sequence-length x vocabulary logit matrix (16k x 262k would not fit)."""
    prompt, comp = turn['prompt_token_ids'], turn['completion_token_ids']
    return prompt + comp, len(comp) + 1, list(comp)


def stratified_sample(turns, n, seed):
    """n turns spread over the length distribution: sort by length, cut into n equal bins, draw one per bin."""
    rng = random.Random(seed)
    ordered = sorted(turns, key=lambda t: (len(t['prompt_token_ids']) + len(t['completion_token_ids']),
                                           t.get('turn', 0)))
    bins = [ordered[i * len(ordered) // n:(i + 1) * len(ordered) // n] for i in range(n)]
    return [rng.choice(b) for b in bins if b]


def fit_time_model(lengths, seconds):
    """Least-squares line seconds = a + b * length."""
    n = len(lengths)
    mx, my = sum(lengths) / n, sum(seconds) / n
    sxx = sum((x - mx) ** 2 for x in lengths)
    b = sum((x - mx) * (y - my) for x, y in zip(lengths, seconds)) / sxx if sxx else 0.0
    return my - b * mx, b


def epoch_hours(model, lengths):
    a, b = model
    return sum(a + b * x for x in lengths) / 3600


def task_overlap(episodes, task_ids):
    return sorted({ep['task_id'] for ep in episodes} & set(task_ids))
