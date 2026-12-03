"""Pure helpers for S1v2: turn our own harness traces into exact-format chat messages. No torch; tests run on CPU.

Design: docs/superpowers/specs/2026-11-15-s1v2-lora-design.md. A trace (ATIF, from swegemma) stores the system
prompt, the first user message (bug report, budgets, rules, workspace layout) and every agent step: its thought
text (`message`, event type "thinking"), its tool calls, the tool results and `metrics.prompt_tokens`, the prompt
length the model really saw before that step. Gate D1 compares our rendering with that number.
"""

import json

# Tool errors that mean the call itself was bad. A failing command (`CommandError`, non-zero exit) is often
# deliberate work, such as running a reproduction script, so it is not one of them.
BAD_CALL_ERRORS = ('FileEditError', 'ValidationError', 'BudgetExceeded', 'ToolNotFound', 'TypeError', 'ValueError',
                   'KeyError', 'JSONDecodeError')


def _results(observation, n_calls):
    if observation is None:
        return []
    items = observation if isinstance(observation, list) else [observation]
    out = [o.get('content', '') if isinstance(o, dict) else str(o) for o in items]
    return out[:n_calls] if n_calls else out


def _is_bad_call(result_text):
    try:
        r = json.loads(result_text)
    except (TypeError, ValueError):
        return False
    return isinstance(r, dict) and r.get('status') == 'error' and r.get('error_type') in BAD_CALL_ERRORS


def load_trace(path):
    """{'system', 'user', 'turns'}; each turn: thought, calls [{name, arguments}], results, prompt_tokens, error."""
    steps = json.loads(open(path, encoding='utf-8').read())['steps']
    system = next(s.get('message') or '' for s in steps if s.get('source') == 'system')
    user = next(s.get('message') or '' for s in steps if s.get('source') == 'user')
    turns = []
    for s in steps:
        if s.get('source') != 'agent':
            continue
        calls = [{'name': c.get('function_name'), 'arguments': c.get('arguments') or {}} for c in s.get('tool_calls') or []]
        results = _results(s.get('observation'), len(calls))
        turns.append({'thought': s.get('message') or '', 'calls': calls, 'results': results,
                      'prompt_tokens': (s.get('metrics') or {}).get('prompt_tokens') or 0,
                      'event': (s.get('extra') or {}).get('event_type'),
                      'error': any(_is_bad_call(r) for r in results)})
    return {'system': system, 'user': user, 'turns': turns}


AGENT_NAME = 'swe_baseline_agent'       # name in S0's (and E8/E9b/E10's) agent.yaml
# ADK's identity processor appends this to the instruction, joined by a blank line (seen in the kit's requests).
ADK_IDENTITY = f'\n\nYou are an agent. Your internal name is "{AGENT_NAME}".'


def to_messages(trace, system_override=None):
    """OpenAI-style chat messages: assistant turns carry `reasoning_content` and `tool_calls`; results are tool turns."""
    system = (trace['system'] if system_override is None else system_override) + ADK_IDENTITY
    msgs = [{'role': 'system', 'content': system},
            {'role': 'user', 'content': trace['user']}]
    n = 0
    for turn in trace['turns']:
        m = {'role': 'assistant', 'content': '', 'reasoning_content': turn['thought']}
        ids = []
        if turn['calls']:
            m['tool_calls'] = []
            for c in turn['calls']:
                n += 1
                ids.append(f'call_{n}')
                # A dict, not a JSON string: vLLM parses arguments before templating (gate D1, 2026-11-15).
                m['tool_calls'].append({'id': ids[-1], 'type': 'function',
                                        'function': {'name': c['name'], 'arguments': c['arguments']}})
        msgs.append(m)
        for i, res in zip(ids, turn['results']):
            msgs.append({'role': 'tool', 'tool_call_id': i, 'content': res})
    return msgs


def assistant_index(messages, turn):
    """Position in `messages` of the assistant message of turn number `turn` (0-based)."""
    seen = -1
    for i, m in enumerate(messages):
        if m['role'] == 'assistant':
            seen += 1
            if seen == turn:
                return i
    raise IndexError(f'turn {turn} not found')


D1_TOLERANCE = 0.01        # locked: rendered prompt length within 1% of the recorded prompt_tokens


def encode(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)['input_ids']


def clean_prefix(trace):
    """Number of leading turns whose history is append-only, so one sequence reproduces every one of them.

    The prefix ends at the first turn that has no tool call, or a recorded prompt of 0 (the closing 'final'
    record), or a shorter prompt than the turn before (history condensed); that turn and all later ones are left
    out. After a text-only turn the harness strips its thought and adds a nudge, so later prompts change."""
    turns = trace['turns']
    for k, t in enumerate(turns):
        if not t['calls'] or not t['prompt_tokens'] or (k and t['prompt_tokens'] < turns[k - 1]['prompt_tokens']):
            return k
    return len(turns)


def d1_check(tokenizer, trace, tools, system_override=None):
    """Gate D1 for one trace: does our rendering reproduce the prompt length the model saw before each turn?"""
    msgs = to_messages(trace, system_override)
    n_clean = clean_prefix(trace)
    cut = n_clean if n_clean < len(trace['turns']) else None
    kept = trace['turns'][:n_clean]
    worst, matched = 0.0, 0
    for k, turn in enumerate(kept):
        n = len(encode(tokenizer, render(tokenizer, msgs, tools, k)))
        ratio = abs(n - turn['prompt_tokens']) / max(turn['prompt_tokens'], 1)
        worst = max(worst, ratio)
        matched += ratio <= D1_TOLERANCE
    return {'steps': len(kept), 'matched': matched, 'worst_ratio': worst, 'cut_at': cut,
            'pass': matched == len(kept) and len(kept) > 0}


def render(tokenizer, messages, tools, upto_turn):
    """The prompt text the model saw just before turn `upto_turn`, ready for its reply."""
    k = assistant_index(messages, upto_turn)
    return tokenizer.apply_chat_template(messages[:k], tools=tools or None, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True)   # the harness sends this with thinking_budget > 0
