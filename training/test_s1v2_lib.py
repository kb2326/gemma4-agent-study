"""Tests for training/s1v2_lib.py (CPU only, synthetic traces, no competition text). Run: python test_s1v2_lib.py"""
import json
import tempfile
from pathlib import Path

import s1v2_lib as lib


def step(source, message='', calls=(), obs=None, prompt_tokens=0, event='thinking'):
    s = {'source': source, 'message': message, 'extra': {'event_type': event}}
    if source == 'agent':
        s['tool_calls'] = [{'function_name': n, 'arguments': a} for n, a in calls]
        s['observation'] = obs
        s['metrics'] = {'prompt_tokens': prompt_tokens}
    return s


def ok(text='fine'):
    return {'content': json.dumps({'status': 'ok', 'stdout': text})}


def err(kind):
    return {'content': json.dumps({'status': 'error', 'error_type': kind, 'error_message': 'x'})}


def trace(*agent_steps):
    return {'steps': [step('system', 'SYS'), step('user', 'TASK'), *agent_steps]}


def write(t):
    p = Path(tempfile.mkdtemp()) / 'trace.json'
    p.write_text(json.dumps(t), encoding='utf-8')
    return p


def test_load_trace_keeps_order_and_multi_calls():
    obs = [ok('a'), ok('b')]
    t = lib.load_trace(write(trace(step('agent', 'think', [('read_file', {'filepath': 'x'}),
                                                            ('run_command', {'command': 'ls'})], obs, 50))))
    assert t['system'] == 'SYS' and t['user'] == 'TASK'
    (turn,) = t['turns']
    assert [c['name'] for c in turn['calls']] == ['read_file', 'run_command']
    assert len(turn['results']) == 2 and turn['prompt_tokens'] == 50 and turn['thought'] == 'think'


def test_error_flag_only_for_bad_calls():
    # A failing command (exit code 1) is legitimate work, e.g. a reproduction script; a failed edit is a bad call.
    t = lib.load_trace(write(trace(step('agent', 'a', [('run_command', {'command': 'pytest'})], err('CommandError'), 10),
                                   step('agent', 'b', [('edit_file', {'filepath': 'x'})], err('FileEditError'), 20))))
    assert [x['error'] for x in t['turns']] == [False, True]


def test_to_messages_roles():
    t = lib.load_trace(write(trace(step('agent', 'one', [('read_file', {'filepath': 'x'})], ok(), 10),
                                   step('agent', 'two', [('submit_patch', {})], ok(), 20))))
    msgs = lib.to_messages(t)
    assert [m['role'] for m in msgs] == ['system', 'user', 'assistant', 'tool', 'assistant', 'tool']
    assert [m['reasoning_content'] for m in msgs if m['role'] == 'assistant'] == ['one', 'two']
    call = msgs[2]['tool_calls'][0]
    # vLLM parses the arguments JSON before the chat template renders it; a string renders differently (D1 found it).
    assert call['function']['name'] == 'read_file' and call['function']['arguments'] == {'filepath': 'x'}
    assert msgs[3]['tool_call_id'] == call['id']


IDENT = '\n\nYou are an agent. Your internal name is "swe_baseline_agent".'


def test_system_override():
    t = lib.load_trace(write(trace(step('agent', 'one', [('read_file', {'filepath': 'x'})], ok(), 10))))
    assert lib.to_messages(t, system_override='X')[0]['content'] == 'X' + IDENT


def test_system_gets_adk_identity():
    # ADK's identity processor appends this sentence to every agent's instruction (seen in the kit's requests).
    t = lib.load_trace(write(trace(step('agent', 'one', [('read_file', {'filepath': 'x'})], ok(), 10))))
    assert lib.to_messages(t)[0]['content'] == 'SYS' + IDENT


def test_render_turns_thinking_on():
    seen = {}

    class KwTok:
        def apply_chat_template(self, messages, **kw):
            seen.update(kw)
            return ''
    t = lib.load_trace(write(trace(step('agent', 'one', [('read_file', {'filepath': 'x'})], ok(), 10))))
    lib.render(KwTok(), lib.to_messages(t), tools=[], upto_turn=0)
    assert seen.get('enable_thinking') is True and seen.get('add_generation_prompt') is True


def test_turn_without_calls_has_no_tool_message():
    t = lib.load_trace(write(trace(step('agent', 'done', [], None, 30, event='final'))))
    msgs = lib.to_messages(t)
    assert [m['role'] for m in msgs] == ['system', 'user', 'assistant'] and 'tool_calls' not in msgs[2]


class FakeTok:
    """apply_chat_template joins role names, so the cut point of `render` is visible in the text."""
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kw):
        return '|'.join(m['role'] for m in messages) + ('|GEN' if add_generation_prompt else '')


def test_render_stops_before_turn():
    t = lib.load_trace(write(trace(step('agent', 'one', [('read_file', {'filepath': 'x'})], ok(), 10),
                                   step('agent', 'two', [('submit_patch', {})], ok(), 20))))
    msgs = lib.to_messages(t)
    assert lib.render(FakeTok(), msgs, tools=[], upto_turn=0) == 'system|user|GEN'
    assert lib.render(FakeTok(), msgs, tools=[], upto_turn=1) == 'system|user|assistant|tool|GEN'


class LenTok:
    """Tokenizer stub: rendering gives a string whose token count we control through the turn index."""
    def __init__(self, lengths):
        self.lengths = lengths      # token count of the prompt before turn k

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kw):
        k = sum(m['role'] == 'assistant' for m in messages)
        return 'x' * self.lengths[k]

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': list(range(len(text)))}


def four_turns(prompt_tokens):
    return lib.load_trace(write(trace(*[step('agent', f't{i}', [('read_file', {'filepath': 'x'})], ok(), p)
                                        for i, p in enumerate(prompt_tokens)])))


def test_d1_cut_at_squeeze():
    t = four_turns([100, 200, 150, 260])                 # history squeezed before turn 2
    r = lib.d1_check(LenTok([100, 200, 999, 999]), t, tools=[])
    assert r['cut_at'] == 2 and r['steps'] == 2 and r['matched'] == 2 and r['pass'] is True


def test_clean_prefix_ends_at_first_turn_without_calls():
    # After a text-only turn the harness strips its thought and adds a nudge, so later prompts are not append-only.
    t = lib.load_trace(write(trace(step('agent', 'a', [('read_file', {'filepath': 'x'})], ok(), 100),
                                   step('agent', 'b', [], None, 200),
                                   step('agent', 'c', [('read_file', {'filepath': 'y'})], ok(), 180))))
    assert lib.clean_prefix(t) == 1


def test_clean_prefix_ignores_final_record():
    # The closing 'final' record has prompt_tokens 0 and no call; it ends the run, it is not a squeeze.
    t = lib.load_trace(write(trace(step('agent', 'a', [('read_file', {'filepath': 'x'})], ok(), 100),
                                   step('agent', 'b', [('submit_patch', {})], ok(), 200),
                                   step('agent', 'done', [], None, 0, event='final'))))
    assert lib.clean_prefix(t) == 2
    assert lib.d1_check(LenTok([100, 200]), t, tools=[])['steps'] == 2


def test_d1_tolerance():
    t = four_turns([1000, 2000])
    assert lib.d1_check(LenTok([1000, 2030]), t, tools=[])['pass'] is False     # 1.5% off
    r = lib.d1_check(LenTok([1000, 2010]), t, tools=[])                         # 0.5% off
    assert r['pass'] is True and r['cut_at'] is None and abs(r['worst_ratio'] - 0.005) < 1e-9


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all s1v2_lib tests passed')
