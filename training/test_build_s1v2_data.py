"""Tests for training/build_s1v2_data.py (CPU, synthetic traces). Run: python test_build_s1v2_data.py"""
import json

import build_s1v2_data as b
import s1v2_lib as lib
from test_s1v2_lib import err, ok, step, trace, write


class CharTok:
    """One token per character. The template mimics Gemma 4's tool loop: the model's turn ends at the
    <|tool_response> stop marker, the tool result follows, then the next model turn starts."""
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kw):
        out = f"S[{messages[0]['content']}]U[{messages[1]['content']}]"
        for m in messages[2:]:
            if m['role'] == 'assistant':
                calls = ','.join(c['function']['name'] for c in m.get('tool_calls') or [])
                out += f"G>M({m['reasoning_content']}|{calls})<|tool_response>"   # G> = the model-turn header
            else:
                out += f"R({m['content']})"
        return out + ('G>' if add_generation_prompt else '')

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {'input_ids': [ord(c) for c in text]}
        if return_offsets_mapping:
            out['offset_mapping'] = [(i, i + 1) for i in range(len(text))]
        return out


def labelled_text(ex):
    return ''.join(chr(t) for t, l in zip(ex['input_ids'], ex['labels']) if l != -100)


def cand(arm, task, calls=10, graph=0, max_repeat=1, d1=True):
    return {'arm': arm, 'task': task, 'tool_calls': calls, 'graph_calls': graph, 'max_repeat': max_repeat, 'd1_pass': d1}


def test_cap_three_per_task():
    c = [cand(a, 't1') for a in ('e9b', 'e8', 'e10')] + [cand('e10', 't1')]       # 4 runs of one task
    kept = b.select_runs(c)
    assert len(kept) == 3 and [k['arm'] for k in kept] == ['e10', 'e10', 'e8']


def test_filters():
    c = [cand('e10', 'a', calls=29), cand('e10', 'b', graph=1), cand('e10', 'c', max_repeat=3),
         cand('e10', 'd', d1=False), cand('e10', 'e')]
    assert [k['task'] for k in b.select_runs(c)] == ['e']


def test_free_calls_do_not_count_toward_budget():
    # submit_patch and get_status are free in the harness, so a run can make 30 calls inside a 28-call budget.
    t = lib.load_trace(write(trace(*[step('agent', 'r', [('read_file', {'filepath': str(i)})], ok(), i + 1) for i in range(28)],
                                   step('agent', 's', [('get_status', {})], ok(), 40),
                                   step('agent', 'p', [('submit_patch', {})], ok(), 41))))
    assert b.budget_calls(t) == 28


def test_label_spans_cover_only_model_turns():
    t = lib.load_trace(write(trace(step('agent', 'look', [('read_file', {'filepath': 'x'})], ok('A'), 10),
                                   step('agent', 'fix', [('edit_file', {'filepath': 'x'})], ok('B'), 20),
                                   step('agent', 'send', [('submit_patch', {})], ok('C'), 30))))
    ex = b.build_example(CharTok(), t, tools=[], system='SYS')
    assert labelled_text(ex) == ('M(look|read_file)<|tool_response>M(fix|edit_file)<|tool_response>'
                                 'M(send|submit_patch)<|tool_response>')


def test_mask_error_turn():
    t = lib.load_trace(write(trace(step('agent', 'bad', [('edit_file', {'filepath': 'x'})], err('FileEditError'), 10),
                                   step('agent', 'good', [('submit_patch', {})], ok(), 20))))
    ex = b.build_example(CharTok(), t, tools=[], system='SYS')
    text = ''.join(chr(i) for i in ex['input_ids'])
    assert 'bad|edit_file' in text and 'bad' not in labelled_text(ex) and 'good|submit_patch' in labelled_text(ex)


def test_mask_after_last_submit():
    t = lib.load_trace(write(trace(step('agent', 'send', [('submit_patch', {})], ok(), 10),
                                   step('agent', 'again', [('get_status', {})], ok(), 20))))
    ex = b.build_example(CharTok(), t, tools=[], system='SYS')
    assert labelled_text(ex) == 'M(send|submit_patch)<|tool_response>' and 'again' not in labelled_text(ex)


def test_e9b_trained_with_s0_prompt():
    t = lib.load_trace(write(trace(step('agent', 'send', [('submit_patch', {})], ok(), 10))))     # trace system 'SYS'
    ex = b.build_example(CharTok(), t, tools=[], system='S0PROMPT')
    assert ''.join(chr(i) for i in ex['input_ids']).startswith('S[S0PROMPT' + lib.ADK_IDENTITY)


def test_too_long_is_cut_at_a_turn_boundary():
    t = lib.load_trace(write(trace(*[step('agent', 'x' * 50, [('read_file', {'filepath': 'x'})], ok(), 10 * (i + 1))
                                     for i in range(5)])))
    full = b.build_example(CharTok(), t, tools=[], system='SYS')
    ex = b.build_example(CharTok(), t, tools=[], system='SYS', max_len=len(full['input_ids']) - 10)
    assert len(ex['input_ids']) < len(full['input_ids']) and labelled_text(ex).endswith('<|tool_response>')


def test_no_leakage():
    unused = set(json.loads((b.REPO / 'experiments' / 'unused58.json').read_text()))
    for arm in b.TEACHER_ARMS:
        assert not unused & set(b.passing(arm)), arm


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all build_s1v2_data tests passed')
