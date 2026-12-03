"""Checks for training/s1_lib.py with a fake tokenizer (no model files needed). Run: python training/test_s1_lib.py"""

import tempfile
from pathlib import Path

from s1_lib import (encode, fidelity, rerender_all, rerender_turn, render_prompt, sha256_file, template_diff,
                    templates_agree)


class FakeTokenizer:
    """Character-level tokenizer with a tiny chat template; `tag` changes the template like a different model."""

    def __init__(self, tag='A'):
        self.tag = tag

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kw):
        assert tokenize is False
        text = ''.join(f'<{self.tag}:{m["role"]}>{m["content"]}' for m in messages)
        if tools:
            text = f'[tools:{len(tools)}]' + text
        if kw.get('enable_thinking'):
            text = '<think>' + text
        return text + (f'<{self.tag}:model>' if add_generation_prompt else '')

    def __call__(self, text, add_special_tokens=True):
        return {'input_ids': [ord(ch) for ch in text]}


def turn(content='fix it', completion='done', tools=('run',), kwargs=None, tok=None):
    tok = tok or FakeTokenizer('A')
    request = {'messages': [{'role': 'user', 'content': content}], 'tools': list(tools),
               'chat_template_kwargs': kwargs or {'enable_thinking': True}}
    prefix = render_prompt(tok, request)
    return {'turn': 0, 'request': request, 'prefix': prefix, 'completion': completion,
            'prompt_token_ids': encode(tok, prefix), 'completion_token_ids': encode(tok, completion),
            'finish_reason': 'tool_calls', 'native_tool_schema_violations': []}


def test_render_uses_tools_and_template_kwargs():
    t = turn()
    assert render_prompt(FakeTokenizer('A'), t['request']) == '<think>[tools:1]<A:user>fix it<A:model>'


def test_fidelity_is_perfect_with_the_source_tokenizer_and_detects_a_different_one():
    turns = [turn(content=f'issue {i}') for i in range(3)]
    assert fidelity(FakeTokenizer('A'), turns) == {'turns': 3, 'prefix_text_equal': 3, 'prompt_ids_equal': 3,
                                                   'completion_ids_equal': 3}
    other = fidelity(FakeTokenizer('B'), turns)
    assert other['prefix_text_equal'] == 0 and other['completion_ids_equal'] == 3


def test_rerender_switches_to_the_target_template_and_keeps_other_fields():
    t = turn()
    p, c = rerender_turn(FakeTokenizer('B'), t)
    assert ''.join(map(chr, p)) == '<think>[tools:1]<B:user>fix it<B:model>' and ''.join(map(chr, c)) == 'done'
    out = rerender_all(FakeTokenizer('B'), [t])
    assert out[0]['finish_reason'] == 'tool_calls' and out[0]['turn'] == 0
    assert out[0]['prompt_token_ids'] == p and t['prompt_token_ids'] != p     # the input is not modified


class ThinkOffTokenizer(FakeTokenizer):
    """Like FakeTokenizer('A') but adds an empty thought block only when thinking is off (the real 31B/E4B diff)."""

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kw):
        text = super().apply_chat_template(messages, tools, tokenize, add_generation_prompt, **kw)
        return text + ('<empty-thought>' if add_generation_prompt and not kw.get('enable_thinking') else '')


def test_templates_agree_only_where_the_difference_is_not_used():
    on = [turn(content=f'issue {i}', kwargs={'enable_thinking': True}) for i in range(3)]
    off = [turn(content='x', kwargs={'enable_thinking': False})]
    assert templates_agree(FakeTokenizer('A'), ThinkOffTokenizer('A'), on) == {'turns': 3, 'agree': 3}
    assert templates_agree(FakeTokenizer('A'), ThinkOffTokenizer('A'), on + off) == {'turns': 4, 'agree': 3}
    assert templates_agree(FakeTokenizer('A'), FakeTokenizer('B'), on)['agree'] == 0


def test_template_diff_and_hash():
    assert template_diff('a\nb\n', 'a\nb\n') == ''
    d = template_diff('a\nb\n', 'a\nc\n')
    assert '-b' in d and '+c' in d
    with tempfile.TemporaryDirectory() as tmp:
        f1, f2 = Path(tmp) / 'x', Path(tmp) / 'y'
        f1.write_bytes(b'same'); f2.write_bytes(b'same')
        assert sha256_file(f1) == sha256_file(f2)
        f2.write_bytes(b'diff')
        assert sha256_file(f1) != sha256_file(f2)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all s1_lib tests passed')
