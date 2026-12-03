"""Pure helpers for S1 (E4B LoRA trained on Gemma-31B's successful runs). No torch, so they test on CPU.

The kit stores, for every turn, the original chat request (`messages`, `tools`, `chat_template_kwargs`), the
prompt as served (`prefix`), the model's reply text (`completion`) and 31B token IDs. S1 re-renders every turn
with E4B's own chat template and tokenizer, so the training format is exactly what E4B sees when serving.
Plan entry: docs/superpowers/specs/2026-10-18-experiment-plan-design.md, "S1 E4B LoRA".
"""

import difflib
import hashlib


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def template_diff(a, b, name_a='31B', name_b='E4B'):
    """Unified diff of two chat templates ('' when identical)."""
    return ''.join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), name_a, name_b))


def render_prompt(tokenizer, request):
    """The prompt text a chat template produces for one stored request, ready for the model's reply."""
    return tokenizer.apply_chat_template(request['messages'], tools=request.get('tools') or None, tokenize=False,
                                         add_generation_prompt=True, **(request.get('chat_template_kwargs') or {}))


def encode(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)['input_ids']


def rerender_turn(tokenizer, turn):
    """(prompt_token_ids, completion_token_ids) for one stored turn under `tokenizer` and its chat template."""
    return encode(tokenizer, render_prompt(tokenizer, turn['request'])), encode(tokenizer, turn['completion'])


def fidelity(tokenizer, turns):
    """How well rendering with the *source* tokenizer reproduces what the kit stored.

    Returns counts of turns whose rendered prompt text equals the stored `prefix`, and whose re-encoded prompt
    and completion equal the stored token IDs. High agreement shows the re-rendering method is faithful, so
    rendering the same requests with E4B's template gives E4B's true serving format."""
    out = {'turns': 0, 'prefix_text_equal': 0, 'prompt_ids_equal': 0, 'completion_ids_equal': 0}
    for t in turns:
        out['turns'] += 1
        text = render_prompt(tokenizer, t['request'])
        out['prefix_text_equal'] += text == t['prefix']
        out['prompt_ids_equal'] += encode(tokenizer, text) == list(t['prompt_token_ids'])
        out['completion_ids_equal'] += encode(tokenizer, t['completion']) == list(t['completion_token_ids'])
    return out


def templates_agree(tok_a, tok_b, turns):
    """Count of `turns` whose stored request renders to identical text under both tokenizers' chat templates.

    F0 amendment (owner, 2026-11-14): when the tokenizers are byte-identical and the templates agree on every
    sampled request, the kit's stored token IDs (exactly what was served) are also E4B's serving format."""
    agree = sum(render_prompt(tok_a, t['request']) == render_prompt(tok_b, t['request']) for t in turns)
    return {'turns': len(turns), 'agree': agree}


def rerender_all(tokenizer, turns):
    """Copies of `turns` with prompt/completion token IDs replaced by the `tokenizer`'s rendering.

    Everything else (turn number, finish reason, schema-violation flags) is kept, so the L0 selection rules
    (`l0_lib.select_turns`) apply unchanged."""
    out = []
    for t in turns:
        p, c = rerender_turn(tokenizer, t)
        out.append({**t, 'prompt_token_ids': p, 'completion_token_ids': c})
    return out
