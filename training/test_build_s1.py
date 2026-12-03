"""Checks the generated S1 notebook before it is pushed. Run: python training/test_build_s1.py"""

import ast
import json

from build_s1_notebook import (ALPHA, BASE, F0_FIDELITY_MIN, MAX_LEN, OUT, RANK, SERVED_31B, SERVED_E4B, STEPS,
                               main)


def sources():
    main()
    nb = json.loads((OUT / 's1_train.ipynb').read_text(encoding='utf-8'))
    return [c['source'] for c in nb['cells'] if c['cell_type'] == 'code']


def test_every_cell_parses_and_has_the_gates():
    src = sources()
    for s in src:
        ast.parse(s)
    joined = '\n'.join(src)
    for needle in ("RESULT['F0']", "RESULT['F1']", "RESULT['F2']", 'sha256_file(', 'template_diff(', 'fidelity(',
                   'rerender_all(dst_tok', 'templates_agree(src_tok, dst_tok', 'all_requests_thinking_on', 'select_turns(', 'task_overlap(', 's1_adapter', 's1_f0f1f2.json',
                   's1_template_diff.txt', 'logits_to_keep=keep', 'sorted(sample, key=tlen)'):
        assert needle in joined, needle
    # F0 must finish before turns are selected, so selection sees E4B-format token counts.
    assert joined.index("RESULT['F0'] = f0") < joined.index('kept, dropped = select_turns(')


def test_settings_match_the_plan():
    assert (RANK, ALPHA, STEPS, MAX_LEN, F0_FIDELITY_MIN) == (16, 8, 20, 12288, 0.95)
    assert BASE == 'gemma-4-e4b-it-qat-q4_0-unquantized'
    assert (SERVED_E4B, SERVED_31B) == ('gemma-4-e4b-it-qat-w4a16-ct', 'gemma-4-31b-it-qat-w4a16-ct')


def test_metadata_attaches_twin_served_e4b_and_31b():
    main()
    meta = json.loads((OUT / 'kernel-metadata.json').read_text(encoding='utf-8'))
    assert meta['id'] == 'karthickbalaje/gemma4-s1-train' and meta['code_file'] == 's1_train.ipynb'
    assert meta['model_sources'] == ['google/gemma-4/Transformers/gemma-4-e4b-it-qat-q4_0-unquantized/2',
                                     'google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2',
                                     'google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2']
    assert meta['competition_sources'] == ['gemma-4-developer-agent'] and meta['enable_internet'] is False
    assert 'karthickbalaje/gemma4-train-wheels' in meta['dataset_sources']
    assert 'dmitriigluzdov/gemma-4-serving-and-lora-verification-kit' in meta['dataset_sources']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all build_s1 tests passed')
