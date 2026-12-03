"""Checks the generated L0 notebook before it is pushed. Run: python training/test_build_l0.py"""

import ast
import json

from build_l0_notebook import ALPHA, BASE, MAX_LEN, OUT, RANK, STEPS, main


def test_notebook_builds_and_every_cell_parses():
    main()
    nb = json.loads((OUT / 'l0_train.ipynb').read_text(encoding='utf-8'))
    src = [c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
    for s in src:
        ast.parse(s)
    joined = '\n'.join(src)
    for needle in ('select_turns(', 'task_overlap(', 'logits_to_keep=keep', 'gradient_checkpointing_enable',
                   "'epoch_fits'", "'L4' in g", 'save_pretrained', 'l0_f1f2.json', 'expandable_segments', 'is_gradient_checkpointing',
                   'sorted(sample, key=tlen)', 'OutOfMemoryError as e', "'peak_gib'"):
        assert needle in joined, needle


def test_locked_settings_match_the_plan():
    """Plan L0 (F2 retry): rank 16, alpha 8 (scale 0.5), 20 steps, sequences up to 12,288, bf16 QAT release."""
    assert (RANK, ALPHA, STEPS, MAX_LEN) == (16, 8, 20, 12288)
    assert BASE == 'gemma-4-31b-it-qat-q4_0-unquantized'


def test_kernel_metadata():
    main()
    meta = json.loads((OUT / 'kernel-metadata.json').read_text(encoding='utf-8'))
    assert meta['id'] == 'karthickbalaje/gemma4-l0-train' and meta['is_private'] is True
    assert meta['machine_shape'] == 'NvidiaL4' and meta['enable_gpu'] is True
    assert meta['model_sources'] == [f'google/gemma-4/Transformers/{BASE}/2']
    assert 'dmitriigluzdov/gemma-4-serving-and-lora-verification-kit' in meta['dataset_sources']
    assert meta['enable_internet'] is False and 'karthickbalaje/gemma4-train-wheels' in meta['dataset_sources']
    assert meta['competition_sources'] == ['gemma-4-developer-agent']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all build_l0 tests passed')
