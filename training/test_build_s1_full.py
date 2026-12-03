"""Checks the S1 full-training notebook. Run: python training/test_build_s1_full.py"""

import ast
import json

import build_s1_notebook as gate
from build_s1_full import CHECKPOINT_EVERY, FULL_WALL_LIMIT_S, OUT, main


def test_full_notebook_differs_from_the_gate_only_where_intended():
    main()
    nb = json.loads((OUT / 's1_full.ipynb').read_text(encoding='utf-8'))
    src = [c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
    for s in src:
        ast.parse(s)
    joined = '\n'.join(src)
    for needle in ('sample = list(kept)', 'shuffle(order)', 'math.ceil(len(order) / 4)', 'last_checkpoint_step',
                   f'% {CHECKPOINT_EVERY} == 0', str(FULL_WALL_LIMIT_S), 's1_full.json', 's1_full_adapter',
                   "RESULT['F0']", 'templates_agree(src_tok, dst_tok', 'logits_to_keep=keep'):
        assert needle in joined, needle
    for gone in ('stratified_sample(kept, 80', 'sorted(sample, key=tlen)', 's1_f0f1f2.json', "'/kaggle/working/s1_adapter'"):
        assert gone not in joined, gone
    assert (gate.RANK, gate.ALPHA, gate.LR) == (16, 8, 1e-4)     # same adapter and optimiser as the gate run


def test_metadata():
    main()
    meta = json.loads((OUT / 'kernel-metadata.json').read_text(encoding='utf-8'))
    assert meta['id'] == 'karthickbalaje/gemma4-s1-full' and meta['code_file'] == 's1_full.ipynb'
    assert len(meta['model_sources']) == 3 and meta['enable_internet'] is False
    assert meta['competition_sources'] == ['gemma-4-developer-agent']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all build_s1_full tests passed')
