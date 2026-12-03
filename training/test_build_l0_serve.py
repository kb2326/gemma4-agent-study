"""Checks the generated L0 serving notebook (F3-F5) before it is pushed. Run: python training/test_build_l0_serve.py"""

import ast
import json
import sys
from pathlib import Path

from build_l0_serve import (F3_TASK, F4_MIN_EFFECT, F4_MIN_RATIO, F5_MIN_SPEED_RATIO, LORA_TARGETS, OUT, REPO,
                            main)

sys.path.insert(0, str(REPO / 'notebooks'))
from build_notebooks import arm_files  # noqa: E402


def source():
    main()
    nb = json.loads((OUT / 'l0_serve.ipynb').read_text(encoding='utf-8'))
    return [c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
            for c in nb['cells'] if c['cell_type'] == 'code']


def test_every_cell_parses_and_covers_the_gates():
    src = source()
    for s in src:
        ast.parse(s)
    joined = '\n'.join(src)
    for needle in ("R['F3']", "R['F4']", "R['F5']", 'enable_lora=True', "'main_lora'", 'placeholder_lora',
                   'weight_shape', "rglob('*.safetensors')", 'names_error', 'compile_submission',
                   'evaluate_task', "'ignore_eos': True", 'save()'):
        assert needle in joined, needle


def test_agent_is_e8():
    """The agent files embedded are exactly E8's (current base); only main_lora is swapped at run time."""
    joined = '\n'.join(source())
    line = next(l for l in joined.splitlines() if l.startswith('AGENT_FILES = '))
    assert ast.literal_eval(line[len('AGENT_FILES = '):]) == arm_files('e8')


def test_pass_lines_match_the_plan():
    assert (F4_MIN_RATIO, F4_MIN_EFFECT, F5_MIN_SPEED_RATIO) == (10.0, 0.01, 0.90)
    assert LORA_TARGETS == ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    assert F3_TASK in json.loads((REPO / 'experiments' / 'practice30.json').read_text())


def test_metadata_attaches_the_trained_adapter():
    main()
    meta = json.loads((OUT / 'kernel-metadata.json').read_text(encoding='utf-8'))
    assert meta['id'] == 'karthickbalaje/gemma4-l0-serve' and meta['code_file'] == 'l0_serve.ipynb'
    assert meta['kernel_sources'] == ['karthickbalaje/gemma4-l0-train']
    assert meta['competition_sources'] == ['gemma-4-developer-agent'] and meta['enable_internet'] is False
    assert meta['model_sources'] == ['google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2']
    assert meta['machine_shape'] == 'NvidiaL4'


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all build_l0_serve tests passed')
