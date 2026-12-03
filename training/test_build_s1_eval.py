"""Checks the generated S1 evaluation notebook before it is pushed. Run: python training/test_build_s1_eval.py"""

import ast
import json
import sys

from build_s1_eval import (F4_MIN_EFFECT, F4_MIN_RATIO, LORA_TARGETS, OUT, REPO, SERVED_E4B, agent_files, main)

sys.path.insert(0, str(REPO / 'notebooks'))
from build_notebooks import arm_files  # noqa: E402


def source():
    main()
    nb = json.loads((OUT / 's1_eval.ipynb').read_text(encoding='utf-8'))
    return [c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
            for c in nb['cells'] if c['cell_type'] == 'code']


def index_of(src, needle):
    hits = [i for i, s in enumerate(src) if needle in s]
    assert len(hits) == 1, (needle, hits)
    return hits[0]


def test_every_cell_parses_and_covers_the_gates():
    src = source()
    for s in src:
        ast.parse(s)
    joined = '\n'.join(src)
    for needle in ("R['F3']", "R['F4']", 's1_full_adapter', 'weight_shape', "rglob('*.safetensors')",
                   'compile_submission', 'pruned_nonzero', 'evaluate_task', 'baseline.jsonl', 'save()',
                   "'main_lora'", 's1_full.json'):
        assert needle in joined, needle


def test_agent_is_s0_plus_the_trained_adapter():
    """Same files as S0 (the baseline it is judged against); the only change is the adapter line."""
    s0, s1 = arm_files('s0'), agent_files()
    assert set(s1) == set(s0)
    assert {k: v for k, v in s1.items() if k != 'agent.yaml'} == {k: v for k, v in s0.items() if k != 'agent.yaml'}
    assert s1['agent.yaml'] == s0['agent.yaml'].replace(f'model: {SERVED_E4B}\n',
                                                        f'model: {SERVED_E4B}\nadapter: main_lora\n')
    assert 'include_thoughts: true' in s1['configs/sampling.yaml']      # plan rule: serving matches training
    line = next(l for l in '\n'.join(source()).splitlines() if l.startswith('AGENT_FILES = '))
    assert ast.literal_eval(line[len('AGENT_FILES = '):]) == s1


def test_gates_run_before_the_tasks():
    src = source()
    install, vllm = index_of(src, "R['F3'] = f3"), index_of(src, 'VllmServer(VllmConfig(')
    gate, loop = index_of(src, 'GATE'), index_of(src, 'evaluator.evaluate_task')
    assert index_of(src, 'AGENT_FILES = ') < install < vllm < gate < loop


def test_pass_lines_match_the_plan():
    assert (F4_MIN_RATIO, F4_MIN_EFFECT) == (10.0, 0.01)                 # same as L0 F4
    assert LORA_TARGETS == ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    assert SERVED_E4B == 'gemma-4-e4b-it-qat-w4a16-ct'


def test_metadata_attaches_model_competition_and_trained_adapter():
    main()
    meta = json.loads((OUT / 'kernel-metadata.json').read_text(encoding='utf-8'))
    assert meta['id'] == 'karthickbalaje/gemma4-s1-eval' and meta['code_file'] == 's1_eval.ipynb'
    assert meta['kernel_sources'] == ['karthickbalaje/gemma4-s1-full']
    assert meta['model_sources'] == [f'google/gemma-4/Other/{SERVED_E4B}/2']
    assert meta['competition_sources'] == ['gemma-4-developer-agent'] and meta['enable_internet'] is False
    assert meta['machine_shape'] == 'NvidiaL4' and meta['enable_gpu'] is True


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all build_s1_eval tests passed')
