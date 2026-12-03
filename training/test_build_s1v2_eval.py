"""Tests for training/build_s1v2_eval.py. Run: python test_build_s1v2_eval.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'notebooks'))
import build_s1v2_eval as b  # noqa: E402
from build_notebooks import arm_files  # noqa: E402


def source(nb_path):
    nb = json.loads(Path(nb_path).read_text(encoding='utf-8'))
    return '\n'.join(c['source'] if isinstance(c['source'], str) else ''.join(c['source']) for c in nb['cells'])


def test_loopcheck_tasks_are_unseen_practice_bugs():
    loop = json.loads((REPO / 'experiments' / 'loopcheck8.json').read_text())
    practice = set(json.loads((REPO / 'experiments' / 'practice30.json').read_text()))
    report = json.loads((REPO / 'data' / 's1v2' / 'data_report.json').read_text(encoding='utf-8'))
    trained = {k.split('/')[1] for k in report['per_run']}
    assert len(loop) == 8 and loop == sorted(loop) and set(loop) <= practice and not set(loop) & trained


def test_agent_is_s0_with_turn_cap_and_adapter():
    files, s0 = b.agent_files(), arm_files('s0')
    assert files['agent.yaml'] == s0['agent.yaml'].replace('model: gemma-4-e4b-it-qat-w4a16-ct\n',
                                                           'model: gemma-4-e4b-it-qat-w4a16-ct\nadapter: main_lora\n')
    assert files['eval_config.yaml'] == arm_files('s0_58')['eval_config.yaml']        # same turn cap as S0-58
    assert files['configs/sampling.yaml'] == s0['configs/sampling.yaml'] and files['prompts/system.md'] == s0['prompts/system.md']


def test_loop_notebooks():
    for which in ('a', 'b'):
        out = b.build(f'loop_{which}')
        src = source(out / f's1v2_loop_{which}.ipynb')
        assert f"p.parent.name == 's1v2_{which}'" in src and 's1_full_adapter' not in src
        assert "json.loads((REPO / 'experiments' / 'loopcheck8.json')" not in src     # task IDs are embedded
        for t in json.loads((REPO / 'experiments' / 'loopcheck8.json').read_text()):
            assert t in src
        assert 'raise RuntimeError' in src                                               # F3/F4 hard stop kept
        meta = json.loads((out / 'kernel-metadata.json').read_text())
        assert meta['id'] == f'karthickbalaje/gemma4-s1v2-loop-{which}' and meta['kernel_sources'] == []
        assert 'karthickbalaje/gemma4-s1v2-adapters' in meta['dataset_sources']
        assert meta['model_sources'] == ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2']
        assert meta['competition_sources'] == ['gemma-4-developer-agent'] and meta['enable_internet'] is False


def test_58_notebook_uses_chosen_adapter_and_unused58():
    out = b.build('58_b')
    src = source(out / 's1v2_58_b.ipynb')
    assert "p.parent.name == 's1v2_b'" in src
    for t in json.loads((REPO / 'experiments' / 'unused58.json').read_text()):
        assert t in src
    assert json.loads((out / 'kernel-metadata.json').read_text())['id'] == 'karthickbalaje/gemma4-s1v2-58-b'


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all build_s1v2_eval tests passed')
