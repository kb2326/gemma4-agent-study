"""Builds the S1v2 evaluation notebooks (design docs/superpowers/specs/2026-11-15-s1v2-lora-design.md, 6.2a and 6.4).

Reuses the S1 evaluation cells (training/build_s1_eval.py: adapter install, F3 files, compiler, F3 served, F4 live,
hard stop), changing only where the adapter comes from and which tasks run. The S1 notebook is untouched.

    python training/build_s1v2_eval.py loop_a | loop_b    -> 8 loop-check bugs (experiments/loopcheck8.json)
    python training/build_s1v2_eval.py 58_a | 58_b        -> the 58 never-used bugs, with the chosen adapter

Agent = S0 + the 58-bug turn cap (max_turns 60, approved 2026-11-17) + `adapter: main_lora`, where main_lora is
s1v2_a (alpha 32) or s1v2_b (alpha 16) from the private dataset karthickbalaje/gemma4-s1v2-adapters.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'notebooks'))
sys.path.insert(0, str(HERE))
import build_s1_eval as s1  # noqa: E402
from build_notebooks import BUILD_COMMIT, BUILD_DIRTY, arm_files, baseline_cells, code, md, write_notebook  # noqa: E402

DATASET = 'karthickbalaje/gemma4-s1v2-adapters'
TASK_SETS = {'loop': 'loopcheck8', '58': 'unused58'}


def agent_files():
    files = dict(arm_files('s0_58'))                    # S0 + turn cap
    agent = files['agent.yaml']
    assert agent.count(f'model: {s1.SERVED_E4B}\n') == 1 and 'adapter:' not in agent
    files['agent.yaml'] = agent.replace(f'model: {s1.SERVED_E4B}\n', f'model: {s1.SERVED_E4B}\nadapter: main_lora\n')
    return files


def retarget(cell, adapter):
    """The S1 install cell with the adapter folder and training-log name changed to S1v2's."""
    text = cell['source'] if isinstance(cell['source'], str) else ''.join(cell['source'])
    assert text.count("'s1_full_adapter'") == 1 and text.count("'s1_full.json'") == 1
    text = (text.replace("'s1_full_adapter'", repr(adapter)).replace("'s1_full.json'", "'train_log.json'")
            .replace('trained adapter (s1_full_adapter/)', f'trained adapter ({adapter}/)')
            .replace("RESULTS / 's1_eval.json'", "RESULTS / 's1v2_eval.json'"))
    return code(text)


def cells(kind, which):
    adapter = f's1v2_{which}'
    task_ids = json.loads((REPO / 'experiments' / f'{TASK_SETS[kind]}.json').read_text())
    out = baseline_cells(task_ids, agent_files())
    src = [c['source'] if isinstance(c['source'], str) else ''.join(c['source']) for c in out]
    i_agent = next(i for i, s in enumerate(src) if 'AGENT_FILES = ' in s)
    i_vllm = next(i for i, s in enumerate(src) if 'VllmServer(VllmConfig(' in s)
    gate = code(''.join(s1.GATE['source']) if not isinstance(s1.GATE['source'], str) else s1.GATE['source'])
    header = md(f'''
# S1v2 · {'loop check on 8 unseen practice bugs' if kind == 'loop' else 'the 58 never-used bugs'} · adapter {adapter}

Built from commit `{BUILD_COMMIT}` (uncommitted changes: {BUILD_DIRTY}).
Agent = S0 + `max_turns: 60` + `adapter: main_lora` ({adapter} from `{DATASET}`).
Gates first: F3 (names and shapes vs the served E4B, validator, compiler, served by vLLM) and F4 (the adapter
changes the output). If either fails, the notebook stops before the tasks.
Locked rules: {'pick s1v2_a only if 0 harness-limit endings and mean agent time ≤ 1.5 × S0 on these bugs; else s1v2_b under the same rule; else stop' if kind == 'loop' else 'P1 net ≥ +3 vs S0-58; P2 time ≤ 1.5 × S0, ≤ 3 harness-limit endings, tool errors ≤ 2 × S0'}.
''')
    out = (out[:i_agent + 1] + [md('## S1v2 · install the adapter, gate F3 (files)'), retarget(s1.INSTALL, adapter),
                                s1.COMPILER]
           + out[i_agent + 1:i_vllm + 1] + [md('## S1v2 · gate F3 (served) and F4 (live)'), gate] + out[i_vllm + 1:]
           + [s1.RECORD])
    return [header] + out


def build(name):
    kind, which = name.split('_')
    assert kind in TASK_SETS and which in ('a', 'b'), name
    slug = f's1v2_{kind}_{which}'
    out = REPO / 'notebooks' / slug
    out.mkdir(parents=True, exist_ok=True)
    write_notebook(cells(kind, which), out / f'{slug}.ipynb')
    meta = json.loads((REPO / 'notebooks' / 'practice30' / 'kernel-metadata.json').read_text(encoding='utf-8'))
    meta.update(id=f'karthickbalaje/gemma4-{slug.replace("_", "-")}', title=f'gemma4-{slug.replace("_", "-")}',
                code_file=f'{slug}.ipynb', model_sources=[f'google/gemma-4/Other/{s1.SERVED_E4B}/2'], kernel_sources=[])
    meta['dataset_sources'] = sorted(set(meta.get('dataset_sources', [])) | {DATASET})
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return out


if __name__ == '__main__':
    print('wrote', build(sys.argv[1]))
