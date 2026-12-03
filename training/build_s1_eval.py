"""Builds the S1 evaluation notebook: gates F3 (serve) and F4 (live), then practice30, for Kaggle.

The agent is S0 (plain E4B, the baseline S1 is judged against) plus one line, `adapter: main_lora`, with main_lora
replaced by the adapter from S1 full training (output of kernel gemma4-s1-full, attached as a kernel source).
The practice-run cells are S0's own (notebooks/build_notebooks.py, baseline_cells), so the scoring path is the
same; the gates are inserted before vLLM starts (F3 files) and before the first task (F3 served, F4 live).
If a gate fails, the notebook stops before the 30 tasks to save quota.

    python training/build_s1_eval.py     ->  notebooks/s1_eval/{s1_eval.ipynb, kernel-metadata.json}

Plan entry: docs/superpowers/specs/2026-10-18-experiment-plan-design.md, "Small-model track · S1".
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'notebooks'))
from build_notebooks import (BUILD_COMMIT, BUILD_DIRTY, PRACTICE30, arm_files, baseline_cells,  # noqa: E402
                             code, md, write_notebook)

OUT = REPO / 'notebooks' / 's1_eval'
SERVED_E4B = 'gemma-4-e4b-it-qat-w4a16-ct'
N_LIVE = 20
F4_MIN_RATIO, F4_MIN_EFFECT = 10.0, 0.01   # as L0 F4: median effect >= 10 x median drift, and >= 0.01 nats
LORA_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def agent_files():
    files = dict(arm_files('s0'))
    agent = files['agent.yaml']
    assert agent.count(f'model: {SERVED_E4B}\n') == 1 and 'adapter:' not in agent
    files['agent.yaml'] = agent.replace(f'model: {SERVED_E4B}\n', f'model: {SERVED_E4B}\nadapter: main_lora\n')
    return files


INSTALL = code(r'''
OUT_JSON = RESULTS / 's1_eval.json'
R = {'built_from_commit': ''' + repr(BUILD_COMMIT) + r''', 'uncommitted_changes': ''' + repr(BUILD_DIRTY) + r'''}
def save():
    R['total_seconds'] = round(time.perf_counter() - T_START)
    OUT_JSON.write_text(json.dumps(R, indent=1, default=str))
save()

# --- The trained adapter (latest checkpoint of S1 full training) -> adapters/main_lora ---
from safetensors import safe_open
from safetensors.torch import load_file, save_file

hits = sorted(p.parent for p in Path('/kaggle/input').rglob('adapter_model.safetensors')
              if p.parent.name == 's1_full_adapter')
assert hits, 'trained adapter (s1_full_adapter/) not found under /kaggle/input'
TRAINED = hits[0]
f3 = {'adapter_source': str(TRAINED)}
logs = sorted(Path('/kaggle/input').rglob('s1_full.json'))
if logs:                                       # how far training got (scalars only)
    info = json.loads(logs[0].read_text())
    f3['training'] = {k: v for k, v in info.items() if not isinstance(v, (list, dict))}
cfg = json.loads((TRAINED / 'adapter_config.json').read_text())
f3['config_as_trained'] = {k: cfg.get(k) for k in ('r', 'lora_alpha', 'target_modules', 'base_model_name_or_path')}
# Packaging, as in L0 F3: the official placeholder's form (list of targets, served model name, inference mode).
cfg['target_modules'] = ''' + repr(LORA_TARGETS) + r'''
cfg['base_model_name_or_path'] = 'google/''' + SERVED_E4B + r''''
cfg['inference_mode'] = True

# --- F3 · module names and shapes against the served 4-bit E4B ---
MODEL_PATH = find_input('/kaggle/input/models/google/gemma-4/other/''' + SERVED_E4B + r'''/2',
                        '/kaggle/input/gemma-4/other/''' + SERVED_E4B + r'''/2')
idx = {}
for wf in sorted(MODEL_PATH.rglob('*.safetensors')):
    with safe_open(str(wf), 'pt') as f:
        idx.update({k: wf for k in f.keys()})
f3['served_tensors'] = len(idx)
f3['served_examples'] = sorted(k for k in idx if 'layers.0.self_attn' in k)[:8]
lora = load_file(str(TRAINED / 'adapter_model.safetensors'))
modules = {}
for k, t in lora.items():                      # base_model.model.<module>.lora_A.weight
    mod = k.removeprefix('base_model.model.').rsplit('.lora_', 1)[0]
    modules.setdefault(mod, {})['A' if '.lora_A.' in k else 'B'] = t
f3['lora_modules_trained'] = len(modules)
# A module the served model does not have can never be applied. Rule written before the run: drop it from the
# file only if its B is all zeros (it never trained, e.g. a layer that reuses another layer's keys and values);
# any dropped module with non-zero B fails F3.
missing = sorted(m for m in modules if not any(s.startswith(m + '.') for s in idx))
pruned_zero = [m for m in missing if float(modules[m]['B'].abs().max()) == 0.0]
pruned_nonzero = [m for m in missing if m not in pruned_zero]
for m in missing:
    del modules[m]
shape_checked, shape_bad = 0, []
for m, ab in sorted(modules.items()):          # A is [r, in], B is [out, r]
    key = m + '.weight_shape'
    if key in idx:
        with safe_open(str(idx[key]), 'pt') as f:
            out_in = tuple(int(x) for x in f.get_tensor(key).tolist())
        shape_checked += 1
        if (ab['B'].shape[0], ab['A'].shape[1]) != out_in:
            shape_bad.append((m, tuple(ab['A'].shape), tuple(ab['B'].shape), out_in))
keep = {k: v.contiguous() for k, v in lora.items()
        if k.removeprefix('base_model.model.').rsplit('.lora_', 1)[0] in modules}
main = AGENT_DIR / 'adapters' / 'main_lora'
shutil.rmtree(AGENT_DIR / 'adapters', ignore_errors=True)
main.mkdir(parents=True)
save_file(keep, str(main / 'adapter_model.safetensors'))
(main / 'adapter_config.json').write_text(json.dumps(cfg, indent=1))
f3.update(lora_modules_kept=len(modules), n_pruned_zero=len(pruned_zero), pruned_zero=pruned_zero[:10],
          n_pruned_nonzero=len(pruned_nonzero), pruned_nonzero=pruned_nonzero[:10],
          shapes_checked=shape_checked, shapes_bad=shape_bad[:10],
          size_mib=round((main / 'adapter_model.safetensors').stat().st_size / 2**20, 1))

from adk_submission import discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
found = getattr(discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS), 'adapters', None) or {}
f3['discovered'] = {n: {'rank': getattr(i, 'rank', None), 'format': getattr(i, 'format', None)} for n, i in found.items()}
f3['names_and_shapes_ok'] = bool(modules and not pruned_nonzero and not shape_bad and shape_checked > 0
                                 and f3['discovered'].get('main_lora', {}).get('rank') == 16)
R['F3'] = f3; save()
print(json.dumps({k: v for k, v in f3.items() if k not in ('served_examples',)}, indent=1, default=str))
''')

COMPILER = code(r'''
# F3 · the competition's own validator and compiler on the real folder (as tools/check_submission.py offline).
from adk_submission import compile_submission
from adk_submission.discovery import validate_directory
from adk_submission.registry import ModelRegistry
from google.adk.models.lite_llm import LiteLlm
from swegemma.config import build_submission_limits
from swegemma.harness.agent_runner import resolve_swegemma_adapter
_limits, _gen = build_submission_limits()
_manifest = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
try:
    validate_directory(AGENT_DIR, _limits)
    _reg = ModelRegistry(); _reg.register(''' + repr(SERVED_E4B) + r''', LiteLlm(model='openai/x', api_base='http://127.0.0.1:1/v1'))
    _tools = {}
    for _n in ['run_command', 'read_file', 'write_file', 'edit_file', 'submit_patch', 'get_status']:
        _fn = (lambda arg='': {}); _fn.__name__ = _n; _tools[_n] = _fn
    compile_submission(AGENT_DIR, _tools, _reg, limits=_limits, generation_constraints=_gen, adapter_manifest=_manifest,
                       adapter_resolver_fn=lambda base, info: resolve_swegemma_adapter(base, info, _reg))
    f3['compiler_ok'] = True
except Exception as e:
    f3['compiler_ok'] = False; f3['compiler_error'] = repr(e)[:1000]
save(); print('compiler ok:', f3['compiler_ok'], f3.get('compiler_error', ''))
''')

GATE = code(r'''
# F3 · served by vLLM?  F4 · live? Next-token log-probabilities, adapter vs two no-adapter runs (as L0 F4).
import requests
import statistics as st
from transformers import AutoTokenizer

BASE_URL = 'http://127.0.0.1:8000/v1'
served_names = [m['id'] for m in requests.get(BASE_URL + '/models', timeout=30).json()['data']]
f3['served_models'] = served_names
f3['adapter_served'] = 'main_lora' in served_names
BASE_NAME = next(n for n in served_names if n != 'main_lora')
f3['pass'] = bool(f3['names_and_shapes_ok'] and f3['compiler_ok'] and f3['adapter_served'])
save()

tok = AutoTokenizer.from_pretrained(str(MODEL_PATH))
def prompt_text(task):
    msg = [{'role': 'user', 'content': 'Find the file and function that cause this bug:\n\n' + task.problem_statement[:6000]}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
PROMPTS = [prompt_text(t) for t in tasks[:''' + repr(N_LIVE) + r''']]

def top_logprobs(model, prompt, k=5):
    out = requests.post(BASE_URL + '/completions', timeout=600, json={
        'model': model, 'prompt': prompt, 'max_tokens': 1, 'temperature': 0, 'logprobs': k}).json()
    return out['choices'][0]['logprobs']['top_logprobs'][0]

def gap(a, b):
    return sum(abs(v - b.get(t, -30.0)) for t, v in a.items()) / len(a)

f4 = {'prompts': len(PROMPTS), 'drift': [], 'effect': []}
try:
    for p in PROMPTS:
        b1, b2, ad = top_logprobs(BASE_NAME, p), top_logprobs(BASE_NAME, p), top_logprobs('main_lora', p)
        f4['drift'].append(gap(b1, b2)); f4['effect'].append(gap(b1, ad))
    f4['median_drift'], f4['median_effect'] = st.median(f4['drift']), st.median(f4['effect'])
    f4['pass'] = bool(f4['median_effect'] >= ''' + repr(F4_MIN_EFFECT) + r''' and
                      f4['median_effect'] >= ''' + repr(F4_MIN_RATIO) + r''' * f4['median_drift'])
except Exception as e:
    f4['pass'] = False; f4['error'] = repr(e)[:1000]
R['F4'] = f4; save()
print('F3', f3['pass'], {k: f3.get(k) for k in ('adapter_served', 'compiler_ok', 'names_and_shapes_ok')})
print('F4', f4['pass'], {k: v for k, v in f4.items() if k not in ('drift', 'effect')})

# GATE: stop before the 30 tasks if the adapter is not served correctly or not live (saves the quota).
if not (f3['pass'] and f4['pass']):
    server.stop()
    raise RuntimeError('S1 gate failed (see s1_eval.json): not running practice30')
''')

RECORD = code(r'''
R['practice'] = {'tasks': len(df), 'gold_passes': int(df['gold_resolved'].sum()),
                 'solved_fair': int(df.loc[df['gold_resolved'], 'agent_resolved'].sum()),
                 'mean_seconds': round(float(df['seconds'].mean()), 1), 'vllm_seconds': round(VLLM_SECONDS)}
save(); print(R['practice'])
''')


def cells():
    out = baseline_cells(PRACTICE30, agent_files())
    src = [c['source'] if isinstance(c['source'], str) else ''.join(c['source']) for c in out]
    i_agent = next(i for i, s in enumerate(src) if 'AGENT_FILES = ' in s)
    i_vllm = next(i for i, s in enumerate(src) if 'VllmServer(VllmConfig(' in s)
    header = md(f'''
# S1 evaluation · E4B with the LoRA distilled from 31B, against S0 on practice30

Built from commit `{BUILD_COMMIT}` (uncommitted changes: {BUILD_DIRTY}).
Agent = S0 (plain E4B, thoughts kept) plus `adapter: main_lora`, the adapter from S1 full training.
Gates first: F3 (names and shapes vs the served E4B, validator and compiler, served by vLLM) and F4 (the adapter
changes the model's output). If either fails, the notebook stops before the tasks.
Locked predictions: P1 gains minus losses vs S0 ≥ +3; P2 no rise in schema or format errors.
''')
    out = (out[:i_agent + 1] + [md('## S1 · install the trained adapter, gate F3 (files)'), INSTALL, COMPILER]
           + out[i_agent + 1:i_vllm + 1] + [md('## S1 · gate F3 (served) and F4 (live)'), GATE] + out[i_vllm + 1:]
           + [RECORD])
    return [header] + out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write_notebook(cells(), OUT / 's1_eval.ipynb')
    meta = json.loads((REPO / 'notebooks' / 'practice30' / 'kernel-metadata.json').read_text(encoding='utf-8'))
    meta.update(id='karthickbalaje/gemma4-s1-eval', title='gemma4-s1-eval', code_file='s1_eval.ipynb',
                model_sources=[f'google/gemma-4/Other/{SERVED_E4B}/2'],
                kernel_sources=['karthickbalaje/gemma4-s1-full'])      # its output holds s1_full_adapter/
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
