"""Builds the L0 serving notebook (gates F3 serve, F4 live, F5 speed) for Kaggle.

Uses the adapter trained in L0 v3 (output of kernel gemma4-l0-train, attached as a kernel source) and the same
setup, vLLM start and evaluator as our practice runs (notebooks/build_notebooks.py), i.e. the scorer's code path.
The agent is E8 (current base) with main_lora replaced by the trained adapter.

    python training/build_l0_serve.py     ->  notebooks/l0_serve/{l0_serve.ipynb, kernel-metadata.json}

Plan entry: docs/superpowers/specs/2026-10-18-experiment-plan-design.md, "Main competition · L0 LoRA feasibility".
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'notebooks'))
from build_notebooks import (BUILD_COMMIT, BUILD_DIRTY, HARDWARE, RUN_SYNC, SETUP,  # noqa: E402
                             agent_cell, arm_files, code, md, write_notebook)

OUT = REPO / 'notebooks' / 'l0_serve'
F3_TASK = 'fastapi_14786'            # E8's quickest solve (53 s): one task to prove the agent runs with the adapter
N_LIVE, N_SPEED, SPEED_TOKENS = 20, 10, 256
# Concrete pass lines, written before the run (plan, L0 F4/F5):
F4_MIN_RATIO, F4_MIN_EFFECT = 10.0, 0.01   # median effect >= 10 x median drift, and >= 0.01 nats
F5_MIN_SPEED_RATIO = 0.90                  # trained-adapter decode speed >= 90% of the no-adapter speed
FORMAT_ERRORS = ('ToolNotFound', 'Validation', 'JSONDecode', 'Parse', 'UnknownTool')
LORA_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def cells():
    files = arm_files('e8')
    practice = json.loads((REPO / 'experiments' / 'practice30.json').read_text())
    return [
        md(f'''
# L0 · LoRA feasibility, gates F3 (serve), F4 (live), F5 (speed)

Built from commit `{BUILD_COMMIT}` (uncommitted agent/notebook changes: {BUILD_DIRTY}).
Adapter: the rank-16 / alpha-8 LoRA trained for 20 steps in L0 v3 (kernel `gemma4-l0-train`).
Plumbing only: no claim about solving tasks.
'''),
        SETUP,
        HARDWARE,
        code(r'''
OUT_JSON = RESULTS / 'l0_serve.json'
R = {'built_from_commit': ''' + repr(BUILD_COMMIT) + r'''}
def save():
    R['total_seconds'] = round(time.perf_counter() - T_START)
    OUT_JSON.write_text(json.dumps(R, indent=1, default=str))
save()
'''),
        md('## Agent = E8 (current base) with the trained adapter as main_lora'),
        agent_cell(files),
        code(r'''
import safetensors
from safetensors import safe_open

hits = [p.parent for p in Path('/kaggle/input').rglob('adapter_model.safetensors') if 'l0_adapter' in str(p)]
assert hits, 'trained adapter (l0_adapter/) not found under /kaggle/input'
TRAINED = sorted(hits)[0]
f3 = {'adapter_source': str(TRAINED)}
cfg = json.loads((TRAINED / 'adapter_config.json').read_text())
f3['config_as_trained'] = {k: cfg.get(k) for k in ('r', 'lora_alpha', 'target_modules', 'base_model_name_or_path',
                                                   'peft_type', 'task_type')}
# Packaging (F3 allows one fix): same form as the official placeholder adapters (list target_modules, served
# model name, inference mode) instead of the training run's regex and local path.
cfg['target_modules'] = ''' + repr(LORA_TARGETS) + r'''
cfg['base_model_name_or_path'] = 'google/gemma-4-31b-it-qat-w4a16-ct'
cfg['inference_mode'] = True
main = AGENT_DIR / 'adapters' / 'main_lora'
placeholder = AGENT_DIR / 'adapters' / 'placeholder_lora'     # today's shipped (empty) adapter, for F5 only
shutil.copytree(main, placeholder)
shutil.rmtree(main); main.mkdir()
shutil.copy(TRAINED / 'adapter_model.safetensors', main / 'adapter_model.safetensors')
(main / 'adapter_config.json').write_text(json.dumps(cfg, indent=1))
with safe_open(str(main / 'adapter_model.safetensors'), 'pt') as f:
    lora = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
f3['lora_tensors'] = len(lora)
f3['lora_examples'] = sorted(lora)[:2]
f3['size_mib'] = round((main / 'adapter_model.safetensors').stat().st_size / 2**20, 1)
R['F3'] = f3; save()
print(json.dumps(f3, indent=1))
'''),
        md('## F3 · module names and shapes against the served 4-bit model; the harness accepts the adapter'),
        code(r'''
from adk_submission import discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

MODEL_PATH = find_input('/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2',
                        '/kaggle/input/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2')
f3['served_files'] = sorted(str(p.relative_to(MODEL_PATH)) for p in MODEL_PATH.rglob('*') if p.is_file())[:40]
modules = {}
for k, shape in lora.items():                 # base_model.model.<module>.lora_A.weight
    mod = k.removeprefix('base_model.model.').rsplit('.lora_', 1)[0]
    modules.setdefault(mod, {})['A' if '.lora_A.' in k else 'B'] = shape
f3['lora_modules'] = len(modules)
missing, shape_checked, shape_bad = ['not checked'], 0, []
try:
    # Tensor names straight from the weight files (v1 assumed an index file the checkpoint does not have).
    idx = {}
    for wf in sorted(MODEL_PATH.rglob('*.safetensors')):
        with safe_open(str(wf), 'pt') as f:
            idx.update({k: wf for k in f.keys()})
    f3['served_tensors'] = len(idx)
    f3['served_examples'] = sorted(k for k in idx if 'layers.0.self_attn' in k)[:8]
    missing = sorted(m for m in modules if not any(s.startswith(m + '.') for s in idx))
    # Shapes: A is [r, in], B is [out, r]; compare with the served weight_shape tensors where the checkpoint has them.
    for m, ab in sorted(modules.items()):
        key = m + '.weight_shape'
        if key in idx:
            with safe_open(str(idx[key]), 'pt') as f:
                out_in = tuple(int(x) for x in f.get_tensor(key).tolist())
            shape_checked += 1
            if (ab['B'][0], ab['A'][1]) != out_in:
                shape_bad.append((m, ab, out_in))
except Exception as e:                        # record and go on: the vLLM, F4 and F5 checks must still run
    f3['names_error'] = repr(e)[:1000]
f3.update(modules_missing_in_served=missing[:10], n_missing=len(missing),
          shapes_checked=shape_checked, shapes_bad=shape_bad[:10])
adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
adapter_map = getattr(adapters, 'adapters', None) or {}
f3['discovered'] = {n: {'rank': getattr(i, 'rank', None), 'format': getattr(i, 'format', None)}
                    for n, i in adapter_map.items()}
f3['names_and_shapes_ok'] = (not missing and not shape_bad and shape_checked > 0
                             and f3['discovered'].get('main_lora', {}).get('rank') == 16)
save(); print(json.dumps({k: f3[k] for k in ('lora_modules', 'n_missing', 'modules_missing_in_served',
                                             'shapes_checked', 'shapes_bad', 'discovered', 'names_and_shapes_ok')}, indent=1))
'''),
        code(r'''
# The competition's own validator and compiler on the real folder (as tools/check_submission.py does offline).
from adk_submission import compile_submission
from adk_submission.discovery import discover_declared_models, validate_directory
from adk_submission.registry import ModelRegistry
from google.adk.models.lite_llm import LiteLlm
from swegemma.config import build_submission_limits
from swegemma.harness.agent_runner import resolve_swegemma_adapter
limits, gen_constraints = build_submission_limits()
try:
    validate_directory(AGENT_DIR, limits)
    reg = ModelRegistry(); reg.register('gemma-4-31b-it-qat-w4a16-ct', LiteLlm(model='openai/x', api_base='http://127.0.0.1:1/v1'))
    stub = lambda n: (lambda arg='': {})
    names = ['run_command', 'read_file', 'write_file', 'edit_file', 'submit_patch', 'get_status']
    tools = {}
    for n in names:
        fn = stub(n); fn.__name__ = n; tools[n] = fn
    compile_submission(AGENT_DIR, tools, reg, limits=limits, generation_constraints=gen_constraints,
                       adapter_manifest=adapters,
                       adapter_resolver_fn=lambda base, info: resolve_swegemma_adapter(base, info, reg))
    f3['compiler_ok'] = True
except Exception as e:
    f3['compiler_ok'] = False; f3['compiler_error'] = repr(e)[:1000]
save(); print('compiler ok:', f3['compiler_ok'], f3.get('compiler_error', ''))
'''),
        md('## F3 · start vLLM exactly as the scorer does, with the adapters'),
        code(r'''
import litellm
import torch
from adk_submission import VllmConfig, VllmServer
litellm.drop_params = True
ranks = [r for info in adapter_map.values() if (r := getattr(info, 'rank', None))]
t_vllm = time.perf_counter()
try:
    server = VllmServer(VllmConfig(
        model=str(MODEL_PATH), port=8000, host='127.0.0.1',
        tool_call_parser='gemma4', reasoning_parser='gemma4', max_model_len=32768,
        dtype='bfloat16', gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
        enable_lora=True, max_loras=max(1, len(adapter_map)), max_lora_rank=max(ranks) if ranks else 128,
        scheduler_reserve_full_isl=False, tensor_parallel_size=4, startup_timeout=60 * 20,
    ), adapter_manifest=adapters)
    server.start()
    f3['vllm_started'] = True
except Exception as e:
    f3['vllm_started'] = False; f3['vllm_error'] = repr(e)[:2000]
f3['vllm_seconds'] = round(time.perf_counter() - t_vllm)
save()
assert f3['vllm_started'], f3.get('vllm_error')
import requests
BASE_URL = 'http://127.0.0.1:8000/v1'
served_names = [m['id'] for m in requests.get(BASE_URL + '/models', timeout=30).json()['data']]
f3['served_models'] = served_names
BASE_NAME = next(n for n in served_names if n not in adapter_map)
f3['adapter_served'] = 'main_lora' in served_names
save(); print(served_names, '| base =', BASE_NAME)
'''),
        md('## F3 · the E8 agent runs one practice task with the trained adapter'),
        code(r'''
import yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig
from swegemma.evaluate import Evaluator
from swegemma.models import load_tasks

models = server.create_model_registry(aliases=['gemma-4-31b-it-qat-w4a16-ct'], model_prefix='openai/',
                                      api_key=os.environ.get('LOCAL_API_KEY', 'EMPTY'))
ev = yaml.safe_load((AGENT_DIR / 'eval_config.yaml').read_text())['evaluation']
eval_config = EvalConfig(
    tasks_path=DATA_DIR / 'tasks.jsonl', snapshots_dir=DATA_DIR / 'snapshots',
    results_dir=RESULTS, submission_dir=AGENT_DIR, models=models, sandbox='subprocess',
    timeout_seconds=int(ev['timeout_seconds']), verification_timeout_seconds=300,
    max_time_minutes=float(ev['max_time_minutes']), max_tool_calls=int(ev['max_tool_calls']),
    max_turns=None, limits=limits, generation_constraints=gen_constraints, adapter_manifest=adapters,
    context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
    events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
                                                    token_threshold=14336, event_retention_size=5),
    graph_dir=str(DATA_DIR / 'graphs'), embeddings_dir=str(DATA_DIR / 'embeddings'),
    wheels_dir=DATA_DIR / 'wheels', verbose=False,
)
evaluator = Evaluator(eval_config)
'''),
        RUN_SYNC,
        code(r'''
task = {t.instance_id: t for t in load_tasks(DATA_DIR / 'tasks.jsonl')}[''' + repr(F3_TASK) + r''']
t0 = time.perf_counter()
try:
    r = run_sync(evaluator.evaluate_task, task=task, task_index=1, total_tasks=1)
    trace = json.loads(Path(r.trace_json_path).read_text()) if r.trace_json_path else {'steps': []}
    obs = [json.dumps(s.get('observation') or '') for s in trace['steps'] if s.get('source') == 'agent']
    err_types = [t for o in obs for t in __import__('re').findall(r'error_type\W+([A-Za-z]+)', o)]
    f3['task'] = {'id': task.instance_id, 'resolved': bool(r.resolved), 'seconds': round(time.perf_counter() - t0, 1),
                  'tool_calls': r.tool_calls, 'llm_calls': getattr(r, 'total_llm_calls', None),
                  'error': (r.error or '')[:300], 'tool_error_types': err_types,
                  'patch_lines': len((r.agent_patch or '').splitlines())}
except Exception as e:                        # record and go on to F4/F5
    err_types = []
    f3['task'] = {'id': task.instance_id, 'llm_calls': 0, 'error': 'Traceback ' + repr(e)[:500]}
f3['task_ok'] = (bool(f3['task']['llm_calls']) and not any(any(k in t for k in ''' + repr(FORMAT_ERRORS) + r''')
                                                           for t in err_types)
                 and 'Traceback' not in f3['task']['error'])
f3['pass'] = bool(f3['names_and_shapes_ok'] and f3['compiler_ok'] and f3['vllm_started'] and f3['adapter_served']
                  and f3['task_ok'])
save(); print(json.dumps(f3['task'], indent=1), '\nF3 pass:', f3['pass'])
'''),
        md('## F4 · is the adapter live? Next-token log-probabilities, adapter vs two no-adapter runs'),
        code(r'''
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(MODEL_PATH))
PRACTICE = ''' + repr(practice) + r'''
alltasks = {t.instance_id: t for t in load_tasks(DATA_DIR / 'tasks.jsonl')}
def prompt_text(tid):
    msg = [{'role': 'user', 'content': 'Find the file and function that cause this bug:\n\n'
                                       + alltasks[tid].problem_statement[:6000]}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
PROMPTS = [prompt_text(t) for t in PRACTICE[:''' + repr(N_LIVE) + r''']]

def top_logprobs(model, prompt, k=5):
    out = requests.post(BASE_URL + '/completions', timeout=600, json={
        'model': model, 'prompt': prompt, 'max_tokens': 1, 'temperature': 0, 'logprobs': k}).json()
    return out['choices'][0]['logprobs']['top_logprobs'][0]

def gap(a, b):
    # Mean absolute log-prob difference over the first run's top-5 next tokens (missing -> -30, i.e. ~0 prob).
    return sum(abs(v - b.get(t, -30.0)) for t, v in a.items()) / len(a)

f4 = {'prompts': len(PROMPTS), 'drift': [], 'effect': []}
for p in PROMPTS:
    b1, b2, ad = top_logprobs(BASE_NAME, p), top_logprobs(BASE_NAME, p), top_logprobs('main_lora', p)
    f4['drift'].append(gap(b1, b2)); f4['effect'].append(gap(b1, ad))
import statistics as st
f4['median_drift'], f4['median_effect'] = st.median(f4['drift']), st.median(f4['effect'])
f4['pass'] = bool(f4['median_effect'] >= ''' + repr(F4_MIN_EFFECT) + r''' and
                  f4['median_effect'] >= ''' + repr(F4_MIN_RATIO) + r''' * f4['median_drift'])
R['F4'] = f4; save()
print({k: v for k, v in f4.items() if k not in ('drift', 'effect')})
'''),
        md('## F5 · decode speed: trained adapter vs no adapter vs today\'s placeholder (same prompts, alternating order)'),
        code(r'''
def decode_speed(model, prompt):
    t = time.perf_counter()
    out = requests.post(BASE_URL + '/completions', timeout=600, json={
        'model': model, 'prompt': prompt, 'max_tokens': ''' + repr(SPEED_TOKENS) + r''', 'temperature': 0,
        'ignore_eos': True}).json()
    n = out['usage']['completion_tokens']
    return n / (time.perf_counter() - t)

for name in (BASE_NAME, 'main_lora', 'placeholder_lora'):     # warm-up, not timed
    decode_speed(name, PROMPTS[0])
f5 = {'tokens_per_request': ''' + repr(SPEED_TOKENS) + r''', 'speeds': {BASE_NAME: [], 'main_lora': [], 'placeholder_lora': []}}
for i, p in enumerate(PROMPTS[:''' + repr(N_SPEED) + r''']):
    order = [BASE_NAME, 'main_lora', 'placeholder_lora']
    for name in (order if i % 2 == 0 else order[::-1]):
        f5['speeds'][name].append(decode_speed(name, p))
    R['F5'] = f5; save()
mean = {n: sum(v) / len(v) for n, v in f5['speeds'].items()}
f5['mean_tok_s'] = mean
f5['ratio_trained_vs_base'] = mean['main_lora'] / mean[BASE_NAME]
f5['ratio_trained_vs_placeholder'] = mean['main_lora'] / mean['placeholder_lora']
f5['ratio_placeholder_vs_base'] = mean['placeholder_lora'] / mean[BASE_NAME]
f5['pass'] = bool(f5['ratio_trained_vs_base'] >= ''' + repr(F5_MIN_SPEED_RATIO) + r''')
R['F5'] = f5; save()
print({k: v for k, v in f5.items() if k != 'speeds'})
print('F3', R['F3']['pass'], '| F4', R['F4']['pass'], '| F5', f5['pass'])
server.stop() if hasattr(server, 'stop') else None
'''),
    ]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write_notebook(cells(), OUT / 'l0_serve.ipynb')
    meta = json.loads((REPO / 'notebooks' / 'e8' / 'kernel-metadata.json').read_text(encoding='utf-8'))
    meta.update(id='karthickbalaje/gemma4-l0-serve', title='gemma4-l0-serve', code_file='l0_serve.ipynb',
                kernel_sources=['karthickbalaje/gemma4-l0-train'])     # its output holds l0_adapter/
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
