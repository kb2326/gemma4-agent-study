"""Builds the S1 notebook (gates S1-F0, F1, F2): an E4B LoRA trained on Gemma-31B's successful runs.

  python training/build_s1_notebook.py      -> notebooks/s1_train/{s1_train.ipynb, kernel-metadata.json}

Derived from the L0 notebook (training/build_l0_notebook.py), keeping its proven fixes (12k cap, shortest-first,
save after every turn, memory-saver checks, cleanup outside except). Plan entry: "S1 E4B LoRA".
What the notebook does, in order:
  1. installs the competition wheelhouse plus peft (offline, private wheels dataset);
  2. loads the 103 native Gemma-31B runs from the public kit and re-checks task overlap;
  3. S1-F0: compares the 31B and E4B tokenizers by hash, records the chat-template diff, checks that re-rendering
     with 31B's own template reproduces the stored prompts, then re-renders every turn with E4B's served template
     and tokenizer (owner decision 2026-11-14), and selects clean turns;
  4. F1: loads E4B's trainable twin in 4-bit NF4 across 4 x L4; F2: 20 steps, gradient and probe checks, timing;
  5. saves the adapter and a JSON with every gate number.
No solving is measured here.
"""

import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = REPO / 'notebooks' / 's1_train'

SEED = 20261114
STEPS, ACCUM = 20, 4                      # gate F2: 20 optimiser steps
MAX_LEN = 12288                           # F2 retry (locked rule: one retry with sequences <= 12k); v2 used 16,384
STOP_AFTER_OOMS = 4                       # retry runs shortest-first: this many OOMs in a row = breaking length found
RANK, ALPHA, LR = 16, 8, 1e-4             # scale alpha / r = 0.5
EPOCH_LIMIT_H = 9.0                       # gate F2: one pass over all clean turns must fit one 12 h session
TRAIN_WALL_LIMIT_S = 3.5 * 3600           # stop training early rather than burn quota; project from what ran
BASE = 'gemma-4-e4b-it-qat-q4_0-unquantized'          # E4B's trainable twin (bf16 QAT release)
SERVED_E4B = 'gemma-4-e4b-it-qat-w4a16-ct'           # the model E4B agents are served as (target template)
SERVED_31B = 'gemma-4-31b-it-qat-w4a16-ct'           # the model the kit's runs came from (source tokenizer)
F0_FIDELITY_MIN = 0.95                               # re-rendering with 31B's template must reproduce >= 95%


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n')}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': text.strip('\n')}


def commit():
    run = lambda *a: subprocess.run(['git', *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return run('rev-parse', 'HEAD'), bool(run('status', '--porcelain', '--', 'training'))


def cells():
    lib = (HERE / 'l0_lib.py').read_text(encoding='utf-8')
    s1lib = (HERE / 's1_lib.py').read_text(encoding='utf-8')
    eval_ids = sorted(set(json.loads((REPO / 'experiments' / 'practice30.json').read_text()))
                      | set(json.loads((REPO / 'experiments' / 'heldout41.json').read_text())))
    head, dirty = commit()
    return [
        md(f'''
# S1 · E4B LoRA from Gemma-31B's successful runs: gates F0 (format), F1 (load), F2 (train)

Built from commit `{head}` (uncommitted changes in training/: {dirty}). Plan entry "S1 E4B LoRA".
Plumbing only: it makes no claim about solving tasks.
'''),
        code(r'''
import glob, json, os, subprocess, sys, time
from pathlib import Path
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # less fragmentation after OOMs
T0 = time.time()
OUT_JSON = Path('/kaggle/working/s1_f0f1f2.json')
def save():
    # Called after every unit of work, so a crash can never erase the evidence (v2 lost it).
    RESULT['total_seconds'] = round(time.time() - T0)
    OUT_JSON.write_text(json.dumps(RESULT, indent=1, default=str))
RESULT = {'built_from_commit': ''' + repr(head) + r''', 'uncommitted_training_changes': ''' + repr(dirty) + r'''}

def find_input(*cands):
    for c in cands:
        if Path(c).exists():
            return Path(c)
    raise FileNotFoundError(cands)

def find_dir_with(root, name, must_contain):
    hits = [p.parent for p in Path(root).rglob(name) if must_contain in str(p)]
    if not hits:
        raise FileNotFoundError(f'{name} containing {must_contain!r} under {root}')
    return sorted(hits)[0]

# 1. Same ML stack as the scorer: install the competition wheelhouse offline (as our practice notebooks do).
WHEELHOUSE = find_input('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse',
                        '/kaggle/input/gemma-4-developer-agent-wheelhouse')
tmp = Path('/tmp/wheelhouse'); tmp.mkdir(exist_ok=True)
for w in WHEELHOUSE.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmp / name).exists():
        os.symlink(w, tmp / name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall',
                *sorted(map(str, tmp.glob('*.whl')))], check=True)
# peft is not in the wheelhouse (only training needs it). 4 x L4 with the competition attached forbids internet,
# so peft 0.19.1 and accelerate 1.13.0 come from our private dataset of the two public wheels.
TRAIN_WHEELS = find_input('/kaggle/input/datasets/karthickbalaje/gemma4-train-wheels',
                          '/kaggle/input/gemma4-train-wheels')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--no-index',
                *sorted(map(str, TRAIN_WHEELS.glob('*.whl')))], check=True)

import importlib.metadata as md_
RESULT['versions'] = {p: md_.version(p) for p in ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate')}
RESULT['gpus'] = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                                capture_output=True, text=True).stdout.strip().splitlines()
print(json.dumps(RESULT, indent=1))
# The plan's compute estimate assumes 4 x L4 (24 GB each); stop at once on any other machine.
assert len(RESULT['gpus']) == 4 and all('L4' in g for g in RESULT['gpus']), RESULT['gpus']
'''),
        md('## Helpers (training/l0_lib.py and training/s1_lib.py, embedded verbatim and unit-tested in the repo)'),
        code(lib),
        code(s1lib),
        md('## Data: 103 native Gemma 31B runs from the public kit (CC BY 4.0, dmitriigluzdov)'),
        code(r'''
KIT = find_dir_with('/kaggle/input', 'lora_native_resolved.jsonl', 'lora-verification-kit')
episodes = [json.loads(l) for l in open(KIT / 'lora_native_resolved.jsonl', encoding='utf-8')]
EVAL_TASK_IDS = ''' + repr(eval_ids) + r'''
overlap = task_overlap(episodes, EVAL_TASK_IDS)
assert not overlap, f'training tasks overlap our evaluation tasks: {overlap}'
save()
'''),
        md('## S1-F0 · same tokenizer? template difference? re-render every turn in E4B\'s format'),
        code(r'''
import random
from transformers import AutoTokenizer
SRC_DIR = find_dir_with('/kaggle/input', 'tokenizer.json', ''' + repr(SERVED_31B) + r''')
DST_DIR = find_dir_with('/kaggle/input', 'tokenizer.json', ''' + repr(SERVED_E4B) + r''')
TWIN_DIR = find_dir_with('/kaggle/input', 'tokenizer.json', ''' + repr(BASE) + r''')
f0 = {'tokenizer_sha256': {n: sha256_file(d / 'tokenizer.json') for n, d in
                           (('31b', SRC_DIR), ('e4b_served', DST_DIR), ('e4b_twin', TWIN_DIR))}}
f0['tokenizer_identical'] = len(set(f0['tokenizer_sha256'].values())) == 1
tmpl = {n: (d / 'chat_template.jinja').read_text(encoding='utf-8') for n, d in
        (('31b', SRC_DIR), ('e4b_served', DST_DIR), ('e4b_twin', TWIN_DIR))}
f0['template_diff_31b_vs_e4b'] = template_diff(tmpl['31b'], tmpl['e4b_served'])
f0['template_twin_equals_served'] = tmpl['e4b_twin'] == tmpl['e4b_served']
Path('/kaggle/working/s1_template_diff.txt').write_text(f0['template_diff_31b_vs_e4b'], encoding='utf-8')
src_tok = AutoTokenizer.from_pretrained(str(SRC_DIR))
dst_tok = AutoTokenizer.from_pretrained(str(DST_DIR))
all_turns = [t for ep in episodes for t in ep['sft_examples']]
probe_turns = random.Random(''' + repr(SEED) + r''').sample(all_turns, min(100, len(all_turns)))
try:
    f0['fidelity_31b'] = fidelity(src_tok, probe_turns)   # does re-rendering reproduce what was served?
except Exception as e:                                  # record and go on to the decision below
    f0['fidelity_31b'] = {'error': repr(e)[:1000]}
fid = f0['fidelity_31b']
f0['rerender_trusted'] = bool(fid.get('turns')) and (
    fid['prefix_text_equal'] / fid['turns'] >= ''' + repr(F0_FIDELITY_MIN) + r''')
# F0 amendment (owner, 2026-11-14, after v1 stopped here): the stored IDs are exactly what was served. If the
# tokenizers are byte-identical and both templates render every sampled request identically, the stored IDs are
# also E4B's serving format, so they are used as they are. Re-rendering stays the fallback only when shown faithful.
try:
    f0['templates_agree_on_data'] = templates_agree(src_tok, dst_tok, probe_turns)
except Exception as e:
    f0['templates_agree_on_data'] = {'error': repr(e)[:1000]}
agr = f0['templates_agree_on_data']
f0['all_requests_thinking_on'] = all((t['request'].get('chat_template_kwargs') or {}).get('enable_thinking')
                                     for t in all_turns)
if f0['tokenizer_identical'] and agr.get('turns') and agr['agree'] == agr['turns']:
    f0['token_ids'] = 'stored 31B IDs (tokenizers identical; templates agree on every sampled request)'
elif f0['rerender_trusted']:
    for ep in episodes:
        ep['sft_examples'] = rerender_all(dst_tok, ep['sft_examples'])
    f0['token_ids'] = 're-rendered with the served E4B template'
else:
    f0['token_ids'] = 'none: re-rendering not shown faithful and the formats differ'
f0['pass'] = f0['tokenizer_identical'] and f0['token_ids'] != 'none: re-rendering not shown faithful and the formats differ'
RESULT['F0'] = f0; save()
print(json.dumps({k: v for k, v in f0.items() if k != 'template_diff_31b_vs_e4b'}, indent=1))
print(f0['template_diff_31b_vs_e4b'][:3000] or '(templates identical)')
assert f0['pass'], 'S1-F0 failed: see RESULT["F0"] and s1_template_diff.txt'

kept, dropped = select_turns(episodes, ''' + repr(MAX_LEN) + r''')
lengths = [len(t['prompt_token_ids']) + len(t['completion_token_ids']) for t in kept]
RESULT['data'] = {'episodes': len(episodes), 'kept_turns': len(kept), 'dropped': dropped,
                  'tokens_per_epoch': sum(lengths), 'max_len': max(lengths), 'eval_overlap': overlap}
print(RESULT['data'])
save()
'''),
        md('## F1 · load E4B\'s trainable twin in 4-bit (QLoRA)'),
        code(r'''
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

BASE_DIR = find_dir_with('/kaggle/input', 'config.json', ''' + repr(BASE) + r''')
cfg = json.loads((BASE_DIR / 'config.json').read_text())
text_cfg = cfg.get('text_config', cfg)
RESULT['base'] = {'path': str(BASE_DIR), 'architectures': cfg.get('architectures'),
                  **{k: text_cfg.get(k) for k in ('num_hidden_layers', 'hidden_size', 'intermediate_size',
                                                  'num_attention_heads', 'num_key_value_heads', 'head_dim',
                                                  'vocab_size', 'sliding_window')},
                  'text_config_scalars': {k: v for k, v in text_cfg.items() if not isinstance(v, (list, dict))}}
print(RESULT['base'])

t = time.time()
f1 = {'pass': False}
try:
    model = AutoModelForCausalLM.from_pretrained(
        BASE_DIR,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
        dtype=torch.bfloat16, attn_implementation='sdpa', device_map='balanced',
        max_memory={i: '21GiB' for i in range(torch.cuda.device_count())})
    model.config.use_cache = False
    f1['pass'] = True
except Exception as e:                       # record the failure instead of crashing: it is a gate result
    f1['error'] = repr(e)[:2000]
f1['load_seconds'] = round(time.time() - t)
f1['gpu_mem_gib'] = [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]
if f1['pass']:
    f1['model_class'] = type(model).__name__
    f1['q_proj_names'] = [n for n, _ in model.named_modules() if n.endswith('self_attn.q_proj')][:2]
RESULT['F1'] = f1
save()
print(json.dumps(f1, indent=1))
assert f1['pass'], 'F1 failed: see RESULT["F1"]'
'''),
        md('## F2 · attach LoRA and train 20 steps'),
        code(r'''
import gc
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
import bitsandbytes as bnb

model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.enable_input_require_grads()
# Language model only (the checkpoint also has a vision tower); attention and MLP projections.
lcfg = LoraConfig(r=''' + repr(RANK) + r''', lora_alpha=''' + repr(ALPHA) + r''', lora_dropout=0.0, bias='none',
                  task_type='CAUSAL_LM',
                  target_modules=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)')
model = get_peft_model(model, lcfg)
trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
RESULT['lora'] = {'r': lcfg.r, 'alpha': lcfg.lora_alpha, 'scale': lcfg.lora_alpha / lcfg.r,
                  'trainable_params': sum(p.numel() for _, p in trainable),
                  'lora_modules': sum(1 for n, _ in model.named_modules() if n.endswith('.lora_A'))}
print(RESULT['lora'])
assert all('lora_' in n for n, _ in trainable), 'something other than LoRA weights is trainable'

# Are the memory savers really on? (v2 hypothesis: one of them was not.)
ck = [n for n, m in model.named_modules() if getattr(m, 'gradient_checkpointing', False)]
RESULT['memory_savers'] = {
    'is_gradient_checkpointing': bool(getattr(model, 'is_gradient_checkpointing', False)),
    'modules_with_checkpointing': len(ck), 'checkpointing_examples': ck[:5],
    'attn_implementation': getattr(model.config, '_attn_implementation', None),
    'text_attn_implementation': getattr(getattr(model.config, 'text_config', None), '_attn_implementation', None),
    'sdp_flash_enabled': torch.backends.cuda.flash_sdp_enabled(),
    'sdp_mem_efficient_enabled': torch.backends.cuda.mem_efficient_sdp_enabled(),
    'sdp_math_enabled': torch.backends.cuda.math_sdp_enabled(),
    'alloc_conf': os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}
print(json.dumps(RESULT['memory_savers'], indent=1))
save()

NGPU = torch.cuda.device_count()
def peak_gib():
    return [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(NGPU)]
def reset_peaks():
    for i in range(NGPU):
        torch.cuda.reset_peak_memory_stats(i)
def free():
    model.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()

first_device = next(model.parameters()).device
def turn_loss(t):
    ids, keep, targets = completion_targets(t)
    out = model(input_ids=torch.tensor([ids], device=first_device), logits_to_keep=keep, use_cache=False)
    logits = out.logits[0, :len(targets)].float()
    return F.cross_entropy(logits, torch.tensor(targets, device=logits.device))

tlen = lambda t: len(t['prompt_token_ids']) + len(t['completion_token_ids'])
sample = stratified_sample(kept, ''' + repr(STEPS * ACCUM) + r''', seed=''' + repr(SEED) + r''')
order = sorted(sample, key=tlen)              # shortest first: find the length where memory breaks
probe = order[::len(order) // 8][:8]          # 8 fixed turns spread over the lengths

def probe_losses():
    # Per-turn losses with gradients off; None where a turn runs out of memory.
    model.eval(); v = []
    with torch.no_grad():
        for t in probe:
            try:
                v.append(turn_loss(t).item())
            except torch.cuda.OutOfMemoryError:
                v.append(None)
            free()
    model.train()
    return v

f2 = {'probe_lengths': [tlen(t) for t in probe], 'probe_before': probe_losses(),
      'turns': [], 'step_losses': [], 'oom': []}
RESULT['F2'] = f2; save()
opt = bnb.optim.PagedAdamW8bit([p for _, p in trainable], lr=''' + repr(LR) + r''', weight_decay=0.0)
grad_check = None
t_train = time.time()
oom_streak = 0
for step in range(''' + repr(STEPS) + r'''):
    if time.time() - t_train > ''' + repr(TRAIN_WALL_LIMIT_S) + r''':
        f2['stopped_early'] = f'wall-clock limit at step {step}'
        break
    if oom_streak >= ''' + repr(STOP_AFTER_OOMS) + r''':
        f2['stopped_early'] = f'{oom_streak} OOMs in a row at step {step} (shortest-first: breaking length found)'
        break
    losses = []
    for t in order[step * ''' + repr(ACCUM) + r''':(step + 1) * ''' + repr(ACCUM) + r''']:
        n = tlen(t)
        reset_peaks(); torch.cuda.synchronize(); s = time.time(); oomed = False
        try:
            loss = turn_loss(t)
            (loss / ''' + repr(ACCUM) + r''').backward()
            torch.cuda.synchronize()
            f2['turns'].append({'len': n, 'seconds': round(time.time() - s, 2), 'loss': loss.item(),
                                'peak_gib': peak_gib()})
            losses.append(loss.item()); oom_streak = 0
            del loss
        except torch.cuda.OutOfMemoryError as e:
            f2['oom'].append({'len': n, 'seconds': round(time.time() - s, 2), 'peak_gib': peak_gib(),
                              'error': str(e)[:300]})
            oom_streak += 1; oomed = True
        if oomed:
            free()                            # after the except block, so the error no longer pins GPU memory
        save()
    if losses and grad_check is None:
        g = [(n, p.grad) for n, p in trainable]
        grad_check = {'lora_with_grad': sum(x is not None for _, x in g),
                      'lora_nonzero_grad': sum(x is not None and bool(x.abs().sum() > 0) for _, x in g),
                      'all_finite': all(x is None or bool(torch.isfinite(x).all()) for _, x in g),
                      'base_params_with_grad': sum(1 for n, p in model.named_parameters()
                                                   if not p.requires_grad and p.grad is not None)}
        print('gradient check', grad_check)
    if losses:
        opt.step()
    opt.zero_grad(set_to_none=True)
    f2['step_losses'].append(sum(losses) / len(losses) if losses else None)
    last = order[min(len(order), (step + 1) * ''' + repr(ACCUM) + r''') - 1]
    print(f'step {step + 1}: TRAINED {len(losses)} of ''' + repr(ACCUM) + r''' turns, mean loss {f2["step_losses"][-1]}, '
          f'longest so far {tlen(last)}, OOM so far {len(f2["oom"])}, elapsed {time.time() - t_train:.0f}s', flush=True)
    save()

f2['grad_check'] = grad_check
f2['probe_after'] = probe_losses()
f2['train_seconds'] = round(time.time() - t_train)
save()
'''),
        md('## F2 · projection and verdict'),
        code(r'''
timed = f2['turns'][1:]                      # the first turn includes one-off warm-up
if len(timed) >= 2:
    model_ab = fit_time_model([x['len'] for x in timed], [x['seconds'] for x in timed])
    f2['time_model_seconds'] = {'a': model_ab[0], 'b_per_token': model_ab[1]}
    f2['epoch_hours_projected'] = round(epoch_hours(model_ab, lengths), 2)
    f2['timed_length_range'] = [min(x['len'] for x in timed), max(x['len'] for x in timed)]
else:
    f2['epoch_hours_projected'] = None       # too few trained turns to project anything
pairs = [(a, b) for a, b in zip(f2['probe_before'], f2['probe_after']) if a is not None and b is not None]
f2['probe_pairs'] = len(pairs)
losses = [x['loss'] for x in f2['turns']]
f2['checks'] = {
    'no_oom': not f2['oom'],
    'loss_finite': all(map(lambda v: v == v and abs(v) != float('inf'), losses)) and bool(losses),
    'probe_loss_fell': bool(pairs) and sum(b for _, b in pairs) < sum(a for a, _ in pairs),
    'grads_only_in_lora_and_nonzero': bool(grad_check) and grad_check['base_params_with_grad'] == 0
                                      and grad_check['lora_nonzero_grad'] > 0 and grad_check['all_finite'],
    'epoch_fits': f2['epoch_hours_projected'] is not None and f2['epoch_hours_projected'] <= ''' + repr(EPOCH_LIMIT_H) + r''',
}
f2['pass'] = all(f2['checks'].values())
RESULT['F2'] = f2
print(json.dumps({k: v for k, v in f2.items() if k != 'turns'}, indent=1))

out = Path('/kaggle/working/s1_adapter')
model.save_pretrained(out)
RESULT['adapter_files'] = sorted(p.name for p in out.iterdir())
from safetensors import safe_open
with safe_open(str(out / 'adapter_model.safetensors'), 'pt') as f:
    keys = list(f.keys())
RESULT['adapter_tensors'] = {'count': len(keys), 'examples': keys[:4]}
save()
print('F1', RESULT['F1']['pass'], '| F2', f2['pass'], '| saved', RESULT['adapter_files'])
'''),
    ]


def main():
    nb = {'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 4, 'cells': cells()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 's1_train.ipynb').write_text(json.dumps(nb, indent=1), encoding='utf-8')
    meta = json.loads((REPO / 'notebooks' / 'e7_b' / 'kernel-metadata.json').read_text(encoding='utf-8'))
    meta.update(id='karthickbalaje/gemma4-s1-train', title='gemma4-s1-train', code_file='s1_train.ipynb',
                enable_internet=False,                     # Kaggle: no internet with 4 x L4 + competition
                dataset_sources=['metric/gemma-4-developer-agent-wheelhouse', 'karthickbalaje/gemma4-train-wheels',
                                 'dmitriigluzdov/gemma-4-serving-and-lora-verification-kit'],
                competition_sources=['gemma-4-developer-agent'],  # 4 x L4 comes with the competition (v1 got 2 x T4 without it)
                model_sources=[f'google/gemma-4/Transformers/{BASE}/2',      # trainable twin (version 2 exists)
                               f'google/gemma-4/Other/{SERVED_E4B}/2',       # served E4B: target template
                               f'google/gemma-4/Other/{SERVED_31B}/2'])      # served 31B: source tokenizer
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
