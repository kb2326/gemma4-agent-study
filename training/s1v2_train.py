"""S1v2 LoRA training (one GPU, bf16). Runs on the rented Jarvislabs A100; the pure parts are tested on CPU.

Usage:
  python s1v2_train.py --data train.jsonl --base <model dir> --alpha 32 --out out_a
  python s1v2_train.py --data train.jsonl --alpha 32 --dry-run        (no GPU: counts only)

Settings are Google's recipe (gemma-trainer skill, gemma.ai QLoRA guide) as locked in
docs/superpowers/specs/2026-11-15-s1v2-lora-design.md 6.2: rank 16, alpha 32 or 16, dropout 0.05, lr 2e-4
constant after a short warmup, 3 epochs, 4 sequences per optimizer step, adapters saved after every epoch.
The data is already tokenized with labels (build_s1v2_data.py), so nothing is re-templated here. Loss is computed
only at labelled positions: Gemma's vocabulary is 262k, so full logits for a 16k sequence would not fit.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

RANK, DROPOUT, LR, EPOCHS, ACCUM, WARMUP, SEED, MAX_LEN = 16, 0.05, 2e-4, 3, 4, 3, 20261115, 16384
TARGET_MODULES = r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'   # as S1
# transformers 5.20 refuses sdpa for Gemma 4's audio tower, so attention is set per sub-model: the language model
# (the only part trained) keeps sdpa; audio and vision, never used here, take eager (checked on the A100).
ATTN = {'text_config': 'sdpa', 'vision_config': 'eager', 'audio_config': 'eager'}


def lora_settings(alpha):
    return {'r': RANK, 'lora_alpha': alpha, 'lora_dropout': DROPOUT, 'bias': 'none', 'task_type': 'CAUSAL_LM',
            'target_modules': TARGET_MODULES}


def load_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    for r in rows:
        assert len(r['input_ids']) == len(r['labels']) <= MAX_LEN, r['run']
    return rows


def targets(row):
    """Positions whose logits predict a labelled token, and those tokens (position p predicts token p+1)."""
    ids, lab = row['input_ids'], row['labels']
    idx = [p for p in range(len(ids) - 1) if lab[p + 1] != -100]
    return idx, [ids[p + 1] for p in idx]


def lr_at(step, warmup=WARMUP):
    return LR * min(1.0, (step + 1) / warmup)


def plan(rows):
    return {'sequences': len(rows), 'tokens': sum(len(r['input_ids']) for r in rows),
            'labelled_tokens': sum(sum(l != -100 for l in r['labels']) for r in rows),
            'max_len': max(len(r['input_ids']) for r in rows),
            'optimizer_steps': math.ceil(len(rows) * EPOCHS / ACCUM)}


def train(rows, base, alpha, out):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(SEED)
    out.mkdir(parents=True, exist_ok=True)
    log = {'settings': {**lora_settings(alpha), 'lr': LR, 'epochs': EPOCHS, 'accum': ACCUM, 'warmup': WARMUP,
                        'seed': SEED, 'base': str(base)}, 'plan': plan(rows), 'steps': [], 'epochs': []}
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation=ATTN,
                                                 device_map='cuda')
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(**lora_settings(alpha)))
    log['lora_modules'] = sum(1 for n, _ in model.named_modules() if n.endswith('.lora_A'))
    log['trainable_params'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(json.dumps({'lora_modules': log['lora_modules'], 'trainable_params': log['trainable_params'],
                      'load_seconds': round(time.time() - t0)}), flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    dev = next(model.parameters()).device
    order, step, pending, acc_loss, acc_n = list(range(len(rows))), 0, 0, 0.0, 0
    for epoch in range(1, EPOCHS + 1):
        random.Random(SEED + epoch).shuffle(order)
        model.train()
        for i in order:
            idx, tgt = targets(rows[i])
            ids = torch.tensor([rows[i]['input_ids']], device=dev)
            logits = model(input_ids=ids, logits_to_keep=torch.tensor(idx, device=dev), use_cache=False).logits[0]
            loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(tgt, device=dev))
            (loss / ACCUM).backward()
            acc_loss, acc_n, pending = acc_loss + loss.item(), acc_n + 1, pending + 1
            if pending == ACCUM:
                for g in opt.param_groups:
                    g['lr'] = lr_at(step)
                opt.step(); opt.zero_grad(set_to_none=True)
                log['steps'].append({'step': step, 'epoch': epoch, 'loss': acc_loss / acc_n, 'lr': lr_at(step),
                                     'seconds': round(time.time() - t0),
                                     'peak_gib': round(torch.cuda.max_memory_allocated() / 2**30, 1)})
                print(json.dumps(log['steps'][-1]), flush=True)
                step, pending, acc_loss, acc_n = step + 1, 0, 0.0, 0
        model.save_pretrained(str(out / f'epoch{epoch}'))
        log['epochs'].append({'epoch': epoch, 'seconds': round(time.time() - t0)})
        (out / 'train_log.json').write_text(json.dumps(log, indent=1), encoding='utf-8')
    if pending:                       # leftover partial accumulation at the very end
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        opt.step(); opt.zero_grad(set_to_none=True)
        model.save_pretrained(str(out / f'epoch{EPOCHS}'))
    log['total_seconds'] = round(time.time() - t0)
    (out / 'train_log.json').write_text(json.dumps(log, indent=1), encoding='utf-8')
    print('done', log['total_seconds'], 's', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--alpha', type=int, choices=(32, 16), required=True)
    ap.add_argument('--base')
    ap.add_argument('--out')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--limit', type=int, help='use only the first N sequences (a short smoke run)')
    a = ap.parse_args(argv)
    rows = load_rows(a.data)[:a.limit] if a.limit else load_rows(a.data)
    if a.dry_run:
        print(json.dumps(plan(rows)))
        return
    train(rows, a.base, a.alpha, Path(a.out))


if __name__ == '__main__':
    main(sys.argv[1:])
