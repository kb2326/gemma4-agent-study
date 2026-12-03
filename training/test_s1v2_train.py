"""Tests for training/s1v2_train.py pure parts (CPU, no torch or peft needed). Run: python test_s1v2_train.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import s1v2_train as tr

HERE = Path(__file__).resolve().parent


def test_lora_settings():
    for alpha in (32, 16):
        s = tr.lora_settings(alpha)
        assert s['r'] == 16 and s['lora_alpha'] == alpha and s['lora_dropout'] == 0.05 and s['bias'] == 'none'
        assert s['target_modules'] == r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'
    assert tr.LR == 2e-4 and tr.EPOCHS == 3 and tr.SEED == 20261115 and tr.MAX_LEN == 16384


def test_attention_per_submodel():
    # transformers 5.20 refuses sdpa for Gemma 4's audio tower; text keeps sdpa (checked on the A100, 2026-11-15).
    assert tr.ATTN == {'text_config': 'sdpa', 'vision_config': 'eager', 'audio_config': 'eager'}


def test_targets_are_next_token_positions():
    row = {'input_ids': [10, 11, 12, 13, 14], 'labels': [-100, -100, 12, 13, -100]}
    idx, tgt = tr.targets(row)
    assert idx == [1, 2] and tgt == [12, 13]          # position p predicts token p+1


def test_warmup_then_constant():
    assert [round(tr.lr_at(s, warmup=3), 6) for s in range(5)] == [round(2e-4 / 3, 6), round(4e-4 / 3, 6), 2e-4, 2e-4, 2e-4]


def test_dry_run_counts_labels():
    rows = [{'run': 'a', 'input_ids': [1, 2, 3], 'labels': [-100, 2, 3]},
            {'run': 'b', 'input_ids': [4, 5], 'labels': [-100, 5]}]
    p = Path(tempfile.mkdtemp()) / 'train.jsonl'
    p.write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
    out = subprocess.run([sys.executable, str(HERE / 's1v2_train.py'), '--data', str(p), '--alpha', '32', '--dry-run'],
                         capture_output=True, text=True, check=True).stdout
    rep = json.loads(out)
    assert rep['sequences'] == 2 and rep['labelled_tokens'] == 3 and rep['optimizer_steps'] == 2   # ceil(2*3/4)


def test_limit_for_smoke_run():
    rows = [{'run': str(i), 'input_ids': [1, 2], 'labels': [-100, 2]} for i in range(5)]
    p = Path(tempfile.mkdtemp()) / 'train.jsonl'
    p.write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
    out = subprocess.run([sys.executable, str(HERE / 's1v2_train.py'), '--data', str(p), '--alpha', '16', '--dry-run',
                          '--limit', '2'], capture_output=True, text=True, check=True).stdout
    assert json.loads(out)['sequences'] == 2


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all s1v2_train tests passed')
