"""Builds the S1 full-training notebook: one pass over all clean turns (the gate run trained 20 steps).

  python training/build_s1_full.py      -> notebooks/s1_full/{s1_full.ipynb, kernel-metadata.json}

Same notebook as training/build_s1_notebook.py (F0 format check, F1 load, same LoRA and optimiser), with only
these changes, made as checked text edits of the gate notebook's cells:
  - trains on every kept turn (1,444 at the 12k cap) in one fixed shuffled order, 4 turns per optimiser step;
  - saves the adapter every 50 steps, so a crash or timeout never loses the training done so far;
  - wall-clock cap 10.5 h (F2 projected 7.08 h for one pass); outputs are named s1_full_*.
Plan entry: "S1 E4B LoRA", next step after the gates passed (owner approved 2026-11-14).
"""

import json
from pathlib import Path

import build_s1_notebook as gate

OUT = gate.REPO / 'notebooks' / 's1_full'
FULL_WALL_LIMIT_S = 10.5 * 3600
CHECKPOINT_EVERY = 50


def edit(src, old, new, count=1):
    assert src.count(old) == count, (old[:80], src.count(old))
    return src.replace(old, new)


def cells():
    out = []
    for c in gate.cells():
        if c['cell_type'] == 'code':
            s = c['source']
            if "sample = stratified_sample(kept" in s:                     # the F2 training cell
                s = edit(s, f"sample = stratified_sample(kept, {gate.STEPS * gate.ACCUM}, seed={gate.SEED})",
                         "import math\nsample = list(kept)                          # full pass: every clean turn")
                s = edit(s, "order = sorted(sample, key=tlen)              # shortest first: find the length where memory breaks",
                         f"order = sample[:]; random.Random({gate.SEED}).shuffle(order)   # one fixed shuffled order")
                s = edit(s, f"for step in range({gate.STEPS}):", f"for step in range(math.ceil(len(order) / {gate.ACCUM})):")
                s = edit(s, f"if time.time() - t_train > {gate.TRAIN_WALL_LIMIT_S}:",
                         f"if time.time() - t_train > {FULL_WALL_LIMIT_S}:")
                s = edit(s, """          f'longest so far {tlen(last)}, OOM so far {len(f2["oom"])}, elapsed {time.time() - t_train:.0f}s', flush=True)
    save()""", f"""          f'longest so far {{tlen(last)}}, OOM so far {{len(f2["oom"])}}, elapsed {{time.time() - t_train:.0f}}s', flush=True)
    if (step + 1) % {CHECKPOINT_EVERY} == 0:      # never lose the training done so far
        model.save_pretrained('/kaggle/working/s1_full_adapter')
        RESULT['last_checkpoint_step'] = step + 1
    save()""")
            s = s.replace("/kaggle/working/s1_f0f1f2.json", "/kaggle/working/s1_full.json")
            s = s.replace("Path('/kaggle/working/s1_adapter')", "Path('/kaggle/working/s1_full_adapter')")
            c = {**c, 'source': s}
        elif c['cell_type'] == 'markdown' and c['source'].startswith('# S1'):
            c = {**c, 'source': c['source'] + '\n\n**Full training:** one pass over every clean turn (gate run: 20 steps).'}
        out.append(c)
    return out


def main():
    nb = {'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 4, 'cells': cells()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 's1_full.ipynb').write_text(json.dumps(nb, indent=1), encoding='utf-8')
    gate.main()                                   # writes the gate metadata we start from
    meta = json.loads((gate.OUT / 'kernel-metadata.json').read_text(encoding='utf-8'))
    meta.update(id='karthickbalaje/gemma4-s1-full', title='gemma4-s1-full', code_file='s1_full.ipynb')
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
