"""Split practice30 into two halves of 15 for E7 (plan entry "E7 budget block", approved 2026-11-04).

Why halves: one 30-task run at the 8-minute budget does not fit the quota left before the Nov 7 reset.
Half A runs first, half B after the reset; the two are merged into one 30-task result before anything is read.

How: tasks are grouped by repo and by reference class (solved by all, none or some of the three reference runs
practice30-baseline, e0, e2), shuffled with a fixed seed inside each group, and dealt A, B, A, B... across the
groups in a fixed order. So both halves get a similar mix of easy, hard and flaky tasks from each repo.

Run:  python experiments/make_halves.py           (writes practice30_halfA.json and practice30_halfB.json)
      python experiments/make_halves.py --check   (exit 1 if the committed files differ from a fresh split)
"""

import csv
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
SEED = 20261104
REFERENCE = ['practice30-baseline', 'e0', 'e2']


def solved(run):
    with (HERE / run / 'results.csv').open(encoding='utf-8') as f:
        return {r['instance_id']: r['agent_resolved'].strip().lower() == 'true' for r in csv.DictReader(f)}


def reference_class(tasks):
    runs = [solved(r) for r in REFERENCE]
    counts = {t: sum(run[t] for run in runs) for t in tasks}
    return {t: 'always' if c == len(runs) else 'never' if c == 0 else 'flaky' for t, c in counts.items()}


def split(tasks):
    cls = reference_class(tasks)
    rng = random.Random(SEED)
    a, b = [], []
    i = 0
    for repo in ('fastapi', 'rich'):
        for c in ('always', 'never', 'flaky'):
            group = sorted(t for t in tasks if t.split('_')[0] == repo and cls[t] == c)
            rng.shuffle(group)
            for t in group:
                (a if i % 2 == 0 else b).append(t)
                i += 1
    return sorted(a), sorted(b)


if __name__ == '__main__':
    p30 = json.loads((HERE / 'practice30.json').read_text())
    a, b = split(p30)
    assert len(a) == len(b) == 15 and set(a) | set(b) == set(p30)
    out = {'A': json.dumps(a, indent=1) + '\n', 'B': json.dumps(b, indent=1) + '\n'}
    if '--check' in sys.argv:
        same = all((HERE / f'practice30_half{h}.json').read_text() == text for h, text in out.items())
        print('halves match a fresh split' if same else 'MISMATCH: committed halves differ from a fresh split')
        sys.exit(0 if same else 1)
    for h, text in out.items():
        (HERE / f'practice30_half{h}.json').write_text(text)
    print('wrote practice30_halfA.json and practice30_halfB.json')
    print('A:', a)
    print('B:', b)
