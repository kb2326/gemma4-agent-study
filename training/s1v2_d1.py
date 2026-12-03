"""S1v2 gate D1: do we render our traces exactly as the model saw them? Writes data/s1v2/d1.json (counts only).

Two sets:
  - S0's 30 E4B traces with the served E4B tokenizer: proves the renderer on the format E4B is served with.
  - The passing 31B runs of E8, E9b, E10 with the 31B tokenizer and each run's own system prompt.
Hard stop (design 6.1): any run that fails for a reason other than a history squeeze stops the plan.
Usage: python training/s1v2_d1.py
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import s1v2_lib as lib  # noqa: E402

DATA = REPO / 'data' / 's1v2'
TEACHER_ARMS = ('e8', 'e9b', 'e10')


def passing(arm):
    rows = csv.DictReader(open(REPO / 'experiments' / arm / 'results.csv', encoding='utf-8'))
    return sorted(r['instance_id'] for r in rows if r['agent_resolved'] == 'True')


def trace_path(arm, task):
    return REPO / 'experiments' / arm / 'run' / 'results' / 'traces' / f'trace_{task}.json'


def run_set(tokenizer, tools, runs):
    out = {}
    for arm, task in runs:
        out[f'{arm}/{task}'] = lib.d1_check(tokenizer, lib.load_trace(trace_path(arm, task)), tools)
    return out


def summary(results):
    return {'runs': len(results), 'pass': sum(r['pass'] for r in results.values()),
            'cut': sum(r['cut_at'] is not None for r in results.values()),
            'kept_turns': sum(r['steps'] for r in results.values()),
            'worst_ratio': max((r['worst_ratio'] for r in results.values()), default=0.0),
            'failed': sorted(k for k, r in results.items() if not r['pass'])}


def main():
    from transformers import AutoTokenizer
    tools = json.loads((DATA / 'tools.json').read_text(encoding='utf-8'))
    tok_e4b = AutoTokenizer.from_pretrained(str(DATA / 'tok_e4b'))
    tok_31b = AutoTokenizer.from_pretrained(str(DATA / 'tok_31b'))
    s0_runs = [('s0', p.stem.removeprefix('trace_')) for p in sorted(trace_path('s0', 'x').parent.glob('trace_*.json'))]
    teacher_runs = [(arm, t) for arm in TEACHER_ARMS for t in passing(arm)]
    report = {'s0_e4b': run_set(tok_e4b, tools, s0_runs), 'teacher_31b': run_set(tok_31b, tools, teacher_runs)}
    report['summary'] = {k: summary(v) for k, v in report.items()}
    (DATA / 'd1.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps(report['summary'], indent=1))


if __name__ == '__main__':
    main()
