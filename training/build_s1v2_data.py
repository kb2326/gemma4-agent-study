"""S1v2 Task 3: build the training set from 31B's passing runs. Writes data/s1v2/train.jsonl and data_report.json.

One sequence per run, rendered with the served E4B tokenizer and chat template, exactly as gate D1 checked.
`labels` is -100 except on the model's own output of each trained turn: its thought, its tool calls and the
`<|tool_response>` stop marker that ends a turn. Masked: turns whose call failed as a bad call (FileEditError and
similar), and everything after the last `submit_patch`. Every run uses S0's system prompt (the one we serve).
Design: docs/superpowers/specs/2026-11-15-s1v2-lora-design.md, 6.1. Usage: python training/build_s1v2_data.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import s1v2_lib as lib  # noqa: E402
from s1v2_d1 import DATA, TEACHER_ARMS, passing, trace_path  # noqa: E402

ARM_ORDER = ('e10', 'e8', 'e9b')     # when capping runs per task: newest config first
MAX_CALLS, MAX_PER_TASK, MAX_REPEAT, MAX_LEN = 28, 3, 3, 16384
GRAPH_TOOLS = {'get_code_neighbors', 'search_similar_code', 'get_code_subgraph'}
TOOL_RESPONSE = '<|tool_response>'   # Gemma 4 stop marker: the model's turn ends with it


def select_runs(candidates):
    """Apply the locked filters, then keep at most 3 runs per task, preferring E10, then E8, then E9b."""
    ok = [c for c in candidates if c['tool_calls'] <= MAX_CALLS and not c['graph_calls']
          and c['max_repeat'] < MAX_REPEAT and c['d1_pass']]
    ok.sort(key=lambda c: ARM_ORDER.index(c['arm']))
    kept, per_task = [], {}
    for c in ok:
        if per_task.get(c['task'], 0) < MAX_PER_TASK:
            per_task[c['task']] = per_task.get(c['task'], 0) + 1
            kept.append(c)
    return kept


FREE_TOOLS = {'submit_patch', 'get_status'}    # not counted toward max_tool_calls by the harness


def budget_calls(trace):
    """Tool calls that count toward the 28-call budget (free calls excluded)."""
    return sum(c['name'] not in FREE_TOOLS for t in trace['turns'] for c in t['calls'])


def max_repeat(trace):
    """Longest run of identical consecutive tool calls (same name and arguments)."""
    calls = [json.dumps([c['name'], c['arguments']], sort_keys=True) for t in trace['turns'] for c in t['calls']]
    best = run = 0
    for i, c in enumerate(calls):
        run = run + 1 if i and c == calls[i - 1] else 1
        best = max(best, run)
    return best


def build_example(tokenizer, trace, tools, system, max_len=MAX_LEN):
    """{'input_ids', 'labels', 'turns_trained'} for one run, or None when nothing is left to train."""
    msgs = lib.to_messages(trace, system_override=system)
    n = lib.clean_prefix(trace)
    submits = [k for k in range(n) if any(c['name'] == 'submit_patch' for c in trace['turns'][k]['calls'])]
    end = submits[-1] + 1 if submits else n
    if end == 0:
        return None
    upto = lib.assistant_index(msgs, end) if end < len(trace['turns']) else len(msgs)
    text = tokenizer.apply_chat_template(msgs[:upto], tools=tools or None, tokenize=False,
                                         add_generation_prompt=False, enable_thinking=True)
    spans = []                       # (char start, char end, trained?) of each model turn
    for k in range(end):
        prompt = lib.render(tokenizer, msgs, tools, k)
        assert text.startswith(prompt), f'turn {k}: history is not append-only'
        stop = text.find(TOOL_RESPONSE, len(prompt))
        assert stop >= 0, f'turn {k}: no {TOOL_RESPONSE} after the model turn'
        spans.append((len(prompt), stop + len(TOOL_RESPONSE), not trace['turns'][k]['error']))
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc['input_ids'], enc['offset_mapping']
    if len(ids) > max_len:           # cut at the end of the last whole turn that fits
        fits = [s for s in spans if sum(1 for a, _ in offsets if a < s[1]) <= max_len]
        if not fits:
            return None
        cut = fits[-1][1]
        spans = fits
        keep = sum(1 for a, _ in offsets if a < cut)
        ids, offsets = ids[:keep], offsets[:keep]
    labels = [-100] * len(ids)
    for i, (a, z) in enumerate(offsets):
        if any(s <= a and z <= e and trained for s, e, trained in spans):
            labels[i] = ids[i]
    return {'input_ids': ids, 'labels': labels, 'turns_trained': sum(t for _, _, t in spans)}


def unused58():
    tasks = [json.loads(line)['instance_id'] for line in
             (REPO / 'data' / 'agent' / 'tasks.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    used = set(json.loads((REPO / 'experiments' / 'practice30.json').read_text())) | set(
        json.loads((REPO / 'experiments' / 'heldout41.json').read_text()))
    return sorted(t for t in tasks if t not in used)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(DATA / 'tok_e4b'))
    tools = json.loads((DATA / 'tools.json').read_text(encoding='utf-8'))
    d1 = json.loads((DATA / 'd1.json').read_text(encoding='utf-8'))['teacher_31b']
    unused = unused58()
    (REPO / 'experiments' / 'unused58.json').write_text(json.dumps(unused, indent=1) + '\n', encoding='utf-8')
    traces, cands = {}, []
    for arm in TEACHER_ARMS:
        for task in passing(arm):
            t = lib.load_trace(trace_path(arm, task))
            traces[(arm, task)] = t
            calls = [c['name'] for x in t['turns'] for c in x['calls']]
            cands.append({'arm': arm, 'task': task, 'tool_calls': budget_calls(t),
                          'graph_calls': sum(c in GRAPH_TOOLS for c in calls), 'max_repeat': max_repeat(t),
                          'd1_pass': d1[f'{arm}/{task}']['pass']})
    system = traces[next(k for k in traces if k[0] == 'e10')]['system']
    assert all(t['system'] == system for (arm, _), t in traces.items() if arm in ('e8', 'e10')), 'E8/E10 prompts differ'
    kept = select_runs(cands)
    rows, report = [], {'candidates': len(cands), 'kept_runs': 0, 'dropped': {}, 'per_run': {}}
    for c in cands:
        if c not in kept:
            report['dropped'][f"{c['arm']}/{c['task']}"] = {k: c[k] for k in ('tool_calls', 'graph_calls', 'max_repeat', 'd1_pass')}
    for c in kept:
        ex = build_example(tok, traces[(c['arm'], c['task'])], tools, system)
        key = f"{c['arm']}/{c['task']}"
        if ex is None:
            report['dropped'][key] = 'nothing to train'
            continue
        rows.append({'run': key, 'input_ids': ex['input_ids'], 'labels': ex['labels']})
        report['per_run'][key] = {'tokens': len(ex['input_ids']), 'labelled': sum(l != -100 for l in ex['labels']),
                                  'turns_trained': ex['turns_trained']}
    report['kept_runs'] = len(rows)
    report['distinct_tasks'] = len({r['run'].split('/')[1] for r in rows})
    report['max_tokens'] = max(v['tokens'] for v in report['per_run'].values())
    report['total_tokens'] = sum(v['tokens'] for v in report['per_run'].values())
    report['labelled_tokens'] = sum(v['labelled'] for v in report['per_run'].values())
    report['leakage'] = len({r['run'].split('/')[1] for r in rows} & set(unused))
    with open(DATA / 'train.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    (DATA / 'data_report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('per_run', 'dropped')}, indent=1))
    print('dropped:', report['dropped'])


if __name__ == '__main__':
    main()
