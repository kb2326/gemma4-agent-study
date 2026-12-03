"""L1 (CPU only): how often do plain methods put a gold source file at the top of a shortlist?

For each task, files are read at the task's base commit straight from git (no checkout). Methods:
  mention  files whose path, file name or dotted module name appears in the issue text
  grep     files containing identifiers from the issue (backticked words, snake_case, CamelCase, dotted names),
           ranked by how many distinct identifiers they contain
  bm25     BM25 of the issue text over the files' code
  combo    mention first, then grep, then bm25 (no duplicates)
Only library source counts: tests, docs, docs_src and examples are left out of both shortlists and gold.
Also reports E4B's own first file (S0 traces) for comparison.

Usage: python analysis/shortlist.py [experiments/practice30.json ...]
Needs local clones in data/repos/<name> (git-ignored). Prints counts only, never task text.
"""
import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CLONES = {'fastapi/fastapi': REPO / 'data' / 'repos' / 'fastapi', 'Textualize/rich': REPO / 'data' / 'repos' / 'rich'}
SKIP = re.compile(r'(^|/)(tests?|docs|docs_src|examples|benchmarks|scripts)/|(^|/)test_[^/]*\.py$|conftest\.py$')


def is_source(path):
    return path.endswith('.py') and not SKIP.search(path)


def gold_files(patch):
    paths = set(re.findall(r'^diff --git a/(\S+) b/', patch, flags=re.M))        # git-style headers
    paths |= set(re.findall(r'^\+\+\+ b/(\S+)', patch, flags=re.M))               # plain unified diff
    return {p for p in paths if is_source(p)}


def git(clone, *args):
    return subprocess.run(['git', '-C', str(clone), *args], capture_output=True, text=True,
                          encoding='utf-8', errors='replace').stdout


def files_at(clone, commit):
    return [p for p in git(clone, 'ls-tree', '-r', '--name-only', commit).splitlines() if is_source(p)]


IDENT = re.compile(r'`([^`\n]{3,60})`|\b([a-z]+_[a-z0-9_]+)\b|\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b|'
                   r'\b([a-z_]+(?:\.[a-z_]+){1,4})\b')
STOP = {'e.g', 'i.e', 'self', 'none', 'true', 'false', 'python', 'pip install'}


def identifiers(text):
    out = set()
    for groups in IDENT.findall(text):
        for g in groups:
            g = g.strip().strip('()').split('(')[0].strip()
            if 3 <= len(g) <= 60 and g.lower() not in STOP and ' ' not in g:
                out.add(g)
    return out


def mention_rank(text, files):
    hits = []
    for f in files:
        stem = f[:-3]
        names = {f, stem.replace('/', '.'), f.rsplit('/', 1)[-1]}
        if f.rsplit('/', 1)[-1] in ('__init__.py',):
            names = {f, stem.replace('/', '.')}
        if any(n in text for n in names):
            hits.append(f)
    return sorted(hits, key=lambda f: -len(f))           # longer (more specific) matches first


def tokens(s):
    return re.findall(r'[a-z0-9]+', re.sub(r'([a-z])([A-Z])', r'\1 \2', s).lower())


def build_index(clone, commit, files):
    docs = {f: git(clone, 'show', f'{commit}:{f}') for f in files}
    return docs


def grep_rank(idents, docs):
    score = Counter()
    for f, body in docs.items():
        score[f] = sum(1 for i in idents if i in body)
    return [f for f, s in score.most_common() if s > 0]


def bm25_rank(text, docs, k1=1.2, b=0.75):
    q = Counter(tokens(text))
    tf = {f: Counter(tokens(body + ' ' + f)) for f, body in docs.items()}
    n = len(tf)
    avg = sum(sum(c.values()) for c in tf.values()) / max(n, 1)
    df = Counter(t for c in tf.values() for t in set(c))
    def score(c):
        length = sum(c.values())
        s = 0.0
        for t in q:
            if t in c:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * c[t] * (k1 + 1) / (c[t] + k1 * (1 - b + b * length / avg))
        return s
    return sorted(tf, key=lambda f: -score(tf[f]))


def combo(*ranks):
    out = []
    for r in ranks:
        for f in r:
            if f not in out:
                out.append(f)
    return out


def first_read(trace):
    for s in json.loads(trace.read_text(encoding='utf-8'))['steps']:
        for tc in s.get('tool_calls') or []:
            if tc.get('function_name') == 'read_file':
                return (tc.get('arguments') or {}).get('filepath', '').lstrip('./')
    return None


def main(sets):
    tasks = {}
    for line in (REPO / 'data' / 'agent' / 'tasks.jsonl').read_text(encoding='utf-8').splitlines():
        if line.strip():
            t = json.loads(line)
            tasks[t['instance_id']] = t
    for set_path in sets:
        ids = json.loads(Path(set_path).read_text())
        at = {m: Counter() for m in ('mention', 'grep', 'bm25', 'combo')}
        covered = Counter()
        e4b_first = e4b_seen = 0
        for tid in ids:
            t = tasks[tid]
            clone = CLONES[t['repo']]
            gold = gold_files(t['patch'])
            if not gold:
                continue
            files = files_at(clone, t['base_commit'])
            docs = build_index(clone, t['base_commit'], files)
            text = t['problem_statement'] + '\n' + (t.get('hints_text') or '')
            ranks = {'mention': mention_rank(text, files), 'grep': grep_rank(identifiers(text), docs),
                     'bm25': bm25_rank(text, docs)}
            ranks['combo'] = combo(ranks['mention'], ranks['grep'], ranks['bm25'])
            for m, r in ranks.items():
                for k in (1, 3, 5, 10):
                    at[m][k] += bool(gold & set(r[:k]))
            covered['mention_any'] += bool(gold & set(ranks['mention']))
            trace = REPO / 'experiments' / 's0' / 'run' / 'results' / 'traces' / f'trace_{tid}.json'
            if trace.exists():
                e4b_seen += 1
                fr = first_read(trace)
                e4b_first += bool(fr and fr in gold)
        n = len(ids)
        print(f'\n{Path(set_path).stem}: {n} tasks (gold = changed library files)')
        for m in at:
            print(f'  {m:<8}' + '  '.join(f'top{k} {at[m][k]:>2}/{n}' for k in (1, 3, 5, 10)))
        print(f'  issue names a gold file somewhere: {covered["mention_any"]}/{n}')
        if e4b_seen:
            print(f'  E4B (S0) first read_file is a gold file: {e4b_first}/{e4b_seen}')


if __name__ == '__main__':
    main(sys.argv[1:] or [REPO / 'experiments' / 'practice30.json', REPO / 'experiments' / 'heldout41.json'])
