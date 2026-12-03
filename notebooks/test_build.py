"""Checks for notebooks/build_notebooks.py. Run: python notebooks/test_build.py"""

import ast
import json
import subprocess
import sys
from pathlib import Path

from build_notebooks import REPO, arm_files, build_arm, submission_files

HERE = Path(__file__).parent
DOCKER = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'


def notebook_source(name):
    nb = json.loads((HERE / name / f'{name}.ipynb').read_text(encoding='utf-8'))
    return '\n'.join(''.join(c['source']) for c in nb['cells'])


def embedded(source, var):
    """Value of a `VAR = {...}` literal embedded in a notebook cell."""
    line = next(l for l in source.splitlines() if l.startswith(f'{var} = '))
    return ast.literal_eval(line[len(var) + 3:])


def test_oracle_embeds_hints_and_e2_files():
    build_arm('oracle')
    src = notebook_source('oracle')
    assert embedded(src, 'AGENT_FILES') == submission_files(REPO / 'submission')
    hints = json.loads((REPO / 'experiments' / 'oracle' / 'hints.json').read_text())
    assert embedded(src, 'HINTS') == hints and len(hints) == 30
    assert 'dataclasses.replace(t, hints_text=HINTS[t.instance_id])' in src


def test_e3_1_r2_overrides_prompt():
    build_arm('e3_1_r2')
    files = embedded(notebook_source('e3_1_r2'), 'AGENT_FILES')
    want = submission_files(REPO / 'submission')
    assert files['prompts/system.md'] == (REPO / 'experiments' / 'e3_1' / 'system_v2_1.md').read_text(encoding='utf-8')
    assert {k: v for k, v in files.items() if k != 'prompts/system.md'} == \
        {k: v for k, v in want.items() if k != 'prompts/system.md'}
    assert 'HINTS = ' not in notebook_source('e3_1_r2')


def test_metadata():
    build_arm('oracle')
    meta = json.loads((HERE / 'oracle' / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'karthickbalaje/gemma4-oracle' and meta['title'] == 'gemma4-oracle'
    assert meta['code_file'] == 'oracle.ipynb' and meta['machine_shape'] == 'NvidiaL4'
    assert meta['docker_image'] == DOCKER


def test_agent_dir_keeps_only_sample_adapters():
    assert "if child.name != 'adapters'" in notebook_source('oracle')


def test_graph_probe_is_cpu_and_self_contained():
    build_arm('graph_probe')
    meta = json.loads((HERE / 'graph_probe' / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'karthickbalaje/gemma4-graph-probe'
    assert meta['enable_gpu'] is False and 'machine_shape' not in meta and meta['model_sources'] == []
    src = notebook_source('graph_probe')
    assert 'def issue_symbols' in src and 'def gold_locations' in src      # analysis code embedded, not imported
    assert 'resolve_task_snapshot_paths' in src and 'search_similar_code' in src
    assert embedded(src, 'TASK_IDS') == json.loads((REPO / 'experiments' / 'practice30.json').read_text())
    nb = json.loads((HERE / 'graph_probe' / 'graph_probe.ipynb').read_text(encoding='utf-8'))
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            compile(''.join(c['source']), 'graph_probe', 'exec')


def test_embedded_analysis_code_runs_without_file():
    """Notebook cells have no __file__; the embedded gold/issue_symbols code must still define its functions."""
    from build_notebooks import analysis_source
    ns = {}
    exec(analysis_source('gold') + '\n' + analysis_source('issue_symbols'), ns)
    assert ns['gold_locations']('+++ b/a/b.py\n@@ -1 +1 @@ def f(x):\n+y\n')['files'] == ['a/b.py']
    assert ns['issue_symbols']('`x_y`') == ['x_y']


def test_checkout_handles_standalone_snapshots():
    """Practice snapshots are standalone <task>.tgz files with no base snapshot (base is None on Kaggle)."""
    import io
    import tarfile
    import tempfile
    from build_notebooks import graph_probe_cells
    cell = ''.join(graph_probe_cells(['x'])[3]['source'])
    src = cell[cell.index('def checkout'):cell.index('def py_files')]
    tmp = Path(tempfile.mkdtemp())
    snap = tmp / 'x.tgz'
    with tarfile.open(snap, 'w:gz') as tar:
        data = b'print(1)\n'
        info = tarfile.TarInfo('workspace/pkg/mod.py')
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    ns = {'Path': Path, 'tempfile': tempfile, 'DATA_DIR': tmp,
          'resolve_task_snapshot_paths': lambda d, i, r: (snap, None, None),
          'reconstruct_snapshot': lambda *a, **k: (_ for _ in ()).throw(AssertionError('must not be called'))}
    exec(src, ns)
    root = ns['checkout'](type('T', (), {'instance_id': 'x', 'repo': 'r'})())
    assert (root / 'workspace' / 'pkg' / 'mod.py').read_text() == 'print(1)\n'


def test_e5b_localizer_has_no_tools():
    build_arm('e5b')
    files = embedded(notebook_source('e5b'), 'AGENT_FILES')
    assert files == submission_files(REPO / 'experiments' / 'e5b' / 'submission')
    assert 'tools:' not in files['sub_agents/localizer.yaml'] and 'submit_patch' in files['sub_agents/fixer.yaml']
    assert json.loads((HERE / 'e5b' / 'kernel-metadata.json').read_text())['id'] == 'karthickbalaje/gemma4-e5b'


SAMPLE = REPO / 'data' / 'agent' / 'sample_submission'


def test_submission_is_sample_plus_our_changes():
    """The repo keeps only our own files; a folder without agent.yaml starts from the official sample."""
    files = submission_files(REPO / 'submission')
    assert files['prompts/system.md'] == (SAMPLE / 'prompts' / 'system.md').read_text(encoding='utf-8')
    assert files['agent.yaml'] == (SAMPLE / 'agent.yaml').read_text(encoding='utf-8')
    assert files['configs/sampling.yaml'] == (REPO / 'submission' / 'configs' / 'sampling.yaml').read_text(encoding='utf-8')
    assert 'max_output_tokens: 8192' in files['configs/sampling.yaml']


def test_fixer_marker_becomes_official_prompt():
    """fixer.md stores our preamble plus a marker; the builder inserts the official prompt in its place."""
    from build_notebooks import OFFICIAL_PROMPT_MARKER
    stored = (REPO / 'experiments' / 'e5' / 'submission' / 'prompts' / 'fixer.md').read_text(encoding='utf-8')
    assert OFFICIAL_PROMPT_MARKER in stored
    fixer = submission_files(REPO / 'experiments' / 'e5' / 'submission')['prompts/fixer.md']
    assert OFFICIAL_PROMPT_MARKER not in fixer and fixer.startswith('## You are step 2 of 2')
    assert (SAMPLE / 'prompts' / 'system.md').read_text(encoding='utf-8') in fixer
    assert 'agent.yaml' in submission_files(REPO / 'experiments' / 'e5' / 'submission')   # own agent.yaml, no sample base
    assert 'sub_agents/code_analyzer.yaml' not in submission_files(REPO / 'experiments' / 'e5' / 'submission')


def test_heldout_arms():
    """Week of Oct 31: the four arms run on the 41 held-out tasks; ORACLE hints name files only."""
    h41 = json.loads((REPO / 'experiments' / 'heldout41.json').read_text())
    assert len(h41) == 41 and len(set(h41)) == 41
    assert not set(h41) & set(json.loads((REPO / 'experiments' / 'practice30.json').read_text()))
    for arm, kernel in [('e2_h41', 'e2-h41'), ('e3_1_h41', 'e3-1-h41'), ('e5b_h41', 'e5b-h41'), ('oracle_h41', 'oracle-h41')]:
        build_arm(arm)
        src = notebook_source(arm)
        assert embedded(src, 'TASK_IDS') == h41, arm
        assert json.loads((HERE / arm / 'kernel-metadata.json').read_text())['id'] == f'karthickbalaje/gemma4-{kernel}'
    hints = embedded(notebook_source('oracle_h41'), 'HINTS')
    assert set(hints) == set(h41) and not any('Functions' in h for h in hints.values())
    assert embedded(notebook_source('e2_h41'), 'AGENT_FILES') == submission_files(REPO / 'submission')
    assert 'HINTS = ' not in notebook_source('e5b_h41')


def test_e7_halves_are_a_stratified_split_of_practice30():
    """E7 runs practice30 in two halves (plan, 2026-11-04): disjoint, 15 + 15, together exactly practice30."""
    p30 = json.loads((REPO / 'experiments' / 'practice30.json').read_text())
    a = json.loads((REPO / 'experiments' / 'practice30_halfA.json').read_text())
    b = json.loads((REPO / 'experiments' / 'practice30_halfB.json').read_text())
    assert len(a) == 15 and len(b) == 15 and not set(a) & set(b) and set(a) | set(b) == set(p30)
    for repo in ('fastapi', 'rich'):                    # each repo split as evenly as possible
        na, nb = (sum(t.startswith(repo) for t in h) for h in (a, b))
        assert abs(na - nb) <= 1, repo
    out = subprocess.run([sys.executable, str(REPO / 'experiments' / 'make_halves.py'), '--check'],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr     # deterministic: re-running gives the same files


def test_e7_changes_only_the_budget():
    """E7 = the current submission with only the three budget numbers changed."""
    base = submission_files(REPO / 'submission')
    e7 = submission_files(REPO / 'experiments' / 'e7' / 'submission')
    assert set(e7) == set(base)
    assert [k for k in base if base[k] != e7[k]] == ['eval_config.yaml']
    cfg = e7['eval_config.yaml']
    for line in ('timeout_seconds: 240', 'max_tool_calls: 28', 'max_time_minutes: 8'):
        assert line in cfg, line


def test_e7_arms():
    halves = {h: json.loads((REPO / 'experiments' / f'practice30_half{h}.json').read_text()) for h in 'AB'}
    e7 = submission_files(REPO / 'experiments' / 'e7' / 'submission')
    for arm, kernel, h in [('e7_a', 'e7-a', 'A'), ('e7_b', 'e7-b', 'B')]:
        build_arm(arm)
        src = notebook_source(arm)
        assert embedded(src, 'TASK_IDS') == halves[h], arm
        assert embedded(src, 'AGENT_FILES') == e7, arm
        assert 'HINTS = ' not in src
        assert json.loads((HERE / arm / 'kernel-metadata.json').read_text())['id'] == f'karthickbalaje/gemma4-{kernel}'
    build_arm('e7_submit')
    src = notebook_source('e7_submit')
    assert embedded(src, 'AGENT_FILES') == e7 and 'make_archive' in src and 'TASK_IDS = ' not in src
    meta = json.loads((HERE / 'e7_submit' / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'karthickbalaje/gemma4-e7-submit' and meta['code_file'] == 'e7_submit.ipynb'


def test_e8_drops_only_the_graph_tools():
    """E8 = E7 minus the three graph tools and the code_analyzer helper (and its now-unused files)."""
    e7 = submission_files(REPO / 'experiments' / 'e7' / 'submission')
    e8 = arm_files('e8')
    assert set(e7) - set(e8) == {'sub_agents/code_analyzer.yaml', 'prompts/analyzer.md'} and set(e8) <= set(e7)
    assert [k for k in e8 if e8[k] != e7[k]] == ['agent.yaml']
    for gone in ('get_code_neighbors', 'search_similar_code', 'get_code_subgraph', 'agent_tool', 'code_analyzer'):
        assert gone not in e8['agent.yaml'], gone
    for kept in ('run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch',
                 'instruction: !include prompts/system.md', 'generate_content_config: !include configs/sampling.yaml'):
        assert kept in e8['agent.yaml'], kept


def test_e9_adds_only_the_skill():
    """E9 = E7 plus skills/finish-patch (instructions only, no scripts) declared on the root agent."""
    e7 = submission_files(REPO / 'experiments' / 'e7' / 'submission')
    e9 = arm_files('e9_a')
    assert set(e9) - set(e7) == {'skills/finish-patch/SKILL.md'} and set(e7) <= set(e9)
    assert [k for k in e7 if e9[k] != e7[k]] == ['agent.yaml']
    assert e9['agent.yaml'].replace('skills:\n  - skills/finish-patch\n', '') == e7['agent.yaml']
    skill = e9['skills/finish-patch/SKILL.md']
    assert skill.startswith('---\nname: finish-patch\n') and 'submit_patch' in skill
    assert not any(k.startswith('skills/') and not k.endswith('SKILL.md') for k in e9), 'no scripts in E9'


def test_e8_e9_arms():
    """E8: all 30 practice tasks in one session. E9: the two E7 halves (early warning for a new feature)."""
    practice30 = json.loads((REPO / 'experiments' / 'practice30.json').read_text())
    build_arm('e8')
    src = notebook_source('e8')
    assert sorted(embedded(src, 'TASK_IDS')) == sorted(practice30) and len(practice30) == 30
    assert embedded(src, 'AGENT_FILES') == arm_files('e8')
    assert json.loads((HERE / 'e8' / 'kernel-metadata.json').read_text())['id'] == 'karthickbalaje/gemma4-e8'
    halves = {h: json.loads((REPO / 'experiments' / f'practice30_half{h}.json').read_text()) for h in 'AB'}
    for h in 'ab':
        arm = f'e9_{h}'
        build_arm(arm)
        src = notebook_source(arm)
        assert embedded(src, 'TASK_IDS') == halves[h.upper()], arm
        assert embedded(src, 'AGENT_FILES') == arm_files(arm), arm
        assert json.loads((HERE / arm / 'kernel-metadata.json').read_text())['id'] == f'karthickbalaje/gemma4-e9-{h}'
    for e in ('e8', 'e9'):
        build_arm(f'{e}_submit')
        src = notebook_source(f'{e}_submit')
        assert embedded(src, 'AGENT_FILES') == arm_files(f'{e}_submit') and 'make_archive' in src


OFFICIAL_STEPS = ('  1. Call `submit_patch` immediately.\n'
                  '  2. Verify `patch_size > 0` and `files_changed > 0`.\n'
                  '  3. Output a short summary of the fix to end the session.\n')


def test_e9b_fixes_only_the_submit_order():
    """E9b = E8 with steps 1-3 of the official prompt's section 4 replaced by check-then-submit."""
    e8, e9b = arm_files('e8'), arm_files('e9b')
    assert set(e9b) == set(e8)
    assert [k for k in e8 if e9b[k] != e8[k]] == ['prompts/system.md']
    old, new = e8['prompts/system.md'], e9b['prompts/system.md']
    assert OFFICIAL_STEPS in old and OFFICIAL_STEPS not in new
    assert new.index('get_status') < new.index('git status --short') < new.rindex('submit_patch')
    head, tail = old.split(OFFICIAL_STEPS)
    assert new.startswith(head) and new.endswith(tail), 'only the three steps may change'
    assert '{' not in new.replace('{problem_description}', '').replace('{hints?}', '')


def test_s0_swaps_only_the_model_and_drops_adapters():
    """S0 = E8 with the model set to E4B, no adapter line, and no adapters/ (31B-shaped placeholders)."""
    e8, s0 = arm_files('e8'), arm_files('s0')
    assert set(e8) - set(s0) == {k for k in e8 if k.startswith('adapters/')} and set(s0) <= set(e8)
    assert [k for k in s0 if s0[k] != e8[k]] == ['agent.yaml']
    assert 'model: gemma-4-e4b-it-qat-w4a16-ct' in s0['agent.yaml'] and '31b' not in s0['agent.yaml']
    assert 'adapter:' not in s0['agent.yaml']
    assert s0['agent.yaml'] == (e8['agent.yaml'].replace('gemma-4-31b-it', 'gemma-4-e4b-it')
                                .replace('adapter: main_lora\n', ''))


def test_e9b_s0_arms():
    practice30 = sorted(json.loads((REPO / 'experiments' / 'practice30.json').read_text()))
    for arm in ('e9b', 's0'):
        build_arm(arm)
        src = notebook_source(arm)
        assert sorted(embedded(src, 'TASK_IDS')) == practice30, arm
        assert embedded(src, 'AGENT_FILES') == arm_files(arm), arm
        assert json.loads((HERE / arm / 'kernel-metadata.json').read_text())['id'] == f'karthickbalaje/gemma4-{arm}'
    meta = json.loads((HERE / 's0' / 'kernel-metadata.json').read_text())
    assert meta['model_sources'] == ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2']
    assert "shutil.rmtree(AGENT_DIR / 'adapters'" in notebook_source('s0')
    meta = json.loads((HERE / 'e9b' / 'kernel-metadata.json').read_text())
    assert meta['model_sources'] == ['google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2']


def test_e10_drops_only_the_adapters():
    """E10 = E8 with no adapter line and no adapters/ (the placeholders never changed outputs, only cost speed)."""
    e8, e10 = arm_files('e8'), arm_files('e10')
    assert set(e8) - set(e10) == {k for k in e8 if k.startswith('adapters/')} and set(e10) <= set(e8)
    assert not any(k.startswith('adapters/') for k in e10)
    assert [k for k in e10 if e10[k] != e8[k]] == ['agent.yaml']
    assert e10['agent.yaml'] == e8['agent.yaml'].replace('adapter: main_lora\n', '')
    assert 'model: gemma-4-31b-it-qat-w4a16-ct' in e10['agent.yaml']


def test_no_thoughts_edit_changes_only_include_thoughts():
    """E11 building block: include_thoughts true -> false, nothing else in sampling.yaml."""
    from build_notebooks import no_thoughts
    files = arm_files('e8')
    before = files['configs/sampling.yaml']
    no_thoughts(files)
    assert files['configs/sampling.yaml'] == before.replace('include_thoughts: true', 'include_thoughts: false')
    assert before.count('include_thoughts: true') == 1


def test_e10_arms():
    practice30 = sorted(json.loads((REPO / 'experiments' / 'practice30.json').read_text()))
    build_arm('e10')
    src = notebook_source('e10')
    assert sorted(embedded(src, 'TASK_IDS')) == practice30
    assert embedded(src, 'AGENT_FILES') == arm_files('e10')
    assert "shutil.rmtree(AGENT_DIR / 'adapters'" in src
    meta = json.loads((HERE / 'e10' / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'karthickbalaje/gemma4-e10'
    assert meta['model_sources'] == ['google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2']
    build_arm('e10_submit')
    assert embedded(notebook_source('e10_submit'), 'AGENT_FILES') == arm_files('e10')


def test_e11_is_e10_without_carried_thoughts():
    """E11 is stacked on the adopted base E10: only include_thoughts changes."""
    e10, e11 = arm_files('e10'), arm_files('e11')
    assert set(e11) == set(e10)
    assert [k for k in e10 if e11[k] != e10[k]] == ['configs/sampling.yaml']
    assert e11['configs/sampling.yaml'] == e10['configs/sampling.yaml'].replace('include_thoughts: true',
                                                                               'include_thoughts: false')
    build_arm('e11')
    assert embedded(notebook_source('e11'), 'AGENT_FILES') == e11
    assert json.loads((HERE / 'e11' / 'kernel-metadata.json').read_text())['id'] == 'karthickbalaje/gemma4-e11'


def test_s0b_adds_only_the_keep_fixing_block():
    """S0b = S0 (E4B) + one prompt block placed just before section 4 of the official prompt."""
    s0, s0b = arm_files('s0'), arm_files('s0b')
    assert set(s0b) == set(s0)
    assert [k for k in s0 if s0b[k] != s0[k]] == ['prompts/system.md']
    old, new = s0['prompts/system.md'], s0b['prompts/system.md']
    head, tail = old.split('### 4. Immediate Patch Submission')
    assert new.startswith(head) and new.endswith('### 4. Immediate Patch Submission' + tail)
    added = new[len(head):len(new) - len('### 4. Immediate Patch Submission' + tail)]
    assert 'do not submit' in added and 'get_status' in added and '{' not in added
    build_arm('s0b')
    meta = json.loads((HERE / 's0b' / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'karthickbalaje/gemma4-s0b'
    assert meta['model_sources'] == ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2']
    assert embedded(notebook_source('s0b'), 'AGENT_FILES') == s0b


def test_s3_is_s0_plus_the_correct_file_hints():
    """S3 (ceiling test) = S0's exact agent files; the only difference is the ORACLE hints given to each task."""
    assert arm_files('s3') == arm_files('s0')
    build_arm('s3')
    src = notebook_source('s3')
    hints = json.loads((REPO / 'experiments' / 'oracle' / 'hints.json').read_text(encoding='utf-8'))
    practice30 = sorted(json.loads((REPO / 'experiments' / 'practice30.json').read_text()))
    assert sorted(hints) == practice30 and sorted(embedded(src, 'TASK_IDS')) == practice30
    assert embedded(src, 'HINTS') == hints and 'ORACLE: correct-location hints added' in src
    assert embedded(src, 'AGENT_FILES') == arm_files('s0')
    meta = json.loads((HERE / 's3' / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'karthickbalaje/gemma4-s3'
    assert meta['model_sources'] == ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2']


def test_s4_changes_only_the_sampling_values():
    """S4 = S0 with the model card's sampling: temperature 1.0, top_p 0.95, top_k 64. Thinking unchanged."""
    s0, s4 = arm_files('s0'), arm_files('s4')
    assert set(s4) == set(s0)
    assert [k for k in s0 if s4[k] != s0[k]] == ['configs/sampling.yaml']
    old, new = s0['configs/sampling.yaml'], s4['configs/sampling.yaml']
    assert new == old.replace('temperature: 0.2\n', 'temperature: 1.0\n').replace('top_p: 0.95\n',
                                                                                 'top_p: 0.95\ntop_k: 64\n')
    assert 'include_thoughts: true' in new and 'thinking_budget: 4096' in new
    build_arm('s4')
    assert embedded(notebook_source('s4'), 'AGENT_FILES') == s4
    meta = json.loads((HERE / 's4' / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'karthickbalaje/gemma4-s4'
    assert meta['model_sources'] == ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2']
    build_arm('s4_submit')
    assert embedded(notebook_source('s4_submit'), 'AGENT_FILES') == s4
    meta = json.loads((HERE / 's4_submit' / 'kernel-metadata.json').read_text())
    assert meta['enable_gpu'] is False and 'machine_shape' not in meta      # packaging runs on CPU
    assert meta['competition_sources'] == ['gemma-4-developer-agent'] and meta['enable_internet'] is False


def test_s5_changes_only_thinking_and_output_limits():
    """S5 = S0 with thinking_budget 8192 and max_output_tokens 12288; nothing else."""
    s0, s5 = arm_files('s0'), arm_files('s5')
    assert set(s5) == set(s0) and [k for k in s0 if s5[k] != s0[k]] == ['configs/sampling.yaml']
    old, new = s0['configs/sampling.yaml'], s5['configs/sampling.yaml']
    assert new == old.replace('max_output_tokens: 8192', 'max_output_tokens: 12288').replace(
        'thinking_budget: 4096', 'thinking_budget: 8192')
    assert 'temperature: 0.2' in new and 'include_thoughts: true' in new
    build_arm('s5')
    meta = json.loads((HERE / 's5' / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'karthickbalaje/gemma4-s5'
    assert meta['model_sources'] == ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2']
    build_arm('s5_submit')
    assert embedded(notebook_source('s5_submit'), 'AGENT_FILES') == s5


def test_s6_changes_only_the_thinking_budget_to_zero():
    """S6 = S0 with thinking_budget 0 (thinking off); include_thoughts and max_output_tokens unchanged."""
    s0, s6 = arm_files('s0'), arm_files('s6')
    assert set(s6) == set(s0) and [k for k in s0 if s6[k] != s0[k]] == ['configs/sampling.yaml']
    old, new = s0['configs/sampling.yaml'], s6['configs/sampling.yaml']
    assert new == old.replace('thinking_budget: 4096', 'thinking_budget: 0')
    assert 'include_thoughts: true' in new and 'max_output_tokens: 8192' in new
    build_arm('s6')
    meta = json.loads((HERE / 's6' / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'karthickbalaje/gemma4-s6'
    assert meta['model_sources'] == ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2']
    build_arm('s6_submit')
    assert embedded(notebook_source('s6_submit'), 'AGENT_FILES') == s6


def test_s0_58_is_s0_with_turn_cap_on_unused58():
    """S0-58 = S0 plus max_turns 60, on the 58 never-used tasks."""
    s0, s58 = arm_files('s0'), arm_files('s0_58')
    assert [k for k in s0 if s58[k] != s0[k]] == ['eval_config.yaml']
    assert s58['eval_config.yaml'] == s0['eval_config.yaml'].rstrip('\n') + '\n  max_turns: 60\n'
    build_arm('s0_58')
    src = notebook_source('s0_58')
    unused = json.loads((REPO / 'experiments' / 'unused58.json').read_text())
    assert sorted(embedded(src, 'TASK_IDS')) == sorted(unused) and len(unused) == 58
    assert json.loads((HERE / 's0_58' / 'kernel-metadata.json').read_text())['id'] == 'karthickbalaje/gemma4-s0-58'


def test_s2_is_e4b_fixer_then_verifier():
    """S2 = S0's settings with a SequentialAgent: fixer (cannot submit) then verifier (tests, repairs, submits)."""
    s0, s2 = arm_files('s0'), arm_files('s2')
    assert 'agent_class: SequentialAgent' in s2['agent.yaml']
    assert s2['eval_config.yaml'] == s0['eval_config.yaml'] and s2['configs/sampling.yaml'] == s0['configs/sampling.yaml']
    fixer, verifier = s2['sub_agents/fixer.yaml'], s2['sub_agents/verifier.yaml']
    for agent in (fixer, verifier):
        assert 'model: gemma-4-e4b-it-qat-w4a16-ct' in agent and 'adapter:' not in agent
        for tool in ('run_command', 'read_file', 'edit_file', 'write_file', 'get_status'):
            assert f'  - {tool}' in agent, tool
    assert 'submit_patch' not in fixer and '  - submit_patch' in verifier
    assert '<<OFFICIAL SAMPLE PROMPT>>' not in s2['prompts/fixer.md']
    assert s2['prompts/fixer.md'].endswith(s0['prompts/system.md'].strip() + '\n') or \
        s0['prompts/system.md'].strip() in s2['prompts/fixer.md']
    assert not any(k.startswith('adapters/') for k in s2)
    build_arm('s2')
    meta = json.loads((HERE / 's2' / 'kernel-metadata.json').read_text())
    assert meta['id'] == 'karthickbalaje/gemma4-s2'
    assert meta['model_sources'] == ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2']
    assert embedded(notebook_source('s2'), 'AGENT_FILES') == s2


def test_default_build_unchanged():
    out = subprocess.run([sys.executable, str(HERE / 'build_notebooks.py')], capture_output=True, text=True, check=True)
    assert out.stdout.count('wrote') == 4
    assert 'HINTS = ' not in notebook_source('practice30')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all build tests passed')
