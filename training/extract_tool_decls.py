"""S1v2 Task 1: save the 6 tool declarations exactly as the harness sends them to vLLM on Kaggle.

Why not regenerate them locally: the descriptions are the tools' docstrings, and Python 3.13+ strips docstring
indentation at compile time, while Kaggle's Python keeps it. A local rebuild differs by about 20 tokens (found by
gate D1 on 2026-11-15). The S1 kit (`dmitriigluzdov/gemma-4-serving-and-lora-verification-kit`, CC BY 4.0) stores
the exact requests this harness sent on Kaggle, so we copy the declarations of the 6 tools our agent declares, in
agent.yaml order. A local rebuild is still made and compared, as a sanity check on names and parameters.

Run with the harness venv: .venv-harness/Scripts/python training/extract_tool_decls.py
Writes data/s1v2/tools.json (git-ignored).
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'data' / 'harness' / 'src'))
KIT = REPO / 'data' / 's1v2' / 'kit' / 'lora_native_resolved.jsonl'
DECLARED = ['run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch']   # S0's agent.yaml


def local_params():
    from google.adk.models.lite_llm import _function_declaration_to_tool_param
    from google.adk.tools.function_tool import FunctionTool
    from swegemma.context import SwegemmaContext
    tools = SwegemmaContext().create_tools()
    return {n: _function_declaration_to_tool_param(FunctionTool(tools[n])._get_declaration()) for n in DECLARED}


def kit_params():
    with open(KIT, encoding='utf-8') as f:
        req = json.loads(f.readline())['sft_examples'][0]['request']
    return {t['function']['name']: t for t in req['tools']}


def main():
    kit, local = kit_params(), local_params()
    out = []
    for n in DECLARED:
        k, l = kit[n]['function'], local[n]['function']
        assert k['parameters'] == l['parameters'], f'{n}: parameters differ between kit and local harness'
        assert ' '.join(k['description'].split()) == ' '.join(l['description'].split()), f'{n}: description words differ'
        out.append(kit[n])
    path = REPO / 'data' / 's1v2' / 'tools.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding='utf-8')
    print('wrote', path, [p['function']['name'] for p in out], '(kit text; matches local harness up to whitespace)')


if __name__ == '__main__':
    main()
