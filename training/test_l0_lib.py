"""Checks for training/l0_lib.py (pure functions used by the L0 training notebook).
Run: python training/test_l0_lib.py"""

from l0_lib import (completion_targets, epoch_hours, fit_time_model, select_turns,
                    stratified_sample, task_overlap)


def turn(n, p=10, c=3, finish='tool_calls', bad=()):
    return {'turn': n, 'prompt_token_ids': list(range(p)), 'completion_token_ids': list(range(100, 100 + c)),
            'finish_reason': finish, 'native_tool_schema_violations': list(bad)}


def episode(turns, after_submit=(), task='t1'):
    return {'task_id': task, 'sft_examples': turns,
            'native_recovery_flags': {'tool_turns_after_last_submit': list(after_submit),
                                      'schema_invalid_tool_calls': 0}}


def test_select_keeps_clean_turns_and_reports_drops():
    ep = episode([turn(0), turn(1, bad=['x']), turn(2, finish='length'), turn(3, p=50), turn(4)],
                 after_submit=[{'turn': 4, 'tools': ['get_status']}])   # the kit's real format
    kept, dropped = select_turns([ep], max_len=20)
    assert [t['turn'] for t in kept] == [0]
    assert dropped == {'schema_violation': 1, 'bad_finish': 1, 'too_long': 1, 'after_submit': 1}


def test_select_keeps_stop_turns():
    kept, _ = select_turns([episode([turn(0, finish='stop')])], max_len=100)
    assert len(kept) == 1


def test_completion_targets_line_up_with_logits_to_keep():
    """input = prompt + completion; with logits_to_keep = C + 1 the first C logits predict the C completion tokens."""
    ids, keep, targets = completion_targets(turn(0, p=4, c=3))
    assert ids == [0, 1, 2, 3, 100, 101, 102]
    assert keep == 4 and targets == [100, 101, 102]
    # the logit at kept index i sits at sequence position len(ids) - keep + i and must predict ids[that + 1]
    for i, t in enumerate(targets):
        assert ids[len(ids) - keep + i + 1] == t


def test_stratified_sample_spans_lengths_and_is_seeded():
    turns = [turn(i, p=i) for i in range(1, 101)]
    a = stratified_sample(turns, 10, seed=1)
    assert a == stratified_sample(turns, 10, seed=1) and len(a) == 10
    lens = sorted(len(t['prompt_token_ids']) for t in a)
    assert lens[0] <= 10 and lens[-1] > 90          # one draw from each length decile


def test_fit_and_project_epoch_hours():
    lens = [1000, 2000, 3000, 4000]
    secs = [12.0, 22.0, 32.0, 42.0]                  # 2 s + 10 ms per token
    a, b = fit_time_model(lens, secs)
    assert abs(a - 2.0) < 1e-6 and abs(b - 0.01) < 1e-9
    assert abs(epoch_hours((a, b), [3600 * 100 - 200] * 1) - 1.0) < 1e-6


def test_task_overlap():
    eps = [episode([], task='a'), episode([], task='b')]
    assert task_overlap(eps, {'b', 'c'}) == ['b']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all l0_lib tests passed')
