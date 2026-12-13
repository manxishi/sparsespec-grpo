import pytest

from ssgrpo.engine.sparsespec_profile import StageTimers, log_intervals


def test_timers_preserve_values_arguments_and_restore_after_error():
    class Example:
        def call(self, value, *, fail=False):
            if fail:
                raise RuntimeError("original failure")
            return value + 1

    original = Example.call
    timers = StageTimers(clock=iter([1., 3., 4., 7.]).__next__)
    with pytest.raises(RuntimeError, match="original failure"):
        with timers.patch(Example, "call", "example"):
            assert Example().call(4) == 5
            Example().call(4, fail=True)
    assert Example.call is original
    assert timers.stages == {"example": {"calls": 2, "wall_s": 5., "max_s": 3.}}


def test_inherited_patch_does_not_leave_an_override():
    class Parent:
        def call(self):
            return 1

    class Child(Parent):
        pass

    with StageTimers().patch(Child, "call", "inherited"):
        assert Child().call() == 1
    assert "call" not in vars(Child)
    assert Child.call is Parent.call


def test_saved_intervals_include_prefill_and_sum_to_last_timestamp():
    rows = [{"i": 0, "t_start": 10., "t": 12., "active_seqs": 128, "tokens_emitted": 2},
            {"i": 1, "t_start": 10., "t": 13., "active_seqs": 64, "tokens_emitted": 3}]
    summary = log_intervals(rows)
    assert summary["logged_wall_s"] == 3.
    assert summary["output_tokens"] == 5
    assert summary["iterations"] == 2
    assert summary["top10_intervals"][0]["wall_s"] == 2.
    assert summary["intervals_over_1s"] == 1
    assert summary["wall_in_intervals_over_1s"] == 2.


@pytest.mark.parametrize("rows", [[],
    [{"i": 1, "t_start": 10., "t": 12., "active_seqs": 1, "tokens_emitted": 1}],
    [{"i": 0, "t_start": 10., "t": 9., "active_seqs": 1, "tokens_emitted": 1}],
])
def test_invalid_log_intervals_fail(rows):
    with pytest.raises(ValueError):
        log_intervals(rows)
