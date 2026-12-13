"""Prevent a silently ignored HF cache keyword from invalidating diagnostics."""

import pytest

from ssgrpo.engine.sparsespec_matched_reference import cache_argument, check_cache_growth


class PinnedHF:
    def forward(self, input_ids, past_key_values=None, **kwargs):
        pass


class NewerHF:
    def forward(self, input_ids, cache=None, **kwargs):
        pass


class NoExplicitCache:
    def forward(self, input_ids, **kwargs):
        pass


class FakeCache:
    def __init__(self, lengths):
        self.lengths = lengths

    def get_seq_length(self, layer):
        return self.lengths[layer]


def test_cache_keyword_must_match_explicit_forward_parameter():
    assert cache_argument(PinnedHF()) == "past_key_values"
    assert cache_argument(NewerHF()) == "cache"
    with pytest.raises(ValueError, match="no recognized explicit cache"):
        cache_argument(NoExplicitCache())


def test_cache_history_must_grow_across_every_layer():
    assert check_cache_growth(FakeCache([256, 256]), 256, 2) == [256, 256]
    assert check_cache_growth(FakeCache([512, 512]), 512, 2) == [512, 512]
    with pytest.raises(RuntimeError, match="did not retain every layer"):
        check_cache_growth(FakeCache([256, 0]), 256, 2)
    with pytest.raises(RuntimeError, match="did not retain every layer"):
        check_cache_growth(FakeCache([16, 16]), 272, 2)
