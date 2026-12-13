import array

import numpy as np
import pytest

from ssgrpo.engine.sparsespec_relocation import convert_selected_indices


def test_unsorted_topk_counterexample_converts_every_entry():
    # Original GPU order [8,2,7] is reversed when copied to host.
    selected = np.array([7, 2, 8], dtype=np.int32)[:, None, None]
    converted = convert_selected_indices(selected, array.array("i", range(10)), 3, 10, 10)
    assert converted[:, 0, 0].tolist() == [-3, -8, -2]


def test_chunked_partial_moves_preserve_arbitrary_negative_and_positive_order():
    selected = np.array([7, 2, 8], dtype=np.int32)[:, None, None]
    convert_selected_indices(selected, array.array("i", range(10)), 3, 2, 2)
    assert selected[:, 0, 0].tolist() == [7, 2, -2]
    convert_selected_indices(selected, array.array("i", range(8)), 3, 5, 3)
    assert selected[:, 0, 0].tolist() == [-3, 2, -2]
    convert_selected_indices(selected, array.array("i", range(5)), 3, 10, 5)
    assert selected[:, 0, 0].tolist() == [-3, -8, -2]


def test_multihead_unsorted_selection_survives_relocation_to_different_physical_pages():
    rng = np.random.default_rng(341)
    original_pages = np.array([50, 3, 80, 4, 12, 7, 90, 15, 18, 2], dtype=np.int32)
    restored_pages = np.array([160, 104, 191, 106, 108, 102, 199, 110, 133, 105], dtype=np.int32)
    positions = rng.integers(0, 9, size=(4, 2, 3))
    selected = original_pages[positions].copy()
    remaining = array.array("i", original_pages.tolist())
    host = 0
    for count in (1, 3, 2, 4):
        host += count
        convert_selected_indices(selected, remaining, len(selected), host, count)
        del remaining[-count:]
    assert np.all(selected < 0)
    assert np.array_equal(restored_pages[selected], restored_pages[positions])


@pytest.mark.parametrize("selected,indices,count,host,length", [
    ([20], [0, 1], 1, 2, 2), ([-3], [0, 1], 1, 2, 2),
    ([0], [0, 1], 2, 2, 2), ([0], [0, 1], 1, 1, 2),
    ([0], [0, 1], 1, 0, 0),
])
def test_invalid_or_stale_metadata_fails_closed(selected, indices, count, host, length):
    values = np.array(selected, dtype=np.int32)[:, None, None]
    with pytest.raises(ValueError):
        convert_selected_indices(values, array.array("i", indices), count, host, length)
