import pytest

from ssgrpo.engine.sparsespec_capacity import CAPACITIES, CapacitySampler, probe_specs, summarize_window


def test_abba_changes_only_capacity_and_stays_inside_sparse_metadata_limit():
    specs = probe_specs()
    assert [p["kv_capacity"] for p in specs] == [131072, 245760, 245760, 131072]
    assert len({p["label"] for p in specs}) == 4
    assert max(CAPACITIES) < 256 * 1024


def test_window_counts_committed_tokens_and_weights_residency_by_elapsed_time():
    rows = [{"dt_s": 1., "resident": 10, "parked": 1, "emitted": 30, "drafted": 40, "accepted": 20},
            {"dt_s": 3., "resident": 30, "parked": 3, "emitted": 50, "drafted": 60, "accepted": 50}]
    result = summarize_window(rows, 4.1)
    assert result["tokens_emitted"] == 80
    assert result["tokens_per_s"] == pytest.approx(80 / 4.1)
    assert result["resident_time_mean"] == 25
    assert result["parked_time_mean"] == 2.5
    assert result["acceptance"] == .7


@pytest.mark.parametrize("dt,resident,emitted,drafted,accepted,elapsed", [
    (0., 1, 1, 1, 1, 1.), (1., 0, 1, 1, 1, 1.), (1., 1, -1, 1, 1, 1.),
    (1., 1, 1, 1, 2, 1.), (2., 1, 1, 1, 1, 1.),
])
def test_invalid_window_fails(dt, resident, emitted, drafted, accepted, elapsed):
    with pytest.raises(ValueError):
        summarize_window([{"dt_s": dt, "resident": resident, "parked": 0,
                           "emitted": emitted, "drafted": drafted, "accepted": accepted}], elapsed)


def test_utilization_excludes_warmup_and_missing_data_stays_unknown():
    sampler = CapacitySampler()
    assert sampler.window_utilization(1, 2)["mean_percent"] is None
    sampler.utilization = [{"t": 0., "gpu_percent": 99}, {"t": 1., "gpu_percent": 20},
                           {"t": 2., "gpu_percent": 40}, {"t": 3., "gpu_percent": 100}]
    assert sampler.window_utilization(1, 2) == {"n_samples": 2, "mean_percent": 30., "min_percent": 20, "max_percent": 40}
