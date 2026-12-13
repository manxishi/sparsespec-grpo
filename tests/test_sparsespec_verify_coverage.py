"""VERIFY audits must cover the same request's actual sparse draft block."""

import pytest

from ssgrpo.engine.sparsespec_verify_diagnostic import SparseVerifyCoverage


def complete(coverage, event):
    for layer in coverage.layers:
        coverage.record(event, layer)


def test_early_full_context_verifications_do_not_use_post_sparse_audit_budget():
    coverage = SparseVerifyCoverage((0, 27), limit=1)
    for forward in range(1, 21):
        coverage.observe(3, "DRAFT", 2 * forward - 1, 116, 116)
        assert coverage.observe(3, "VERIFY", 2 * forward, 117, 117) is None
    coverage.observe(3, "DRAFT", 41, 140, 128)
    event = coverage.observe(3, "VERIFY", 42, 141, 141)
    assert event["request_id"] == 3 and event["sparse_draft_forward"] == 41
    assert event["sparse_draft_loaded_tokens"] < event["sparse_draft_context_tokens"]
    complete(coverage, event)
    coverage.require_complete()
    assert coverage.summary()["complete_request_rounds"] == 1


def test_sparse_draft_of_another_request_cannot_qualify_a_verify():
    coverage = SparseVerifyCoverage((0, 27))
    coverage.observe(7, "DRAFT", 1, 140, 128)
    assert coverage.observe(8, "VERIFY", 2, 150, 150) is None
    with pytest.raises(RuntimeError, match="No complete same-request VERIFY"):
        coverage.require_complete()
    event = coverage.observe(7, "VERIFY", 3, 141, 141)
    complete(coverage, event)
    assert coverage.summary()["audited_request_ids"] == [7]


def test_sparse_evidence_is_consumed_at_next_verify_not_reused_in_later_blocks():
    coverage = SparseVerifyCoverage((0, 27))
    coverage.observe(3, "DRAFT", 1, 140, 128)
    complete(coverage, coverage.observe(3, "VERIFY", 2, 141, 141))
    assert coverage.observe(3, "VERIFY", 3, 142, 142) is None
    coverage.observe(3, "DRAFT", 4, 150, 128)
    complete(coverage, coverage.observe(3, "VERIFY", 5, 151, 151))
    assert coverage.summary()["complete_request_rounds"] == 2


def test_all_selected_request_rounds_need_every_required_attention_layer():
    coverage = SparseVerifyCoverage((0, 27))
    coverage.observe(3, "DRAFT", 1, 140, 128)
    event = coverage.observe(3, "VERIFY", 2, 141, 141)
    coverage.record(event, 0)
    with pytest.raises(RuntimeError, match="No complete same-request VERIFY"):
        coverage.require_complete()
    coverage.record(event, 27)
    coverage.require_complete()


def test_audit_limit_bounds_eligible_request_rounds_and_ignores_batch_slot_order():
    coverage = SparseVerifyCoverage((0, 27), limit=1)
    coverage.observe(7, "DRAFT", 1, 140, 128)
    coverage.observe(3, "DRAFT", 1, 150, 128)
    event = coverage.observe(3, "VERIFY", 2, 151, 151)
    complete(coverage, event)
    assert coverage.observe(7, "VERIFY", 2, 141, 141) is None
    assert coverage.summary()["selected_request_rounds"] == 1
    assert coverage.summary()["audited_request_ids"] == [3]


def test_a_sparse_draft_without_a_subsequent_audited_verify_cannot_pass():
    coverage = SparseVerifyCoverage((0, 27))
    coverage.observe(3, "DRAFT", 1, 140, 128)
    with pytest.raises(RuntimeError, match="No complete same-request VERIFY"):
        coverage.require_complete()


def test_duplicate_or_unselected_layer_records_fail_closed():
    coverage = SparseVerifyCoverage((0, 27))
    coverage.observe(3, "DRAFT", 1, 140, 128)
    event = coverage.observe(3, "VERIFY", 2, 141, 141)
    coverage.record(event, 0)
    with pytest.raises(RuntimeError, match="Duplicate attention audit"):
        coverage.record(event, 0)
    with pytest.raises(RuntimeError, match="does not match a selected"):
        coverage.record(event, 1)
