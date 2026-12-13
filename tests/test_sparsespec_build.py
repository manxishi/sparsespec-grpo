"""Source-patch invariants without importing GPU packages."""

from pathlib import Path

import pytest

from ssgrpo.engine.sparsespec_build import replace_once


def test_patch_rejects_missing_or_ambiguous_source(tmp_path: Path):
    path = tmp_path / "source.py"
    path.write_text("old\nold\n")
    with pytest.raises(RuntimeError, match="got 2"):
        replace_once(path, "old", "new")
    assert path.read_text() == "old\nold\n"
    with pytest.raises(RuntimeError, match="got 0"):
        replace_once(path, "missing", "new")


def test_patch_changes_only_expected_location(tmp_path: Path):
    path = tmp_path / "source.py"
    path.write_text("before\nold\nafter\n")
    replace_once(path, "old", "new")
    assert path.read_text() == "before\nnew\nafter\n"
