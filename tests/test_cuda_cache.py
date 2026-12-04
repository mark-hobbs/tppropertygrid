"""Tests for CUDA kernel cache invalidation when package sources change."""

from pathlib import Path

import pytest

from tppropertygrid.cuda import cache


def test_source_revision_includes_shared_and_cuda_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that edits in either source tree change the cache key."""

    def package_files(package: str) -> Path:
        assert package == "tppropertygrid"
        return tmp_path

    monkeypatch.setattr(cache, "files", package_files)
    shared_source = tmp_path / "thermodynamicoperations" / "flashops" / "tp_flash.py"
    cuda_source = tmp_path / "cuda" / "flash.py"
    shared_source.parent.mkdir(parents=True)
    cuda_source.parent.mkdir()
    shared_source.write_text("code = 1\n")
    cuda_source.write_text("code = 2\n")
    original = cache._source_revision()

    shared_source.write_text("code = 3\n")
    after_shared_edit = cache._source_revision()
    assert after_shared_edit != original

    cuda_source.write_text("code = 4\n")
    after_cuda_edit = cache._source_revision()
    assert after_cuda_edit != after_shared_edit

    cuda_source.rename(cuda_source.with_name("equations.py"))
    assert cache._source_revision() != after_cuda_edit
