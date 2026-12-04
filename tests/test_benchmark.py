"""Tests for resolving, verifying and caching the JMH annotation processor."""

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.error import URLError

import pytest

from benchmarks import benchmark


@pytest.fixture
def processor_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate the processor cache and local Maven repository for each test."""
    monkeypatch.setenv("MAVEN_REPOSITORY", str(tmp_path / "maven"))
    monkeypatch.setattr(benchmark, "REFERENCE_OUTPUT", tmp_path / "reference")
    return tmp_path / "reference" / "jmh" / "jmh-generator-annprocess-1.37.jar"


def test_processor_download_and_offline_reuse(
    processor_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that a downloaded processor can be reused offline."""
    data = b"test processor"
    monkeypatch.setattr(
        benchmark, "JMH_PROCESSOR_SHA256", hashlib.sha256(data).hexdigest()
    )
    requests = []

    def download(url: str, *, timeout: int) -> BytesIO:
        requests.append(url)
        assert timeout == 30
        return BytesIO(data)

    monkeypatch.setattr(benchmark, "urlopen", download)
    assert benchmark._jmh_processor() == processor_cache
    assert processor_cache.read_bytes() == data
    assert benchmark._jmh_processor() == processor_cache
    assert len(requests) == 1
    assert requests[0].endswith("/1.37/jmh-generator-annprocess-1.37.jar")


def test_processor_reuses_maven_repository(
    processor_cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that a locally installed processor avoids a download."""
    processor = (
        tmp_path
        / "maven/org/openjdk/jmh/jmh-generator-annprocess/1.37/jmh-generator-annprocess-1.37.jar"
    )
    processor.parent.mkdir(parents=True)
    processor.write_bytes(b"existing processor")
    monkeypatch.setattr(
        benchmark, "urlopen", lambda *a, **k: pytest.fail("unexpected download")
    )
    assert benchmark._jmh_processor() == processor
    assert not processor_cache.exists()


@pytest.mark.parametrize("failure", ["network", "checksum"])
def test_processor_failed_download_is_not_cached(
    processor_cache: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Ensure a network or checksum failure leaves no cached JAR."""

    def download(*args: object, **kwargs: object) -> BytesIO:
        if failure == "network":
            raise URLError("offline")
        return BytesIO(b"invalid download")

    monkeypatch.setattr(benchmark, "urlopen", download)
    error, message = (
        (RuntimeError, "Check network access")
        if failure == "network"
        else (ValueError, "checksum mismatch")
    )
    with pytest.raises(error, match=message):
        benchmark._jmh_processor()
    assert not processor_cache.exists()
