"""Invalidate cached CUDA kernels when shared package code changes.

Numba includes values captured by a kernel's closure in its cache key. The
kernel factories capture a tuple containing a dimension and a source hash, so
edits to shared equation-of-state or transport routines trigger recompilation
on the next run, even if the kernel's own source file is unchanged.
"""

from hashlib import sha256
from importlib.resources import files
from importlib.resources.abc import Traversable

KernelSpecification = tuple[int, str]


def _source_revision() -> str:
    """Hash package-relative paths and Python sources in a deterministic order."""
    digest = sha256()

    def add_sources(directory: Traversable, prefix: str = "") -> None:
        """Include each Python source path and content digest in the package hash."""
        for entry in sorted(directory.iterdir(), key=lambda path: path.name):
            path = prefix + entry.name
            if entry.is_dir():
                add_sources(entry, path + "/")
            elif path.endswith(".py") and entry.is_file():
                digest.update(path.encode())
                digest.update(b"\0")
                digest.update(sha256(entry.read_bytes()).digest())

    add_sources(files("tppropertygrid"))
    return digest.hexdigest()


# Compute the source fingerprint once when this module is imported.
_SOURCE_REVISION = _source_revision()


def kernel_specification(count: int) -> KernelSpecification:
    """Return the dimension and source hash captured by a kernel factory.

    Parameters
    ----------
    count : int
        Fixed component count for flash, temperature and phase properties,
        or output property count for mixture assembly.

    Returns
    -------
    tuple of int and str
        Dimension followed by the package source hash used in the cache key.
    """
    return count, _SOURCE_REVISION
