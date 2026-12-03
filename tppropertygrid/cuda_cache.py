"""Invalidate cached CUDA kernels when shared package code changes.

Numba includes values captured by a kernel's closure in its cache key. The
kernel factories capture a tuple containing a dimension and a source hash, so
edits to shared equation-of-state or transport routines trigger recompilation
on the next run, even if the kernel's own source file is unchanged.
"""

from hashlib import sha256
from importlib.resources import files

KernelSpecification = tuple[int, str]


def _source_revision() -> str:
    """Hash the names and contents of the package's top-level .py files.

    Sorting by name keeps the SHA-256 digest independent of directory order.
    """
    digest = sha256()
    source = files(__package__)
    for entry in sorted(source.iterdir(), key=lambda path: path.name):
        if entry.name.endswith(".py"):
            digest.update(entry.name.encode())
            digest.update(b"\0")
            digest.update(entry.read_bytes())
    return digest.hexdigest()


# Compute the source fingerprint once when this module is imported.
_SOURCE_REVISION = _source_revision()


def kernel_specification(count: int) -> KernelSpecification:
    """Return the fixed kernel dimension and source hash as a tuple.

    ``count`` is the dimension the kernel reads as ``specification[0]``. It is
    the number of fluid components (20) for the flash, temperature and
    phase-property kernels, or the number of output properties (7) for the
    mixture kernel. The flash and mixture kernels also receive a ``count``
    array at launch that stores the number of phases at each state.

    The source hash is the second tuple element. Capturing the tuple makes
    the hash part of Numba's cache key, even though the kernel only reads the
    dimension.
    """
    return count, _SOURCE_REVISION
