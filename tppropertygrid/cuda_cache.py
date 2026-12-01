"""Cache keys for CUDA kernels that call equations in other source files."""

from hashlib import sha256
from importlib.resources import files


def _source_revision():
    digest = sha256()
    source = files(__package__)
    for entry in sorted(source.iterdir(), key=lambda path: path.name):
        if entry.name.endswith(".py"):
            digest.update(entry.name.encode())
            digest.update(b"\0")
            digest.update(entry.read_bytes())
    return digest.hexdigest()


_SOURCE_REVISION = _source_revision()


def kernel_specification(count):
    """Attach the package source revision to a captured kernel dimension.

    Numba includes closure values in cache keys. This makes an edit to a shared
    EOS or transport routine invalidate callers in other modules as well.
    """
    return count, _SOURCE_REVISION
