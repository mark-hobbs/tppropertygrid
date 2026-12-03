"""Typing for the Numba CPU dispatcher used by the solver."""

from collections.abc import Callable
from typing import ParamSpec, Protocol, TypeVar, cast, overload

from numba import njit as _njit

_P = ParamSpec("_P")
_R = TypeVar("_R", covariant=True)


class CompiledFunction(Protocol[_P, _R]):
    @property
    def py_func(self) -> Callable[_P, _R]: ...

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R: ...


class _JitDecorator(Protocol):
    def __call__(self, function: Callable[_P, _R], /) -> CompiledFunction[_P, _R]: ...


class _Jit(Protocol):
    @overload
    def __call__(self, function: Callable[_P, _R], /) -> CompiledFunction[_P, _R]: ...

    @overload
    def __call__(
        self,
        *,
        cache: bool = False,
        error_model: str = "python",
        parallel: bool = False,
    ) -> _JitDecorator: ...


njit = cast(_Jit, _njit)
