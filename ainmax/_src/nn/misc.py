from typing import Literal, overload

import equinox as eqx
from jax import nn as jnn, numpy as jnp

from ainmax._src.axis import Axis, AxisSelection
from ainmax._src.feidhm import (
    array,
    clip,
    ensure_named,
    expm1,
    log,
    mean as ax_mean,
    rsqrt,
    wrap_axiswise_call,
    wrap_elementwise_unary_op,
    wrap_reduction_call,
)
from ainmax._src.random import split, uniform
from ainmax._src.typing import NamedArray, NamedArrayLike


def inverse_softplus(x: NamedArrayLike) -> NamedArray:
    """ """

    x = ensure_named("inverse_softplus", x)

    if jnp.issubdtype(x.dtype, jnp.complexfloating):
        raise TypeError(f"inv_softplus does not support complex inputs. Got {x.dtype}")

    x = eqx.error_if(x, x < 0, "invsere_softplus requires strictly psoitive inputs. ")
    return x + log(-expm1(-x))


def logmeanexp(a: NamedArrayLike, axis: AxisSelection, keepdims: bool = False, where: NamedArrayLike | None = None):
    return wrap_reduction_call(jnn.logsumexp)(a, axis, where=where, keepdims=keepdims)


@overload
def logsumexp(
    a: NamedArrayLike,
    axis: AxisSelection | None = None,
    b: NamedArrayLike | None = None,
    keepdims: bool = False,
    return_sign: Literal[False] = False,
    where: NamedArrayLike | None = None,
) -> NamedArray: ...


@overload
def logsumexp(
    a: NamedArrayLike,
    axis: AxisSelection | None = None,
    b: NamedArrayLike | None = None,
    keepdims: bool = False,
    *,
    return_sign: Literal[True],
    where: NamedArrayLike | None = None,
) -> tuple[NamedArray, NamedArray]: ...


def logsumexp(
    a: NamedArrayLike,
    axis: AxisSelection | None = None,
    b: NamedArrayLike | None = None,
    keepdims: bool = False,
    return_sign: bool = False,
    where: NamedArrayLike | None = None,
) -> NamedArray | tuple[NamedArray, NamedArray]:
    """Compute the log of the sum of exponentials over a selected axis."""

    return wrap_reduction_call(jnn.logsumexp)(a, axis, b, keepdims=keepdims, return_sign=return_sign, where=where)


def softmax(x: NamedArrayLike, axis: AxisSelection, *, where: NamedArrayLike | None = None) -> NamedArray:
    return wrap_axiswise_call(jnn.softmax)(x, axis, where=where)


def log_softmax(x: NamedArrayLike, axis: AxisSelection, *, where: NamedArrayLike | None = None) -> NamedArray:
    return wrap_axiswise_call(jnn.log_softmax)(x, axis, where=where)


def standardize(
    x: NamedArrayLike,
    axis: AxisSelection,
    mean: NamedArrayLike | None = None,
    variance: NamedArrayLike | None = None,
    epsilon: NamedArrayLike = 1e-5,
    where: NamedArrayLike | None = None,
    *,
    algorithm: Literal["stable", "fast"] = "stable",
) -> NamedArray:
    """Shift and scale `x` to zero mean and unit variance over the selected axes.

    Everything is aligned by axis *name*: `mean`, `variance` and `where` should have the reduced axes omitted (not
    kept with size 1, as in `jax.nn.standardize`), and may cover any subset of the other axes of `x`.

    Args:
        mean, variance: precomputed statistics; computed from `x` (over `where`) if omitted.
        epsilon: added to the variance before the inverse square root.
        where: mask of the elements that enter the statistics. Masked elements are still standardized.
        algorithm: `"stable"` uses the two-pass `mean((x - mean)**2)`. `"fast"` uses `mean(x**2) - mean**2`
            (clipped at 0), which saves a pass but loses all precision when `|mean| >> std`.
    """
    x = ensure_named("standardize", x)
    mask = None if where is None else ensure_named("standardize", where)

    mean = ax_mean(x, axis, where=mask) if mean is None else ensure_named("standardize", mean)
    if variance is None:
        if algorithm == "stable":
            centered = x - mean
            variance = ax_mean((centered * centered.conj()).real, axis, where=mask)
        elif algorithm == "fast":
            variance = clip(ax_mean((x * x.conj()).real, axis, where=mask) - (mean * mean.conj()).real, min=0)
        else:
            raise ValueError(f"unknown algorithm {algorithm!r}, expected 'stable' or 'fast'")
    else:
        variance = ensure_named("standardize", variance)

    return (x - mean) * rsqrt(variance + ensure_named("standardize", epsilon))


def one_hot(x: NamedArrayLike, axis: Axis, *, dtype=None) -> NamedArray:
    """One-hot encode integer labels along a new axis.

    Args:
        x: integer labels. Entries outside `[0, axis.size)` encode as all zeros, as in `jax.nn.one_hot`.
        axis: the new class axis (name and number of classes). It is appended as the last axis of the result.
        dtype: output dtype (`jax.nn.one_hot` default if omitted).
    """
    x = ensure_named("one_hot", x)
    if axis.name is None:
        raise ValueError("one_hot: the class axis must be named")
    if any(ax.name == axis.name for ax in x.axes):
        raise ValueError(f"one_hot: axis {axis.name!r} already exists in {x.axes}")

    return array(jnn.one_hot(x.array, axis.size, dtype=dtype), (*x.axes, axis))


def log1mexp(x: NamedArrayLike) -> NamedArray:
    return wrap_elementwise_unary_op(jnn.log1mexp)(x)


def default_rand_init(key, shape, dtype, limit):
    if jnp.issubdtype(dtype, jnp.complexfloating):
        float_dtype = jnp.finfo(dtype).dtype
        re_key, im_key = split(key)

        real_part = uniform(re_key, shape, float_dtype, -limit, limit)
        imag_part = uniform(im_key, shape, float_dtype, -limit, limit)
        return real_part + 1j * imag_part

    return uniform(key, shape, dtype, -limit, limit)
