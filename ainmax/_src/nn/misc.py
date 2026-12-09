from typing import Literal, overload

import equinox as eqx
from jax import nn as jnn, numpy as jnp

from ainmax._src.axis import Axis, AxisSelection, AxisSelector
from ainmax._src.axis_util import axis_index
from ainmax._src.feidhm import (
    array,
    clip,
    ensure_named,
    expm1,
    log,
    mean as ax_mean,
    rsqrt,
    transpose as transpose,
    wrap_axiswise_call,
    wrap_elementwise_unary_op,
    wrap_reduction_call,
)
from ainmax._src.hof import vmap as vmap
from ainmax._src.random import split, uniform
from ainmax._src.typing import NamedArray, NamedArrayLike


def inverse_softplus(x: NamedArrayLike) -> NamedArray:
    """Compute the inverse of the softplus function elementwise."""

    x = ensure_named("inverse_softplus", x)

    if jnp.issubdtype(x.dtype, jnp.complexfloating):
        raise TypeError(f"inv_softplus does not support complex inputs. Got {x.dtype}")

    x = array(
        eqx.error_if(x.array, x.array <= 0, "inverse_softplus requires strictly positive inputs."),
        x.axes,
    )
    return x + log(-expm1(-x))


def logmeanexp(a: NamedArrayLike, axis: AxisSelection, keepdims: bool = False, where: NamedArrayLike | None = None):
    """Compute ``log(mean(exp(a)))`` over the selected named axes."""
    return wrap_reduction_call(jnn.logmeanexp)(a, axis, where=where, keepdims=keepdims)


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

    return wrap_reduction_call(jnn.logsumexp, named_array_kwargs=("b",))(
        a, axis, keepdims=keepdims, return_sign=return_sign, where=where, b=b
    )


def softmax(x: NamedArrayLike, axis: AxisSelection, *, where: NamedArrayLike | None = None) -> NamedArray:
    """Compute a softmax over the selected named axes."""
    return wrap_axiswise_call(jnn.softmax)(x, axis, where=where)


def log_softmax(x: NamedArrayLike, axis: AxisSelection, *, where: NamedArrayLike | None = None) -> NamedArray:
    """Compute a log-softmax over the selected named axes."""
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


@overload
def dot_product_attention(
    query: NamedArrayLike,
    key: NamedArrayLike,
    value: NamedArrayLike,
    bias: NamedArrayLike | None = None,
    mask: NamedArrayLike | None = None,
    *,
    query_axis: AxisSelector,
    key_axis: AxisSelector,
    head_axis: AxisSelector,
    key_value_head_axis: AxisSelector,
    feature_axis: AxisSelector,
    scale: float | None = None,
    is_causal: bool = False,
    query_seq_lengths: NamedArrayLike | None = None,
    key_value_seq_lengths: NamedArrayLike | None = None,
    local_window_size: int | tuple[int, int] | None = None,
    implementation: Literal["xla", "cudnn"] | None = None,
    return_residual: Literal[False] = False,
) -> NamedArray: ...


@overload
def dot_product_attention(
    query: NamedArrayLike,
    key: NamedArrayLike,
    value: NamedArrayLike,
    bias: NamedArrayLike | None = None,
    mask: NamedArrayLike | None = None,
    *,
    query_axis: AxisSelector,
    key_axis: AxisSelector,
    head_axis: AxisSelector,
    key_value_head_axis: AxisSelector,
    feature_axis: AxisSelector,
    scale: float | None = None,
    is_causal: bool = False,
    query_seq_lengths: NamedArrayLike | None = None,
    key_value_seq_lengths: NamedArrayLike | None = None,
    local_window_size: int | tuple[int, int] | None = None,
    implementation: Literal["xla", "cudnn"] | None = None,
    return_residual: Literal[True],
) -> tuple[NamedArray, NamedArray]: ...


def dot_product_attention(
    query: NamedArrayLike,
    key: NamedArrayLike,
    value: NamedArrayLike,
    bias: NamedArrayLike | None = None,
    mask: NamedArrayLike | None = None,
    *,
    query_axis: AxisSelector,
    key_axis: AxisSelector,
    head_axis: AxisSelector,
    key_value_head_axis: AxisSelector,
    feature_axis: AxisSelector,
    scale: float | None = None,
    is_causal: bool = False,
    query_seq_lengths: NamedArrayLike | None = None,
    key_value_seq_lengths: NamedArrayLike | None = None,
    local_window_size: int | tuple[int, int] | None = None,
    implementation: Literal["xla", "cudnn"] | None = None,
    return_residual: bool = False,
) -> NamedArray | tuple[NamedArray, ...]:
    """Scaled dot-product attention over named axes (wraps `jax.nn.dot_product_attention`).

    Computes `softmax(scale * q k^T + bias) v` per head. Unlike the JAX function there is no fixed `BTNH` layout:
    the roles are given by axis selectors and every other axis is a batch axis, mapped with `vmap` (so any number of
    batch axes, in any order, and their shardings are preserved).

    Args:
        query: array with `query_axis`, `head_axis` and `feature_axis`.
        key: array with `key_axis`, `key_value_head_axis` and the same `feature_axis` (by name) as `query`.
        value: array with the same `key_axis`, `key_value_head_axis` and `feature_axis` (by name and size) as `key`.
        bias: optional additive logit bias. May have any subset of `head_axis`, `query_axis`, `key_axis` plus batch
            axes; missing axes broadcast.
        mask: optional boolean mask, `True` = takes part in attention. Same axis rules as `bias`.
        query_axis, key_axis: sequence axes of the query and of the key/value. Their names must differ (rename one
            with `feidhm.rename` for self-attention).
        head_axis: head axis of `query` (N heads).
        key_value_head_axis: head axis of `key`/`value` (K heads). `N % K == 0`; `K < N` is grouped-query attention,
            `K == 1` multi-query attention. May share its name with `head_axis`.
        feature_axis: per-head feature axis (resolved by name in all of `query`, `key` and `value`).
        scale: logit scale, default `1 / sqrt(feature_axis.size)`.
        is_causal: apply a causal mask.
        query_seq_lengths, key_value_seq_lengths: optional integer valid lengths, one per batch element, so axes
            must be a subset of the batch axes (a scalar applies to every batch element).
        local_window_size: `(left, right)` window each token attends to; an `int` is a symmetric window.
        implementation: `"xla"`, `"cudnn"` or `None` (currently `"xla"`).
        return_residual: also return the logsumexp of the logits.

    Returns:
        The attention output with axes `(query_axis, head_axis, feature_axis)` plus the batch axes, ordered like
        `query`. If `return_residual`, a tuple `(output, logsumexp)` where `logsumexp` lacks `feature_axis`.
    """
    fn = "dot_product_attention"
    query, key, value = ensure_named(fn, query, key, value)
    bias = None if bias is None else ensure_named(fn, bias)
    mask = None if mask is None else ensure_named(fn, mask)
    q_len = None if query_seq_lengths is None else ensure_named(fn, query_seq_lengths)
    kv_len = None if key_value_seq_lengths is None else ensure_named(fn, key_value_seq_lengths)

    def find(arr: NamedArray, selector, role: str) -> Axis:
        i = axis_index(arr.axes, selector)
        if i is None:
            raise ValueError(f"{fn}: {role}={selector!r} not found in axes {arr.axes}")
        ax = arr.axes[i]
        if ax.name is None:
            raise ValueError(f"{fn}: {role} must be a named axis, got {ax}")
        return ax

    q_ax = find(query, query_axis, "query_axis")
    h_ax = find(query, head_axis, "head_axis")
    f_ax = find(query, feature_axis, "feature_axis")
    k_ax = find(key, key_axis, "key_axis")
    kh_ax = find(key, key_value_head_axis, "key_value_head_axis")
    for what, arr in (("key", key), ("value", value)):
        if find(arr, f_ax.name, "feature_axis").size != f_ax.size:
            raise ValueError(f"{fn}: feature axis {f_ax.name!r} has a different size in {what} and query")
    if (
        find(value, k_ax.name, "key_axis").size != k_ax.size
        or find(value, kh_ax.name, "key_value_head_axis").size != kh_ax.size
    ):
        raise ValueError(f"{fn}: value must have the same key and head axes as key")

    names = (q_ax.name, k_ax.name, h_ax.name, f_ax.name)
    if len(set(names)) != 4 or kh_ax.name in (q_ax.name, k_ax.name, f_ax.name):
        raise ValueError(f"{fn}: query, key, head and feature axes need distinct names, got {names + (kh_ax.name,)}")

    structural = set(names) | {kh_ax.name}
    inputs = (query, key, value, bias, mask, q_len, kv_len)
    batch: list[str] = []
    for arr in inputs:
        if arr is None:
            continue
        for ax in arr.axes:
            if ax.name is None:
                raise ValueError(f"{fn}: anonymous axes are not supported, got {arr.axes}")
            if ax.name not in structural and ax.name not in batch:
                batch.append(ax.name)
    for what, arr in (("query_seq_lengths", q_len), ("key_value_seq_lengths", kv_len)):
        if arr is not None and any(ax.name in structural for ax in arr.axes):
            raise ValueError(f"{fn}: {what} may only have batch axes, got {arr.axes}")

    def to_layout(x: NamedArray, order: tuple[str | None, ...], role: str):
        """Raw array with axes in `order`; axes missing from `x` become size 1."""
        stray = [ax for ax in x.axes if ax.name not in order]
        if stray:
            raise ValueError(f"{fn}: {role} has unexpected axes {stray}; allowed: {order} and batch axes")
        named_order = tuple(n for n in order if n is not None)
        present = tuple(n for n in named_order if any(ax.name == n for ax in x.axes))
        raw = transpose(x, present).array if len(present) > 1 else x.array
        sizes = {ax.name: ax.size for ax in x.axes}
        return raw.reshape(tuple(sizes.get(n, 1) for n in order))

    def core(q, k, v, b, m, ql, kl):
        if return_residual:
            out = jnn.dot_product_attention(
                to_layout(q, (q_ax.name, h_ax.name, f_ax.name), "query")[None],
                to_layout(k, (k_ax.name, kh_ax.name, f_ax.name), "key")[None],
                to_layout(v, (k_ax.name, kh_ax.name, f_ax.name), "value")[None],
                None if b is None else to_layout(b, (h_ax.name, q_ax.name, k_ax.name), "bias")[None],
                None if m is None else to_layout(m, (h_ax.name, q_ax.name, k_ax.name), "mask")[None],
                scale=scale,
                is_causal=is_causal,
                # JAX wants shape (B,), so give each vmapped (unbatched) call a batch of one
                query_seq_lengths=None if ql is None else ql.array.astype(jnp.int32).reshape(1),
                key_value_seq_lengths=None if kl is None else kl.array.astype(jnp.int32).reshape(1),
                local_window_size=local_window_size,
                implementation=implementation,
                return_residual=True,
            )
            res_out, res = out
            return array(res_out[0], (q_ax, h_ax, f_ax)), array(res[0], (q_ax, h_ax))
        out = jnn.dot_product_attention(
            to_layout(q, (q_ax.name, h_ax.name, f_ax.name), "query")[None],
            to_layout(k, (k_ax.name, kh_ax.name, f_ax.name), "key")[None],
            to_layout(v, (k_ax.name, kh_ax.name, f_ax.name), "value")[None],
            None if b is None else to_layout(b, (h_ax.name, q_ax.name, k_ax.name), "bias")[None],
            None if m is None else to_layout(m, (h_ax.name, q_ax.name, k_ax.name), "mask")[None],
            scale=scale,
            is_causal=is_causal,
            query_seq_lengths=None if ql is None else ql.array.astype(jnp.int32).reshape(1),
            key_value_seq_lengths=None if kl is None else kl.array.astype(jnp.int32).reshape(1),
            local_window_size=local_window_size,
            implementation=implementation,
            return_residual=False,
        )
        return array(out[0], (q_ax, h_ax, f_ax))

    result = vmap(core, tuple(batch))(*inputs) if batch else core(*inputs)

    query_names = [ax.name for ax in query.axes if ax.name is not None]

    def reorder(x: NamedArray) -> NamedArray:
        have = [ax.name for ax in x.axes if ax.name is not None]
        order = [n for n in query_names if n in have] + [n for n in have if n not in query_names]
        return transpose(x, tuple(order))

    return tuple(reorder(r) for r in result) if return_residual else reorder(result)


def log1mexp(x: NamedArrayLike) -> NamedArray:
    """Compute ``log(1 - exp(x))`` accurately for negative ``x``."""
    return wrap_elementwise_unary_op(jnn.log1mexp)(x)


def default_rand_init(key, shape, dtype, limit) -> NamedArray:
    """Initialize a named array uniformly in ``[-limit, limit]``."""
    if jnp.issubdtype(dtype, jnp.complexfloating):
        float_dtype = jnp.finfo(dtype).dtype
        re_key, im_key = split(key)

        real_part = uniform(re_key, shape, float_dtype, -limit, limit)
        imag_part = uniform(im_key, shape, float_dtype, -limit, limit)
        return real_part + 1j * imag_part

    return uniform(key, shape, dtype, -limit, limit)
