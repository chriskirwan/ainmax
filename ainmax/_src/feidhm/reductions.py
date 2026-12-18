from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from ainmax._src.axis import Axis, AxisLike, AxisSelection, AxisSelector
from ainmax._src.axis_util import (
    axis_indices,
    axis_selection_to_tuple,
    check_unique_axis_names,
    match_axes,
    remove_axes,
)
from ainmax._src.feidhm import constructors, creation, operations, util
from ainmax._src.sharding import ShardingLike
from ainmax._src.typing import NamedArray, NamedArrayLike, ScalarLike


py_any = any
py_min = min


def wrap_axiswise_call(fn: Callable, single_axis_only: bool = False) -> Callable:
    """Wrap an axis-wise JAX function so it accepts named axes.

    Args:
        fn: JAX function to wrap.
        single_axis_only: Whether the function accepts only one axis.

    Returns:
        A callable that preserves named-array axes.
    """

    def wrapped_axiswise_fn(
        a: NamedArrayLike, axis: AxisSelection | None = None, where: NamedArrayLike | None = None, **kwargs
    ) -> NamedArray:
        named = util.ensure_named(f"{getattr(fn, '__name__', 'function')}", a)

        if where is not None:
            where = util.ensure_named(f"{getattr(fn, '__name__', 'function')}", where)
            where = operations.broadcast_to(where, named.axes)
            kwargs["where"] = where.array

        if axis is None:
            result = fn(named.array, axis=None, **kwargs)
            return constructors.array(result, named.axes)
        else:
            axis_tuple = axis_selection_to_tuple(axis)
            indices = axis_indices(named.axes, axis_tuple)
            if py_any(x is None for x in indices):
                raise ValueError(f"Axis {axis} not in {named.axes}")
            if len(indices) == 1:
                return constructors.array(fn(named.array, axis=indices[0], **kwargs), named.axes)
            elif single_axis_only:
                raise ValueError(f"{getattr(fn, '__name__', 'function')} only supports a single axis")
            else:
                return constructors.array(fn(named.array, axis=indices, **kwargs), named.axes)

    return wrapped_axiswise_fn


def wrap_reduction_call(
    fn: Callable,
    single_axis_only: bool = False,
    supports_where: bool = True,
    supports_initial: bool = False,
    named_array_kwargs: tuple[str, ...] = (),
) -> Callable:
    """
    Wraps a reduction function to support NamedArray and apply common checks.

    Args:
        fn: The reduction function (e.g., jnp.sum, jnp.mean).
        single_axis_only: If True, the wrapped function will only allow reduction
                          along a single axis for NamedArray inputs.
        supports_where: If False, a ValueError will be raised if 'where' is provided.
        supports_initial: If False, a ValueError will be raised if 'initial' is provided.
        named_array_kwargs: Keyword arguments that accept additional NamedArrayLike operands.

    Returns:
        A wrapped function that can be called with NamedArray or standard array inputs.
    """

    def wrapped_reduction_fn(
        a: NamedArrayLike,
        axis: AxisSelection = (),
        initial: NamedArrayLike | None = None,
        where: NamedArrayLike | None = None,
        **kwargs,
    ):
        if where is not None:
            where = util.ensure_named(f"{getattr(fn, '__name__', 'function')}", where)

        named = util.ensure_named(f"{fn}", a)
        array_kwargs = tuple(name for name in named_array_kwargs if kwargs.get(name) is not None)
        if array_kwargs:
            named_arrays = util.ensure_named_tuple(
                getattr(fn, "__name__", "function"), tuple(kwargs[name] for name in array_kwargs)
            )
            broadcasted, _ = operations.broadcast_arrays_and_shape(named, *named_arrays)
            named, *broadcasted_kwargs = broadcasted
            kwargs.update({name: value.array for name, value in zip(array_kwargs, broadcasted_kwargs, strict=True)})

        return _reduce_one_leaf(
            fn, named, axis, initial, where, single_axis_only, supports_where, supports_initial, **kwargs
        )

    return wrapped_reduction_fn


def _reduce_one_leaf(
    fn: Callable,
    a: NamedArray,
    axis: AxisSelection | None,
    initial: NamedArrayLike | None,
    where: NamedArrayLike | None,
    single_axis_only: bool,
    supports_where: bool,
    supports_initial: bool,
    **kwargs,
):
    """
    Helper function to perform reduction on a single leaf (NamedArray or Array).
    """
    if where is not None and not supports_where:
        raise ValueError(f"where is not supported by {getattr(fn, '__name__', 'function')}")
    if initial is not None and not supports_initial:
        raise ValueError(f"initial is not supported by {getattr(fn, '__name__', 'function')}")

    # These checks apply before any array-specific logic
    if kwargs.get("out", None) is not None:
        raise ValueError("out is not supported for NamedArray")
    keepdims = kwargs.get("keepdims", False)

    if where is not None:
        where = operations.broadcast_to(where, a.axes)
        kwargs["where"] = where.array

    if initial is not None:
        kwargs["initial"] = initial.array if isinstance(initial, NamedArray) else initial

    if axis is None:
        result = fn(a.array, axis=None, **kwargs)
        if keepdims:
            out_axes = tuple(ax.resize(size=1) for ax in a.axes)
        else:
            out_axes = ()

        if isinstance(result, tuple):
            return tuple(constructors.array(r, out_axes) for r in result)
        return constructors.array(result, out_axes)
    else:
        axis_tuple = axis_selection_to_tuple(axis)
        if single_axis_only and len(axis_tuple) > 1:
            raise ValueError(f"{getattr(fn, '__name__', 'function')} only supports a single axis")

        indices = axis_indices(a.axes, axis_tuple)
        if indices is None or py_any(x is None for x in indices):
            raise ValueError(f"axis {axis} is not in {a.axes}")

        new_axes = remove_axes(a.axes, axis)

        if keepdims:
            indices_set = set(indices)
            new_axes = tuple(ax.resize(size=1) if i in indices_set else ax for i, ax in enumerate(a.axes))
        else:
            new_axes = remove_axes(a.axes, axis)

        if single_axis_only:
            result = fn(a.array, axis=indices[0], **kwargs)
        else:
            result = fn(a.array, axis=indices, **kwargs)

        if isinstance(result, tuple):
            return tuple(constructors.array(r, new_axes) for r in result)
        return constructors.array(result, new_axes)


def any(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    keepdims: bool = False,
    *,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Test whether any element is true along the selected axes.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        keepdims: Whether to retain reduced axes with size one.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A boolean ``NamedArray`` containing the result.
    """
    return wrap_reduction_call(jnp.any)(array, axis, keepdims=keepdims, where=where)


def all(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    keepdims: bool = False,
    *,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Test whether all elements are true along the selected axes.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        keepdims: Whether to retain reduced axes with size one.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A boolean ``NamedArray`` containing the result.
    """
    return wrap_reduction_call(jnp.all)(array, axis, keepdims=keepdims, where=where)


def average(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    weights: NamedArrayLike | None = None,
    returned: bool = False,
    keepdims: bool = False,
):
    named = util.ensure_named("average", array)

    if weights is None:
        avg = mean(named, axis, keepdims=keepdims)
        if not returned:
            return avg
        # every element has weight 1, so the weight sum is the reduced count
        w = creation.ones_like(named)
    else:
        w = operations.broadcast_to(util.ensure_named("average", weights), named.axes)
        avg = wrap_reduction_call(jnp.average, supports_where=False)(named, axis, keepdims=keepdims, weights=w.array)
        if not returned:
            return avg

    return avg, sum(w, axis, keepdims=keepdims)


def sum(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    dtype: DTypeLike | None = None,
    keepdims: bool = False,
    initial: ScalarLike | None = None,
    where: NamedArrayLike | None = None,
    promote_integers: bool = True,
) -> NamedArray:
    """Sum array elements over the selected axes.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        dtype: Dtype of the result.
        keepdims: Whether to retain reduced axes with size one.
        initial: Value added to the reduction.
        where: Optional boolean mask selecting elements to include.
        promote_integers: Whether to promote integer inputs.

    Returns:
        A ``NamedArray`` containing the sum along the given axis.
    """
    return wrap_reduction_call(jnp.sum, supports_initial=True)(
        array, axis, dtype=dtype, initial=initial, keepdims=keepdims, where=where, promote_integers=promote_integers
    )


def prod(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    dtype: DTypeLike | None = None,
    keepdims: bool = False,
    initial: ScalarLike | None = None,
    where: NamedArrayLike | None = None,
    promote_integers: bool = True,
) -> NamedArray:
    """Multiply array elements over the selected axes.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        dtype: Dtype of the result.
        keepdims: Whether to retain reduced axes with size one.
        initial: Value multiplied into the reduction.
        where: Optional boolean mask selecting elements to include.
        promote_integers: Whether to promote integer inputs.

    Returns:
        A ``NamedArray`` containing the product.
    """
    return wrap_reduction_call(jnp.prod, supports_initial=True)(
        array, axis, initial=initial, keepdims=keepdims, where=where, dtype=dtype, promote_integers=promote_integers
    )


def mean(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    dtype: DTypeLike | None = None,
    keepdims: bool = False,
    *,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Compute the arithmetic mean over the selected axes.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        dtype: Dtype of the result.
        keepdims: Whether to retain reduced axes with size one.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A ``NamedArray`` containing the mean.
    """
    return wrap_reduction_call(jnp.mean)(array, axis, keepdims=keepdims, where=where, dtype=dtype)


def median(array: NamedArrayLike, axis: AxisSelection | None = None, keepdims: bool = False):
    """Returns the median of array elements along a given

    Args:
        array: Input array.
        axis: Axis along which the median to be computed. If None, median is computed for the flattened array.
        keepdims: Whether to retain reduced axes with size one.
    """
    return wrap_reduction_call(jnp.median)(array, axis, keepdims=keepdims)


def nanmean(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    dtype: DTypeLike | None = None,
    keepdims: bool = False,
    *,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Compute the arithmetic mean over the selected axes, ignoring NaNs.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        dtype: Dtype of the result.
        keepdims: Whether to retain reduced axes with size one.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A ``NamedArray`` containing the mean.
    """
    return wrap_reduction_call(jnp.nanmean)(array, axis, keepdims=keepdims, where=where, dtype=dtype)


def nanmedian(array: NamedArrayLike, axis: AxisSelection | None = None, keepdims: bool = False):
    """Returns the median of array elements along a given, ignoring NaNs.

    Args:
        array: Input array.
        axis: Axis along which the median to be computed. If None, median is computed for the flattened array.
        keepdims: Whether to retain reduced axes with size one.
    """
    return wrap_reduction_call(jnp.nanmedian)(array, axis, keepdims=keepdims)


def _quantile_like(
    name: str,
    fn: Callable,
    a: NamedArrayLike,
    q: NamedArrayLike,
    axis: AxisSelection | None,
    method: str,
    keepdims: bool,
    weights: NamedArrayLike | None,
    index: int,
    out_sharding: ShardingLike | None,
) -> NamedArray:
    a, q = util.ensure_named(name, a, q)

    if q.ndim > 1:
        raise ValueError(f"{name}: `q` must be a scalar or a 1D array, got {q.ndim} axes")

    if axis is None:
        jax_axis = None
        reduced = set(range(a.ndim))
    else:
        indices = axis_indices(a.axes, axis_selection_to_tuple(axis))  # raises if a selector can't be resolved
        if not indices:
            raise ValueError(f"{name}: `axis` selects no axes; use `axis=None` to reduce over all of them")
        jax_axis = indices[0] if len(indices) == 1 else tuple(indices)
        reduced = set(indices)

    if keepdims:
        result_axes = tuple(ax.resize(size=1) if i in reduced else ax for i, ax in enumerate(a.axes))
    else:
        result_axes = tuple(ax for i, ax in enumerate(a.axes) if i not in reduced)

    kwargs = {}
    if weights is not None:
        w = operations.broadcast_to(util.ensure_named(name, weights), a.axes)
        kwargs["weights"] = w.array

    result = fn(a.array, q.array, axis=jax_axis, method=method, keepdims=keepdims, **kwargs)

    if q.ndim == 1:
        q_axis = q.axes[0]
        if q_axis.name is not None and q_axis.name in (ax.name for ax in result_axes):
            raise ValueError(f"{name}: the axis of `q` ({q_axis.name!r}) clashes with an axis of the result")
        position = operations._normalize_insert_index(index, len(result_axes), name)
        # JAX puts the `q` axis first
        result = jnp.moveaxis(result, 0, position)
        result_axes = result_axes[:position] + (q_axis,) + result_axes[position:]

    return constructors.array(result, result_axes, out_sharding=out_sharding)


def percentile(
    a: NamedArrayLike,
    q: NamedArrayLike,
    axis: AxisSelection | None = None,
    method: str = "linear",
    keepdims: bool = False,
    *,
    weights: NamedArrayLike | None = None,
    index: int = 0,
    out_sharding: ShardingLike | None = None,
) -> NamedArray:
    """Compute the ``q``-th percentile of the data along the selected axes.

    Args:
        a: Input array.
        q: Percentile(s) in ``[0, 100]``. Either a scalar or a 1D array; the axis of a 1D ``q`` (including its
            name, if it has one) becomes a new axis of the result.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        method: Interpolation method, as in `jax.numpy.percentile`.
        keepdims: Whether to retain reduced axes with size one.
        weights: Optional weights, broadcast against ``a``. As in NumPy, only supported with
            ``method="inverted_cdf"``.
        index: Position of ``q``'s axis in the result (only used when ``q`` is 1D). Negative values count from
            the end of the *result*. Defaults to ``0``, as in NumPy.
        out_sharding: Optional sharding specification for the output array.

    Returns:
        A ``NamedArray`` of percentiles.
    """
    return _quantile_like("percentile", jnp.percentile, a, q, axis, method, keepdims, weights, index, out_sharding)


def quantile(
    a: NamedArrayLike,
    q: NamedArrayLike,
    axis: AxisSelection | None = None,
    method: str = "linear",
    keepdims: bool = False,
    *,
    weights: NamedArrayLike | None = None,
    index: int = 0,
    out_sharding: ShardingLike | None = None,
) -> NamedArray:
    """Compute the ``q``-th quantile of the data along the selected axes.

    Identical to `percentile` except that ``q`` is in ``[0, 1]``.

    Args:
        a: Input array.
        q: Quantile(s) in ``[0, 1]``. Either a scalar or a 1D array; the axis of a 1D ``q`` (including its name,
            if it has one) becomes a new axis of the result.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        method: Interpolation method, as in `jax.numpy.quantile`.
        keepdims: Whether to retain reduced axes with size one.
        weights: Optional weights, broadcast against ``a``. As in NumPy, only supported with
            ``method="inverted_cdf"``.
        index: Position of ``q``'s axis in the result (only used when ``q`` is 1D). Negative values count from
            the end of the *result*. Defaults to ``0``, as in NumPy.
        out_sharding: Optional sharding specification for the output array.

    Returns:
        A ``NamedArray`` of quantiles.
    """
    return _quantile_like("quantile", jnp.quantile, a, q, axis, method, keepdims, weights, index, out_sharding)


def nanpercentile(
    a: NamedArrayLike,
    q: NamedArrayLike,
    axis: AxisSelection | None = None,
    method: str = "linear",
    keepdims: bool = False,
    *,
    weights: NamedArrayLike | None = None,
    index: int = 0,
    out_sharding: ShardingLike | None = None,
) -> NamedArray:
    """Compute the ``q``-th percentile of the data along the selected axes, ignoring NaNs.

    See `percentile` for the arguments.
    """
    return _quantile_like(
        "nanpercentile", jnp.nanpercentile, a, q, axis, method, keepdims, weights, index, out_sharding
    )


def nanquantile(
    a: NamedArrayLike,
    q: NamedArrayLike,
    axis: AxisSelection | None = None,
    method: str = "linear",
    keepdims: bool = False,
    *,
    weights: NamedArrayLike | None = None,
    index: int = 0,
    out_sharding: ShardingLike | None = None,
) -> NamedArray:
    """Compute the ``q``-th quantile of the data along the selected axes, ignoring NaNs.

    See `quantile` for the arguments.
    """
    return _quantile_like("nanquantile", jnp.nanquantile, a, q, axis, method, keepdims, weights, index, out_sharding)


# TODO: support `mean` parameter
def std(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    dtype: DTypeLike | None = None,
    ddof: int = 0,
    keepdims: bool = False,
    *,
    where: NamedArrayLike | None = None,
    correction: int | float | None = None,
) -> NamedArray:
    """Compute the standard deviation over the selected axes.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        dtype: Dtype of the result.
        ddof: Relative number of degrees of freedom.
        keepdims: Whether to retain reduced axes with size one.
        where: Optional boolean mask selecting elements to include.
        correction: Alternative degrees-of-freedom correction.

    Returns:
        A ``NamedArray`` containing the standard deviation.
    """
    return wrap_reduction_call(jnp.std)(
        array, axis, ddof=ddof, keepdims=keepdims, correction=correction, where=where, dtype=dtype
    )


def var(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    dtype: DTypeLike | None = None,
    ddof: int = 0,
    keepdims: bool = False,
    *,
    where: NamedArrayLike | None = None,
    correction: int | float | None = None,
) -> NamedArray:
    """Compute the variance over the selected axes.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        dtype: Dtype of the result.
        ddof: Relative number of degrees of freedom.
        keepdims: Whether to retain reduced axes with size one.
        where: Optional boolean mask selecting elements to include.
        correction: Alternative degrees-of-freedom correction.

    Returns:
        A ``NamedArray`` containing the variance.
    """
    return wrap_reduction_call(jnp.var)(
        array, axis, ddof=ddof, keepdims=keepdims, correction=correction, where=where, dtype=dtype
    )


def min(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    keepdims: bool = False,
    initial: ScalarLike | None = None,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Compute the minimum over the selected axes.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        keepdims: Whether to retain reduced axes with size one.
        initial: Value used to initialize the reduction.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A ``NamedArray`` containing the minimum.
    """
    return wrap_reduction_call(jnp.min, supports_initial=True)(
        array, axis, keepdims=keepdims, initial=initial, where=where
    )


def max(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    keepdims: bool = False,
    initial: ScalarLike | None = None,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Compute the maximum over the selected axes.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        keepdims: Whether to retain reduced axes with size one.
        initial: Value used to initialize the reduction.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A ``NamedArray`` containing the maximum.
    """
    return wrap_reduction_call(jnp.max, supports_initial=True)(
        array, axis, initial=initial, keepdims=keepdims, where=where
    )


def amin(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    initial: ScalarLike | None = None,
    keepdims: bool = False,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Compute the minimum over the selected axes; alias of :func:`min`.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        initial: Value used to initialize the reduction.
        keepdims: Whether to retain reduced axes with size one.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A ``NamedArray`` containing the minimum.
    """
    return wrap_reduction_call(jnp.amin, supports_initial=True)(
        array, axis, initial=initial, keepdims=keepdims, where=where
    )


def amax(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    keepdims: bool = False,
    initial: ScalarLike | None = None,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Compute the maximum over the selected axes; alias of :func:`max`.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        initial: Value used to initialize the reduction.
        keepdims: Whether to retain reduced axes with size one.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A ``NamedArray`` containing the maximum.
    """
    return wrap_reduction_call(jnp.amax, supports_initial=True)(
        array, axis, initial=initial, keepdims=keepdims, where=where
    )


def argmin(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    keepdims: bool = False,
) -> NamedArray:
    """Return indices of minimum values over the selected axes.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        keepdims: Whether to retain reduced axes with size one.

    Returns:
        An integer ``NamedArray`` containing the minimum indices.
    """
    return wrap_reduction_call(jnp.argmin, single_axis_only=True, supports_where=False)(array, axis, keepdims=keepdims)


def argmax(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    keepdims: bool = False,
) -> NamedArray:
    """Return indices of maximum values over the selected axes.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        keepdims: Whether to retain reduced axes with size one.

    Returns:
        An integer ``NamedArray`` containing the maximum indices.
    """
    return wrap_reduction_call(jnp.argmax, single_axis_only=True, supports_where=False)(array, axis, keepdims=keepdims)


def ptp(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    keepdims: bool = False,
) -> NamedArray:
    """Compute the peak-to-peak range over the selected axes.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        keepdims: Whether to retain reduced axes with size one.

    Returns:
        A ``NamedArray`` containing maximum minus minimum.
    """
    return wrap_reduction_call(jnp.ptp, supports_where=False)(array, axis, keepdims=keepdims)


def nanargmax(array: NamedArrayLike, axis: AxisSelector | None = None, *, keepdims: bool = False) -> NamedArray:
    """Return indices of maximum values while ignoring NaNs.

    Args:
        array: Input array.
        axis: Axis along which to reduce, or ``None`` for all axes.
        keepdims: Whether to retain the reduced axis with size one.

    Returns:
        An integer ``NamedArray`` containing the maximum indices.
    """
    return wrap_reduction_call(jnp.nanargmax, single_axis_only=True, supports_where=False)(
        array, axis, keepdims=keepdims
    )


def nanargmin(array: NamedArrayLike, axis: AxisSelector | None = None, *, keepdims: bool = False) -> NamedArray:
    """Return indices of minimum values while ignoring NaNs.

    Args:
        array: Input array.
        axis: Axis along which to reduce, or ``None`` for all axes.
        keepdims: Whether to retain the reduced axis with size one.

    Returns:
        An integer ``NamedArray`` containing the minimum indices.
    """
    return wrap_reduction_call(jnp.nanargmin, single_axis_only=True, supports_where=False)(
        array, axis, keepdims=keepdims
    )


def nanmax(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    keepdims: bool = False,
    initial: NamedArrayLike | None = None,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Compute the maximum over the selected axes while ignoring NaNs.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        keepdims: Whether to retain reduced axes with size one.
        initial: Value used to initialize the reduction.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A ``NamedArray`` containing the maximum.
    """
    return wrap_reduction_call(jnp.nanmax, supports_initial=True, supports_where=True)(
        array, axis, initial=initial, keepdims=keepdims, where=where
    )


def nanmin(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    keepdims: bool = False,
    initial: NamedArrayLike | None = None,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Compute the minimum over the selected axes while ignoring NaNs.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        keepdims: Whether to retain reduced axes with size one.
        initial: Value used to initialize the reduction.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A ``NamedArray`` containing the minimum.
    """
    return wrap_reduction_call(jnp.nanmin, supports_initial=True, supports_where=True)(
        array, axis, initial=initial, keepdims=keepdims, where=where
    )


def nanprod(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    dtype: DTypeLike | None = None,
    keepdims: bool = False,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Compute the product over the selected axes while ignoring NaNs.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        dtype: Dtype of the result.
        keepdims: Whether to retain reduced axes with size one.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A ``NamedArray`` containing the product.
    """
    return wrap_reduction_call(jnp.nanprod)(array, axis, dtype=dtype, keepdims=keepdims, where=where)


def nanstd(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    dtype: DTypeLike | None = None,
    keepdims: bool = False,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Compute the standard deviation over the selected axes while ignoring NaNs.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        dtype: Dtype of the result.
        keepdims: Whether to retain reduced axes with size one.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A ``NamedArray`` containing the standard deviation.
    """
    return wrap_reduction_call(jnp.nanstd)(array, axis, dtype=dtype, keepdims=keepdims, where=where)


def nansum(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    dtype: DTypeLike | None = None,
    keepdims: bool = False,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Compute the sum over the selected axes while ignoring NaNs.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        dtype: Dtype of the result.
        keepdims: Whether to retain reduced axes with size one.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A ``NamedArray`` containing the sum.
    """
    return wrap_reduction_call(jnp.nansum)(array, axis, dtype=dtype, keepdims=keepdims, where=where)


def nanvar(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    dtype: DTypeLike | None = None,
    ddof: int = 0,
    keepdims: bool = False,
    where: NamedArrayLike | None = None,
) -> NamedArray:
    """Compute the variance over the selected axes while ignoring NaNs.

    Args:
        array: Input array.
        axis: Axis or axes to reduce, or ``None`` for all axes.
        dtype: Dtype of the result.
        ddof: Relative number of degrees of freedom.
        keepdims: Whether to retain reduced axes with size one.
        where: Optional boolean mask selecting elements to include.

    Returns:
        A ``NamedArray`` containing the variance.
    """
    return wrap_reduction_call(jnp.nanvar)(array, axis, dtype=dtype, ddof=ddof, keepdims=keepdims, where=where)


def cumsum(array: NamedArrayLike, axis: AxisSelector, dtype: DTypeLike | None = None) -> NamedArray:
    """Return the cumulative sum along an axis.

    Args:
        array: Input array.
        axis: Axis along which to compute the cumulative sum.
        dtype: Dtype of the result.

    Returns:
        A ``NamedArray`` containing the cumulative sums.
    """
    return wrap_axiswise_call(jnp.cumsum, single_axis_only=True)(array, axis, dtype=dtype)


def cumprod(array: NamedArrayLike, axis: AxisSelector, dtype: DTypeLike | None = None) -> NamedArray:
    """Return the cumulative product along an axis.

    Args:
        array: Input array.
        axis: Axis along which to compute the cumulative product.
        dtype: Dtype of the result.

    Returns:
        A ``NamedArray`` containing the cumulative products.
    """
    return wrap_axiswise_call(jnp.cumprod, single_axis_only=True)(array, axis, dtype=dtype)


def nancumsum(array: NamedArrayLike, axis: AxisSelector, dtype: DTypeLike | None = None) -> NamedArray:
    """Return the cumulative sum along an axis, treating NaNs as zero.

    Args:
        array: Input array.
        axis: Axis along which to compute the cumulative sum.
        dtype: Dtype of the result.

    Returns:
        A ``NamedArray`` containing the cumulative sums.
    """
    return wrap_axiswise_call(jnp.nancumsum, single_axis_only=True)(array, axis, dtype=dtype)


def nancumprod(array: NamedArrayLike, axis: AxisSelector, dtype: DTypeLike | None = None) -> NamedArray:
    """Return the cumulative product along an axis, treating NaNs as one.

    Args:
        array: Input array.
        axis: Axis along which to compute the cumulative product.
        dtype: Dtype of the result.

    Returns:
        A ``NamedArray`` containing the cumulative products.
    """
    return wrap_axiswise_call(jnp.nancumprod, single_axis_only=True)(array, axis, dtype=dtype)


def _lax_cumulative(fn: Callable, name: str, array: NamedArrayLike, axis: AxisSelector, reverse: bool) -> NamedArray:
    named = util.ensure_named(name, array)
    idx = util.require_axis_index(name, named.axes, axis)
    return constructors.array(fn(named.array, axis=idx, reverse=reverse), named.axes)


def cumlogsumexp(array: NamedArrayLike, axis: AxisSelector, *, reverse: bool = False) -> NamedArray:
    """Return the cumulative ``log(sum(exp(array)))`` along an axis, computed stably.

    Args:
        array: Input array, of a floating dtype.
        axis: Axis along which to accumulate.
        reverse: Accumulate from the end of the axis instead of the start.

    Returns:
        A ``NamedArray`` with the axes of ``array``.
    """
    return _lax_cumulative(jax.lax.cumlogsumexp, "cumlogsumexp", array, axis, reverse)


def cummax(array: NamedArrayLike, axis: AxisSelector, *, reverse: bool = False) -> NamedArray:
    """Return the cumulative maximum along an axis.

    Args:
        array: Input array.
        axis: Axis along which to accumulate.
        reverse: Accumulate from the end of the axis instead of the start.

    Returns:
        A ``NamedArray`` with the axes of ``array``.
    """
    return _lax_cumulative(jax.lax.cummax, "cummax", array, axis, reverse)


def cummin(array: NamedArrayLike, axis: AxisSelector, *, reverse: bool = False) -> NamedArray:
    """Return the cumulative minimum along an axis.

    Args:
        array: Input array.
        axis: Axis along which to accumulate.
        reverse: Accumulate from the end of the axis instead of the start.

    Returns:
        A ``NamedArray`` with the axes of ``array``.
    """
    return _lax_cumulative(jax.lax.cummin, "cummin", array, axis, reverse)


def sort(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    *,
    stable: bool = True,
    descending: bool = False,
    kind: str | None = None,
    order: str | None = None,
) -> NamedArray:
    """Sort an array along an axis.

    Args:
        array: Input array.
        axis: Axis along which to sort, or ``None`` for the flattened array.
        stable: Boolean specifying whether a stable sort should be used. Default=True.
        descending: boolean specifying whether to sort in descending order. Default=False.
        kind: Sorting algorithm to use.
        order: Field name for structured arrays.

    Returns:
        A ``NamedArray`` containing the sorted values.
    """
    return wrap_axiswise_call(jnp.sort, single_axis_only=True)(
        array, axis, stable=stable, descending=descending, kind=kind, order=order
    )


def argsort(
    array: NamedArrayLike,
    axis: AxisSelection | None = None,
    *,
    kind: str | None = None,
    order: str | None = None,
    dtype: DTypeLike | None = None,
) -> NamedArray:
    """Return indices that would sort an array along an axis.

    Args:
        array: Input array.
        axis: Axis along which to sort, or ``None`` for the flattened array.
        kind: Sorting algorithm to use.
        order: Field name for structured arrays.
        dtype: Dtype of the returned indices.

    Returns:
        An integer ``NamedArray`` containing the sorting indices.
    """
    return wrap_axiswise_call(jnp.argsort, single_axis_only=True)(array, axis, kind=kind, order=order, dtype=dtype)


def partition(
    a: NamedArrayLike,
    kth: int,
    axis: AxisSelection,
) -> NamedArray:
    """Partition an array around ``kth`` along an axis.

    Args:
        a: Input array.
        kth: Index of the element around which to partition.
        axis: Axis along which to partition.

    Returns:
        A ``NamedArray`` containing the partitioned values.
    """
    return wrap_axiswise_call(jnp.partition, single_axis_only=True)(a, axis, kth=kth)


def argpartition(
    a: NamedArrayLike,
    kth: int,
    axis: AxisSelection,
) -> NamedArray:
    """Return indices that partition an array around ``kth`` along an axis.

    Args:
        a: Input array.
        kth: Index of the element around which to partition.
        axis: Axis along which to partition.

    Returns:
        An integer ``NamedArray`` containing the partitioning indices.
    """
    return wrap_axiswise_call(jnp.argpartition, single_axis_only=True)(a, axis, kth=kth)


def cumulative_prod(
    array: NamedArrayLike, axis: AxisSelector, dtype: DTypeLike | None = None, include_initial: bool = False
) -> NamedArray:
    """Cumulative product along the axis of an array.

    Args:
        array: Input array
        axis: Axis along which to compute the cumulative product.
        dtype: Optional dtype of the output.
        include_initial: if True, then include the initial value in the cumulative product. Default is False.

    Returns:
        A ``NamedArray`` containing the accumulated values.
    """
    named = util.ensure_named("cumulative_prod", array)
    axis_tuple = axis_selection_to_tuple(axis)
    indices = axis_indices(named.axes, axis_tuple)
    if indices is None or len(indices) != 1 or indices[0] is None:
        raise ValueError(f"cumulative_prod requires a single axis, got {axis}")

    idx = indices[0]
    result_array = jnp.cumulative_prod(named.array, axis=idx, dtype=dtype, include_initial=include_initial)

    if include_initial:
        out_axes = tuple(ax.resize(size=result_array.shape[i]) if i == idx else ax for i, ax in enumerate(named.axes))
    else:
        out_axes = named.axes

    return constructors.array(result_array, out_axes)


def cumulative_sum(
    array: NamedArrayLike, axis: AxisSelector, dtype: DTypeLike | None = None, include_initial: bool = False
) -> NamedArray:
    """Cumulative sum along the axis of an array.

    Args:
        array: Input array
        axis: Axis along which to compute the cumulative sum.
        dtype: Optional dtype of the output.
        include_initial: if True, then include the initial value in the cumulative sum. Default is False.

    Returns:
        A ``NamedArray`` containing the accumulated values.
    """
    named = util.ensure_named("cumulative_sum", array)
    axis_tuple = axis_selection_to_tuple(axis)
    indices = axis_indices(named.axes, axis_tuple)
    if indices is None or len(indices) != 1 or indices[0] is None:
        raise ValueError(f"cumulative_sum requires a single axis, got {axis}")

    idx = indices[0]
    result_array = jnp.cumulative_sum(named.array, axis=idx, dtype=dtype, include_initial=include_initial)

    if include_initial:
        out_axes = tuple(ax.resize(size=result_array.shape[i]) if i == idx else ax for i, ax in enumerate(named.axes))
    else:
        out_axes = named.axes

    return constructors.array(result_array, out_axes)


def count_nonzero(a: NamedArrayLike, axis: AxisSelection | None = None, keepdims: bool = False) -> NamedArray:
    """Return the number of nonzero elements along a given axis.

    Args:
        a: input array.
        axis: Axis along which the number of nonzeros are counted. If None, counts within the full array.
        keepdims: bool, default=False. If true, reduced axes are left in the result with size 1.

    Returns:
        An array with number of nonzeros elements along specified axis of the input.
    """

    return wrap_reduction_call(jnp.count_nonzero)(a, axis, keepdims=keepdims)


def minmax(
    a: NamedArrayLike,
    axis: AxisSelection | None = None,
    keepdims: bool = False,
    initial: NamedArrayLike | None = None,
    where: NamedArrayLike | None = None,
):
    return wrap_reduction_call(jnp.minmax, supports_initial=True, supports_where=True)(
        a, axis, keepdims=keepdims, initial=initial, where=where
    )


# Covariance and correlation


def _observation_weights(fn_name: str, weights: NamedArrayLike | None, obs: Axis, param: str):
    if weights is None:
        return None
    weights = util.ensure_named(fn_name, weights)
    if weights.ndim != 1 or weights.axes[0].size != obs.size:
        raise ValueError(f"{fn_name}: `{param}` must be 1-D with one entry per observation, got axes {weights.axes}")
    if weights.axes[0].name is not None and obs.name is not None and weights.axes[0].name != obs.name:
        raise ValueError(
            f"{fn_name}: `{param}` is along {weights.axes[0].name!r}, not the observation axis {obs.name!r}"
        )
    return weights.array


def _covariance_like(
    fn_name: str,
    fn: Callable,
    m: NamedArrayLike,
    axis: AxisSelector,
    variables: AxisSelector | None,
    out_axis: AxisLike | None,
) -> NamedArray:
    """Apply a 2-D ``(variables, observations)`` routine such as ``jnp.cov`` to every batch of ``m``."""
    m = util.ensure_named(fn_name, m)
    obs_idx = util.require_axis_index(fn_name, m.axes, axis)
    var_idx = None if variables is None else util.require_axis_index(fn_name, m.axes, variables, "variables")
    if var_idx == obs_idx:
        raise ValueError(f"{fn_name}: `axis` and `variables` select the same axis {m.axes[obs_idx].label!r}")

    batch = tuple(i for i in range(m.ndim) if i not in (obs_idx, var_idx))
    raw = m.array
    if var_idx is None:
        raw = jnp.expand_dims(jnp.transpose(raw, (*batch, obs_idx)), -2)
        n_vars = 1
    else:
        raw = jnp.transpose(raw, (*batch, var_idx, obs_idx))
        n_vars = m.axes[var_idx].size

    def run(x):  # `jnp.cov`/`jnp.corrcoef` squeeze size-1 results, so restore `(n_vars, n_vars)`
        return jnp.reshape(fn(x), (n_vars, n_vars))

    for _ in batch:
        run = jax.vmap(run)
    result = run(raw)

    batch_axes = tuple(m.axes[i] for i in batch)
    if var_idx is None:
        return constructors.array(result[..., 0, 0], batch_axes)
    out_ax = util.resolve_new_axis(out_axis, n_vars, fn_name, "out_axis")
    out_axes = (*batch_axes, m.axes[var_idx], out_ax)
    check_unique_axis_names(out_axes)
    return constructors.array(result, out_axes)


def cov(
    m: NamedArrayLike,
    axis: AxisSelector,
    variables: AxisSelector | None = None,
    *,
    out_axis: AxisLike | None = None,
    bias: bool = False,
    ddof: int | None = None,
    fweights: NamedArrayLike | None = None,
    aweights: NamedArrayLike | None = None,
) -> NamedArray:
    """Estimate the covariance matrix of the variables in ``m``.

    ``axis`` holds the observations and ``variables`` the variables. Every other axis is a batch axis: a separate
    covariance matrix is computed for each of its entries.

    Args:
        m: Observations of the variables.
        axis: The observation axis.
        variables: The variable axis, or ``None`` if ``m`` holds a single variable (then the variance is returned).
        out_axis: The second variable axis of the result, which has the size of ``variables``: ``None`` for an
            anonymous axis, a name, or an ``Axis``. It must not repeat the name of ``variables``.
        bias, ddof: As in ``jax.numpy.cov``.
        fweights: Optional 1-D integer frequency weights, one per observation.
        aweights: Optional 1-D observation weights, one per observation.

    Returns:
        A ``NamedArray`` with the batch axes (in input order), then ``variables``, then ``out_axis``; without
        ``variables``, just the batch axes.
    """
    named = util.ensure_named("cov", m)
    obs = named.axes[util.require_axis_index("cov", named.axes, axis)]
    fw = _observation_weights("cov", fweights, obs, "fweights")
    aw = _observation_weights("cov", aweights, obs, "aweights")

    def fn(x):
        return jnp.cov(x, rowvar=True, bias=bias, ddof=ddof, fweights=fw, aweights=aw)

    return _covariance_like("cov", fn, named, axis, variables, out_axis)


def corrcoef(
    m: NamedArrayLike,
    axis: AxisSelector,
    variables: AxisSelector | None = None,
    *,
    out_axis: AxisLike | None = None,
) -> NamedArray:
    """Pearson correlation coefficients of the variables in ``m``.

    Axes are handled as in :func:`cov`: ``axis`` holds the observations, ``variables`` the variables, and every other
    axis is a batch axis.

    Args:
        m: Observations of the variables.
        axis: The observation axis.
        variables: The variable axis, or ``None`` if ``m`` holds a single variable.
        out_axis: The second variable axis of the result, as in :func:`cov`.

    Returns:
        A ``NamedArray`` with the batch axes, then ``variables``, then ``out_axis``; without ``variables``, just the
        batch axes.
    """
    return _covariance_like("corrcoef", lambda x: jnp.corrcoef(x, rowvar=True), m, axis, variables, out_axis)


# Segment reductions


def _segment_reduction(
    fn: Callable,
    fn_name: str,
    data: NamedArrayLike,
    segment_ids: NamedArrayLike,
    segments: Axis | int,
    indices_are_sorted: bool,
    unique_indices: bool,
    mode: str | None,
) -> NamedArray:
    data, segment_ids = util.ensure_named(fn_name, data, segment_ids)
    if segment_ids.ndim == 0:
        raise ValueError(f"{fn_name}: `segment_ids` must have at least one axis")
    if not jnp.issubdtype(segment_ids.dtype, jnp.integer):
        raise TypeError(f"{fn_name}: `segment_ids` must be integers, got {segment_ids.dtype}")
    segment_axis = Axis(segments) if isinstance(segments, int) and not isinstance(segments, bool) else segments
    if not isinstance(segment_axis, Axis):
        raise TypeError(f"{fn_name}: `segments` must be an int or an Axis, got {type(segments).__name__}")

    matched = match_axes(segment_ids.axes, data.axes, allow_positional_fallback=True)
    if matched.unmatched_source:
        missing = [segment_ids.axes[i] for i in matched.unmatched_source]
        raise ValueError(f"{fn_name}: `segment_ids` axes {missing} not found in data axes {data.axes}")
    positions = [m.target for m in sorted(matched.matches)]  # data position of each `segment_ids` axis, in order
    for i, p in enumerate(positions):
        if segment_ids.axes[i].size != data.axes[p].size:
            raise ValueError(
                f"{fn_name}: `segment_ids` axis {segment_ids.axes[i]} does not match data axis {data.axes[p]}"
            )

    rest = [i for i in range(data.ndim) if i not in positions]
    # `jax.ops.segment_*` take 1-D ids, so flatten the segmented axes (in `segment_ids` order) into one.
    raw = jnp.transpose(data.array, (*positions, *rest))
    raw = jnp.reshape(raw, (segment_ids.size, *raw.shape[len(positions) :]))
    result = fn(
        raw,
        jnp.reshape(segment_ids.array, (-1,)),
        num_segments=segment_axis.size,
        indices_are_sorted=indices_are_sorted,
        unique_indices=unique_indices,
        mode=mode,
    )

    insert_at = py_min(positions)  # the segment axis takes the place of the first segmented axis
    out_axes = tuple(data.axes[i] for i in rest)
    out_axes = out_axes[:insert_at] + (segment_axis,) + out_axes[insert_at:]
    check_unique_axis_names(out_axes)
    return constructors.array(jnp.moveaxis(result, 0, insert_at), out_axes)


def _segment_docstring(what: str, empty: str) -> str:
    return f"""Compute the {what} of ``data`` within each segment.

    ``segment_ids`` assigns a segment to every position along one or more axes of ``data`` (matched by name, or
    positionally among anonymous axes). Those axes are replaced by a single segment axis, placed where the first of
    them was; all other axes are kept in order.

    Args:
        data: Values to reduce.
        segment_ids: Integer segment index for each position along the segmented axes. Indices outside
            ``[0, segments)`` are dropped.
        segments: The segment axis of the result, or its size (giving an anonymous axis). Must be static.
        indices_are_sorted, unique_indices, mode: As in ``jax.ops.segment_sum``.

    Returns:
        A ``NamedArray`` with the segment axis in place of the segmented axes. Empty segments hold {empty}.
    """


def segment_sum(
    data: NamedArrayLike,
    segment_ids: NamedArrayLike,
    segments: Axis | int,
    *,
    indices_are_sorted: bool = False,
    unique_indices: bool = False,
    mode: str | None = None,
) -> NamedArray:
    return _segment_reduction(
        jax.ops.segment_sum, "segment_sum", data, segment_ids, segments, indices_are_sorted, unique_indices, mode
    )


def segment_prod(
    data: NamedArrayLike,
    segment_ids: NamedArrayLike,
    segments: Axis | int,
    *,
    indices_are_sorted: bool = False,
    unique_indices: bool = False,
    mode: str | None = None,
) -> NamedArray:
    return _segment_reduction(
        jax.ops.segment_prod, "segment_prod", data, segment_ids, segments, indices_are_sorted, unique_indices, mode
    )


def segment_max(
    data: NamedArrayLike,
    segment_ids: NamedArrayLike,
    segments: Axis | int,
    *,
    indices_are_sorted: bool = False,
    unique_indices: bool = False,
    mode: str | None = None,
) -> NamedArray:
    return _segment_reduction(
        jax.ops.segment_max, "segment_max", data, segment_ids, segments, indices_are_sorted, unique_indices, mode
    )


def segment_min(
    data: NamedArrayLike,
    segment_ids: NamedArrayLike,
    segments: Axis | int,
    *,
    indices_are_sorted: bool = False,
    unique_indices: bool = False,
    mode: str | None = None,
) -> NamedArray:
    return _segment_reduction(
        jax.ops.segment_min, "segment_min", data, segment_ids, segments, indices_are_sorted, unique_indices, mode
    )


segment_sum.__doc__ = _segment_docstring("sum", "0")
segment_prod.__doc__ = _segment_docstring("product", "1")
segment_max.__doc__ = _segment_docstring("maximum", "the dtype's lowest value (``-inf`` for floats)")
segment_min.__doc__ = _segment_docstring("minimum", "the dtype's highest value (``inf`` for floats)")
