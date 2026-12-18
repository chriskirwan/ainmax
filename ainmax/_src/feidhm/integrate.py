import jax
import jax.numpy as jnp
from jax import Array

from ainmax._src.axis import AxisSelector
from ainmax._src.axis_util import axis_index, match_axes, remove_axes
from ainmax._src.feidhm import constructors, operations, util
from ainmax._src.typing import NamedArray, NamedArrayLike


def _coordinates(fn_name: str, a: NamedArray, x: NamedArrayLike, idx: int) -> Array:
    """Sample coordinates `x` for integrating `a` along axis `idx`, broadcast to the axes of `a`."""
    x = util.ensure_named(fn_name, x)
    integrated_axis = a.axes[idx]

    if x.ndim == 0:
        raise ValueError(f"{fn_name}: `x` must contain the integration axis")

    if x.ndim == 1:
        x_axis = x.axes[0]
        if x_axis.size != integrated_axis.size:
            raise ValueError(
                f"{fn_name}: `x` has {x_axis.size} samples, but axis {integrated_axis.label!r} has size "
                f"{integrated_axis.size}"
            )
        if x_axis.name is not None and x_axis.name != integrated_axis.name:
            raise ValueError(
                f"{fn_name}: `x` axis {x_axis.name!r} does not match integration axis {integrated_axis.name!r}"
            )
        # A 1-D `x` is aligned positionally with the integration axis, whatever its name.
        x = constructors.array(x.array, (integrated_axis,))
        return operations.broadcast_to(x, a.axes).array

    # Match the coordinate array's axes against the input axes.
    matched = match_axes(x.axes, a.axes, allow_positional_fallback=True)
    axis_match = next((m for m in matched.matches if m.target == idx), None)

    if axis_match is None:
        raise ValueError(f"{fn_name}: `x` must contain integration axis {integrated_axis.label!r}")

    x_axis = x.axes[axis_match.source]
    if x_axis.size != integrated_axis.size:
        raise ValueError(
            f"{fn_name}: `x` has {x_axis.size} samples along {integrated_axis.label!r}, "
            f"expected {integrated_axis.size}"
        )
    return operations.broadcast_to(x, a.axes).array


def trapezoid(
    a: NamedArrayLike,
    x: NamedArrayLike | None = None,
    dx: NamedArrayLike = 1.0,
    axis: AxisSelector = -1,
) -> NamedArray:
    """Integrate along an axis using the composite trapezoidal rule.

    If ``x`` is provided, its values specify the sample coordinates. Otherwise, equally spaced samples with spacing
    ``dx`` are assumed.

    Args:
        a: The array to integrate.
        x: Optional sample coordinates, which may be a rank-1 array corresponding to the integration axis, or a
        higher-dimensional array broadcastable to ``a`` that includes the integration axis.
        dx: Spacing between samples when ``x`` is ``None`` which may be a scalar or an array broadcastable to the
            remaining axes of ``a``.
        axis: The axis along which to integrate. Defaults to the last axis.

    Returns:
        A ``NamedArray`` with the integration axis removed.
    """

    a = util.ensure_named("trapezoid", a)

    idx = axis_index(a.axes, axis)
    if idx is None:
        raise ValueError(f"trapezoid: axis {axis!r} not found in {a.axes}")

    out_axes = remove_axes(a.axes, idx)

    if x is None:
        dx = util.ensure_named("trapezoid", dx)
        dx = operations.broadcast_to(dx, out_axes)

        result = jnp.trapezoid(a.array, axis=idx) * dx.array
    else:
        result = jnp.trapezoid(a.array, x=_coordinates("trapezoid", a, x, idx), axis=idx)

    return constructors.array(result, out_axes)


def cumulative_trapezoid(
    y: NamedArrayLike,
    x: NamedArrayLike | None = None,
    dx: NamedArrayLike = 1.0,
    axis: AxisSelector = -1,
    initial: NamedArrayLike | None = None,
) -> NamedArray:
    """Cumulatively integrate along an axis using the composite trapezoidal rule.

    The named counterpart of ``scipy.integrate.cumulative_trapezoid``. Element ``k`` of the result is the integral
    from the first sample to sample ``k + 1`` (or to sample ``k`` when ``initial`` is given).

    Args:
        y: The values to integrate.
        x: Optional sample coordinates, as in :func:`trapezoid`.
        dx: Spacing between samples when ``x`` is ``None``: a scalar or an array broadcastable to the remaining axes
            of ``y``.
        axis: The axis along which to integrate. Defaults to the last axis.
        initial: Optional scalar inserted as the first value of the result, so that the integration axis keeps its
            size.

    Returns:
        A ``NamedArray`` with the axes of ``y``; the integration axis has size ``n - 1``, or ``n`` with ``initial``.
    """
    y = util.ensure_named("cumulative_trapezoid", y)
    idx = util.require_axis_index("cumulative_trapezoid", y.axes, axis)
    n = y.axes[idx].size
    if n < 2 and initial is None:
        raise ValueError(
            f"cumulative_trapezoid: axis {y.axes[idx].label!r} needs at least 2 samples, or pass `initial`"
        )

    def segment(v: Array, start: int, stop: int) -> Array:
        return jax.lax.slice_in_dim(v, start, stop, axis=idx)

    average = (segment(y.array, 0, n - 1) + segment(y.array, 1, n)) / 2
    if x is None:
        dx = operations.broadcast_to(util.ensure_named("cumulative_trapezoid", dx), remove_axes(y.axes, idx))
        widths = jnp.expand_dims(dx.array, idx)
    else:
        widths = jnp.diff(_coordinates("cumulative_trapezoid", y, x, idx), axis=idx)
    result = jnp.cumsum(average * widths, axis=idx)

    if initial is not None:
        start = util.ensure_scalar("cumulative_trapezoid", initial).array
        shape = result.shape[:idx] + (1,) + result.shape[idx + 1 :]
        result = jnp.concatenate([jnp.full(shape, start, dtype=result.dtype), result], axis=idx)

    return constructors.array(result, y.axes[:idx] + (y.axes[idx].resize(result.shape[idx]),) + y.axes[idx + 1 :])
