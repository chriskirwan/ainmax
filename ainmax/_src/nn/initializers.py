"""Named-axis weight initializers (wrapping `jax.nn.initializers`).

An initializer is called as `init(key, shape, dtype=None, *, out_sharding=None) -> NamedArray`, where `shape` is an
`Axis` or a tuple of `Axis`, the same signature as the samplers in `ainmax.random`.

Fan-based initializers (`variance_scaling` and its presets) take their fan-in, fan-out and batch axes as axis
selectors resolved against `shape` at call time. Positions follow ainmax's own parameter layout, `(out, in,
*receptive_field)` (see `Linear`, `Conv` and the recurrent cells), so the defaults are `out_axis=0, in_axis=1`; this
differs from JAX, whose defaults `in_axis=-2, out_axis=-1` follow the `(in, out)` kernels of Flax. Selecting by name
(e.g. `in_axis="features"`) works for any layout.
"""

from collections.abc import Callable
from typing import Literal, Protocol

import jax.nn.initializers as jinit
from jax.typing import DTypeLike

from ainmax._src.axis import Axis, AxisSelection, AxisSelector, AxisShape
from ainmax._src.axis_util import axis_indices, axis_selection_to_tuple, axis_shape_to_tuple, axis_sizes
from ainmax._src.feidhm import array
from ainmax._src.random import PRNGKey, resolve_shardings_for_samplers
from ainmax._src.sharding import ShardingLike
from ainmax._src.typing import NamedArray


Mode = Literal["fan_in", "fan_out", "fan_avg", "fan_geo_avg"]
Distribution = Literal["truncated_normal", "normal", "uniform"]


class Initializer(Protocol):
    """A parameter initializer: `init(key, shape, dtype=None, *, out_sharding=None) -> NamedArray`."""

    def __call__(
        self,
        key: PRNGKey,
        shape: AxisShape,
        dtype: DTypeLike | None = None,
        *,
        out_sharding: ShardingLike | None = None,
    ) -> NamedArray: ...


def _named(name: str, make: Callable[[tuple[Axis, ...]], jinit.Initializer]) -> Initializer:
    """Turn `make(axes) -> jax initializer` into a named initializer; `make` resolves selectors against `axes`."""

    def init(
        key: PRNGKey,
        shape: AxisShape,
        dtype: DTypeLike | None = None,
        *,
        out_sharding: ShardingLike | None = None,
    ) -> NamedArray:
        axes = axis_shape_to_tuple(shape)
        jax_sharding = resolve_shardings_for_samplers(axes, out_sharding, name)
        # Only forward `dtype` when given: an explicit `None` would override the factory's default dtype.
        dtype_kw = {} if dtype is None else {"dtype": dtype}
        raw = make(axes)(key, axis_sizes(axes), out_sharding=jax_sharding, **dtype_kw)
        return array(raw, axes)

    init.__name__ = init.__qualname__ = name
    return init


def _fixed(name: str, jax_init: jinit.Initializer) -> Initializer:
    return _named(name, lambda axes: jax_init)


def _positions(fn: str, axes: tuple[Axis, ...], selection: AxisSelection, param: str) -> tuple[int, ...]:
    try:
        return axis_indices(axes, axis_selection_to_tuple(selection))
    except ValueError as e:
        raise ValueError(f"{fn}: `{param}` {selection!r} does not select axes of {axes}") from e


# Constant initializers

zeros: Initializer = _fixed("zeros", jinit.zeros)
zeros.__doc__ = "Initialize with zeros."

ones: Initializer = _fixed("ones", jinit.ones)
ones.__doc__ = "Initialize with ones."


def constant(value: complex, dtype: DTypeLike | None = None) -> Initializer:
    """Initializer that fills the array with `value`."""
    return _fixed("constant", jinit.constant(value, dtype))


# Simple distributions


def uniform(scale: float = 1e-2, dtype: DTypeLike | None = None) -> Initializer:
    """Initializer that samples uniformly from `[0, scale)`."""
    return _fixed("uniform", jinit.uniform(scale, dtype))


def normal(stddev: float = 1e-2, dtype: DTypeLike | None = None) -> Initializer:
    """Initializer that samples from a zero-mean normal with standard deviation `stddev`."""
    return _fixed("normal", jinit.normal(stddev, dtype))


def truncated_normal(
    stddev: float = 1e-2,
    dtype: DTypeLike | None = None,
    lower: float = -2.0,
    upper: float = 2.0,
) -> Initializer:
    """Initializer that samples from a normal with standard deviation `stddev`, truncated to
    `[lower * stddev, upper * stddev]` (the bounds are in units of `stddev`, as in JAX)."""
    return _fixed("truncated_normal", jinit.truncated_normal(stddev, dtype, lower, upper))


# Variance scaling


def variance_scaling(
    scale: float,
    mode: Mode,
    distribution: Distribution,
    in_axis: AxisSelection = 1,
    out_axis: AxisSelection = 0,
    batch_axis: AxisSelection = (),
    dtype: DTypeLike | None = None,
) -> Initializer:
    """Initializer whose variance is `scale / n`, where `n` depends on `mode` (see `jax.nn.initializers`).

    With `fan_in = |in_axis| * receptive` and `fan_out = |out_axis| * receptive`, where `|.|` is the product of the
    selected axis sizes and `receptive` the product of all remaining axes except `batch_axis`, `n` is `fan_in`,
    `fan_out`, their mean (`"fan_avg"`) or their geometric mean (`"fan_geo_avg"`).

    Args:
        scale: scaling factor (positive).
        mode: which fan sets the variance.
        distribution: `"truncated_normal"` (truncated at two standard deviations and rescaled to the target
            variance), `"normal"` or `"uniform"`.
        in_axis: the fan-in axes, by name or position. The default `1` matches ainmax's `(out, in, ...)` layout.
        out_axis: the fan-out axes, by name or position. The default `0` matches ainmax's `(out, in, ...)` layout.
        batch_axis: axes excluded from the fan computation (e.g. a stack of scanned layers).
        dtype: default dtype, used when the initializer is called without one.
    """

    def make(axes: tuple[Axis, ...]) -> jinit.Initializer:
        fn = "variance_scaling"
        return jinit.variance_scaling(
            scale,
            mode,
            distribution,
            in_axis=_positions(fn, axes, in_axis, "in_axis"),
            out_axis=_positions(fn, axes, out_axis, "out_axis"),
            batch_axis=_positions(fn, axes, batch_axis, "batch_axis"),
            dtype=dtype,
        )

    return _named(f"variance_scaling_{mode}_{distribution}", make)


def _preset(name: str, scale: float, mode: Mode, distribution: Distribution, doc: str):
    def factory(
        in_axis: AxisSelection = 1,
        out_axis: AxisSelection = 0,
        batch_axis: AxisSelection = (),
        dtype: DTypeLike | None = None,
    ) -> Initializer:
        return variance_scaling(scale, mode, distribution, in_axis, out_axis, batch_axis, dtype)

    factory.__name__ = factory.__qualname__ = name
    factory.__doc__ = f"{doc}\n\nA preset of :func:`variance_scaling`; see there for the axis arguments."
    return factory


glorot_uniform = _preset("glorot_uniform", 1.0, "fan_avg", "uniform", "Glorot (Xavier) uniform initializer.")
glorot_normal = _preset(
    "glorot_normal", 1.0, "fan_avg", "truncated_normal", "Glorot (Xavier) truncated-normal initializer."
)
lecun_uniform = _preset("lecun_uniform", 1.0, "fan_in", "uniform", "LeCun uniform initializer.")
lecun_normal = _preset("lecun_normal", 1.0, "fan_in", "truncated_normal", "LeCun truncated-normal initializer.")
he_uniform = _preset("he_uniform", 2.0, "fan_in", "uniform", "He (Kaiming) uniform initializer.")
he_normal = _preset("he_normal", 2.0, "fan_in", "truncated_normal", "He (Kaiming) truncated-normal initializer.")

xavier_uniform = glorot_uniform
xavier_normal = glorot_normal
kaiming_uniform = he_uniform
kaiming_normal = he_normal


# Orthogonal


def orthogonal(scale: float = 1.0, column_axis: AxisSelector = -1, dtype: DTypeLike | None = None) -> Initializer:
    """Initializer for (scaled) orthogonal matrices.

    The array is viewed as a matrix whose columns are indexed by `column_axis` and whose rows are indexed by all the
    other axes (flattened); the result has orthonormal rows or columns, whichever are fewer, times `scale`.
    """

    def make(axes: tuple[Axis, ...]) -> jinit.Initializer:
        (col,) = _positions("orthogonal", axes, (column_axis,), "column_axis")
        return jinit.orthogonal(scale, col, dtype)

    return _named("orthogonal", make)
