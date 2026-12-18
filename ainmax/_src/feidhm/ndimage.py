from collections.abc import Mapping

import jax.scipy.ndimage as jnd

from ainmax._src.axis import AxisSelector
from ainmax._src.axis_util import axis_index
from ainmax._src.feidhm import constructors, operations, util
from ainmax._src.hof import vmap
from ainmax._src.typing import NamedArray, NamedArrayLike


def _batch_names(fn: str, a: NamedArray, sampled: tuple[int, ...]) -> tuple[str, ...]:
    names: list[str] = []
    for i, ax in enumerate(a.axes):
        if i in sampled:
            continue
        if ax.name is None:
            raise ValueError(f"{fn}: axes that are not interpolated must be named to act as batch axes, got {a.axes}")
        names.append(ax.name)
    return tuple(names)


def map_coordinates(
    input: NamedArrayLike,
    coordinates: Mapping[AxisSelector, NamedArrayLike],
    order: int,
    mode: str = "constant",
    cval: complex = 0.0,
) -> NamedArray:
    """Interpolate ``input`` at fractional coordinates along selected axes (see `jax.scipy.ndimage.map_coordinates`).

    ``coordinates`` maps each interpolated axis of ``input`` (by name, ``Axis`` or position) to the coordinates at
    which to sample it, in index units. The coordinate arrays are broadcast together by name; their axes are the axes
    of the sample points. The axes of ``input`` that are not interpolated are batch axes: they must be named, and a
    coordinate array that has one of them samples each batch element at its own points.

    Args:
        input: array to interpolate.
        coordinates: one coordinate array per interpolated axis.
        order: spline order, ``0`` (nearest) or ``1`` (linear).
        mode: how to treat points outside the array, as in JAX: ``"constant"``, ``"nearest"``, ``"wrap"``,
            ``"mirror"`` or ``"reflect"``.
        cval: value of points outside the array when ``mode == "constant"`` (a static Python number, as in JAX).

    Returns:
        A ``NamedArray`` with the batch axes of ``input`` (in order) followed by the remaining point axes.
    """
    fn = "map_coordinates"
    a = util.ensure_named(fn, input)
    if not coordinates:
        raise ValueError(f"{fn}: `coordinates` must select at least one axis")
    sampled: list[int] = []
    for sel in coordinates:
        i = axis_index(a.axes, sel)
        if i is None:
            raise ValueError(f"{fn}: axis {sel!r} not found in {a.axes}")
        if i in sampled:
            raise ValueError(f"{fn}: axis {a.axes[i]} is selected more than once")
        sampled.append(i)
    batch = _batch_names(fn, a, tuple(sampled))
    sampled_names = {name for i in sampled if (name := a.axes[i].name) is not None}
    coords = operations.broadcast_arrays(*util.ensure_named_tuple(fn, tuple(coordinates.values())))
    if clash := sampled_names & {ax.name for ax in coords[0].axes}:
        raise ValueError(f"{fn}: coordinates cannot have the interpolated axes {sorted(clash)}")

    # Batch axes first, then the interpolated axes in the order of `coordinates`; `vmap` strips the batch axes.
    perm = (*(i for i in range(a.ndim) if i not in sampled), *sampled)
    a = constructors.array(a.array.transpose(perm), tuple(a.axes[i] for i in perm))

    def core(x: NamedArray, *cs: NamedArray) -> NamedArray:
        out = jnd.map_coordinates(x.array, [c.array for c in cs], order, mode, cval)
        return constructors.array(out, cs[0].axes)

    # `vmap` prepends the mapped axes in order, which gives (*batch, *point axes).
    return vmap(core, batch)(a, *coords) if batch else core(a, *coords)
