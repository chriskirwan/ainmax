from collections.abc import Mapping
from typing import Literal

import equinox as eqx
import jax.numpy as jnp
import jax.scipy.interpolate as jsi

from ainmax._src.axis import Axis, AxisSelector
from ainmax._src.axis_util import axis_index
from ainmax._src.feidhm import constructors, operations, util
from ainmax._src.typing import NamedArray, NamedArrayLike


class RegularGridInterpolator(eqx.Module):
    """Interpolation on a rectilinear grid whose dimensions are named axes (see
    `jax.scipy.interpolate.RegularGridInterpolator`).

    The grid axes of ``values`` are the keys of ``points``; any other axes of ``values`` are carried along, so one
    interpolator can interpolate several fields at once. Out-of-bounds points get ``fill_value`` (``None``
    extrapolates); ``bounds_error=True`` is not supported, as in JAX.

    Attributes:
        grid: the 1-D coordinates of each grid axis, each on that axis, in the order of ``grid_axes``.
        values: ``values`` with the grid axes moved to the front, in the order of ``grid_axes``.
        grid_axes: the grid axes of ``values``.
        value_axes: the remaining axes of ``values``.
    """

    grid: tuple[NamedArray, ...]
    values: NamedArray
    grid_axes: tuple[Axis, ...] = eqx.field(static=True)
    value_axes: tuple[Axis, ...] = eqx.field(static=True)
    method: Literal["linear", "nearest"] = eqx.field(static=True)
    fill_value: float | None = eqx.field(static=True)

    def __init__(
        self,
        points: Mapping[AxisSelector, NamedArrayLike],
        values: NamedArrayLike,
        method: Literal["linear", "nearest"] = "linear",
        bounds_error: bool = False,
        fill_value: float | None = jnp.nan,
    ):
        """Create the interpolator.

        Args:
            points: maps each grid axis of ``values`` (by name, ``Axis`` or position) to its strictly increasing 1-D
                coordinates, whose length must equal the size of that axis.
            values: the data on the grid.
            method: ``"linear"`` or ``"nearest"``.
            bounds_error: must be ``False``.
            fill_value: value for points outside the grid; ``None`` extrapolates.
        """
        fn = type(self).__name__
        if bounds_error:
            raise NotImplementedError(f"{fn}: `bounds_error=True` is not supported")
        if method not in ("linear", "nearest"):
            raise ValueError(f"{fn}: method must be 'linear' or 'nearest', got {method!r}")
        if not points:
            raise ValueError(f"{fn}: `points` must give at least one grid axis")
        v = util.ensure_named(fn, values)
        positions: list[int] = []
        grid: list[NamedArray] = []
        for sel, coords in points.items():
            i = axis_index(v.axes, sel)
            if i is None:
                raise ValueError(f"{fn}: grid axis {sel!r} not found in values {v.axes}")
            if i in positions:
                raise ValueError(f"{fn}: grid axis {v.axes[i]} is given more than once")
            c = util.ensure_named(fn, coords)
            if c.ndim != 1 or c.size != v.axes[i].size:
                raise ValueError(f"{fn}: points for axis {v.axes[i]} must be 1-D of that size, got axes {c.axes}")
            positions.append(i)
            grid.append(constructors.array(c.array, (v.axes[i],)))
        rest = tuple(i for i in range(v.ndim) if i not in positions)
        perm = (*positions, *rest)

        self.grid = tuple(grid)
        self.values = constructors.array(v.array.transpose(perm), tuple(v.axes[i] for i in perm))
        self.grid_axes = tuple(v.axes[i] for i in positions)
        self.value_axes = tuple(v.axes[i] for i in rest)
        self.method = method
        self.fill_value = fill_value

    def __call__(
        self, xi: Mapping[AxisSelector, NamedArrayLike], method: Literal["linear", "nearest"] | None = None
    ) -> NamedArray:
        """Interpolate at the points ``xi``.

        Args:
            xi: maps every grid axis (by name, ``Axis`` or position in ``grid_axes``) to the coordinates of the
                query points along it. The arrays are broadcast together by name; their axes are the point axes.
            method: overrides the interpolation method of the interpolator.

        Returns:
            A ``NamedArray`` with the point axes followed by ``value_axes``.
        """
        fn = type(self).__name__
        order: list[int] = []
        for sel in xi:
            i = axis_index(self.grid_axes, sel)
            if i is None:
                raise ValueError(f"{fn}: {sel!r} is not a grid axis; grid axes are {self.grid_axes}")
            if i in order:
                raise ValueError(f"{fn}: grid axis {self.grid_axes[i]} is given more than once")
            order.append(i)
        if len(order) != len(self.grid_axes):
            missing = [ax for i, ax in enumerate(self.grid_axes) if i not in order]
            raise ValueError(f"{fn}: no query coordinates for grid axes {missing}")

        coords = operations.broadcast_arrays(*util.ensure_named_tuple(fn, tuple(xi.values())))
        by_axis = dict(zip(order, coords, strict=True))
        point_axes = coords[0].axes
        known = {ax.name for ax in (*self.grid_axes, *self.value_axes) if ax.name is not None}
        clash = {ax.name for ax in point_axes if ax.name is not None} & known
        if clash:
            raise ValueError(f"{fn}: query point axes {sorted(clash)} clash with the axes of values")

        stacked = jnp.stack([by_axis[i].array for i in range(len(self.grid_axes))], axis=-1)
        interp = jsi.RegularGridInterpolator(
            tuple(g.array for g in self.grid),
            self.values.array,
            method=self.method if method is None else method,
            bounds_error=False,
            fill_value=self.fill_value,
        )
        # JAX treats a bare (ndim,) query as a batch of one point; drop that batch for scalar queries.
        out = interp(stacked[None])[0] if not point_axes else interp(stacked)
        return constructors.array(out, (*point_axes, *self.value_axes))
