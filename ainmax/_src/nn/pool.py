from collections.abc import Callable
from math import prod

import equinox as eqx
import jax
import jax.lax as lax
import jax.numpy as jnp

from ainmax._src.axis import AxisSpec
from ainmax._src.axis_util import axis_indices
from ainmax._src.feidhm import array, ensure_scalar
from ainmax._src.nn.conv import enforce_named_axes, KernelParam, resolve_kernel_padding, resolve_kernel_param
from ainmax._src.random import PRNGKey
from ainmax._src.typing import NamedArray, NamedScalar, NamedScalarLike


class Pool(eqx.Module):
    """Reduce sliding windows along named spatial axes, leaving other axes untouched."""

    init: NamedScalar
    operation: Callable[[NamedArray, NamedArray], NamedArray]
    spatial_axes: tuple[str, ...] = eqx.field(static=True)
    kernel_size: tuple[int, ...] = eqx.field(static=True)
    stride: tuple[int, ...] = eqx.field(static=True)
    padding: tuple[tuple[int, int], ...] = eqx.field(static=True)
    use_ceil: bool = eqx.field(static=True)

    def __init__(
        self,
        init: NamedScalarLike,
        operation: Callable[[NamedArray, NamedArray], NamedArray],
        spatial_axes: AxisSpec,
        kernel_size: KernelParam[int],
        stride: KernelParam[int] = 1,
        padding: KernelParam[int | tuple[int, int]] = 0,
        use_ceil: bool = False,
    ):
        """Create a window reduction.

        Supply an associative scalar operation and its identity (also used for padding).
        Spatial axes are selected by name, not size. Kernel sizes, strides and padding
        may be shared, ordered by spatial axis, or mapped by name. With ceil mode a
        trailing partial window is included if it starts before the end of the input.
        """

        self.spatial_axes = enforce_named_axes(spatial_axes)
        self.init = ensure_scalar("Pool", init)
        self.operation = operation
        self.kernel_size = resolve_kernel_param(kernel_size, self.spatial_axes)
        self.stride = resolve_kernel_param(stride, self.spatial_axes)
        if isinstance(padding, str):
            raise ValueError("Pool requires numeric padding")
        resolved_padding = resolve_kernel_padding(padding, self.spatial_axes)
        if isinstance(resolved_padding, str):
            raise ValueError("Pool requires numeric padding")
        self.padding = resolved_padding
        self.use_ceil = use_ceil

    def __call__(self, x: NamedArray, *, key: PRNGKey | None = None) -> NamedArray:
        """Pool the selected axes in place in the axis order; preserve the input dtype."""
        del key
        windows = [1] * x.ndim
        strides = [1] * x.ndim
        pads = [(0, 0)] * x.ndim
        positions = axis_indices(x.axes, self.spatial_axes)
        for pos, width, step, (left, right) in zip(positions, self.kernel_size, self.stride, self.padding):
            windows[pos] = width
            strides[pos] = step
            if self.use_ceil:
                size = x.axes[pos].size
                extra = (width - size - left - right) % step
                if right + extra < width:
                    right += extra
            pads[pos] = (left, right)

        def reduce_pair(a, b):
            return self.operation(array(a, ()), array(b, ())).array

        identity = self.init.array.astype(x.dtype)
        padded = lax.pad(x.array, identity, [(lo, hi, 0) for lo, hi in pads])
        # Each offset selects one element from every output window. Scanning offsets
        # keeps user-defined scalar reducers differentiable without unrolling the kernel.
        spans = tuple(size - width + 1 for size, width in zip(padded.shape, windows))
        if min(spans) < 1:
            raise ValueError("Pool: kernel does not fit the padded input")
        out_shape = tuple((span - 1) // step + 1 for span, step in zip(spans, strides))

        def reduce_offset(index, values):
            starts = jnp.unravel_index(index, tuple(windows))
            view = lax.dynamic_slice(padded, starts, spans)
            samples = lax.slice(view, (0,) * x.ndim, spans, strides)
            return jax.vmap(reduce_pair)(values, samples.ravel())

        initial = jnp.full((prod(out_shape),), identity)
        result = lax.fori_loop(0, prod(windows), reduce_offset, initial)
        return array(result.reshape(out_shape), tuple(ax.resize(size) for ax, size in zip(x.axes, out_shape)))
