from collections.abc import Callable, Mapping, Sequence
from math import prod, sqrt
from typing import Any, Literal

import equinox as eqx
import jax
import jax.lax as lax
import jax.numpy as jnp
from jax.typing import DTypeLike

from ainmax._src.axis import Axis, AxisLike, AxisShape, AxisSpec
from ainmax._src.axis_util import (
    axis_indices,
    axis_names,
    axis_shape_to_tuple,
    axis_sizes,
    axis_spec_to_tuple,
    make_axes,
    resolve_axes,
)
from ainmax._src.config import config
from ainmax._src.feidhm import array, broadcast_to, pad
from ainmax._src.nn.misc import default_rand_init
from ainmax._src.random import PRNGKey, split
from ainmax._src.sharding.util import named_mesh_axes, shape_dtype_struct
from ainmax._src.typing import NamedArray


type KernelParam[T] = T | Sequence[T] | Mapping[AxisLike, T]
LaxPaddingStr = Literal["same", "same_lower", "valid"]
PaddingMode = Literal["zeros", "reflect", "replicate", "circular"]
PaddingModeLike = PaddingMode | Callable[..., Any]

_NUMPY_MODE = {"zeros": "constant", "reflect": "reflect", "replicate": "edge", "circular": "wrap"}


class Convolution(eqx.Module):
    spatial_axes: tuple[str, ...] = eqx.field(static=True)
    in_channel: Axis = eqx.field(static=True)
    out_channel: Axis = eqx.field(static=True)
    weight: NamedArray
    bias: NamedArray | None

    def validate_input(self, x: NamedArray):
        names = axis_names(x.axes)
        if None in names:
            raise ValueError(f"{type(self).__name__} cannot use anonymous axes, got axes {x.axes}")
        if len(set(names)) != len(names):
            raise ValueError(f"{type(self).__name__} got duplicate axis names: {names}")

        expected, actual = {*self.spatial_axes, self.in_channel.name}, set(names)
        if actual != expected:
            missing, extra = sorted(expected - actual, key=str), sorted(actual - expected, key=str)
            raise ValueError(
                f"{type(self).__name__} expected axes {sorted(expected, key=str)}, got {sorted(actual, key=str)}; "
                f"missing={missing}, extra={extra}"
            )

        channel = next(ax for ax in x.axes if ax.name == self.in_channel.name)
        if channel.size != self.in_channel.size:
            raise ValueError(
                f"{type(self).__name__} expected channel axis {self.in_channel.name} of size "
                f"{self.in_channel.size}, got size {channel.size}"
            )

    def _partitioned(self, apply: Callable[[NamedArray], NamedArray], x: NamedArray) -> NamedArray:
        """``apply(x)``, letting XLA partition it when a spatial axis of `x` is sharded over explicit mesh axes.

        Padding grows a spatial axis and a convolution may shrink it, so intermediates and outputs need not divide
        evenly over the mesh axes that shard it, which explicit sharding rejects. In `Auto` mode XLA partitions the
        padding and the convolution itself, exchanging halos between neighbouring shards. Each output axis is
        sharded like the input axis of the same name when its size divides evenly, and is replicated otherwise.
        """
        mesh_axes = named_mesh_axes(x)
        if not any(name in mesh_axes for name in self.spatial_axes):
            return apply(x)

        mesh = jax.sharding.get_abstract_mesh()
        out_axes = jax.eval_shape(apply, shape_dtype_struct(x)).axes

        def entry(ax: Axis):
            spec = mesh_axes.get(ax.name)
            if spec is None:
                return None
            shards = prod(mesh.shape[name] for name in (spec if isinstance(spec, tuple) else (spec,)))
            return spec if ax.size % shards == 0 else None

        out_spec = jax.P(*(entry(ax) for ax in out_axes))
        return jax.sharding.auto_axes(apply, out_sharding=out_spec)(x)


def enforce_named_axes(axes: AxisSpec) -> tuple[str, ...]:
    names = []
    for ax in axis_spec_to_tuple(axes):
        name = ax.name if isinstance(ax, Axis) else ax
        if name is None:
            raise ValueError("`names` must be named")
        names.append(name)
    if not names:
        raise ValueError("``names` must have at least one axis")
    if len(set(names)) != len(names):
        raise ValueError(f"`names` got duplicate axes: {names}")
    return tuple(names)


def _axis_key(key: AxisLike) -> str:
    name = key.name if isinstance(key, Axis) else key
    if name is None:
        raise ValueError("anonymous axes cannot be used as keys")
    return name


def _resolve_raw[T](parameter: KernelParam[T], names: tuple[str, ...]) -> tuple[T, ...]:
    if isinstance(parameter, Mapping):
        by_name = {_axis_key(k): v for k, v in parameter.items()}
        if len(by_name) != len(parameter):
            raise ValueError(f"mapping names the same axis more than once: {list(parameter)}")
        unknown = sorted(set(by_name) - set(names))
        if unknown:
            raise ValueError(f"unknown axes {unknown}; the spatial axes are {list(names)}")
        missing = [ax for ax in names if ax not in by_name]
        if missing:
            raise ValueError(f"mapping is missing spatial axes {missing}; give a value for each of {list(names)}")
        return tuple(by_name[ax] for ax in names)

    if isinstance(parameter, Sequence):
        if isinstance(parameter, (str, bytes)):
            raise ValueError(f"str/bytes is not a valid axis sequence: {parameter!r}")
        if len(parameter) != len(names):
            raise ValueError(f"length mismatch: got {len(parameter)} values for {len(names)} spatial axes")
        return tuple(parameter)

    return (parameter,) * len(names)


def _validate_positive_ints(names: tuple[str, ...], values: tuple[Any, ...]) -> None:
    for name, v in zip(names, values):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"parameter for axis {name} must be a positive int, got {v!r}")


def resolve_kernel_param[T](
    parameter: KernelParam[T], names: tuple[str, ...], positivity: bool = True
) -> tuple[T, ...]:
    """Resolve ``parameter`` to one value per spatial axis, in the order of `names`.

    A mapping must name every spatial axis exactly once; a sequence must have one entry per axis; anything else
    is broadcast to all axes. With `positivity`, every value must be a positive integer (returned as a Python int).
    """
    out: tuple[T, ...] = _resolve_raw(parameter, names)
    if positivity:
        _validate_positive_ints(names, out)
    return out


def resolve_kernel_padding(
    padding: LaxPaddingStr | KernelParam[int | tuple[int, int]], spatial_axes: tuple[str, ...]
) -> str | tuple[tuple[int, int], ...]:
    if isinstance(padding, str):
        if padding in ["same", "same_lower", "valid"]:
            return padding
        raise ValueError(f"unknown padding mode: {padding}")

    if len(spatial_axes) == 1 and isinstance(padding, tuple) and len(padding) == 2 and isinstance(padding[0], int):
        raise ValueError(
            f"padding: a bare {padding} is read as one value per spatial axis; "
            f"for a single axis use padding=({padding},) or {{{spatial_axes[0]}: {padding}}}"
        )

    result = []
    for name, value in zip(spatial_axes, resolve_kernel_param(padding, spatial_axes, False)):
        pair = (value, value) if isinstance(value, int) else tuple(value)
        if len(pair) != 2 or not all(isinstance(p, int) and p >= 0 for p in pair):
            raise ValueError(f"padding for axis {name} must be a non-negative int or (lo, hi) pair, got {value}")
        result.append((pair[0], pair[1]))

    return tuple(result)


class Conv(Convolution):
    """General N-dimensional convolution."""

    kernel_size: tuple[int, ...] = eqx.field(static=True)
    stride: tuple[int, ...] = eqx.field(static=True)
    dilation: tuple[int, ...] = eqx.field(static=True)
    padding: str | tuple[tuple[int, int], ...] = eqx.field(static=True)
    padding_mode: PaddingMode = eqx.field(static=True)
    groups: int = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        spatial_axes: AxisShape,
        in_channel: Axis,
        out_channel: Axis,
        kernel_size: KernelParam[int],
        stride: KernelParam[int] = 1,
        dilation: KernelParam[int] = 1,
        padding: LaxPaddingStr | KernelParam[int | tuple[int, int]] = 0,
        padding_mode: PaddingMode = "zeros",
        groups: int = 1,
        use_bias: bool = True,
        dtype: DTypeLike | None = None,
    ):
        spatial_axis_names = enforce_named_axes(axis_shape_to_tuple(spatial_axes))
        if padding_mode not in _NUMPY_MODE:
            raise ValueError(f"`padding_mode` must be one of {sorted(_NUMPY_MODE)}, got {padding_mode!r}")

        self.spatial_axes = spatial_axis_names
        self.in_channel = in_channel
        self.out_channel = out_channel

        self.kernel_size = resolve_kernel_param(kernel_size, spatial_axis_names)
        self.stride = resolve_kernel_param(stride, spatial_axis_names)
        self.dilation = resolve_kernel_param(dilation, spatial_axis_names)
        self.padding = resolve_kernel_padding(padding, spatial_axis_names)
        self.padding_mode = padding_mode
        self.groups = groups

        dtype = config.floating_dtype if dtype is None else dtype

        grouped_in_channel = Axis(in_channel.size // groups, in_channel.name)
        lim = 1 / sqrt(grouped_in_channel.size * prod(self.kernel_size))

        w_key, b_key = split(key, 2)
        w_shape = (self.out_channel, grouped_in_channel, *make_axes(self.kernel_size, self.spatial_axes))

        self.weight = default_rand_init(w_key, w_shape, dtype, lim)
        self.bias = default_rand_init(b_key, self.out_channel, dtype, lim) if use_bias else None

    def _pad_input(self, x: NamedArray) -> tuple[NamedArray, str | tuple[tuple[int, int], ...]]:
        if self.padding_mode == "zeros":
            return x, self.padding

        if isinstance(self.padding, str):
            spatial_shape = axis_sizes(resolve_axes(x.axes, self.spatial_axes))
            rhs_shape = tuple(d * (k - 1) + 1 for k, d in zip(self.kernel_size, self.dilation, strict=True))
            padding = tuple(lax.padtype_to_pads(spatial_shape, rhs_shape, self.stride, self.padding))
        else:
            padding = self.padding

        out = pad(x, dict(zip(self.spatial_axes, padding, strict=True)), _NUMPY_MODE[self.padding_mode])
        return out, ((0, 0),) * len(self.spatial_axes)

    def __call__(self, x: NamedArray, *, key: PRNGKey | None = None):
        del key
        self.validate_input(x)
        return self._partitioned(self._apply, x)

    def _apply(self, x: NamedArray) -> NamedArray:
        x, lax_padding = self._pad_input(x)

        x_batched = x[None, ...]

        # `lax.conv_general_dilated` needs matching dtypes: promote both operands to their common type
        dtype = jnp.result_type(x_batched.array.dtype, self.weight.array.dtype)
        lhs_spec = (0, *(i + 1 for i in axis_indices(x.axes, (self.in_channel, *self.spatial_axes))))
        rhs_spec = tuple(axis_indices(self.weight.axes, (self.out_channel, self.in_channel, *self.spatial_axes)))

        dim_nums = lax.ConvDimensionNumbers(lhs_spec=lhs_spec, rhs_spec=rhs_spec, out_spec=lhs_spec)

        jax_y = lax.conv_general_dilated(
            lhs=x_batched.array.astype(dtype),
            rhs=self.weight.array.astype(dtype),
            window_strides=self.stride,
            padding=lax_padding,
            rhs_dilation=self.dilation,
            feature_group_count=self.groups,
            dimension_numbers=dim_nums,
        )
        if any(size <= 0 for size in jax_y.shape):
            raise ValueError(
                f"{type(self).__name__} produced an empty output of shape {jax_y.shape} from input {x.axes}"
            )
        out_axes = tuple(
            self.out_channel if ax.name == self.in_channel.name else Axis(size, ax.name)
            for ax, size in zip(x.axes, jax_y[0].shape)
        )

        out = array(jax_y[0], out_axes)
        return out if self.bias is None else out + broadcast_to(self.bias, out.axes)


def resolve_output_padding(parameter: KernelParam[int], names: tuple[str, ...], *, minimum: int) -> tuple[int, ...]:
    """`_per_axis` where every value must be an int ``>= minimum``."""
    out = _resolve_raw(parameter, names)
    for name, v in zip(names, out):
        if not isinstance(v, int) or isinstance(v, bool) or v < minimum:
            kind = "a positive int" if minimum == 1 else f"an int >= {minimum}"
            raise ValueError(f"axis {name} must be {kind}, got {v}")
    return out


class ConvTranspose(Convolution):
    kernel_size: tuple[int, ...] = eqx.field(static=True)
    stride: tuple[int, ...] = eqx.field(static=True)
    dilation: tuple[int, ...] = eqx.field(static=True)
    padding: str | tuple[tuple[int, int], ...] = eqx.field(static=True)
    output_padding: tuple[int, ...] = eqx.field(static=True)
    padding_mode: PaddingMode = eqx.field(static=True)
    groups: int = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        spatial_axes: AxisShape,
        in_channel: Axis,
        out_channel: Axis,
        kernel_size: KernelParam[int],
        stride: KernelParam[int] = 1,
        dilation: KernelParam[int] = 1,
        padding: LaxPaddingStr | KernelParam[int | tuple[int, int]] = 0,
        output_padding: KernelParam[int] = 0,
        padding_mode: PaddingMode = "zeros",
        groups: int = 1,
        use_bias: bool = True,
        dtype: DTypeLike | None = None,
    ):
        spatial_axis_names = enforce_named_axes(axis_shape_to_tuple(spatial_axes))

        self.spatial_axes = spatial_axis_names
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.kernel_size = resolve_kernel_param(kernel_size, spatial_axis_names)
        self.stride = resolve_kernel_param(stride, spatial_axis_names)
        self.dilation = resolve_kernel_param(dilation, spatial_axis_names)
        self.padding = resolve_kernel_padding(padding, spatial_axis_names)
        self.output_padding = resolve_output_padding(output_padding, spatial_axis_names, minimum=0)
        self.padding_mode = padding_mode
        self.groups = groups

        for name, op, stride_value in zip(self.spatial_axes, self.output_padding, self.stride, strict=True):
            if op >= stride_value:
                raise ValueError(
                    f"output_padding for axis {name} must be smaller than stride ({stride_value}), got {op}"
                )
        if padding_mode not in _NUMPY_MODE:
            raise ValueError(f"`padding_mode` must be one of {sorted(_NUMPY_MODE)}, got {padding_mode!r}")
        if padding_mode in ("reflect", "replicate"):
            raise NotImplementedError(f"ConvTranspose does not support padding_mode={padding_mode!r}")
        if padding_mode == "circular":
            if any(self.output_padding):
                raise NotImplementedError("ConvTranspose circular padding requires output_padding=0")
            if padding not in ("same", "same_lower"):
                raise NotImplementedError("ConvTranspose circular padding requires 'same' or 'same_lower' padding")

        grouped_in_channel = Axis(in_channel.size // groups, in_channel.name)
        lim = 1 / sqrt(grouped_in_channel.size * prod(self.kernel_size))

        w_key, b_key = split(key, 2)
        w_shape = (self.out_channel, grouped_in_channel, *make_axes(self.kernel_size, self.spatial_axes))

        self.weight = default_rand_init(w_key, w_shape, dtype, lim)
        self.bias = default_rand_init(b_key, self.out_channel, dtype, lim) if use_bias else None

    def _pad_input(self, x: NamedArray):
        n = len(self.spatial_axes)

        if isinstance(self.padding, str):  # same / same_lower
            if self.padding == "valid":
                lax_padding = ((0, 0),) * n
            else:
                lower = int(self.padding == "same_lower")
                pads = []
                for k, s, d in zip(self.kernel_size, self.stride, self.dilation, strict=True):
                    total = max(d * (k - 1) + 1 - s, 0)
                    lo = (total + lower) // 2
                    pads.append((lo, total - lo))
                lax_padding = tuple(pads)
        else:
            lax_padding = self.padding

        n = len(self.spatial_axes)
        out_padding = []
        for (lo, hi), op, k, s, d in zip(
            lax_padding, self.output_padding, self.kernel_size, self.stride, self.dilation, strict=True
        ):
            effective = d * (k - 1) + 1
            if isinstance(self.padding, str) and self.padding != "valid":
                op += max(s - effective, 0)  # kernel smaller than stride: nothing to crop, append instead
            out_padding.append((effective - 1 - lo, effective - 1 - hi + op))

        if self.padding_mode == "circular":
            # wrap whole input elements, and leave the remainder (< stride) as the zeros between dilated elements
            wrap: dict = {
                name: (lo // s, hi // s) for name, (lo, hi), s in zip(self.spatial_axes, lax_padding, self.stride)
            }
            x = pad(x, wrap, "wrap")
            out_padding = [(lo % s, hi % s) for (lo, hi), s in zip(lax_padding, self.stride, strict=True)]

        return x, tuple(out_padding)

    def __call__(self, x: NamedArray, *, key: PRNGKey | None = None):
        del key
        self.validate_input(x)
        return self._partitioned(self._apply, x)

    def _apply(self, x: NamedArray) -> NamedArray:
        x, lax_padding = self._pad_input(x)

        x_batched = x[None, ...]

        # `lax.conv_general_dilated` needs matching dtypes: promote both operands to their common type
        dtype = jnp.result_type(x_batched.array.dtype, self.weight.array.dtype)
        lhs_spec = (0, *(i + 1 for i in axis_indices(x.axes, (self.in_channel, *self.spatial_axes))))
        rhs_spec = tuple(axis_indices(self.weight.axes, (self.out_channel, self.in_channel, *self.spatial_axes)))

        dim_nums = lax.ConvDimensionNumbers(lhs_spec=lhs_spec, rhs_spec=rhs_spec, out_spec=lhs_spec)

        jax_y = lax.conv_general_dilated(
            lhs=x_batched.array.astype(dtype),
            rhs=self.weight.array.astype(dtype),
            window_strides=self.stride,
            padding=lax_padding,
            rhs_dilation=self.dilation,
            feature_group_count=self.groups,
            dimension_numbers=dim_nums,
        )
        if any(size <= 0 for size in jax_y.shape):
            raise ValueError(
                f"{type(self).__name__} produced an empty output of shape {jax_y.shape} from input {x.axes}"
            )
        out_axes = tuple(
            self.out_channel if ax.name == self.in_channel.name else Axis(size, ax.name)
            for ax, size in zip(x.axes, jax_y[0].shape)
        )
        out = array(jax_y[0], out_axes)
        return out if self.bias is None else out + broadcast_to(self.bias, out.axes)
