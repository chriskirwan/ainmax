from collections.abc import Callable, Mapping, Sequence
from math import prod, sqrt
from typing import Any, Literal

import equinox as eqx
import jax.lax as lax
import jax.numpy as jnp
from jax.typing import DTypeLike

from ainmax._src.axis import Axis, AxisLike, AxisSpec
from ainmax._src.axis_util import (
    axis_indices,
    axis_sizes,
    axis_spec_to_tuple,
    is_anonymous_axis,
    make_axes,
    resolve_axes,
)
from ainmax._src.feidhm import array, broadcast_to, pad
from ainmax._src.nn.misc import default_rand_init
from ainmax._src.random import PRNGKey, split
from ainmax._src.typing import NamedArray
from ainmax._src.util import default_floating_dtype


type KernelParam[T] = T | Sequence[T] | Mapping[AxisLike, T]
LaxPaddingStr = Literal["same", "same_lower", "valid"]
PaddingMode = Literal["zeros", "reflect", "replicate", "circular"]
PaddingModeLike = PaddingMode | Callable[..., Any]

_NUMPY_MODE = {"zeros": "constant", "reflect": "reflect", "replicate": "edge", "circular": "wrap"}


def _spatial_names(spatial_axes: AxisSpec) -> tuple[str, ...]:
    names = []
    for ax in axis_spec_to_tuple(spatial_axes):
        name = ax.name if isinstance(ax, Axis) else ax
        if name is None:
            raise ValueError("`spatial_axes` must be named")
        names.append(name)
    if not names:
        raise ValueError("``spatial_axes` must have at least one axis")
    if len(set(names)) != len(names):
        raise ValueError(f"`spatial_axes` got duplicate axes: {names}")
    return tuple(names)


def _normalize_kernel_param[T](param: KernelParam[T], spatial_axes: tuple[str, ...], positivity: bool = True):
    """Resolve ``param`` to one value per spatial axis, in the order of `spatial_axes`.

    A mapping must name every spatial axis exactly once; a sequence must have one entry per axis; anything else
    is broadcast to all axes. With `positivity`, every value must be a positive integer (returned as a Python int).
    """

    def _axis_key(key):
        name = key.name if isinstance(key, Axis) else key
        if name is None:
            raise ValueError("anonymous axes cannot be used as keys")
        return name

    if isinstance(param, Mapping):
        by_name = {_axis_key(k): v for k, v in param.items()}
        if len(by_name) != len(param):
            raise ValueError(f"mapping names the same axis more than once: {list(param)}")
        unknown = sorted(set(by_name) - set(spatial_axes))
        if unknown:
            raise ValueError(f"unknown axes {unknown}; the spatial axes are {list(spatial_axes)}")
        missing = [ax for ax in spatial_axes if ax not in by_name]
        if missing:
            raise ValueError(
                f"mapping is missing spatial axes {missing}; give a value for each of {list(spatial_axes)}"
            )
        out = tuple(by_name[ax] for ax in spatial_axes)
    elif isinstance(param, Sequence) and not isinstance(param, str):
        if len(param) != len(spatial_axes):
            raise ValueError(f"length mismatch: got {len(param)} values for {len(spatial_axes)} spatial axes")
        out = tuple(param)
    else:
        out = (param,) * len(spatial_axes)

    if positivity:
        for name, v in zip(spatial_axes, out):
            if not isinstance(v, int) or v < 1:
                raise ValueError(f"parameter for axis {name} must be a positive int, got {v!r}")
        out = tuple(v for v in out)
    return out


def _normalize_kernel_padding(
    padding: LaxPaddingStr | KernelParam[int | tuple[int, int]], spatial_axes: tuple[str, ...]
) -> LaxPaddingStr | tuple[tuple[int, int], ...]:
    if padding == "same":
        return "same"
    if padding == "same_lower":
        return "same_lower"
    if padding == "valid":
        return "valid"
    if isinstance(padding, str):
        raise ValueError(f"unknown padding mode: {padding}")

    if len(spatial_axes) == 1 and isinstance(padding, tuple) and len(padding) == 2 and isinstance(padding[0], int):
        raise ValueError(
            f"padding: a bare {padding} is read as one value per spatial axis; "
            f"for a single axis use padding=({padding},) or {{{spatial_axes[0]}: {padding}}}"
        )

    result = []
    for name, value in zip(spatial_axes, _normalize_kernel_param(padding, spatial_axes, False)):
        pair = (value, value) if isinstance(value, int) else tuple(value)
        if len(pair) != 2 or not all(isinstance(p, int) and p >= 0 for p in pair):
            raise ValueError(f"padding for axis {name} must be a non-negative int or (lo, hi) pair, got {value}")
        result.append((pair[0], pair[1]))

    return tuple(result)


def _conv_output_size(
    input_size: int,
    kernel_size: int,
    stride: int,
    dilation: int,
    padding: tuple[int, int],
) -> int:
    lo, hi = padding
    effective_kernel = dilation * (kernel_size - 1) + 1
    return (input_size + lo + hi - effective_kernel) // stride + 1


class Convolution(eqx.Module):
    """Shared state and axis bookkeeping for convolutional layers"""

    spatial_axes: tuple[str, ...] = eqx.field(static=True)
    in_channel: Axis = eqx.field(static=True)
    out_channel: Axis = eqx.field(static=True)
    weight: NamedArray
    bias: NamedArray | None

    @staticmethod
    def _validate_axes(spatial_axes: AxisSpec, in_channel: Axis, out_channel: Axis, groups: int) -> tuple[str, ...]:
        """Check spatial/channel axis names and `groups`; returns the spatial axis names."""
        names = _spatial_names(spatial_axes)
        for ax in (in_channel, out_channel):
            if is_anonymous_axis(ax):
                raise ValueError(f"channel axis {ax} must be named")
            if ax.name in names:
                raise ValueError(f"channel axis {ax} cannot share a spatial axis name")
        if in_channel.name == out_channel.name:
            raise ValueError(f"in_channel and out_channel must have different names, got {in_channel.name} twice")

        if not isinstance(groups, int) or groups < 1:
            raise ValueError(f"`groups` must be a positive int, got {groups}")
        for ch in (in_channel, out_channel):
            if ch.size % groups:
                raise ValueError(f"`groups` must divide channel axis {ch.name} of size {ch.size} evenly")
        return names

    def _check_input(self, x: NamedArray) -> None:
        """No implicit batching: `x` must have exactly the spatial axes plus the input channel, with its size."""
        names = [ax.name for ax in x.axes]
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


class Conv(Convolution):
    kernel_size: tuple[int, ...] = eqx.field(static=True)
    stride: tuple[int, ...] = eqx.field(static=True)
    dilation: tuple[int, ...] = eqx.field(static=True)
    padding: LaxPaddingStr | tuple[tuple[int, int], ...] = eqx.field(static=True)
    padding_mode: PaddingMode = eqx.field(static=True)
    groups: int = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        spatial_axes: AxisSpec,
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
        spatial_axis_names = self._validate_axes(spatial_axes, in_channel, out_channel, groups)
        if padding_mode not in _NUMPY_MODE:
            raise ValueError(f"`padding_mode` must be one of {sorted(_NUMPY_MODE)}, got {padding_mode!r}")

        self.spatial_axes = spatial_axis_names
        self.in_channel = in_channel
        self.out_channel = out_channel

        self.kernel_size = _normalize_kernel_param(kernel_size, spatial_axis_names)
        self.stride = _normalize_kernel_param(stride, spatial_axis_names)
        self.dilation = _normalize_kernel_param(dilation, spatial_axis_names)
        self.padding = _normalize_kernel_padding(padding, spatial_axis_names)
        self.padding_mode = padding_mode
        self.groups = groups

        dtype = default_floating_dtype().floating if dtype is None else dtype

        grouped_in_channel = Axis(in_channel.size // groups, in_channel.name)
        lim = 1 / sqrt(grouped_in_channel.size * prod(self.kernel_size))

        w_key, b_key = split(key, 2)
        w_shape = (self.out_channel, grouped_in_channel, *make_axes(self.kernel_size, self.spatial_axes))

        self.weight = default_rand_init(w_key, w_shape, dtype, lim)
        self.bias = default_rand_init(b_key, self.out_channel, dtype, lim) if use_bias else None

    def __call__(self, x: NamedArray, *, key: PRNGKey | None = None) -> NamedArray:
        self._check_input(x)
        out_axes = self._conv_output_shape(x)

        x, lax_padding = self._pad_input(x)

        x_batched = x[None, ...]
        dim_nums = self._named_conv_dimension_numbers(x_batched)

        # `lax.conv_general_dilated` needs matching dtypes: promote both operands to their common type
        dtype = jnp.result_type(x_batched.array.dtype, self.weight.array.dtype)
        jax_y = lax.conv_general_dilated(
            lhs=x_batched.array.astype(dtype),
            rhs=self.weight.array.astype(dtype),
            window_strides=self.stride,
            padding=lax_padding,
            rhs_dilation=self.dilation,
            feature_group_count=self.groups,
            dimension_numbers=dim_nums,
        )
        out = array(jax_y[0], out_axes)
        return out if self.bias is None else out + broadcast_to(self.bias, out.axes)

    def _resolve_padding(self, x: NamedArray) -> tuple[tuple[int, int], ...]:
        if isinstance(self.padding, str):
            spatial_shape = axis_sizes(resolve_axes(x.axes, self.spatial_axes))
            rhs_shape = tuple(d * (k - 1) + 1 for k, d in zip(self.kernel_size, self.dilation, strict=True))
            return tuple(lax.padtype_to_pads(spatial_shape, rhs_shape, self.stride, self.padding))
        return self.padding

    def _pad_input(self, x: NamedArray):
        if self.padding_mode == "zeros":
            return x, self.padding

        padding = self._resolve_padding(x)

        x = pad(x, dict(zip(self.spatial_axes, padding, strict=True)), _NUMPY_MODE[self.padding_mode])

        lax_padding = ((0, 0),) * len(self.spatial_axes)
        return x, lax_padding

    def _conv_output_shape(self, x):
        padding = self._resolve_padding(x)

        sizes = {
            name: _conv_output_size(ax.size, kernel, stride, dilation, pads)
            for name, ax, kernel, stride, dilation, pads in zip(
                self.spatial_axes,
                resolve_axes(x.axes, self.spatial_axes),
                self.kernel_size,
                self.stride,
                self.dilation,
                padding,
                strict=True,
            )
        }

        out_axes = []
        for ax in x.axes:
            if ax.name is None:
                raise ValueError("Conv cannot use an anonymous axis")
            out_axes.append(self.out_channel if ax.name == self.in_channel.name else Axis(sizes[ax.name], ax.name))

        return tuple(out_axes)

    def _named_conv_dimension_numbers(
        self,
        batched: NamedArray,
    ) -> lax.ConvDimensionNumbers:
        lhs_axes = batched.axes
        rhs_axes = self.weight.axes

        return lax.ConvDimensionNumbers(
            lhs_spec=axis_indices(lhs_axes, (lhs_axes[0], self.in_channel, *self.spatial_axes)),
            rhs_spec=axis_indices(rhs_axes, (self.out_channel, self.weight.axes[1], *self.spatial_axes)),
            out_spec=axis_indices(lhs_axes, (lhs_axes[0], self.in_channel, *self.spatial_axes)),
        )


class ConvTranspose(Convolution):
    kernel_size: tuple[int, ...] = eqx.field(static=True)
    stride: tuple[int, ...] = eqx.field(static=True)
    dilation: tuple[int, ...] = eqx.field(static=True)
    padding: LaxPaddingStr | tuple[tuple[int, int], ...] = eqx.field(static=True)
    output_padding: tuple[int, ...] = eqx.field(static=True)
    padding_mode: PaddingMode = eqx.field(static=True)
    groups: int = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        spatial_axes: AxisSpec,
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
        spatial_axis_names = self._validate_axes(spatial_axes, in_channel, out_channel, groups)
        if padding_mode not in _NUMPY_MODE:
            raise ValueError(f"`padding_mode` must be one of {sorted(_NUMPY_MODE)}, got {padding_mode!r}")

        self.spatial_axes = spatial_axis_names
        self.in_channel = in_channel
        self.out_channel = out_channel

        self.kernel_size = _normalize_kernel_param(kernel_size, spatial_axis_names)
        self.stride = _normalize_kernel_param(stride, spatial_axis_names)
        self.dilation = _normalize_kernel_param(dilation, spatial_axis_names)
        self.padding = _normalize_kernel_padding(padding, spatial_axis_names)
        self.output_padding = _normalize_kernel_param(output_padding, spatial_axis_names, False)
        self.padding_mode = padding_mode
        self.groups = groups

        dtype = default_floating_dtype().floating if dtype is None else dtype

        grouped_in_channel = Axis(in_channel.size // groups, in_channel.name)
        lim = 1 / sqrt((in_channel.size // groups) * prod(self.kernel_size))

        w_key, b_key = split(key, 2)
        w_shape = (out_channel, grouped_in_channel, *make_axes(self.kernel_size, self.spatial_axes))

        self.weight = default_rand_init(w_key, w_shape, dtype, lim)
        self.bias = default_rand_init(b_key, out_channel, dtype, lim) if use_bias else None

        for name, output_padding_value, stride_value in zip(
            spatial_axis_names, self.output_padding, self.stride, strict=True
        ):
            if not isinstance(output_padding_value, int) or output_padding_value < 0:
                raise ValueError(f"output_padding for axis {name} must be a non-negative int")
            if output_padding_value >= stride_value:
                raise ValueError(
                    f"output_padding for axis {name} must be smaller than stride ({stride_value}), "
                    f"got {output_padding_value}"
                )

        if padding_mode in ("reflect", "replicate"):
            raise NotImplementedError(f"ConvTranspose does not support padding_mode={padding_mode!r}")
        if padding_mode == "circular":
            if any(self.output_padding):
                raise NotImplementedError("ConvTranspose circular padding requires output_padding=0")
            if self.padding not in ("same", "same_lower"):
                raise NotImplementedError("ConvTranspose circular padding requires 'same' or 'same_lower' padding")

    def __call__(self, x: NamedArray, *, key: PRNGKey | None = None) -> NamedArray:
        """Apply an N-dimensional transposed convolution to a named, unbatched input."""
        del key
        self._check_input(x)

        padding = self._transpose_padding()
        out_axes = []
        for ax in x.axes:
            if ax.name == self.in_channel.name:
                out_axes.append(self.out_channel)
            else:
                i = self.spatial_axes.index(ax.name)
                lo, hi = self._transpose_padding()[i]
                effective_kernel = self.dilation[i] * (self.kernel_size[i] - 1) + 1
                size = (ax.size - 1) * self.stride[i] + 1 + lo + hi - effective_kernel + 1
                if size <= 0:
                    raise ValueError(f"ConvTranspose produced a non-positive size {size} for axis {ax.name!r}")
                out_axes.append(Axis(size, ax.name))
        out_axes = tuple(out_axes)

        if self.padding_mode == "circular":
            pad_width = {
                name: (lo // stride, hi // stride)
                for name, (lo, hi), stride in zip(self.spatial_axes, padding, self.stride, strict=True)
            }
            padded_axes = tuple(
                Axis(ax.size + sum(pad_width[ax.name]), ax.name) if ax.name in pad_width else ax for ax in x.axes
            )
            x = array(
                jnp.pad(x.array, tuple(pad_width.get(ax.name, (0, 0)) for ax in x.axes), mode="wrap"),
                padded_axes,
            )
            padding = tuple((lo % stride, hi % stride) for (lo, hi), stride in zip(padding, self.stride, strict=True))

        x_batched = x[None, ...]
        lhs_axes, rhs_axes = x_batched.axes, self.weight.axes
        dim_nums = lax.ConvDimensionNumbers(
            lhs_spec=axis_indices(lhs_axes, (lhs_axes[0], self.in_channel, *self.spatial_axes)),
            rhs_spec=axis_indices(rhs_axes, (self.out_channel, self.weight.axes[1], *self.spatial_axes)),
            out_spec=axis_indices(lhs_axes, (lhs_axes[0], self.in_channel, *self.spatial_axes)),
        )
        dtype = jnp.result_type(x_batched.array.dtype, self.weight.array.dtype)
        result = lax.conv_general_dilated(
            lhs=x_batched.array.astype(dtype),
            rhs=self.weight.array.astype(dtype),
            window_strides=(1,) * len(self.spatial_axes),
            padding=padding,
            lhs_dilation=self.stride,
            rhs_dilation=self.dilation,
            feature_group_count=self.groups,
            dimension_numbers=dim_nums,
        )[0]
        out = array(result, out_axes)
        return out if self.bias is None else out + broadcast_to(self.bias, out.axes)

    def _transpose_padding(self) -> tuple[tuple[int, int], ...]:
        """Convert Conv padding to the padding used after dilating the transposed input."""
        if self.padding == "valid":
            pads = ((0, 0),) * len(self.spatial_axes)
            output_padding = self.output_padding
        elif self.padding in ("same", "same_lower"):
            pads = []
            output_padding_values = []
            lower = int(self.padding == "same_lower")
            for kernel, stride, dilation, output_padding_value in zip(
                self.kernel_size, self.stride, self.dilation, self.output_padding, strict=True
            ):
                effective_kernel_minus_one = dilation * (kernel - 1)
                total = effective_kernel_minus_one - stride + output_padding_value + 1
                adjusted_output_padding = max(-total, 0)
                total = max(total, 0)
                lo = (total + lower) // 2
                hi = total - lo
                pads.append((lo, hi))
                output_padding_values.append(adjusted_output_padding)
            output_padding = tuple(output_padding_values)
            pads = tuple(pads)
        else:
            pads = self.padding
            output_padding = self.output_padding

        return tuple(
            (
                dilation * (kernel - 1) - lo,
                dilation * (kernel - 1) - hi + output_padding_value,
            )
            for kernel, dilation, (lo, hi), output_padding_value in zip(
                self.kernel_size, self.dilation, pads, output_padding, strict=True
            )
        )
