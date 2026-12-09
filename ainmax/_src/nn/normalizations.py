from typing import overload

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from ainmax._src.axis import Axis, AxisSelection, AxisSelector, AxisShape
from ainmax._src.axis_util import (
    axis_indices,
    axis_selection_to_tuple,
    axis_shape_to_tuple,
    match_axes,
    remove_axes,
)
from ainmax._src.config import numpy_dtype_promotion
from ainmax._src.feidhm import matmul, maximum, mean, reshape, rsqrt, transpose, var, vector_norm, where
from ainmax._src.feidhm.creation import ones, zeros
from ainmax._src.random import normal, split
from ainmax._src.typing import NamedArray


def check_axes(x: NamedArray, axes: tuple[Axis, ...], fn: str):
    """Validate that ``x`` contains the required axes with matching sizes."""
    matched = match_axes(x.axes, axes, allow_positional_fallback=True)
    if matched.unmatched_target:
        missing = tuple(axes[i] for i in matched.unmatched_target)
        raise ValueError(f"{fn}: input is missing required axes {missing}; input axes are {x.axes}")

    positions = []
    for match in matched.matches:
        actual = x.axes[match.source]
        expected = axes[match.target]
        if actual.size != expected.size:
            label = repr(expected.name) if expected.name is not None else f"at position {match.target} (anonymous)"
            raise ValueError(
                f"{fn}: axis {label} has size {actual.size} in the input but {expected.size} in the layer"
            )
        positions.append((match.target, match.source))
    return tuple(source for _, source in sorted(positions))


class LayerNorm(eqx.Module):
    r"""
    Computes a mean and standard deviation over the whole input array, and uses these
    to normalise the whole array. Optionally applies an elementwise affine
    transformation afterwards.

    Given an input array $x$, this layer computes

    $$\frac{x - \mathbb{E}[x]}{\sqrt{\text{Var}[x] + \varepsilon}} * \gamma + \beta$$

    where $\gamma$, $\beta$ have the same shape as $x$ if `elementwise_affine=True`,
    and $\gamma = 1$, $\beta = 0$ if `elementwise_affine=False`.

    ??? cite
        [Layer Normalization](https://arxiv.org/abs/1607.06450)

        ```bibtex
        @article{ba2016layer,
            author={Jimmy Lei Ba, Jamie Ryan Kriso, Geoffrey E. Hinton},
            title={Layer Normalization},
            year={2016},
            journal={arXiv:1607.06450},
        }
        ```

    Note:
        If you need to normalise over only some input dimensions, then this can be
        achieved by vmap'ing. For example the following will compute statistics over
        every dimension *except* the first:
        ```python
        layer = LayerNorm(...)
        array = ainmax.vmap(layer, axis)(array)
        ```
    """

    shape: tuple[Axis, ...] = eqx.field(static=True)
    eps: float = eqx.field(static=True)
    weight: NamedArray | None
    bias: NamedArray | None

    def __init__(
        self,
        shape: AxisShape,
        eps: float = 1e-5,
        use_weight: bool = True,
        use_bias: bool = True,
        dtype: DTypeLike | None = None,
    ):
        """Create a layer normalization module.

        Args:
            shape: Axes covered by the normalization and affine parameters.
            eps: Value added to the variance for numerical stability.
            use_weight: Whether to learn a multiplicative affine parameter.
            use_bias: Whether to learn an additive affine parameter.
            dtype: Parameter dtype.
        """
        self.shape = axis_shape_to_tuple(shape)
        self.eps = eps
        self.weight = ones(self.shape, dtype=dtype) if use_weight else None
        self.bias = zeros(self.shape, dtype=dtype) if use_bias else None

    @overload
    def __call__(self, x: NamedArray, *, key: jax.Array | None = None) -> NamedArray: ...

    @overload
    def __call__(
        self, x: NamedArray, state: eqx.nn.State, *, key: jax.Array | None = None
    ) -> tuple[NamedArray, eqx.nn.State]: ...

    def __call__(
        self, x: NamedArray, state: eqx.nn.State | None = None, *, key: jax.Array | None = None
    ) -> NamedArray | tuple[NamedArray, eqx.nn.State]:
        """Normalize the complete configured input shape and optionally pass state through."""
        del key
        check_axes(x, self.shape, "LayerNorm")

        orig_dtype = x.dtype
        with numpy_dtype_promotion("standard"):
            dtype = jnp.promote_types(x.dtype, jnp.float32)

        x = x.astype(dtype)

        mu = mean(x)
        sigma2 = maximum(0.0, var(x))
        inv = rsqrt(sigma2 + self.eps)
        y = (x - mu) * inv
        y = y * self.weight if self.weight is not None else y
        y = y + self.bias if self.bias is not None else y
        y = y.astype(orig_dtype)
        return y if state is None else (y, state)


class RMSNorm(eqx.Module):
    r"""
    A simplified version of LayerNorm which rescales the inputs, but does not center
    them. Optionally applies a learned reweighting of the transformed array afterward.

    Given an input array $x$, this layer computes

    $$\frac{x}{\sqrt{\varepsilon + \frac{1}{n}\Vert x \Vert^2_2}} \gamma + \beta$$

    where $\Vert x \Vert^2_2 = \sum_{i=1}^n x_i^2$, $n = \dim(x)$, and $\gamma$ is a
    learned array with the same shape as $x$ if `use_weight=True`, or
    $\gamma = 1$ if `use_weight=False`, as proposed in
    [this paper](https://arxiv.org/abs/2307.14995). `\beta` is an optional bias term.

    ??? cite

        [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)

        ```bibtex
        @article{zhang2019root,
            title={Root Mean Square Layer Normalization},
            author={Biao Zhang and Rico Sennrich},
            year={2019},
            journal={arXiv:1910.07467}
        }
        ```
    """

    shape: tuple[Axis, ...] = eqx.field(static=True)
    eps: float = eqx.field(static=True)
    weight: NamedArray | None
    bias: NamedArray | None

    def __init__(
        self,
        shape: AxisShape,
        eps: float = 1e-05,
        use_weight: bool = True,
        use_bias: bool = True,
        dtype: DTypeLike | None = None,
    ):
        """Create an RMS normalization module.

        Args:
            shape: Axes covered by the normalization and affine parameters.
            eps: Value added to the mean square for numerical stability.
            use_weight: Whether to learn a multiplicative affine parameter.
            use_bias: Whether to learn an additive affine parameter.
            dtype: Parameter dtype.
        """
        self.shape = axis_shape_to_tuple(shape)
        self.eps = eps
        self.weight = ones(self.shape, dtype=dtype) if use_weight else None
        self.bias = zeros(self.shape, dtype=dtype) if use_bias else None

    @overload
    def __call__(self, x: NamedArray, *, key: jax.Array | None = None) -> NamedArray: ...

    @overload
    def __call__(
        self, x: NamedArray, state: eqx.nn.State, *, key: jax.Array | None = None
    ) -> tuple[NamedArray, eqx.nn.State]: ...

    def __call__(
        self, x: NamedArray, state: eqx.nn.State | None = None, *, key: jax.Array | None = None
    ) -> NamedArray | tuple[NamedArray, eqx.nn.State]:
        """RMS-normalize the configured input shape and optionally pass state through."""
        del key
        check_axes(x, self.shape, "RMSNorm")

        orig_dtype = x.dtype
        with numpy_dtype_promotion("standard"):
            dtype = jnp.promote_types(x.dtype, jnp.float32)

        x = x.astype(dtype)
        inv_rms = rsqrt(mean(x**2) + self.eps)
        y = x * inv_rms

        y = y * self.weight if self.weight is not None else y
        y = y + self.bias if self.bias is not None else y
        y = y.astype(orig_dtype)
        return y if state is None else (y, state)


def _split_axis(a: NamedArray, axis: AxisSelector, replace: tuple[Axis, ...]) -> NamedArray:
    (idx,) = axis_indices(a.axes, axis)
    axes = a.axes[:idx] + replace + a.axes[idx + 1 :]

    return reshape(a, axes)


def _merge_axis(a: NamedArray, axes: AxisSelection, replace: Axis) -> NamedArray:
    idx = axis_indices(a.axes, axes)
    first, last = idx[0], idx[-1]
    axes = a.axes[:first] + (replace,) + a.axes[last + 1 :]

    return reshape(a, axes)


class GroupNorm(eqx.Module):
    r"""
    Splits the "channel" axis into groups of fixed size. Computes a mean and standard deviation over the contents of
    each group, and uses these to normalise the group. Optionally applies a channel-wise affine transformation
    afterwards.

    Given an input array $x$ with `channels` axis , this layer splits this axis up into
    `groups`-many axes each of size `(channels.size/groups, ...)`, and for each grouped component $x_i$ computes

    $$\frac{x_i - \mathbb{E}[x_i]}{\sqrt{\text{Var}[x_i] + \varepsilon}} * \gamma_i + \beta_i$$

    ??? cite
        [Group Normalization](https://arxiv.org/abs/1803.08494)

        ```bibtex
        @article{wu2018group,
            author={Yuxin Wu and Kaiming He},
            title={Group Normalization},
            year={2018},
            journal={arXiv:1803.08494},
        }
        ```
    """

    groups: int = eqx.field(static=True)
    channels: Axis = eqx.field(static=True)
    eps: float = eqx.field(static=True)
    weight: NamedArray | None
    bias: NamedArray | None

    def __init__(
        self,
        groups: int,
        channels: Axis,
        eps: float = 1e-05,
        use_weight: bool = True,
        use_bias: bool = True,
        dtype: DTypeLike | None = None,
    ):
        """
        Args:
            groups: Number of groups; must divide ``channels.size``.
            channels: The (named) channel axis that is split into groups.
            eps: Value added to the variance for numerical stability.
            use_weight: Whether to learn a per-channel multiplicative parameter.
            use_bias: Whether to learn a per-channel additive parameter.
            dtype: dtype of ``weight`` and ``bias``.
        """
        if groups <= 0 or channels.size % groups != 0:
            raise ValueError(f"`groups` ({groups}) must be positive and divide the channel count ({channels.size})")

        self.groups = groups
        self.channels = channels
        self.eps = eps
        self.weight = ones(channels, dtype=dtype) if use_weight else None
        self.bias = zeros(channels, dtype=dtype) if use_bias else None

    @overload
    def __call__(self, x: NamedArray, *, key: jax.Array | None = None) -> NamedArray: ...

    @overload
    def __call__(
        self, x: NamedArray, state: eqx.nn.State, *, key: jax.Array | None = None
    ) -> tuple[NamedArray, eqx.nn.State]: ...

    def __call__(
        self, x: NamedArray, state: eqx.nn.State | None = None, *, key: jax.Array | None = None
    ) -> NamedArray | tuple[NamedArray, eqx.nn.State]:
        """Normalize each channel group and optionally pass state through."""
        del key
        check_axes(x, (self.channels,), "GroupNorm")

        orig_dtype = x.dtype
        with numpy_dtype_promotion("standard"):
            dtype = jnp.promote_types(x.dtype, jnp.float32)

        x = x.astype(dtype)
        channels_per_group = self.channels.size // self.groups
        new_axes = (Axis(self.groups), self.channels.resize(channels_per_group))
        grouped = _split_axis(x, self.channels, new_axes)
        reduce_axes = remove_axes(grouped.axes, Axis(self.groups))

        mu = mean(grouped, axis=reduce_axes)
        variance = maximum(0.0, var(grouped, axis=reduce_axes))
        y = (grouped - mu) * rsqrt(variance + self.eps)
        y = _merge_axis(y, new_axes, self.channels)
        y = y * self.weight if self.weight is not None else y
        y = y + self.bias if self.bias is not None else y
        y = y.astype(orig_dtype)
        return y if state is None else (y, state)


class BatchNorm(eqx.nn.StatefulLayer):
    """Batch normalization over explicitly selected named axes.

    ``input_axes`` are the axes carrying independent statistics and affine parameters.
    By default, statistics are reduced over every other input axis; ``batch_axes`` can
    select that set explicitly. Running statistics are stored in Equinox ``State``.
    """

    input_axes: tuple[Axis, ...] = eqx.field(static=True)
    batch_axes: tuple[AxisSelector, ...] | None = eqx.field(static=True)
    eps: float = eqx.field(static=True)
    momentum: float = eqx.field(static=True)
    inference: bool
    weight: NamedArray | None
    bias: NamedArray | None
    stats_index: eqx.nn.StateIndex
    batch_counter: eqx.nn.StateIndex

    def __init__(
        self,
        input_axes: AxisShape,
        batch_axes: AxisSelection | None = None,
        eps: float = 1e-5,
        use_weight: bool = True,
        use_bias: bool = True,
        momentum: float = 0.99,
        inference: bool = False,
        dtype: DTypeLike | None = None,
    ):
        """Create a stateful batch normalization module.

        Args:
            input_axes: Axes retained by the statistics and affine parameters.
            batch_axes: Axes reduced for batch statistics; omitted means all
                remaining input axes.
            eps: Value added to the variance for numerical stability.
            use_weight: Whether to learn a multiplicative affine parameter.
            use_bias: Whether to learn an additive affine parameter.
            momentum: Exponential moving-average momentum for running statistics.
            inference: Whether to use running statistics by default.
            dtype: Parameter and state dtype.
        """
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"`momentum` must be in [0, 1), got {momentum}")
        self.input_axes = axis_shape_to_tuple(input_axes)
        self.batch_axes = None if batch_axes is None else axis_selection_to_tuple(batch_axes)
        self.eps = eps
        self.momentum = momentum
        self.inference = inference
        self.weight = ones(self.input_axes, dtype=dtype) if use_weight else None
        self.bias = zeros(self.input_axes, dtype=dtype) if use_bias else None
        self.stats_index = eqx.nn.StateIndex((zeros(self.input_axes, dtype=dtype), ones(self.input_axes, dtype=dtype)))
        self.batch_counter = eqx.nn.StateIndex(jnp.array(0, dtype=jnp.int32))

    def __call__(
        self,
        x: NamedArray,
        state: eqx.nn.State,
        *,
        inference: bool | None = None,
        key: jax.Array | None = None,
    ) -> tuple[NamedArray, eqx.nn.State]:
        """Normalize using batch or running statistics and update ``state``."""
        del key
        if inference is None:
            inference = self.inference
        check_axes(x, self.input_axes, "BatchNorm")
        if self.batch_axes is None:
            reduce_axes = remove_axes(x.axes, self.input_axes)
        else:
            reduce_axes = self.batch_axes
            # Validate explicit reduction axes and reject any axes not described by either set.
            selected = set(axis_indices(x.axes, reduce_axes))
            retained = set(axis_indices(x.axes, self.input_axes))
            if selected & retained or selected | retained != set(range(x.ndim)):
                raise ValueError(
                    "BatchNorm: input axes must be exactly the disjoint union of input_axes and batch_axes"
                )

        orig_dtype = x.dtype
        with numpy_dtype_promotion("standard"):
            dtype = jnp.promote_types(x.dtype, jnp.float32)
        x = x.astype(dtype)
        running_mean, running_var = state.get(self.stats_index)
        if inference:
            mu, variance = running_mean, running_var
        else:
            mu = mean(x, axis=reduce_axes) if reduce_axes else x
            centered = x - mu
            variance = (
                mean((centered * centered.conj()).real, axis=reduce_axes)
                if reduce_axes
                else (centered * centered.conj()).real
            )
            variance = maximum(0.0, variance)
            mu = transpose(mu, self.input_axes)
            variance = transpose(variance, self.input_axes)
            counter = state.get(self.batch_counter)
            running_mean = self.momentum * running_mean + (1 - self.momentum) * mu
            running_var = self.momentum * running_var + (1 - self.momentum) * variance
            state = state.set(self.stats_index, (running_mean, running_var))
            state = state.set(self.batch_counter, counter + 1)

        y = (x - mu) * rsqrt(variance + self.eps)
        y = y * self.weight if self.weight is not None else y
        y = y + self.bias if self.bias is not None else y
        return y.astype(orig_dtype), state


def _spectral_matrix(weight: NamedArray) -> NamedArray:
    rows = weight.axes[0]
    cols = Axis(weight.size // rows.size)
    with numpy_dtype_promotion("standard"):
        dtype = jnp.promote_types(weight.dtype, jnp.float32)
    return reshape(weight.astype(dtype), (rows, cols))


def _unit_vector(x: NamedArray, previous: NamedArray, eps: float) -> NamedArray:
    length = vector_norm(x)
    return where(length > 0, x / maximum(length, eps).astype(x.dtype), previous)


def _power_iterations(matrix, u, v, count, eps):
    matrix = jax.lax.stop_gradient(matrix)
    adjoint = matrix.conj()
    for _ in range(count):
        v = _unit_vector(matmul(adjoint, u, ((0,), (0,))), v, eps)
        u = _unit_vector(matmul(matrix, v, ((1,), (0,))), u, eps)
    return u, v


class SpectralNorm(eqx.nn.StatefulLayer):
    """Call a layer with one named weight divided by its estimated largest singular value.

    The first weight axis indexes rows; all remaining axes together index columns.
    Power iteration updates the singular vectors in Equinox state during training.
    Inference reuses the saved vectors. The wrapped parameter itself is not modified.
    """

    layer: eqx.Module
    weight_name: str = eqx.field(static=True)
    num_power_iterations: int = eqx.field(static=True)
    eps: float = eqx.field(static=True)
    inference: bool
    uv_index: eqx.nn.StateIndex

    def __init__(
        self,
        layer: eqx.Module,
        weight_name: str = "weight",
        num_power_iterations: int = 1,
        eps: float = 1e-12,
        inference: bool = False,
        *,
        key: jax.Array,
    ):
        """Initialize singular vectors for a nonempty floating or complex weight of rank at least two."""
        weight = getattr(layer, weight_name)
        if not isinstance(weight, NamedArray) or weight.ndim < 2 or not weight.size:
            raise ValueError("SpectralNorm requires a nonempty NamedArray weight of rank at least two")
        if not jnp.issubdtype(weight.dtype, jnp.inexact):
            raise ValueError("SpectralNorm requires a floating or complex weight")
        if num_power_iterations < 1 or eps <= 0:
            raise ValueError("num_power_iterations and eps must be positive")
        self.layer = layer
        self.weight_name = weight_name
        self.num_power_iterations = num_power_iterations
        self.eps = eps
        self.inference = inference

        matrix = _spectral_matrix(weight)
        u_key, v_key = split(key)
        u = normal(u_key, matrix.axes[0], matrix.dtype)
        v = normal(v_key, matrix.axes[1], matrix.dtype)
        self.uv_index = eqx.nn.StateIndex(_power_iterations(matrix, u, v, 15, eps))

    def __call__(
        self,
        x: NamedArray,
        state: eqx.nn.State,
        *,
        inference: bool | None = None,
        key: jax.Array | None = None,
    ) -> tuple[NamedArray, eqx.nn.State]:
        """Apply the wrapped unary layer and return its output and the updated state."""
        del key
        weight = getattr(self.layer, self.weight_name)
        matrix = _spectral_matrix(weight)
        u, v = state.get(self.uv_index)
        if not (self.inference if inference is None else inference):
            u, v = _power_iterations(matrix, u, v, self.num_power_iterations, self.eps)
            state = state.set(self.uv_index, (u, v))
        projected = matmul(matrix, v, ((1,), (0,)))
        sigma = abs(matmul(u.conj(), projected, ((0,), (0,))))
        normalized = matrix / maximum(sigma, self.eps).astype(matrix.dtype)
        normalized = reshape(normalized.astype(weight.dtype), weight.axes)
        layer = eqx.tree_at(lambda layer: getattr(layer, self.weight_name), self.layer, normalized)
        return layer(x), state
