from jax import nn as jnn, numpy as jnp

from ainmax._src.axis import AxisSelector
from ainmax._src.axis_util import axis_index
from ainmax._src.feidhm import (
    array,
    ensure_named,
    wrap_elementwise_binary_op,
    wrap_elementwise_unary_op,
)
from ainmax._src.typing import NamedArray, NamedArrayLike


def relu(x: NamedArrayLike) -> NamedArray:
    """Apply the rectified linear unit, ``max(x, 0)``."""
    return wrap_elementwise_unary_op(jnn.relu)(x)


def relu6(x: NamedArrayLike) -> NamedArray:
    """Apply ``min(max(x, 0), 6)``."""
    return wrap_elementwise_unary_op(jnn.relu6)(x)


def sigmoid(x: NamedArrayLike) -> NamedArray:
    """Apply the logistic sigmoid function."""
    return wrap_elementwise_unary_op(jnn.sigmoid)(x)


def softplus(x: NamedArrayLike) -> NamedArray:
    """Apply the smooth approximation to ReLU, ``log(1 + exp(x))``."""
    return wrap_elementwise_unary_op(jnn.softplus)(x)


def sparse_plus(x: NamedArrayLike) -> NamedArray:
    """Apply JAX's sparse-plus activation."""
    return wrap_elementwise_unary_op(jnn.sparse_plus)(x)


def sparse_sigmoid(x: NamedArrayLike) -> NamedArray:
    """Apply JAX's sparse sigmoid activation."""
    return wrap_elementwise_unary_op(jnn.sparse_sigmoid)(x)


def soft_sign(x: NamedArrayLike) -> NamedArray:
    """Apply the soft-sign activation ``x / (1 + |x|)``."""
    return wrap_elementwise_unary_op(jnn.soft_sign)(x)


def silu(x: NamedArrayLike) -> NamedArray:
    """Apply the sigmoid linear unit, ``x * sigmoid(x)``."""
    return wrap_elementwise_unary_op(jnn.silu)(x)


def swish(x: NamedArrayLike) -> NamedArray:
    """Alias for :func:`silu`."""
    return wrap_elementwise_unary_op(jnn.swish)(x)


def log_sigmoid(x: NamedArrayLike) -> NamedArray:
    """Apply the numerically stable logarithm of the sigmoid."""
    return wrap_elementwise_unary_op(jnn.log_sigmoid)(x)


def leaky_relu(x: NamedArrayLike, negative_slope: NamedArrayLike) -> NamedArray:
    """Apply leaky ReLU with the given negative slope."""
    return wrap_elementwise_binary_op(jnn.leaky_relu)(x, negative_slope)


def hard_sigmoid(x: NamedArrayLike) -> NamedArray:
    """Apply the piecewise-linear hard sigmoid."""
    return wrap_elementwise_unary_op(jnn.hard_sigmoid)(x)


def hard_silu(x: NamedArrayLike) -> NamedArray:
    """Apply the hard sigmoid linear unit."""
    return wrap_elementwise_unary_op(jnn.hard_silu)(x)


def hard_swish(x: NamedArrayLike) -> NamedArray:
    """Alias for :func:`hard_silu`."""
    return wrap_elementwise_unary_op(jnn.hard_swish)(x)


def hard_tanh(x: NamedArrayLike) -> NamedArray:
    """Clip values to the interval ``[-1, 1]``."""
    return wrap_elementwise_unary_op(jnn.hard_tanh)(x)


def tanh(a: NamedArrayLike) -> NamedArray:
    """Apply the hyperbolic tangent."""
    return wrap_elementwise_unary_op(jnn.tanh)(a)


def elu(x: NamedArrayLike) -> NamedArray:
    """Apply the exponential linear unit."""
    return wrap_elementwise_unary_op(jnn.elu)(x)


def celu(x: NamedArrayLike) -> NamedArray:
    """Apply the continuously differentiable exponential linear unit."""
    return wrap_elementwise_unary_op(jnn.celu)(x)


def selu(x: NamedArrayLike) -> NamedArray:
    """Apply the scaled exponential linear unit."""
    return wrap_elementwise_unary_op(jnn.selu)(x)


def gelu(x: NamedArrayLike, approximate: bool = True) -> NamedArray:
    """Apply Gaussian error linear units, optionally using the approximation."""
    return wrap_elementwise_unary_op(jnn.gelu)(x, approximate=approximate)


def glu(x: NamedArrayLike, axis: AxisSelector) -> NamedArray:
    """Apply the gated linear unit along ``axis``."""
    named = ensure_named("glu", x)

    idx = axis_index(named.axes, axis)
    if idx is None:
        raise ValueError(f"Axis {axis} not found in input axes {named.axes}")

    jax_array = jnn.glu(named.array, idx)
    axes = tuple(axis.resize(axis.size // 2) if i == idx else axis for i, axis in enumerate(named.axes))
    return array(jax_array, axes)


def squareplus(x: NamedArrayLike, b: NamedArrayLike = 4):
    """Apply the squareplus activation ``(x + sqrt(x**2 + b)) / 2``."""
    return wrap_elementwise_binary_op(jnn.squareplus)(x, b)


def mish(x: NamedArrayLike) -> NamedArray:
    """Apply the Mish activation."""
    return wrap_elementwise_unary_op(jnn.mish)(x)


def identity(x: NamedArrayLike) -> NamedArray:
    """Return ``x`` as a named array without changing its values."""
    return ensure_named("identity", x)


def quick_gelu(x):
    """Apply the fast sigmoid approximation to GELU."""
    return x * sigmoid(1.702 * x)


def relu_squared(x: NamedArrayLike) -> NamedArray:
    """Apply the squared ReLU activation, ``square(maximum(0, x))``."""

    def _fn(a):
        return jnp.square(jnn.relu(a))

    return wrap_elementwise_unary_op(_fn)(x)
