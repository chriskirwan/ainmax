import ainmax as ax
import ainmax.feidhm as axf
import jax
import jax.numpy as jnp
import jax.test_util as jtu
import numpy as np
import pytest
from jax import nn as jnn


jax.config.update("jax_enable_x64", True)

AXES = (ax.Axis(3, "batch"), ax.Axis(4, "features"))

JAX_ACTIVATIONS = (
    "celu",
    "elu",
    "gelu",
    "hard_sigmoid",
    "hard_silu",
    "hard_swish",
    "hard_tanh",
    "log_sigmoid",
    "mish",
    "relu",
    "relu6",
    "selu",
    "sigmoid",
    "silu",
    "soft_sign",
    "softplus",
    "sparse_plus",
    "sparse_sigmoid",
    "swish",
    "tanh",
)


@pytest.fixture
def x():
    return ax.random.uniform(ax.random.key(0), AXES, minval=-2.0, maxval=2.0)


@pytest.mark.parametrize("name", JAX_ACTIVATIONS)
def test_activation_matches_jax(name, x):
    out = getattr(ax.nn, name)(x)

    np.testing.assert_allclose(out.array, getattr(jnn, name)(x.array), rtol=1e-6, atol=1e-6)
    assert out.axes == x.axes


@pytest.mark.parametrize(
    ("name", "reference"),
    [
        ("identity", lambda x: x),
        ("quick_gelu", lambda x: x * jnn.sigmoid(1.702 * x)),
        ("relu_squared", lambda x: jnp.square(jnn.relu(x))),
    ],
)
def test_custom_activation_matches_reference(name, reference, x):
    out = getattr(ax.nn, name)(x)

    np.testing.assert_allclose(out.array, reference(x.array), rtol=1e-6, atol=1e-6)
    assert out.axes == x.axes


@pytest.mark.parametrize(
    ("activation", "reference"),
    [
        (lambda x: ax.nn.leaky_relu(x, 0.2), lambda x: jnn.leaky_relu(x, 0.2)),
        (lambda x: ax.nn.squareplus(x, 3.0), lambda x: jnn.squareplus(x, 3.0)),
        (lambda x: ax.nn.gelu(x, approximate=False), lambda x: jnn.gelu(x, approximate=False)),
    ],
)
def test_activation_options_match_jax(activation, reference, x):
    out = activation(x)

    np.testing.assert_allclose(out.array, reference(x.array), rtol=1e-6, atol=1e-6)
    assert out.axes == x.axes


def test_glu_matches_jax_and_resizes_selected_axis(x):
    out = ax.nn.glu(x, "features")
    expected_axes = (AXES[0], AXES[1].resize(2))

    np.testing.assert_allclose(out.array, jnn.glu(x.array, axis=1), rtol=1e-6, atol=1e-6)
    assert out.axes == expected_axes


def test_glu_requires_existing_axis(x):
    with pytest.raises(ValueError, match="not found"):
        ax.nn.glu(x, "missing")


@pytest.mark.parametrize("name", ("gelu", "mish", "quick_gelu", "sigmoid", "softplus", "squareplus"))
def test_smooth_activation_gradients(name):
    raw = ax.random.uniform(jax.random.key(1), AXES, minval=-1.5, maxval=1.5, dtype=jnp.float64)

    def f(values):
        return getattr(ax.nn, name)(axf.array(values, AXES)).array.sum()

    jtu.check_grads(f, (raw.array,), order=1, modes=["rev"])
