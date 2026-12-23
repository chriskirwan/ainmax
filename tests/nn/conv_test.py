from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, feidhm
from ainmax._src.nn.conv import Conv, ConvTranspose, resolve_kernel_padding, resolve_kernel_param
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P


def _named(values, *axes):
    return feidhm.array(jnp.asarray(values), axes)


def test_kernel_parameters_resolve_scalars_sequences_and_axis_mappings():
    assert resolve_kernel_param(2, ("x", "y")) == (2, 2)
    assert resolve_kernel_param((2, 3), ("x", "y")) == (2, 3)
    assert resolve_kernel_param({"y": 3, Axis(4, "x"): 2}, ("x", "y")) == (2, 3)
    assert resolve_kernel_padding({"y": (1, 2), "x": 0}, ("x", "y")) == ((0, 0), (1, 2))


@pytest.mark.parametrize(
    ("parameter", "names", "error"),
    [
        ((2,), ("x", "y"), "length mismatch"),
        ({"x": 1}, ("x", "y"), "missing spatial axes"),
        ({"x": 1, "z": 2}, ("x", "y"), "unknown axes"),
        (0, ("x",), "positive int"),
        (True, ("x",), "positive int"),
    ],
)
def test_kernel_parameter_validation(parameter, names, error):
    with pytest.raises(ValueError, match=error):
        resolve_kernel_param(parameter, names)


@pytest.mark.parametrize("names", [(), (Axis(3),), (Axis(2, "x"), Axis(3, "x"))])
def test_convolution_requires_unique_named_spatial_axes(names):
    with pytest.raises((TypeError, ValueError)):
        Conv(jax.random.key(0), names, Axis(1, "channel"), Axis(1, "out"), 1)


def test_convolution_preserves_input_axis_order_and_replaces_channel_axis():
    width, channels, outputs = Axis(5, "width"), Axis(1, "channel"), Axis(1, "out")
    layer = Conv(jax.random.key(1), (width,), channels, outputs, kernel_size=1, use_bias=False)
    layer = eqx.tree_at(
        lambda module: module.weight,
        layer,
        _named([[[2.0]]], outputs, channels, Axis(1, "width")),
    )
    x = _named(jnp.arange(5, dtype=jnp.float32).reshape(5, 1), width, channels)

    y = layer(x)

    np.testing.assert_array_equal(y.array, 2 * x.array)
    assert y.axes == (width, outputs)


def test_numeric_zero_padding_is_applied_once():
    width, channels, outputs = Axis(4, "width"), Axis(1, "channel"), Axis(1, "out")
    layer = Conv(jax.random.key(10), (width,), channels, outputs, kernel_size=3, padding=1, use_bias=False)
    layer = eqx.tree_at(
        lambda module: module.weight,
        layer,
        _named([[[1.0, 1.0, 1.0]]], outputs, channels, Axis(3, "width")),
    )
    x = _named([[1.0, 2.0, 3.0, 4.0]], channels, width)

    y = layer(x)

    np.testing.assert_array_equal(y.array, [[3.0, 6.0, 9.0, 7.0]])
    assert y.axes == (outputs, width)


def test_convolution_supports_mapped_kernel_options_and_nonzero_padding_modes():
    width, channels, outputs = Axis(4, "width"), Axis(1, "channel"), Axis(1, "out")
    layer = Conv(
        jax.random.key(2),
        {"width": 4},
        channels,
        outputs,
        kernel_size={"width": 3},
        padding={"width": (1, 1)},
        padding_mode="replicate",
        use_bias=False,
    )
    x = _named(jnp.arange(4, dtype=jnp.float32).reshape(1, 4), channels, width)

    y = layer(x)

    assert layer.kernel_size == (3,)
    assert y.axes == (outputs, width)
    assert y.shape == x.shape


def test_convolution_rejects_missing_extra_anonymous_and_wrong_sized_axes():
    width, channels, outputs = Axis(4, "width"), Axis(2, "channel"), Axis(3, "out")
    layer = Conv(jax.random.key(3), (width,), channels, outputs, kernel_size=1)

    with pytest.raises(ValueError, match="missing"):
        layer(_named(jnp.ones(4), width))
    with pytest.raises(ValueError, match="extra"):
        layer(_named(jnp.ones((4, 2, 2)), width, channels, Axis(2, "extra")))
    with pytest.raises(ValueError, match="size"):
        layer(_named(jnp.ones((4, 1)), width, Axis(1, "channel")))
    with pytest.raises(ValueError, match="anonymous"):
        layer(_named(jnp.ones((4, 2)), width, Axis(2)))


def test_transposed_convolution_with_unit_kernel_is_identity():
    width, channels, outputs = Axis(4, "width"), Axis(1, "channel"), Axis(1, "out")
    layer = ConvTranspose(jax.random.key(4), (width,), channels, outputs, kernel_size=1, use_bias=False)
    layer = eqx.tree_at(
        lambda module: module.weight,
        layer,
        _named([[[1.0]]], outputs, channels, Axis(1, "width")),
    )
    x = _named(jnp.arange(4, dtype=jnp.float32).reshape(4, 1), width, channels)

    y = layer(x)

    np.testing.assert_array_equal(y.array, x.array)
    assert y.axes == (width, outputs)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"padding": "unknown"}, "unknown padding"),
        ({"padding": (1, 2)}, "bare"),
        ({"stride": 0}, "positive int"),
    ],
)
def test_convolution_rejects_invalid_padding_and_kernel_options(kwargs, error):
    with pytest.raises(ValueError, match=error):
        Conv(jax.random.key(5), (Axis(4, "width"),), Axis(1, "channel"), Axis(1, "out"), 3, **kwargs)


def test_transposed_convolution_validates_output_padding_and_unsupported_modes():
    args = (jax.random.key(6), (Axis(4, "width"),), Axis(1, "channel"), Axis(1, "out"), 3)

    with pytest.raises(ValueError, match="smaller than stride"):
        ConvTranspose(*args, stride=2, output_padding=2)
    with pytest.raises(NotImplementedError, match="reflect"):
        ConvTranspose(*args, padding_mode="reflect")


_SHARDED_LAYERS: dict[str, tuple[type[Conv] | type[ConvTranspose], dict[str, Any]]] = {
    "circular": (Conv, {"padding": "same", "padding_mode": "circular"}),
    "reflect": (Conv, {"padding": "same", "padding_mode": "reflect"}),
    "replicate": (Conv, {"padding": "same", "padding_mode": "replicate"}),
    "zeros-same": (Conv, {"padding": "same"}),
    "zeros-valid": (Conv, {}),
    "circular-stride": (Conv, {"stride": 2, "padding": "same", "padding_mode": "circular"}),
    "transpose-circular": (ConvTranspose, {"padding": "same", "padding_mode": "circular"}),
    "transpose-circular-stride": (ConvTranspose, {"stride": 2, "padding": "same", "padding_mode": "circular"}),
}


@pytest.fixture(scope="module")
def explicit_mesh():
    if len(jax.devices()) < 4:
        pytest.skip("needs at least 4 simulated devices")
    return jax.make_mesh((4,), ("d",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:4])


@pytest.mark.parametrize("name", list(_SHARDED_LAYERS))
def test_convolution_on_a_sharded_spatial_axis_matches_unsharded(explicit_mesh, name):
    cls, kwargs = _SHARDED_LAYERS[name]
    width, height, channels, outputs = Axis(8, "width"), Axis(8, "height"), Axis(3, "channel"), Axis(5, "out")
    layer = cls(jax.random.key(11), (width, height), channels, outputs, 3, **kwargs)
    x = feidhm.array(jax.random.normal(jax.random.key(12), (8, 8, 3)), (width, height, channels))

    def loss(layer, x):
        return feidhm.sum(layer(x) ** 2).array

    expected, expected_grad = layer(x), eqx.filter_grad(loss)(layer, x)
    with jax.set_mesh(explicit_mesh):
        xs = feidhm.array(jax.device_put(x.array, NamedSharding(explicit_mesh, P("d", None, None))), x.axes)
        y = eqx.filter_jit(lambda layer, x: layer(x))(layer, xs)
        grad = eqx.filter_jit(eqx.filter_grad(loss))(layer, xs)

    assert y.axes == expected.axes
    np.testing.assert_allclose(y.array, expected.array, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(grad.weight.array, expected_grad.weight.array, rtol=1e-4, atol=1e-4)
    divisible = expected.axes[0].size % 4 == 0
    assert jax.typeof(y.array).sharding.spec[0] == ("d" if divisible else None)
