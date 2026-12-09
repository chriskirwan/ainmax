import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, feidhm, nn
from ainmax._src.nn.linear import Bilinear


def _named(values, *axes):
    return feidhm.array(jnp.asarray(values), axes)


def test_linear_matches_named_matrix_product_and_preserves_leading_axes():
    batch, features, outputs = Axis(2, "batch"), Axis(3, "feature"), Axis(4, "output")
    layer = nn.Linear(jax.random.key(0), features, outputs, dtype=jnp.float32)
    x = _named(jnp.arange(6, dtype=jnp.float32).reshape(2, 3), batch, features)

    y = layer(x)

    expected = jnp.einsum("oi,bi->ob", layer.weight.array, x.array) + layer.bias.array[:, None]  # ty: ignore[missing-union-attribute]
    np.testing.assert_allclose(y.array, expected)
    assert y.axes == (outputs, batch)


def test_linear_without_bias_and_with_explicit_dtype():
    features, outputs = Axis(3, "feature"), Axis(2, "output")
    layer = nn.Linear(jax.random.key(1), features, outputs, use_bias=False, dtype=jnp.float64)

    assert layer.bias is None
    assert layer.weight.dtype == jnp.float64
    assert layer.weight.axes == (outputs, features)


def test_bilinear_matches_einsum_with_independent_named_inputs():
    left, right, outputs = Axis(2, "left"), Axis(3, "right"), Axis(4, "output")
    batch = Axis(5, "batch")
    layer = Bilinear(jax.random.key(2), left, right, outputs)
    x1 = _named(jnp.arange(10, dtype=jnp.float32).reshape(5, 2), batch, left)
    x2 = _named(jnp.arange(15, dtype=jnp.float32).reshape(5, 3), batch, right)

    y = layer(x1, x2)

    expected = jnp.einsum("bi,oij,bj->bo", x1.array, layer.weight.array, x2.array) + layer.bias.array  # ty: ignore[missing-union-attribute]
    np.testing.assert_allclose(y.array, expected, rtol=1e-6, atol=1e-6)
    assert y.axes == (batch, outputs)


def test_bilinear_without_bias():
    left, right, outputs = Axis(2, "left"), Axis(3, "right"), Axis(4, "output")
    layer = Bilinear(jax.random.key(3), left, right, outputs, use_bias=False)

    assert layer.bias is None


def test_identity_returns_the_exact_input():
    x = _named(jnp.arange(6).reshape(2, 3), Axis(2, "batch"), Axis(3, "feature"))

    assert nn.Identity()(x) is x


@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("depth", [0, 1, 3])
def test_mlp_depth_and_scan_modes_preserve_output_axes(scan, depth):
    features, outputs = Axis(3, "feature"), Axis(2, "category")
    model = nn.MLP(jax.random.key(4), features, outputs, hidden_features=5, depth=depth, scan=scan)
    x = _named(jnp.arange(3, dtype=jnp.float32), features)

    y = model(x)

    assert y.axes == (outputs,)
    assert y.shape == (outputs.size,)


def test_mlp_scanned_and_unscanned_hidden_layers_are_compositionally_equivalent():
    features, outputs = Axis(3, "feature"), Axis(2, "category")
    x = _named(jnp.arange(3, dtype=jnp.float32), features)
    unscanned = nn.MLP(jax.random.key(5), features, outputs, hidden_features=4, depth=3, scan=False)
    scanned = nn.MLP(jax.random.key(5), features, outputs, hidden_features=4, depth=3, scan=True)

    np.testing.assert_allclose(scanned(x).array, unscanned(x).array, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"depth": -1}, "depth"), ({"depth": 2, "hidden_features": 0}, "hidden_features")],
)
def test_mlp_rejects_invalid_depth_configuration(kwargs, message):
    options = {"hidden_features": 4, "depth": 1}
    options.update(kwargs)

    with pytest.raises(ValueError, match=message):
        nn.MLP(jax.random.key(6), Axis(3, "feature"), Axis(2, "category"), **options)  # ty: ignore[invalid-argument-type]


def test_linear_is_composable_with_jit_and_preserves_named_metadata():
    features, outputs = Axis(3, "feature"), Axis(2, "output")
    layer = nn.Linear(jax.random.key(7), features, outputs)
    x = _named(jnp.arange(3, dtype=jnp.float32), features)

    eager, compiled = layer(x), jax.jit(lambda value: layer(value))(x)

    np.testing.assert_allclose(compiled.array, eager.array, rtol=1e-6, atol=1e-6)
    assert compiled.axes == eager.axes == (outputs,)


def test_module_parameter_replacement_keeps_equinoX_tree_semantics():
    features, outputs = Axis(2, "feature"), Axis(2, "output")
    layer = nn.Linear(jax.random.key(8), features, outputs, use_bias=False)
    replacement = _named(jnp.eye(2), outputs, features)
    replaced = eqx.tree_at(lambda module: module.weight, layer, replacement)

    np.testing.assert_array_equal(replaced.weight.array, jnp.eye(2))
    assert layer.weight is not replaced.weight
