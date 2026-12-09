import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, feidhm, nn
from ainmax._src.nn.linear import Linear
from ainmax._src.nn.normalizations import SpectralNorm


def _named(values, *axes):
    return feidhm.array(jnp.asarray(values), axes)


def test_layer_norm_matches_mean_variance_reference_and_preserves_input_dtype():
    axes = (Axis(2, "height"), Axis(3, "feature"))
    x = _named([[1, 2, 4], [3, 5, 8]], *axes).astype(jnp.float16)
    layer = nn.LayerNorm(axes, use_weight=False, use_bias=False)

    y = layer(x)

    values = x.array.astype(jnp.float32)
    expected = (values - values.mean()) / jnp.sqrt(values.var() + layer.eps)
    np.testing.assert_allclose(y.array, expected.astype(jnp.float16), rtol=2e-3, atol=2e-3)
    assert y.axes == x.axes
    assert y.dtype == x.dtype


def test_layer_norm_affine_parameters_are_applied_elementwise():
    feature = Axis(3, "feature")
    x = _named([1.0, 3.0, 5.0], feature)
    layer = nn.LayerNorm((feature,), use_weight=True, use_bias=True)
    layer = eqx.tree_at(
        lambda module: (module.weight, module.bias),
        layer,
        (_named([2.0, 3.0, 4.0], feature), _named([1.0, 0.0, -1.0], feature)),
    )

    y = layer(x)

    normalized = (x.array - x.array.mean()) / jnp.sqrt(x.array.var() + layer.eps)
    np.testing.assert_allclose(y.array, normalized * jnp.array([2.0, 3.0, 4.0]) + jnp.array([1.0, 0.0, -1.0]))


def test_norm_layers_accept_axis_permutations_but_require_configured_sizes():
    shape = (Axis(2, "x"), Axis(3, "y"))
    layer = nn.LayerNorm(shape, use_weight=False, use_bias=False)
    x = _named(jnp.arange(6, dtype=jnp.float32).reshape(3, 2), Axis(3, "y"), Axis(2, "x"))

    assert layer(x).axes == x.axes
    with pytest.raises(ValueError, match="size"):
        layer(_named(jnp.ones((3, 4)), Axis(3, "y"), Axis(4, "x")))
    with pytest.raises(ValueError, match="missing"):
        layer(_named(jnp.ones(2), Axis(2, "x")))


def test_rms_norm_matches_mean_square_reference_and_affine_disabled_mode():
    axes = (Axis(2, "batch"), Axis(3, "feature"))
    x = _named([[1.0, -2.0, 3.0], [4.0, 1.0, -1.0]], *axes)
    layer = nn.RMSNorm(axes, use_weight=False, use_bias=False, eps=1e-4)

    y = layer(x)

    expected = x.array / jnp.sqrt(jnp.mean(x.array**2) + layer.eps)
    np.testing.assert_allclose(y.array, expected, rtol=1e-6, atol=1e-6)
    assert y.axes == x.axes


def test_group_norm_normalizes_each_channel_group_independently():
    batch, channel, width = Axis(2, "batch"), Axis(4, "channel"), Axis(3, "width")
    x = _named(jnp.arange(24, dtype=jnp.float32).reshape(2, 4, 3), batch, channel, width)
    layer = nn.GroupNorm(groups=2, channels=channel, use_weight=False, use_bias=False)

    y = layer(x)

    grouped = x.array.reshape(2, 2, 2, 3)
    mean = grouped.mean(axis=(0, 2, 3), keepdims=True)
    variance = grouped.var(axis=(0, 2, 3), keepdims=True)
    expected = ((grouped - mean) / jnp.sqrt(variance + layer.eps)).reshape(x.shape)
    np.testing.assert_allclose(y.array, expected, rtol=1e-6, atol=1e-6)
    assert y.axes == x.axes


@pytest.mark.parametrize("groups", [0, -1, 3])
def test_group_norm_rejects_nonpositive_or_nondividing_group_count(groups):
    with pytest.raises(ValueError, match="groups"):
        nn.GroupNorm(groups, Axis(4, "channel"))


def test_batch_norm_uses_batch_statistics_updates_state_and_supports_inference():
    batch, channel = Axis(4, "batch"), Axis(2, "channel")
    x = _named([[1.0, 5.0], [3.0, 7.0], [5.0, 9.0], [7.0, 11.0]], batch, channel)
    layer = nn.BatchNorm((channel,), momentum=0.0, inference=False)
    state = eqx.nn.State(layer)

    y, state = layer(x, state)
    inferred, inferred_state = layer(x, state, inference=True)
    running_mean, running_var = state.get(layer.stats_index)

    expected = (x.array - x.array.mean(axis=0)) / jnp.sqrt(x.array.var(axis=0) + layer.eps)
    np.testing.assert_allclose(y.array, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(inferred.array, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(running_mean.array, x.array.mean(axis=0))
    np.testing.assert_allclose(running_var.array, x.array.var(axis=0))
    np.testing.assert_array_equal(inferred_state.get(layer.batch_counter), state.get(layer.batch_counter))
    assert y.axes == inferred.axes == x.axes


def test_batch_norm_validates_explicit_batch_axes_and_momentum():
    with pytest.raises(ValueError, match="momentum"):
        nn.BatchNorm((Axis(2, "channel"),), momentum=1.0)

    channel, batch = Axis(2, "channel"), Axis(3, "batch")
    layer = nn.BatchNorm((channel,), batch_axes="channel")
    x = _named(jnp.ones((3, 2)), batch, channel)
    state = eqx.nn.State(layer)
    with pytest.raises(ValueError, match="disjoint union"):
        layer(x, state, inference=False)


def test_batch_norm_passes_state_through_for_single_sample_update():
    channel = Axis(2, "channel")
    layer = nn.BatchNorm((channel,), momentum=0.5)
    state = eqx.nn.State(layer)
    x = _named([2.0, 4.0], channel)

    y, updated = layer(x, state)

    np.testing.assert_array_equal(y.array, jnp.zeros(2))
    np.testing.assert_allclose(updated.get(layer.stats_index)[0].array, [1.0, 2.0])
    assert int(updated.get(layer.batch_counter)) == 1


def test_spectral_norm_wraps_a_named_linear_layer_and_updates_state():
    feature, output = Axis(3, "feature"), Axis(2, "output")
    linear = Linear(jax.random.key(0), feature, output)
    layer = SpectralNorm(linear, num_power_iterations=3, key=jax.random.key(1))
    x = _named([1.0, 2.0, 3.0], feature)
    state = eqx.nn.State(layer)

    y, updated = layer(x, state)
    inferred, _ = layer(x, updated, inference=True)

    assert y.axes == inferred.axes == (output,)
    assert jnp.isfinite(y.array).all()


def test_spectral_norm_rejects_nonmatrix_weight():
    feature, output = Axis(2, "feature"), Axis(2, "output")
    layer = Linear(jax.random.key(2), feature, output)

    with pytest.raises(ValueError, match="weight"):
        SpectralNorm(layer, weight_name="bias", key=jax.random.key(3))


def test_norm_layers_are_composable_with_jit_and_pass_explicit_state_through():
    axes = (Axis(2, "batch"), Axis(3, "feature"))
    x = _named(jnp.arange(6, dtype=jnp.float32).reshape(2, 3), *axes)
    layer = nn.RMSNorm(axes)
    state = eqx.nn.State(layer)

    eager, compiled = layer(x), jax.jit(lambda value: layer(value))(x)

    np.testing.assert_allclose(compiled.array, eager.array, rtol=1e-6, atol=1e-6)
    out, returned_state = layer(x, state)
    assert out.axes == x.axes
    assert returned_state is state
