import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, feidhm, nn


def test_inference_dropout_is_identity_and_needs_no_key():
    x = feidhm.array(jnp.arange(6, dtype=jnp.float32), Axis(6, "feature"))

    assert nn.Dropout(p=0.5, inference=True)(x) is x


def test_dropout_mask_matches_jax_and_preserves_axes():
    axes = (Axis(2, "batch"), Axis(5, "feature"))
    x = feidhm.array(jnp.ones((2, 5)), axes)
    key = jax.random.key(0)
    p = 0.4

    out = nn.Dropout(p)(x, key=key)
    expected = jnp.where(jax.random.bernoulli(key, 1 - p, x.shape), 1 / (1 - p), 0)

    np.testing.assert_array_equal(out.array, expected)
    assert out.axes == x.axes


def test_dropout_zero_probability_needs_no_key():
    x = feidhm.array(jnp.arange(4), Axis(4, "feature"))

    out = nn.Dropout(p=0)(x)

    assert out is x


def test_dropout_probability_one_returns_zeros():
    x = feidhm.array(jnp.ones(4), Axis(4, "feature"))

    out = nn.Dropout(p=1.0)(x, key=jax.random.key(1))

    np.testing.assert_array_equal(out.array, jnp.zeros(4))


def test_dropout_requires_key_only_when_randomly_applied():
    x = feidhm.array(jnp.ones(4), Axis(4, "feature"))

    with pytest.raises(RuntimeError, match="requires a key"):
        nn.Dropout(p=0.5)(x)


@pytest.mark.parametrize("p", [-0.1, 1.1])
def test_dropout_rejects_probability_outside_unit_interval(p):
    with pytest.raises(ValueError, match="between 0 and 1"):
        nn.Dropout(p)


def test_call_override_and_equinox_inference_mode_are_composable():
    x = feidhm.array(jnp.ones(8), Axis(8, "feature"))
    layer = nn.Dropout(p=0.5)

    overridden = layer(x, inference=True)
    inferred = eqx.nn.inference_mode(layer, True)(x)

    assert overridden is x
    assert inferred is x


def test_dropout_is_jittable_with_an_explicit_key():
    x = feidhm.array(jnp.ones((2, 3)), (Axis(2, "batch"), Axis(3, "feature")))
    layer = nn.Dropout(p=0.25)
    key = jax.random.key(2)

    eager, compiled = layer(x, key=key), jax.jit(layer)(x, key=key)

    np.testing.assert_array_equal(compiled.array, eager.array)
    assert compiled.axes == x.axes
