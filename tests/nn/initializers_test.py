import jax
import jax.nn.initializers as jinit
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, nn
from ainmax.nn import initializers as init


KEY = jax.random.key(0)
OUT, IN, K = Axis(16, "out_ch"), Axis(32, "in_ch"), Axis(3, "kernel")
CONV = (OUT, IN, K)


@pytest.mark.parametrize(
    "name", ["glorot_uniform", "glorot_normal", "lecun_uniform", "lecun_normal", "he_uniform", "he_normal"]
)
def test_presets_match_jax_on_the_out_in_layout(name):
    got = getattr(init, name)()(KEY, CONV)
    want = getattr(jinit, name)(in_axis=1, out_axis=0)(KEY, (16, 32, 3))

    assert got.axes == CONV
    np.testing.assert_array_equal(got.array, want)


def test_axes_can_be_selected_by_name_in_any_layout():
    layout = (K, IN, OUT)
    got = init.variance_scaling(2.0, "fan_avg", "normal", in_axis="in_ch", out_axis="out_ch")(KEY, layout)
    want = jinit.variance_scaling(2.0, "fan_avg", "normal", in_axis=1, out_axis=2)(KEY, (3, 32, 16))

    assert got.axes == layout
    np.testing.assert_array_equal(got.array, want)


def test_batch_axis_is_excluded_from_the_fans():
    layers = Axis(4, "layer")
    got = init.lecun_normal(in_axis="in_ch", out_axis="out_ch", batch_axis="layer")(KEY, (layers, OUT, IN))
    want = jinit.lecun_normal(in_axis=2, out_axis=1, batch_axis=0)(KEY, (4, 16, 32))

    np.testing.assert_array_equal(got.array, want)


def test_aliases_are_the_same_presets():
    assert init.xavier_uniform is init.glorot_uniform
    assert init.kaiming_normal is init.he_normal
    assert init.he_normal.__name__ == "he_normal"


def test_dtype_default_and_override():
    assert init.he_uniform(dtype=jnp.float16)(KEY, CONV).dtype == jnp.float16
    assert init.he_uniform()(KEY, CONV, jnp.bfloat16).dtype == jnp.bfloat16
    assert init.lecun_normal()(KEY, (OUT, IN), jnp.complex64).dtype == jnp.complex64


def test_unknown_axis_raises():
    with pytest.raises(ValueError, match="`in_axis` 'nope' does not select axes"):
        init.he_normal(in_axis="nope")(KEY, CONV)


def test_constant_and_simple_distributions():
    shape = (OUT, IN)
    np.testing.assert_array_equal(init.zeros(KEY, shape).array, jnp.zeros((16, 32)))
    np.testing.assert_array_equal(init.ones(KEY, OUT).array, jnp.ones(16))
    np.testing.assert_array_equal(init.constant(2.5)(KEY, shape).array, jnp.full((16, 32), 2.5))
    np.testing.assert_array_equal(init.normal(0.1)(KEY, shape).array, jinit.normal(0.1)(KEY, (16, 32)))
    np.testing.assert_array_equal(init.uniform(0.3)(KEY, shape).array, jinit.uniform(0.3)(KEY, (16, 32)))
    got = init.truncated_normal(0.2, lower=-1.0, upper=1.0)(KEY, shape)
    np.testing.assert_array_equal(got.array, jinit.truncated_normal(0.2, lower=-1.0, upper=1.0)(KEY, (16, 32)))
    assert init.zeros(KEY, shape).axes == shape


def test_orthogonal_by_named_column_axis():
    got = init.orthogonal(scale=2.0, column_axis="out_ch")(KEY, (OUT, IN))
    want = jinit.orthogonal(scale=2.0, column_axis=0)(KEY, (16, 32))

    np.testing.assert_array_equal(got.array, want)
    np.testing.assert_allclose(got.array @ got.array.T, 4.0 * np.eye(16), atol=1e-4)


def test_initializers_work_under_jit():
    got = jax.jit(lambda k: init.he_normal()(k, CONV))(KEY)
    assert got.axes == CONV


def test_embedding_accepts_a_named_initializer():
    emb = nn.Embedding(KEY, Axis(10, "vocab"), Axis(4, "embed"), init=init.normal(0.5))
    np.testing.assert_array_equal(emb.weight.array, jinit.normal(0.5)(KEY, (10, 4)))
