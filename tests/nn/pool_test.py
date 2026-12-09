import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, feidhm, nn


def _max(a, b):
    return feidhm.maximum(a, b)


def test_max_pool_reduces_named_axis_and_preserves_other_axis_order():
    batch, time, feature = Axis(2, "batch"), Axis(5, "time"), Axis(3, "feature")
    data = jnp.arange(30, dtype=jnp.float32).reshape(2, 5, 3)
    x = feidhm.array(data, (batch, time, feature))
    pool = nn.Pool(-jnp.inf, _max, ("time",), kernel_size=2, stride=2)

    y = pool(x)

    np.testing.assert_array_equal(y.array, jnp.maximum(data[:, :4:2], data[:, 1:4:2]))
    assert y.axes == (batch, time.resize(2), feature)


def test_pool_ceiling_mode_includes_trailing_partial_window():
    time = Axis(5, "time")
    x = feidhm.array(jnp.array([1.0, 4.0, 2.0, 3.0, 7.0]), time)
    pool = nn.Pool(-jnp.inf, _max, time, kernel_size=2, stride=2, use_ceil=True)

    y = pool(x)

    np.testing.assert_array_equal(y.array, [4.0, 3.0, 7.0])
    assert y.axes == (time.resize(3),)


def test_pool_supports_axiswise_parameters_and_named_axes_as_selectors():
    x_axes = (Axis(5, "x"), Axis(4, "y"))
    x = feidhm.array(jnp.arange(20, dtype=jnp.float32).reshape(5, 4), x_axes)
    pool = nn.Pool(0, lambda a, b: a + b, ("y", "x"), kernel_size={"x": 2, "y": 2}, stride={"x": 2, "y": 1})

    y = pool(x)

    assert y.axes == (Axis(2, "x"), Axis(3, "y"))
    assert y.shape == (2, 3)


def test_pool_preserves_input_dtype_and_supports_custom_reducers():
    time = Axis(4, "time")
    x = feidhm.array(jnp.array([1, 2, 3, 4], dtype=jnp.int32), time)
    pool = nn.Pool(0, lambda a, b: a + b, time, kernel_size=2, stride=2)

    y = pool(x)

    np.testing.assert_array_equal(y.array, [3, 7])
    assert y.dtype == jnp.int32


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"kernel_size": 0}, "positive int"),
        ({"stride": -1}, "positive int"),
        ({"padding": "same"}, "numeric padding"),
    ],
)
def test_pool_rejects_invalid_configuration(kwargs, error):
    options = {"kernel_size": 2}
    options.update(kwargs)

    with pytest.raises(ValueError, match=error):
        nn.Pool(0, _max, ("time",), **options)  # ty: ignore[invalid-argument-type]


def test_pool_fails_when_kernel_does_not_fit_after_padding():
    x = feidhm.array(jnp.ones(2), Axis(2, "time"))
    pool = nn.Pool(-jnp.inf, _max, ("time",), kernel_size=3)

    with pytest.raises(ValueError, match="kernel does not fit"):
        pool(x)


def test_pool_composes_with_jit():
    x = feidhm.array(jnp.arange(8, dtype=jnp.float32), Axis(8, "time"))
    pool = nn.Pool(-jnp.inf, _max, ("time",), kernel_size=2, stride=2)

    eager, compiled = pool(x), jax.jit(lambda value: pool(value))(x)

    np.testing.assert_array_equal(compiled.array, eager.array)
    assert compiled.axes == eager.axes
