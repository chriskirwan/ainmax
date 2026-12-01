import jax
import jax.numpy as jnp
import numpy as np
from ainmax import Axis, axis_sizes, feidhm


AXIS_SHAPE = (("batch", 3), ("x", 4))


def assert_named(res, axes, expected=None):
    axes = tuple(axes)
    assert res.axes == axes
    assert res.shape == axis_sizes(axes)
    if expected is not None:
        np.testing.assert_array_equal(res.array, expected)


def named(data, *axes):
    shape = axes[0] if len(axes) == 1 else axes
    return feidhm.array(jnp.asarray(data), shape)


def named_vector(data, axis="c"):
    data = jnp.asarray(data)
    return named(data, Axis(data.shape[0], axis))


def assert_close(got, want, tol=1e-5):
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=tol, atol=tol)


def sample(key, shape, dtype, domain):
    if jnp.issubdtype(dtype, jnp.integer):
        lo, hi = int(domain[0]), int(domain[1])
        return jax.random.randint(key, shape, lo, hi + 1, dtype=dtype)
    if dtype == jnp.bool_:
        return jax.random.bernoulli(key, 0.5, shape)
    lo, hi = domain
    return jax.random.uniform(key, shape, dtype=dtype, minval=lo, maxval=hi)


def make_named(key, dtype, domain, axis_shape=AXIS_SHAPE):
    axes = tuple(Axis(size, name) for name, size in axis_shape)
    shape = tuple(size for _, size in axis_shape)
    return feidhm.array(sample(key, shape, dtype, domain), axes)


def tol_for(record, dtype):
    return record.tol.get(dtype, 1e-6)
