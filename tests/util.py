import jax.numpy as jnp
import numpy as np
from ainmax import Axis, axis_sizes, feidhm, random


AXIS_SHAPE = (("batch", 3), ("x", 4))


def assert_named(res, axes, expected=None):
    axes = tuple(axes)
    assert res.axes == tuple(axes)
    assert res.shape == axis_sizes(axes)
    if expected is not None:
        np.testing.assert_array_equal(res.array, expected)


def named(data, *axes):
    shape = axes[0] if len(axes) == 1 else axes
    return feidhm.array(data, shape)


def named_vector(data, axis="c"):
    return named(data, Axis(len(data), axis))


def assert_close(got, want, tol=1e-5):
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=tol, atol=tol)


def make_named(key, dtype, domain, axis_shape=AXIS_SHAPE):
    axes = tuple(Axis(size, name) for name, size in axis_shape)
    if jnp.issubdtype(dtype, jnp.integer):
        lo, hi = int(domain[0]), int(domain[1])
        return random.randint(key, axes, lo, hi + 1, dtype=dtype)
    if dtype == jnp.bool_:
        return random.bernoulli(key, axes, 0.5)
    lo, hi = domain
    return random.uniform(key, axes, dtype=dtype, minval=lo, maxval=hi)


def tol_for(record, dtype):
    return record.tol.get(dtype, 1e-6)
