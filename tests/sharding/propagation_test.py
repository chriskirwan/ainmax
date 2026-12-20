"""Sharding propagation in JAX's explicit sharding mode.

Arrays created while tracing, scalars and `iota` masks are replicated. `*_like` creators should take the sharding of
their prototype, and `where` / `select` should give all their operands one sharding, since `select` rejects operands
sharded differently.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, feidhm as axf
from ainmax._src.sharding import common_sharding
from ainmax.sharding import PM
from jax import P
from jax.sharding import AxisType


B, L = Axis(8, "batch"), Axis(6, "site")


@pytest.fixture(scope="module")
def mesh():
    n = len(jax.devices())
    if n < 4 or n % 2:
        pytest.skip("needs an even number (>= 4) of simulated devices")
    return jax.make_mesh((n // 2, 2), ("x", "y"), axis_types=(AxisType.Explicit,) * 2)


def spec(a):
    return jax.typeof(a.array).sharding.spec


def sharded(axes, pm):
    return axf.broadcast_to(axf.arange(L, dtype=jnp.float32), axes, out_sharding=pm)


@pytest.mark.parametrize("fn", ["zeros_like", "ones_like", "empty_like"])
def test_like_inherits_prototype_sharding(mesh, fn):
    with jax.set_mesh(mesh):
        x = sharded((B, L), PM({"batch": "x"}))
        out = jax.jit(getattr(axf, fn))(x)
    assert spec(out) == P("x", None)


def test_full_like_inherits_prototype_sharding(mesh):
    with jax.set_mesh(mesh):
        x = sharded((B, L), PM({"batch": "x"}))
        out = jax.jit(lambda a: axf.full_like(a, 2.0))(x)
    assert spec(out) == P("x", None)
    np.testing.assert_array_equal(np.asarray(out.array), 2.0)


def test_like_with_shape_matches_axes_by_name(mesh):
    with jax.set_mesh(mesh):
        x = sharded((B, L), PM({"batch": "x", "site": "y"}))
        out = jax.jit(lambda a: axf.zeros_like(a, shape=(Axis(3, "other"), B)))(x)
    assert spec(out) == P(None, "x")


def test_like_explicit_out_sharding_wins(mesh):
    with jax.set_mesh(mesh):
        x = sharded((B, L), PM({"batch": "x"}))
        out = jax.jit(lambda a: axf.zeros_like(a, out_sharding=PM({"site": "y"})))(x)
    assert spec(out) == P(None, "y")


def test_like_outside_mesh_is_unchanged():
    x = axf.arange(L, dtype=jnp.float32)
    out = axf.zeros_like(x)
    assert out.axes == x.axes and out.dtype == x.dtype


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(lambda a: axf.where(a > 3, a, 0.0), id="scalar"),
        pytest.param(lambda a: axf.where(a > 3, a, axf.zeros((B, L))), id="unsharded-array"),
        pytest.param(lambda a: axf.where(axf.iota(L) > 2, a, -a), id="iota-mask"),
        pytest.param(lambda a: axf.where(axf.full((B, L), True), a, -a), id="unsharded-mask"),
        pytest.param(lambda a: axf.select([a > 3, a < 1], [a, -a], 0.0), id="select"),
    ],
)
def test_select_like_with_replicated_operands(mesh, case):
    with jax.set_mesh(mesh):
        x = sharded((B, L), PM({"batch": "x"}))
        out = jax.jit(case)(x)
        expected = case(axf.broadcast_to(axf.arange(L, dtype=jnp.float32), (B, L)))
    assert dict(zip((a.name for a in out.axes), spec(out)))["batch"] == "x"
    np.testing.assert_array_equal(np.asarray(axf.transpose(out, expected.axes).array), np.asarray(expected.array))


def test_where_combines_shardings_over_different_axes(mesh):
    with jax.set_mesh(mesh):
        x = sharded((B, L), PM({"batch": "x"}))
        y = sharded((B, L), PM({"site": "y"}))
        out = jax.jit(lambda a, b: axf.where(a > 3, a, b))(x, y)
    assert spec(out) == P("x", "y")


def test_where_rejects_conflicting_shardings(mesh):
    with jax.set_mesh(mesh):
        x = sharded((B, L), PM({"batch": "x"}))
        y = sharded((B, L), PM({"batch": "y"}))
        with pytest.raises(ValueError, match="where: axis 'batch'"):
            jax.jit(lambda a, b: axf.where(a > 3, a, b))(x, y)


def test_common_sharding_rejects_shared_mesh_axis(mesh):
    with jax.set_mesh(mesh):
        x = sharded((B, L), PM({"batch": "y"}))
        y = sharded((B, L), PM({"site": "y"}))
        with pytest.raises(ValueError, match="mesh axis 'y'"):
            common_sharding("f", x, y)


def test_common_sharding_outside_mesh_is_none():
    assert common_sharding("f", axf.arange(L)) is None


@pytest.mark.parametrize("exponent", [2, 3, -1, 0.5])
def test_grad_of_scalar_power_keeps_sharding(mesh, exponent):
    def loss(a):
        return axf.sum(a**exponent).array

    expected = jax.grad(loss)(axf.broadcast_to(axf.arange(L, dtype=jnp.float32) + 1, (B, L)))
    with jax.set_mesh(mesh):
        x = sharded((B, L), PM({"batch": "x"})) + 1
        grads = jax.jit(jax.grad(loss))(x)
    assert spec(grads) == P("x", None)
    np.testing.assert_allclose(np.asarray(grads.array), np.asarray(expected.array), rtol=1e-6)
