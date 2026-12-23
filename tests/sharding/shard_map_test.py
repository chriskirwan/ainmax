import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, feidhm
from ainmax.sharding import PM, shard_map
from jax import P
from jax.sharding import AxisType, NamedSharding


SITE, CHANNEL = Axis(8, "site"), Axis(3, "channel")


@pytest.fixture(scope="module")
def mesh():
    if len(jax.devices()) < 4:
        pytest.skip("needs at least 4 simulated devices")
    return jax.make_mesh((4,), ("d",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:4])


def spec(a):
    return jax.typeof(a.array).sharding.spec


@pytest.fixture
def x():
    return feidhm.array(jnp.arange(24.0).reshape(8, 3), (SITE, CHANNEL))


def sharded(mesh, x):
    return feidhm.array(jax.device_put(x.array, NamedSharding(mesh, P("d", None))), x.axes)


@pytest.mark.parametrize("out_specs", [P("d", None), PM({"site": "d"})], ids=["positional", "named"])
def test_sharded_output_has_global_axes(mesh, x, out_specs):
    with jax.set_mesh(mesh):
        y = shard_map(lambda a: 2 * a, mesh=mesh, out_specs=out_specs)(sharded(mesh, x))

    assert y.axes == x.axes
    assert spec(y) == P("d", None)
    np.testing.assert_array_equal(y.array, 2 * x.array)


def test_positional_out_specs_with_explicit_in_specs(mesh, x):
    with jax.set_mesh(mesh):
        y = shard_map(lambda a: a + 1, mesh=mesh, in_specs=P("d", None), out_specs=P("d", None))(sharded(mesh, x))

    assert y.axes == x.axes
    np.testing.assert_array_equal(y.array, x.array + 1)


def test_positional_out_specs_for_an_output_with_other_axes(mesh, x):
    with jax.set_mesh(mesh):
        y = shard_map(lambda a: feidhm.sum(a, CHANNEL), mesh=mesh, out_specs=P("d"))(sharded(mesh, x))

    assert y.axes == (SITE,)
    assert spec(y) == P("d")
    np.testing.assert_array_equal(y.array, x.array.sum(1))


@pytest.mark.parametrize("named_spec", [P("d", None), PM({"site": "d"})], ids=["positional", "named"])
def test_out_specs_for_a_pytree_of_named_and_plain_outputs(mesh, x, named_spec):
    def f(a):
        return a * 3, jax.lax.psum(feidhm.sum(a, "site").array, "d")  # local axes: select by name

    with jax.set_mesh(mesh):
        y, total = shard_map(f, mesh=mesh, out_specs=(named_spec, P()))(sharded(mesh, x))

    assert y.axes == x.axes
    assert spec(y) == P("d", None)
    np.testing.assert_array_equal(y.array, 3 * x.array)
    np.testing.assert_array_equal(total, x.array.sum(0))
