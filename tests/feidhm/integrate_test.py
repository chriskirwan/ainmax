import jax.numpy as jnp
import pytest
from ainmax import Axis
from ainmax._src.feidhm.integrate import trapezoid
from ainmax.feidhm import arange, array, broadcast_to


class TestTrapezoid:
    def test_named_coordinate_vector_and_named_axis(self, batch_array):
        a = batch_array
        x = array([0.0, 0.5, 2.0, 4.0], (Axis(4, "x"),))

        got = trapezoid(a, x=x, axis="x")
        want = jnp.trapezoid(a.array, x=x.array, axis=1)

        assert got.axes == (Axis(3, "batch"), Axis(5, "y"))
        assert jnp.allclose(got.array, want)

    def test_default_coordinates_and_named_dx(self, batch_array):
        a = batch_array
        dx = array(2.0, ())

        got = trapezoid(a, dx=dx, axis=1)
        want = jnp.trapezoid(a.array, dx=2.0, axis=1)

        assert got.axes == (Axis(3, "batch"), Axis(5, "y"))
        assert jnp.allclose(got.array, want)

    def test_full_named_coordinates_are_aligned_to_input_axes(self, batch_array):
        a = batch_array
        x_axis = arange(Axis(4, "x"), dtype=jnp.float32)
        x = broadcast_to(x_axis, (Axis(3, "batch"), *x_axis.axes, Axis(5, "y")))

        got = trapezoid(a, x=x, axis="x")
        want = jnp.trapezoid(a.array, x=x.array, axis=1)

        assert jnp.allclose(got.array, want)

    def test_scalar_coordinate_keeps_jax_validation(self):
        x = array(2.0, ())

        with pytest.raises(ValueError, match="must contain the integration axis"):
            trapezoid(arange(Axis(4, "x"), dtype=jnp.float32), x=x, axis="x")

    def test_unresolved_axis_raises(self, batch_array):
        with pytest.raises(ValueError, match="axis 'missing' not found"):
            trapezoid(batch_array, axis="missing")
