import jax.numpy as jnp
import numpy as np
import pytest
import scipy.integrate as si
from ainmax import Axis
from ainmax._src.feidhm.integrate import cumulative_trapezoid, trapezoid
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


class TestCumulativeTrapezoid:
    def test_matches_scipy_with_coordinates_on_a_leading_axis(self):
        t, f = Axis(5, "t"), Axis(2, "f")
        y = array(jnp.arange(10.0).reshape(5, 2) ** 2, (t, f))
        xs = jnp.array([0.0, 0.5, 2.0, 3.0, 5.0])

        got = cumulative_trapezoid(y, x=array(xs, Axis(5)), axis="t")

        assert got.axes == (Axis(4, "t"), f)
        np.testing.assert_allclose(got.array, si.cumulative_trapezoid(np.asarray(y.array), np.asarray(xs), axis=0))

    def test_named_dx_and_initial(self):
        t, f = Axis(4, "t"), Axis(2, "f")
        y = array(jnp.arange(8.0).reshape(4, 2), (t, f))

        got = cumulative_trapezoid(y, dx=array(jnp.array([1.0, 2.0]), f), axis="t", initial=0)

        want = si.cumulative_trapezoid(np.asarray(y.array), dx=1.0, axis=0, initial=0) * np.array([1.0, 2.0])
        assert got.axes == (t, f)
        np.testing.assert_allclose(got.array, want)

    def test_last_entry_matches_trapezoid(self, batch_array):
        got = cumulative_trapezoid(batch_array, axis="x")
        np.testing.assert_allclose(got.array[:, -1], trapezoid(batch_array, axis="x").array)

    def test_needs_two_samples_without_initial(self):
        y = array(jnp.ones(1), Axis(1, "t"))
        with pytest.raises(ValueError, match="at least 2 samples"):
            cumulative_trapezoid(y, axis="t")
        assert cumulative_trapezoid(y, axis="t", initial=0).axes == (Axis(1, "t"),)


def test_trapezoid_anonymous_coordinates_on_a_leading_axis():
    y = array(jnp.arange(10.0).reshape(5, 2), (Axis(5, "t"), Axis(2, "f")))
    xs = jnp.array([0.0, 0.5, 2.0, 3.0, 5.0])

    got = trapezoid(y, x=array(xs, Axis(5)), axis="t")

    np.testing.assert_allclose(got.array, jnp.trapezoid(y.array, x=xs, axis=0))
