import jax.numpy as jnp
import jax.scipy.ndimage as jnd
import numpy as np
import pytest
import scipy.ndimage as snd
from ainmax import Axis
from ainmax.feidhm import array
from ainmax.feidhm.ndimage import map_coordinates


RNG = np.random.default_rng(0)
IMG = RNG.random((4, 6, 7))
B, Y, X, P = Axis(4, "b"), Axis(6, "y"), Axis(7, "x"), Axis(5, "p")
YS, XS = RNG.random(5) * 5, RNG.random(5) * 6


def _image():
    return array(jnp.asarray(IMG), (B, Y, X))


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("mode", ["constant", "nearest", "wrap", "mirror", "reflect"])
def test_unbatched_matches_jax_for_every_mode(order, mode):
    a = array(jnp.asarray(IMG[0]), (Y, X))
    ys, xs = YS * 1.5 - 1, XS * 1.5 - 1  # some points fall outside
    got = map_coordinates(a, {"y": array(ys, (P,)), "x": array(xs, (P,))}, order, mode, cval=-1.0)
    # out-of-range handling of `constant` and `wrap` follows JAX, which differs from SciPy
    want = jnd.map_coordinates(jnp.asarray(IMG[0]), [jnp.asarray(ys), jnp.asarray(xs)], order, mode, -1.0)

    assert got.axes == (P,)
    np.testing.assert_allclose(got.array, want, atol=1e-6)


@pytest.mark.parametrize("order", [0, 1])
def test_in_range_points_match_scipy(order):
    a = array(jnp.asarray(IMG[0]), (Y, X))
    got = map_coordinates(a, {"y": array(YS, (P,)), "x": array(XS, (P,))}, order)
    np.testing.assert_allclose(got.array, snd.map_coordinates(IMG[0], [YS, XS], order=order), atol=1e-6)


def test_coordinate_order_follows_the_mapping_not_the_array():
    got = map_coordinates(_image(), {"x": array(XS, (P,)), "y": array(YS, (P,))}, 1)
    want = np.stack([snd.map_coordinates(IMG[i], [YS, XS], order=1) for i in range(4)])

    assert got.axes == (B, P)
    np.testing.assert_allclose(got.array, want, atol=1e-6)


def test_coordinates_broadcast_by_name_into_a_grid():
    Q = Axis(3, "q")
    xs = RNG.random(3) * 6
    got = map_coordinates(_image(), {"y": array(YS, (P,)), "x": array(xs, (Q,))}, 1)
    yy, xx = np.meshgrid(YS, xs, indexing="ij")
    want = np.stack([snd.map_coordinates(IMG[i], [yy, xx], order=1) for i in range(4)])

    assert got.axes == (B, P, Q)
    np.testing.assert_allclose(got.array, want, atol=1e-6)


def test_coordinates_with_a_batch_axis_sample_each_batch_element_separately():
    yb = RNG.random((4, 5)) * 5
    got = map_coordinates(_image(), {"y": array(yb, (B, P)), "x": array(XS, (P,))}, 1)
    want = np.stack([snd.map_coordinates(IMG[i], [yb[i], XS], order=1) for i in range(4)])

    assert got.axes == (B, P)
    np.testing.assert_allclose(got.array, want, atol=1e-6)


def test_positional_selection_and_anonymous_axes():
    a = array(jnp.asarray(IMG[1]), (Axis(6), Axis(7)))
    got = map_coordinates(a, {0: array(YS, (Axis(5),)), 1: array(XS, (Axis(5),))}, 0)
    np.testing.assert_allclose(got.array, snd.map_coordinates(IMG[1], [YS, XS], order=0))


@pytest.mark.parametrize(
    ("coords", "match"),
    [
        ({}, "at least one axis"),
        ({"z": array(XS, (P,))}, "axis 'z' not found"),
        ({"x": array(XS, (P,)), 2: array(XS, (P,))}, "more than once"),
        ({"x": array(np.ones((7, 5)), (X, P)), "y": array(YS, (P,))}, "interpolated axes"),
    ],
)
def test_errors(coords, match):
    with pytest.raises(ValueError, match=match):
        map_coordinates(_image(), coords, 1)


def test_anonymous_batch_axis_raises():
    a = array(jnp.asarray(IMG), (Axis(4), Y, X))
    with pytest.raises(ValueError, match="must be named"):
        map_coordinates(a, {"y": array(YS, (P,)), "x": array(XS, (P,))}, 1)
