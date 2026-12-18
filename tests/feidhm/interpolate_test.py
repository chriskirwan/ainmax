import jax
import numpy as np
import pytest
import scipy.interpolate as si
from ainmax import Axis
from ainmax.feidhm import array
from ainmax.feidhm.interpolate import RegularGridInterpolator


RNG = np.random.default_rng(0)
XG, YG = np.linspace(0.0, 1.0, 5), np.linspace(0.0, 2.0, 7)
C, Y, X, P = Axis(3, "c"), Axis(7, "y"), Axis(5, "x"), Axis(4, "p")
VALUES = RNG.random((3, 7, 5))
QX, QY = RNG.random(4), RNG.random(4) * 2


def _interp(**kwargs):
    return RegularGridInterpolator(
        {"x": array(XG, (Axis(5, "grid_x"),)), "y": array(YG, (Axis(7),))}, array(VALUES, (C, Y, X)), **kwargs
    )


def _scipy(method="linear"):
    return si.RegularGridInterpolator((XG, YG), np.transpose(VALUES, (2, 1, 0)), method=method)


@pytest.mark.parametrize("method", ["linear", "nearest"])
def test_matches_scipy_and_carries_value_axes(method):
    r = _interp(method=method)
    got = r({"y": array(QY, (P,)), "x": array(QX, (P,))})

    assert r.grid_axes == (X, Y) and r.value_axes == (C,)
    assert got.axes == (P, C)
    np.testing.assert_allclose(got.array, _scipy(method)(np.stack([QX, QY], -1)), atol=1e-6)


def test_query_axes_broadcast_by_name():
    Q = Axis(2, "q")
    qy = RNG.random(2) * 2
    got = _interp()({"x": array(QX, (P,)), "y": array(qy, (Q,))})
    xx, yy = np.meshgrid(QX, qy, indexing="ij")

    assert got.axes == (P, Q, C)
    np.testing.assert_allclose(got.array, _scipy()(np.stack([xx, yy], -1)), atol=1e-6)


def test_scalar_query_and_method_override():
    got = _interp()({"x": 0.3, "y": 1.1}, method="nearest")
    assert got.axes == (C,)
    np.testing.assert_allclose(got.array, _scipy("nearest")([0.3, 1.1])[0], atol=1e-6)


def test_fill_value_and_extrapolation():
    q = {"x": array([2.0], (Axis(1, "q"),)), "y": 0.0}
    assert np.isnan(_interp()(q).array).all()
    np.testing.assert_allclose(_interp(fill_value=-1.0)(q).array, -1.0)
    extrapolated = _interp(fill_value=None)(q).array
    want = si.RegularGridInterpolator((XG, YG), np.transpose(VALUES, (2, 1, 0)), bounds_error=False, fill_value=None)
    np.testing.assert_allclose(extrapolated, want([[2.0, 0.0]]), atol=1e-6)


def test_is_a_pytree_that_works_under_jit():
    r = _interp()
    got = jax.jit(lambda r, q: r({"x": q, "y": q}))(r, array(QX, (P,)))
    np.testing.assert_allclose(got.array, _scipy()(np.stack([QX, QX], -1)), atol=1e-6)


@pytest.mark.parametrize(
    ("points", "match"),
    [
        ({}, "at least one grid axis"),
        ({"z": array(XG, (X,))}, "'z' not found"),
        ({"x": array(XG[:3], (Axis(3),))}, "must be 1-D of that size"),
    ],
)
def test_construction_errors(points, match):
    with pytest.raises(ValueError, match=match):
        RegularGridInterpolator(points, array(VALUES, (C, Y, X)))


def test_bounds_error_is_not_supported():
    with pytest.raises(NotImplementedError):
        _interp(bounds_error=True)


@pytest.mark.parametrize(
    ("xi", "match"),
    [
        ({"x": 0.1}, "no query coordinates for grid axes"),
        ({"x": 0.1, "y": 0.1, "c": 0.1}, "'c' is not a grid axis"),
        ({"x": array(QX, (Axis(4, "c"),)), "y": 0.1}, "clash"),
    ],
)
def test_query_errors(xi, match):
    with pytest.raises(ValueError, match=match):
        _interp()(xi)
