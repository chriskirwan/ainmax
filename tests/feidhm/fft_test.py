import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis
from ainmax._src.feidhm.fft import (
    fft,
    fft2,
    fftfreq,
    fftn,
    fftshift,
    hfft,
    ifft,
    ifft2,
    ifftn,
    ifftshift,
    ihfft,
    irfft,
    irfft2,
    irfftn,
    rfft,
    rfft2,
    rfftfreq,
    rfftn,
)
from ainmax.feidhm import array
from hypothesis import given, strategies as st
from strategies import named_array_and_axis, named_arrays


BATCH, TIME, SPACE = Axis(3, "batch"), Axis(8, "time"), Axis(6, "space")


@pytest.fixture
def real():
    data = jnp.sin(jnp.arange(3 * 8 * 6, dtype=jnp.float32)).reshape(3, 8, 6)
    return array(data, (BATCH, TIME, SPACE))


@pytest.fixture
def cplx(real):
    return array(real.array * (1 + 0.5j) + jnp.cos(real.array), real.axes)


def _close(got, want, tol=1e-5):
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=tol, atol=tol)


ONE_D = [
    (fft, jnp.fft.fft),
    (ifft, jnp.fft.ifft),
    (rfft, jnp.fft.rfft),
    (irfft, jnp.fft.irfft),
    (hfft, jnp.fft.hfft),
    (ihfft, jnp.fft.ihfft),
]
REAL_INPUT = {rfft, ihfft}


def _input(fn, real, cplx):
    return real if fn in REAL_INPUT else cplx


class TestOneDimensional:
    @pytest.mark.parametrize(("fn", "jfn"), ONE_D)
    @pytest.mark.parametrize(("axis", "idx"), [("time", 1), (1, 1), (-1, 2), (-2, 1), (TIME, 1), ("space", 2)])
    def test_matches_jnp_and_keeps_axis_names(self, fn, jfn, axis, idx, real, cplx):
        x = _input(fn, real, cplx)
        res = fn(x, axis=axis)
        want = jfn(x.array, axis=idx)

        assert res.shape == want.shape
        assert res.axes == tuple(Axis(size, ax.name) for size, ax in zip(want.shape, x.axes))
        _close(res.array, want)

    @pytest.mark.parametrize(("fn", "jfn"), ONE_D)
    @pytest.mark.parametrize("n", [4, 5, 11])
    @pytest.mark.parametrize("norm", [None, "backward", "ortho", "forward"])
    def test_n_and_norm_match_jnp(self, fn, jfn, n, norm, real, cplx):
        x = _input(fn, real, cplx)
        res = fn(x, n=n, axis="time", norm=norm)
        want = jfn(x.array, n=n, axis=1, norm=norm)

        assert res.axes == (BATCH, Axis(want.shape[1], "time"), SPACE)
        _close(res.array, want)

    def test_real_transforms_change_the_axis_size(self, real, cplx):
        assert rfft(real, axis="time").axes[1] == Axis(5, "time")
        assert irfft(rfft(real, axis="time"), n=8, axis="time").axes[1] == Axis(8, "time")
        assert irfft(rfft(real, axis="time"), axis="time").axes[1] == Axis(8, "time")
        assert ihfft(real, axis="space").axes[2] == Axis(4, "space")

    def test_anonymous_axes_stay_anonymous(self):
        x = array(jnp.arange(8.0), (Axis(8),))
        assert rfft(x).axes == (Axis(5),)
        assert fft(x, n=4, axis=0).axes == (Axis(4),)

    def test_scalar_input_has_no_axis_to_transform(self):
        with pytest.raises(ValueError, match="Axes could not be resolved"):
            fft(1.0)

    @pytest.mark.parametrize("fn", [fft, ifft, rfft, irfft, hfft, ihfft])
    def test_round_trip_names(self, fn, real, cplx):
        x = _input(fn, real, cplx)
        res = fn(x, axis="space", out_axis="mode")
        assert res.axes[:2] == x.axes[:2]
        assert res.axes[2].name == "mode"

    def test_forward_then_inverse_recovers_the_input(self, cplx):
        res = ifft(fft(cplx, axis="time"), axis="time")
        assert res.axes == cplx.axes
        _close(res.array, cplx.array, 1e-4)

    def test_real_forward_then_inverse_recovers_the_input(self, real):
        res = irfft(rfft(real, axis="space"), n=6, axis="space")
        assert res.axes == real.axes
        _close(res.array, real.array, 1e-4)

    def test_rejects_unknown_repeated_and_multiple_axes(self, real):
        with pytest.raises(ValueError, match="Axes could not be resolved"):
            fft(real, axis="missing")
        with pytest.raises(ValueError, match="Axes could not be resolved"):
            fft(real, axis=3)
        with pytest.raises(TypeError, match="single axis"):
            fft(real, axis=("time", "space"))

    def test_works_under_jit(self, real):
        res = jax.jit(lambda x: rfft(x, axis="time", out_axis="freq"))(real)
        want = rfft(real, axis="time", out_axis="freq")
        assert res.axes == want.axes
        _close(res.array, want.array)


class TestOutAxis:
    def test_name_and_axis_rename_the_transformed_axis(self, real):
        assert fft(real, axis="time", out_axis="freq").axes == (BATCH, Axis(8, "freq"), SPACE)
        assert rfft(real, axis="time", out_axis=Axis(5, "freq")).axes == (BATCH, Axis(5, "freq"), SPACE)

    def test_axis_of_the_wrong_size_is_rejected(self, real):
        with pytest.raises(ValueError, match="out_axis"):
            rfft(real, axis="time", out_axis=Axis(8, "freq"))

    def test_name_clashing_with_another_axis_is_rejected(self, real):
        with pytest.raises(ValueError, match="collides"):
            fft(real, axis="time", out_axis="space")

    def test_existing_name_is_fine_for_the_axis_itself(self, real):
        assert fft(real, axis="time", out_axis="time").axes == real.axes

    def test_integer_selectors_cannot_name_a_new_axis(self, real):
        with pytest.raises(TypeError, match="Integer selectors"):
            fft(real, axis="time", out_axis=1)  # pyrefly: ignore[bad-argument-type]


class TestMultiDimensional:
    N_D = [
        (fftn, jnp.fft.fftn),
        (ifftn, jnp.fft.ifftn),
        (rfftn, jnp.fft.rfftn),
        (irfftn, jnp.fft.irfftn),
    ]

    @pytest.mark.parametrize(("fn", "jfn"), N_D)
    def test_all_axes_by_default(self, fn, jfn, real, cplx):
        x = real if fn is rfftn else cplx
        res = fn(x)
        want = jfn(x.array)

        assert res.axes == tuple(Axis(size, ax.name) for size, ax in zip(want.shape, x.axes))
        _close(res.array, want)

    @pytest.mark.parametrize(("fn", "jfn"), N_D)
    @pytest.mark.parametrize(
        ("axes", "idx"),
        [
            (("time", "space"), (1, 2)),
            (("space", "time"), (2, 1)),
            ((1, -1), (1, 2)),
            ("time", (1,)),
            (("batch",), (0,)),
        ],
    )
    def test_selected_axes_match_jnp(self, fn, jfn, axes, idx, real, cplx):
        x = real if fn is rfftn else cplx
        res = fn(x, axes=axes)
        want = jfn(x.array, axes=idx)

        assert res.axes == tuple(Axis(size, ax.name) for size, ax in zip(want.shape, x.axes))
        _close(res.array, want)

    @pytest.mark.parametrize(("fn", "jfn"), N_D)
    def test_s_without_axes_selects_the_last_axes(self, fn, jfn, real, cplx):
        x = real if fn is rfftn else cplx
        res = fn(x, s=(4, 5))
        want = jfn(x.array, s=(4, 5))

        assert res.axes == (BATCH, Axis(want.shape[1], "time"), Axis(want.shape[2], "space"))
        _close(res.array, want)

    def test_s_pairs_with_axes_in_order(self, real):
        res = rfftn(real, s=(4, 6), axes=("space", "time"))
        want = jnp.fft.rfftn(real.array, s=(4, 6), axes=(2, 1))

        assert res.axes == (BATCH, Axis(want.shape[1], "time"), Axis(want.shape[2], "space"))
        _close(res.array, want)

    def test_the_half_spectrum_axis_is_the_last_one_given(self, real):
        assert rfftn(real, axes=("time", "space")).axes == (BATCH, Axis(8, "time"), Axis(4, "space"))
        assert rfftn(real, axes=("space", "time")).axes == (BATCH, Axis(5, "time"), Axis(6, "space"))

    def test_out_axes_rename_in_the_order_of_axes(self, real):
        res = fftn(real, axes=("space", "time"), out_axes=("k", Axis(8, "omega")))
        assert res.axes == (BATCH, Axis(8, "omega"), Axis(6, "k"))

        with pytest.raises(ValueError, match="out_axes"):
            fftn(real, axes=("time", "space"), out_axes="p")

    def test_round_trips(self, cplx, real):
        _close(ifftn(fftn(cplx)).array, cplx.array, 1e-4)
        _close(irfftn(rfftn(real, axes=("time", "space")), s=(8, 6), axes=("time", "space")).array, real.array, 1e-4)

    def test_rejects_bad_axes(self, real):
        with pytest.raises(ValueError, match="Axes could not be resolved"):
            fftn(real, axes=("time", "missing"))
        with pytest.raises(ValueError, match="more than once"):
            fftn(real, axes=("time", "time"))
        with pytest.raises(ValueError, match="more than once"):
            fftn(real, axes=(1, -2))
        with pytest.raises(ValueError, match="only 3 axes"):
            fftn(real, s=(1, 2, 3, 4))

    TWO_D = [
        (fft2, jnp.fft.fft2),
        (ifft2, jnp.fft.ifft2),
        (rfft2, jnp.fft.rfft2),
        (irfft2, jnp.fft.irfft2),
    ]

    @pytest.mark.parametrize(("fn", "jfn"), TWO_D)
    def test_two_dimensional_defaults_to_the_last_two_axes(self, fn, jfn, real, cplx):
        x = real if fn is rfft2 else cplx
        res = fn(x)
        want = jfn(x.array)

        assert res.axes == tuple(Axis(size, ax.name) for size, ax in zip(want.shape, x.axes))
        _close(res.array, want)

    @pytest.mark.parametrize(("fn", "jfn"), TWO_D)
    def test_two_dimensional_with_named_axes(self, fn, jfn, real, cplx):
        x = real if fn is rfft2 else cplx
        res = fn(x, axes=("batch", "space"))
        want = jfn(x.array, axes=(0, 2))

        assert res.axes == tuple(Axis(size, ax.name) for size, ax in zip(want.shape, x.axes))
        _close(res.array, want)

    @pytest.mark.parametrize("fn", [fft2, ifft2, rfft2, irfft2])
    @pytest.mark.parametrize("axes", ["time", ("batch", "time", "space")])
    def test_two_dimensional_requires_exactly_two_axes(self, fn, axes, real):
        with pytest.raises(ValueError, match="exactly 2 axes"):
            fn(real, axes=axes)


class TestFrequencies:
    @pytest.mark.parametrize("n", [1, 2, 7, 8])
    @pytest.mark.parametrize("d", [1.0, 0.25])
    def test_match_jnp(self, n, d):
        axis = Axis(n, "time")

        res = fftfreq(axis, d)
        assert res.axes == (axis,)
        _close(res.array, jnp.fft.fftfreq(n, d))

        res = rfftfreq(axis, d)
        assert res.axes == (Axis(n // 2 + 1, "time"),)
        _close(res.array, jnp.fft.rfftfreq(n, d))

    def test_axes_line_up_with_the_transforms(self, real):
        spectrum = rfft(real, axis="time")
        freqs = rfftfreq(TIME)
        assert freqs.axes[0] == spectrum.axes[1]

        spectrum = fft(real, axis="time", out_axis="freq")
        freqs = fftfreq(TIME, out_axis="freq")
        assert freqs.axes[0] == spectrum.axes[1]

    def test_spacing_may_be_a_scalar_named_array_and_dtype_is_forwarded(self):
        d = array(jnp.array(0.5), ())
        _close(fftfreq(Axis(8, "t"), d).array, jnp.fft.fftfreq(8, 0.5))
        assert fftfreq(Axis(8, "t"), dtype=jnp.float16).dtype == jnp.float16
        assert rfftfreq(Axis(8, "t"), dtype=jnp.float16).dtype == jnp.float16

    def test_out_axis_and_non_scalar_spacing(self):
        assert fftfreq(Axis(4, "t"), out_axis="k").axes == (Axis(4, "k"),)
        assert rfftfreq(Axis(4, "t"), out_axis=Axis(3, "k")).axes == (Axis(3, "k"),)
        with pytest.raises(ValueError, match="out_axis"):
            rfftfreq(Axis(4, "t"), out_axis=Axis(4, "k"))
        with pytest.raises(TypeError):
            fftfreq(Axis(4, "t"), array(jnp.ones(2), (Axis(2, "d"),)))

    def test_anonymous_axis(self):
        assert fftfreq(Axis(5)).axes == (Axis(5),)
        assert rfftfreq(Axis(5)).axes == (Axis(3),)


class TestShifts:
    @pytest.mark.parametrize(("fn", "jfn"), [(fftshift, jnp.fft.fftshift), (ifftshift, jnp.fft.ifftshift)])
    @pytest.mark.parametrize(
        ("axes", "idx"), [(None, None), ("time", 1), (("time", "space"), (1, 2)), (-1, 2), (("space", 0), (2, 0))]
    )
    def test_match_jnp(self, fn, jfn, axes, idx, real):
        res = fn(real, axes)
        assert res.axes == real.axes
        _close(res.array, jfn(real.array, axes=idx))

    def test_inverse_pair_and_frequency_ordering(self, real):
        _close(ifftshift(fftshift(real)).array, real.array)
        _close(ifftshift(fftshift(real, "time"), "time").array, real.array)

        freqs = fftshift(fftfreq(Axis(8, "t")))
        assert np.all(np.diff(np.asarray(freqs.array)) > 0)

    def test_rejects_unknown_axes(self, real):
        with pytest.raises(ValueError, match="Axes could not be resolved"):
            fftshift(real, "missing")
        with pytest.raises(ValueError, match="more than once"):
            fftshift(real, ("time", "time"))


class TestProperties:
    @given(named_array_and_axis())
    def test_inverse_recovers_the_input(self, pair):
        x, axis = pair
        res = ifft(fft(x, axis=axis), axis=axis)
        assert res.axes == x.axes
        np.testing.assert_allclose(np.asarray(res.array), np.asarray(x.array), atol=1e-3)

    @given(named_array_and_axis())
    def test_real_inverse_recovers_the_input(self, pair):
        x, axis = pair
        # `rfft` resizes the axis, so it is selected by name from here on.
        res = irfft(rfft(x, axis=axis), n=axis.size, axis=axis.name)
        assert res.axes == x.axes
        np.testing.assert_allclose(np.asarray(res.array), np.asarray(x.array), atol=1e-3)

    @given(named_array_and_axis())
    def test_ortho_preserves_the_norm(self, pair):
        x, axis = pair
        res = fft(x, axis=axis, norm="ortho")
        np.testing.assert_allclose(
            float(jnp.linalg.norm(res.array)), float(jnp.linalg.norm(x.array)), rtol=1e-4, atol=1e-3
        )

    @given(named_arrays(min_dims=2, max_dims=3), st.data())
    def test_n_d_transform_is_the_composition_of_one_d_transforms(self, x, data):
        first, second = data.draw(st.lists(st.sampled_from(x.axes), min_size=2, max_size=2, unique=True))
        both = fftn(x, axes=(first, second))
        composed = fft(fft(x, axis=first), axis=second)

        assert both.axes == composed.axes == x.axes
        np.testing.assert_allclose(np.asarray(both.array), np.asarray(composed.array), rtol=1e-3, atol=1e-2)

    @given(named_array_and_axis())
    def test_rfft_is_the_leading_half_of_fft_for_real_input(self, pair):
        x, axis = pair
        full = fft(x, axis=axis)
        half = rfft(x, axis=axis)
        keep = half.axes[x.axes.index(axis)].size
        idx = [slice(None)] * x.ndim
        idx[x.axes.index(axis)] = slice(0, keep)
        np.testing.assert_allclose(np.asarray(full.array[tuple(idx)]), np.asarray(half.array), rtol=1e-3, atol=1e-2)
