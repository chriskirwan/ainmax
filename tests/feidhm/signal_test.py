from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.signal as jsignal
import numpy as np
import pytest
from ainmax._src.axis import Axis
from ainmax._src.feidhm.constructors import array
from ainmax._src.feidhm.signal import (
    bartlett,
    blackman,
    convolve,
    correlate,
    csd,
    detrend,
    fftconvolve,
    hamming,
    hanning,
    istft,
    kaiser,
    stft,
    unwrap,
    welch,
)
from hypothesis import given, strategies as st


def assert_named(res, axes, expected=None):
    assert res.axes == tuple(axes)
    assert res.array.shape == tuple(ax.size for ax in axes)
    if expected is not None:
        np.testing.assert_array_equal(res.array, expected)


# Window operations moved from operations.py


class TestWindows:
    @pytest.mark.parametrize(
        ("fn", "jfn"),
        [
            (bartlett, jnp.bartlett),
            (blackman, jnp.blackman),
            (hanning, jnp.hanning),
            (hamming, jnp.hamming),
        ],
    )
    @pytest.mark.parametrize("n", [1, 2, 7, 16])
    def test_matches_jnp(self, fn, jfn, n):
        res = fn(Axis(n, "t"))
        assert_named(res, (Axis(n, "t"),))
        np.testing.assert_allclose(res.array, jfn(n), atol=1e-6)

    @pytest.mark.parametrize("beta", [0.0, 2.0, 8.6])
    def test_kaiser_with_python_and_named_beta(self, beta):
        expected = jnp.kaiser(9, beta)
        np.testing.assert_allclose(kaiser(Axis(9, "t"), beta).array, expected, rtol=1e-5)
        np.testing.assert_allclose(kaiser(Axis(9, "t"), array(jnp.array(beta), ())).array, expected, rtol=1e-5)

    @pytest.mark.parametrize("fn", [bartlett, blackman, hanning])
    @given(n=st.integers(min_value=2, max_value=32))
    def test_symmetric_and_bounded(self, fn, n):
        w = fn(Axis(n, "t")).array
        np.testing.assert_allclose(w, w[::-1], atol=1e-6)
        assert float(w.max()) <= 1.0 + 1e-6

    def test_axis_object_is_preserved(self):
        axis = Axis(7, "time")
        for fn in (bartlett, blackman, hanning, hamming):
            assert fn(axis).axes == (axis,)

    def test_kaiser_preserves_axis_and_rejects_non_scalar_beta(self):
        axis = Axis(9, "time")
        result = kaiser(axis, array(jnp.array(2.0), ()))
        assert_named(result, (axis,), jnp.kaiser(9, 2.0))

        with pytest.raises(TypeError, match="incompatible shapes"):
            kaiser(axis, array(jnp.ones(2), (Axis(2, "beta"),)))


class TestUnwrap:
    def test_default_and_named_axis_match_jnp(self):
        axes = (Axis(2, "batch"), Axis(5, "phase"))
        values = jnp.array([[0.0, 2.0, 4.0, 6.0, 8.0], [1.0, 3.0, 5.0, 7.0, 9.0]])
        signal = array(values, axes)

        for axis in (-1, "phase"):
            result = unwrap(signal, axis=axis)
            assert result.axes == axes
            np.testing.assert_allclose(result.array, jnp.unwrap(values, axis=1))

    def test_custom_period_and_discontinuity_match_jnp(self):
        values = jnp.array([0.0, 200.0, 400.0, 600.0])
        signal = array(values, (Axis(4, "angle"),))
        result = unwrap(signal, discont=150.0, axis="angle", period=360.0)
        np.testing.assert_allclose(result.array, jnp.unwrap(values, discont=150.0, period=360.0))

    def test_unknown_axis_raises(self, batch_array):
        with pytest.raises(ValueError, match="Axes could not be resolved"):
            unwrap(batch_array, axis="missing")


class TestConvolve:
    @pytest.mark.parametrize("mode", ["full", "same", "valid"])
    def test_modes_match_jnp_and_keep_common_axis_name(self, mode):
        a = array(jnp.array([1.0, 2.0, 3.0, 4.0]), (Axis(4, "time"),))
        v = array(jnp.array([2.0, -1.0, 3.0]), (Axis(3, "time"),))
        result = convolve(a, v, mode)

        assert result.axes == (Axis(jnp.convolve(a.array, v.array, mode=mode).size, "time"),)
        np.testing.assert_allclose(result.array, jnp.convolve(a.array, v.array, mode=mode))

    def test_output_axis_name_is_inferred_from_the_named_input(self):
        a = array(jnp.array([1.0, 2.0, 3.0]), (Axis(3),))
        v = array(jnp.array([2.0, 1.0]), (Axis(2, "kernel"),))
        assert convolve(a, v).axes == (Axis(4, "kernel"),)

    def test_incompatible_axis_names_and_non_1d_inputs_raise(self):
        a = array(jnp.arange(3.0), (Axis(3, "left"),))
        b = array(jnp.arange(2.0), (Axis(2, "right"),))
        with pytest.raises(ValueError, match="incompatible names"):
            convolve(a, b)

        two_dimensional = array(jnp.ones((2, 3)), (Axis(2, "x"), Axis(3, "y")))
        with pytest.raises(ValueError, match="same number of dimensions"):
            convolve(two_dimensional, b)


class TestCorrelate:
    @pytest.mark.parametrize("mode", ["full", "same", "valid"])
    def test_modes_match_jnp(self, mode):
        a = array(jnp.array([1.0, 2.0, 3.0, 4.0]), (Axis(4, "time"),))
        v = array(jnp.array([2.0, -1.0, 3.0]), (Axis(3, "time"),))
        result = correlate(a, v, mode)

        expected = jnp.correlate(a.array, v.array, mode=mode)
        assert result.axes == (Axis(expected.size, "time"),)
        np.testing.assert_allclose(result.array, expected)

    def test_incompatible_names_and_non_1d_inputs_raise(self):
        a = array(jnp.arange(3.0), (Axis(3, "left"),))
        b = array(jnp.arange(2.0), (Axis(2, "right"),))
        with pytest.raises(ValueError, match="incompatible names"):
            correlate(a, b)

        with pytest.raises(ValueError, match="same number of dimensions"):
            correlate(array(jnp.ones((2, 3)), (Axis(2, "x"), Axis(3, "y"))), b)


class TestDetrend:
    @pytest.mark.parametrize("trend_type", ["constant", "linear"])
    def test_matches_jnp(self, trend_type):
        values = jnp.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        signal = array(values, (Axis(6, "time"),))

        result = detrend(signal, axis="time", type=trend_type)

        assert result.axes == signal.axes
        np.testing.assert_allclose(result.array, jsignal.detrend(values, axis=0, type=trend_type))


class TestSpectralAnalysis:
    def test_csd_matches_jax_and_keeps_named_frequency_axis(self):
        x = array(jnp.arange(8.0), (Axis(8, "time"),))
        y = array(jnp.cos(jnp.linspace(0.0, 2.0 * jnp.pi, 8)), (Axis(8, "time"),))
        freq_axis = Axis(5, "freq")

        freqs, result = csd(
            x, y, fs=2.0, nperseg=4, noverlap=2, nfft=8, detrend=False, axis="time", freq_axis=freq_axis
        )
        expected_freqs, expected = jsignal.csd(
            x.array,
            y.array,
            fs=2.0,
            nperseg=4,
            noverlap=2,
            nfft=8,
            detrend=False,  # ty: ignore[invalid-argument-type]
            axis=0,
        )

        assert freqs.axes == (freq_axis,)
        assert result.axes == (freq_axis,)
        np.testing.assert_allclose(freqs.array, expected_freqs)
        np.testing.assert_allclose(result.array, expected)

    def test_welch_matches_jax_and_keeps_named_frequency_axis(self):
        x = array(jnp.arange(8.0), (Axis(8, "time"),))
        freq_axis = Axis(5, "freq")

        freqs, result = welch(
            x, fs=2.0, nperseg=4, noverlap=2, nfft=8, detrend=False, axis="time", freq_axis=freq_axis
        )
        expected_freqs, expected = jsignal.welch(x.array, fs=2.0, nperseg=4, noverlap=2, nfft=8, detrend=False, axis=0)  # ty: ignore[invalid-argument-type]

        assert freqs.axes == (freq_axis,)
        assert result.axes == (freq_axis,)
        np.testing.assert_allclose(freqs.array, expected_freqs)
        np.testing.assert_allclose(result.array, expected)

    def test_stft_matches_jax_and_keeps_named_axes(self):
        x = array(jnp.arange(8.0), (Axis(8, "time"),))
        freq_axis = Axis(5, "freq")
        segment_axis = Axis(3, "segment")

        freqs, times, result = stft(
            x,
            fs=2.0,
            window="hann",
            nperseg=4,
            noverlap=0,
            nfft=8,
            boundary="zeros",
            padded=False,
            axis="time",
            freq_axis=freq_axis,
            time_axis=segment_axis,
        )
        expected_freqs, expected_times, expected = jsignal.stft(
            x.array,
            fs=2.0,
            window="hann",
            nperseg=4,
            noverlap=0,
            nfft=8,
            boundary="zeros",
            padded=False,
            axis=0,
        )

        assert freqs.axes == (freq_axis,)
        assert times.axes == (segment_axis,)
        assert result.axes == (freq_axis, segment_axis)
        np.testing.assert_allclose(freqs.array, expected_freqs)
        np.testing.assert_allclose(times.array, expected_times)
        np.testing.assert_allclose(result.array, expected)

    def test_istft_inverts_stft_and_names_the_axes(self):
        x = array(jnp.arange(8.0), (Axis(8, "time"),))
        freq_axis = Axis(5, "freq")
        segment_axis = Axis(3, "segment")

        _, _, zxx = stft(
            x,
            fs=2.0,
            window=np.ones(4),
            nperseg=4,
            noverlap=0,
            nfft=8,
            boundary="zeros",
            padded=False,
            axis="time",
            freq_axis=freq_axis,
            time_axis=segment_axis,
        )
        times, result = istft(
            zxx,
            fs=2.0,
            window=np.ones(4),
            nperseg=4,
            noverlap=0,
            nfft=8,
            input_onesided=True,
            boundary=True,
            time_axis="segment",
            freq_axis="freq",
        )

        # A rectangular window, so that segments that don't overlap still cover the signal. (`jax.scipy.signal.istft`
        # treats `noverlap=0` as the default `nperseg // 2`, so it doesn't invert this stft.)
        assert times.axes == (Axis(8, "segment"),)
        assert result.axes == (Axis(8, "segment"),)
        np.testing.assert_allclose(times.array, jnp.arange(8.0) / 2.0)
        np.testing.assert_allclose(result.array, x.array, atol=1e-6)


def _signal(*shape, seed=0, complex_=False):
    rng = np.random.default_rng(seed)
    out = rng.normal(size=shape)
    return out + 1j * rng.normal(size=shape) if complex_ else out


class TestFftConvolve:
    @pytest.mark.parametrize("mode", ["full", "same", "valid"])
    @pytest.mark.parametrize("complex_", [False, True])
    @pytest.mark.parametrize(("shape_a", "shape_v"), [((9,), (4,)), ((4,), (9,)), ((6, 5), (3, 2)), ((5, 4), (5, 4))])
    def test_matches_jax(self, mode, complex_, shape_a, shape_v):
        names = ("p", "q")[: len(shape_a)]
        a, v = _signal(*shape_a, complex_=complex_), _signal(*shape_v, seed=1)
        result = fftconvolve(
            array(jnp.asarray(a), tuple(Axis(s, n) for s, n in zip(shape_a, names))),
            array(jnp.asarray(v), tuple(Axis(s, n) for s, n in zip(shape_v, names))),
            mode,
        )
        expected = jsignal.fftconvolve(a, v, mode=mode)

        assert result.axes == tuple(Axis(s, n) for s, n in zip(expected.shape, names))
        np.testing.assert_allclose(result.array, expected, atol=1e-5)

    def test_axes_with_a_single_element_broadcast(self):
        a, v = _signal(4, 1), _signal(1, 5, seed=1)
        result = fftconvolve(
            array(jnp.asarray(a), (Axis(4, "p"), Axis(1, "q"))), array(jnp.asarray(v), (Axis(1, "p"), Axis(5, "q")))
        )
        np.testing.assert_allclose(result.array, jsignal.fftconvolve(a, v), atol=1e-5)

    def test_names_are_inferred_across_anonymous_axes(self):
        a, v = _signal(5, 4), _signal(3, 2, seed=1)
        result = fftconvolve(
            array(jnp.asarray(a), (Axis(5), Axis(4, "t"))), array(jnp.asarray(v), (Axis(3, "u"), Axis(2))), "same"
        )
        assert result.axes == (Axis(5, "u"), Axis(4, "t"))
        np.testing.assert_allclose(result.array, jsignal.fftconvolve(a, v, mode="same"), atol=1e-5)

    def test_errors(self):
        a, b = array(jnp.arange(3.0), (Axis(3, "left"),)), array(jnp.arange(2.0), (Axis(2, "right"),))
        with pytest.raises(ValueError, match="incompatible names"):
            fftconvolve(a, b)
        with pytest.raises(ValueError, match="mode must be one of"):
            fftconvolve(a, array(jnp.arange(2.0), (Axis(2, "left"),)), "wrong")  # ty: ignore[invalid-argument-type]
        mixed_a, mixed_v = array(jnp.ones((4, 2)), (Axis(4), Axis(2))), array(jnp.ones((2, 4)), (Axis(2), Axis(4)))
        with pytest.raises(ValueError, match="valid"):
            fftconvolve(mixed_a, mixed_v, "valid")

    @pytest.mark.parametrize("mode", ["full", "same", "valid"])
    def test_convolve_and_correlate_with_method_fft_match_direct(self, mode):
        a = array(jnp.asarray(_signal(8, complex_=True)), (Axis(8, "t"),))
        v = array(jnp.asarray(_signal(3, seed=2, complex_=True)), (Axis(3, "t"),))
        for fn in (convolve, correlate):
            fast, direct = fn(a, v, mode, method="fft"), fn(a, v, mode, method="direct")
            assert fast.axes == direct.axes
            np.testing.assert_allclose(fast.array, direct.array, atol=1e-5)

    def test_works_under_jit(self):
        a, v = array(jnp.arange(6.0), (Axis(6, "t"),)), array(jnp.arange(3.0), (Axis(3, "t"),))
        np.testing.assert_allclose(jax.jit(fftconvolve)(a, v).array, jnp.convolve(a.array, v.array), atol=1e-5)


SPECTRAL_OPTIONS = [
    {},
    {"nperseg": 9, "noverlap": 3, "nfft": 12},
    {"nperseg": 10, "noverlap": 0, "detrend": "linear"},
    {"nperseg": 8, "scaling": "spectrum", "detrend": False},
    {"nperseg": 8, "return_onesided": False},
    {"nperseg": 7, "nfft": 16, "average": "median"},
    {"window": np.hanning(6), "noverlap": 2},
]


class TestSpectralEstimators:
    @pytest.mark.parametrize("options", SPECTRAL_OPTIONS)
    @pytest.mark.parametrize("axis", ["t", "b"])
    def test_csd_and_welch_match_jax(self, options, axis):
        x, y = _signal(4, 40, 2), _signal(4, 40, 2, seed=1)
        idx = {"b": 0, "t": 1}[axis]
        if axis == "b" and "window" in options:
            pytest.skip("the window array has a fixed length")
        options: dict[str, Any] = {"nperseg": 4, **options} if axis == "b" and "nperseg" not in options else options
        X, Y = (array(jnp.asarray(a), (Axis(4, "b"), Axis(40, "t"), Axis(2, "c"))) for a in (x, y))

        freqs, result = csd(X, Y, fs=2.0, axis=axis, freq_axis="f", **options)
        expected_freqs, expected = jsignal.csd(x, y, fs=2.0, axis=idx, **options)
        names = ["b", "t", "c"]
        names[idx] = "f"
        assert [a.name for a in result.axes] == names
        np.testing.assert_allclose(freqs.array, expected_freqs, atol=1e-6)
        np.testing.assert_allclose(result.array, expected, rtol=1e-4, atol=1e-6)

        freqs, result = welch(X, fs=2.0, axis=axis, freq_axis="f", **options)
        expected_freqs, expected = jsignal.welch(x, fs=2.0, axis=idx, **options)
        assert [a.name for a in result.axes] == names
        np.testing.assert_allclose(result.array, expected, rtol=1e-4, atol=1e-6)

    def test_complex_input_is_two_sided_and_matches_jax(self):
        x = _signal(30, complex_=True)
        with pytest.warns(UserWarning, match="complex"):
            freqs, result = welch(array(jnp.asarray(x), (Axis(30, "t"),)), nperseg=8)
        expected_freqs, expected = jsignal.welch(x, nperseg=8)
        assert result.axes == (Axis(8),)
        np.testing.assert_allclose(result.array, expected, rtol=1e-4, atol=1e-6)

    def test_csd_pairs_signals_that_differ_in_length_and_broadcast(self):
        x, y = _signal(4, 40), _signal(1, 30, seed=1)
        _, result = csd(
            array(jnp.asarray(x), (Axis(4, "b"), Axis(40, "t"))),
            array(jnp.asarray(y), (Axis(1, "b"), Axis(30, "t"))),
            nperseg=8,
        )
        np.testing.assert_allclose(result.array, jsignal.csd(x, y, nperseg=8)[1], rtol=1e-4, atol=1e-6)

    @pytest.mark.parametrize("boundary", ["zeros", "even", "odd", "constant", None])
    @pytest.mark.parametrize("padded", [True, False])
    @pytest.mark.parametrize(
        "options", [{"nperseg": 8}, {"nperseg": 9, "noverlap": 5, "nfft": 12}, {"nperseg": 6, "detrend": "constant"}]
    )
    def test_stft_matches_jax(self, boundary, padded, options):
        x = _signal(3, 41)
        freqs, times, result = stft(
            array(jnp.asarray(x), (Axis(3, "b"), Axis(41, "t"))),
            fs=3.0,
            boundary=boundary,
            padded=padded,
            axis="t",
            **options,
        )
        expected_freqs, expected_times, expected = jsignal.stft(
            x, fs=3.0, boundary=boundary, padded=padded, axis=1, **options
        )

        assert [a.name for a in result.axes] == ["b", None, "t"]
        assert times.axes == (result.axes[-1],)
        np.testing.assert_allclose(freqs.array, expected_freqs, atol=1e-6)
        np.testing.assert_allclose(times.array, expected_times, atol=1e-6)
        np.testing.assert_allclose(result.array, expected, rtol=1e-4, atol=1e-6)

    @pytest.mark.parametrize("onesided", [True, False])
    @pytest.mark.parametrize("boundary", [True, False])
    @pytest.mark.parametrize(
        ("nperseg", "noverlap", "nfft"), [(8, None, None), (8, 0, None), (9, 6, 12), (8, 7, None)]
    )
    def test_istft_inverts_stft(self, onesided, boundary, nperseg, noverlap, nfft):
        x = _signal(2, 33)
        # A Hamming window is never zero, so every sample is recoverable even without overlap or extension.
        kwargs: dict[str, Any] = {
            "window": np.hamming(nperseg),
            "nperseg": nperseg,
            "noverlap": noverlap,
            "nfft": nfft,
            "boundary": "zeros" if boundary else None,
        }
        _, _, zxx = stft(
            array(jnp.asarray(x), (Axis(2, "b"), Axis(33, "t"))), return_onesided=onesided, axis="t", **kwargs
        )
        times, result = istft(
            zxx,
            window=np.hamming(nperseg),
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            input_onesided=onesided,
            boundary=boundary,
            time_axis="t",
            freq_axis=1,
        )

        assert [a.name for a in result.axes] == ["b", "t"]
        assert times.axes == (result.axes[-1],)
        np.testing.assert_allclose(result.array[:, :33], x, atol=1e-5)

    def test_istft_accepts_the_axes_in_any_order(self):
        x = _signal(2, 30, 3)
        _, _, zxx = stft(
            array(jnp.asarray(x), (Axis(2, "b"), Axis(30, "t"), Axis(3, "c"))),
            nperseg=8,
            axis="t",
            freq_axis="f",
            time_axis="s",
        )
        assert [a.name for a in zxx.axes] == ["b", "f", "c", "s"]

        for perm in [(0, 1, 2, 3), (3, 2, 1, 0), (1, 3, 0, 2)]:
            permuted = array(jnp.transpose(zxx.array, perm), tuple(zxx.axes[p] for p in perm))
            _, result = istft(permuted, nperseg=8, time_axis="s", freq_axis="f")
            expected_names = [a.name for a in permuted.axes if a.name != "f"]
            assert [a.name for a in result.axes] == expected_names
            canonical = jnp.transpose(result.array, [expected_names.index(n) for n in ("b", "s", "c")])
            np.testing.assert_allclose(canonical[:, :30, :], x, atol=1e-5)

    def test_internal_axis_names_do_not_collide_with_the_callers(self):
        x = _signal(3, 24)
        X = array(jnp.asarray(x), (Axis(3, "_segment"), Axis(24, "_sample")))
        _, result = welch(X, nperseg=8, axis="_sample", freq_axis="_frequency")
        assert [a.name for a in result.axes] == ["_segment", "_frequency"]
        np.testing.assert_allclose(result.array, jsignal.welch(x, nperseg=8)[1], rtol=1e-4, atol=1e-6)

        _, _, zxx = stft(X, nperseg=8, axis="_sample", freq_axis="_frequency", time_axis="_position")
        _, back = istft(zxx, nperseg=8, time_axis="_position", freq_axis="_frequency")
        assert [a.name for a in back.axes] == ["_segment", "_position"]
        np.testing.assert_allclose(back.array, x, atol=1e-5)

    def test_anonymous_axes_are_kept(self):
        x = _signal(2, 24, 3)
        X = array(jnp.asarray(x), (Axis(2), Axis(24, "t"), Axis(3)))
        _, _, zxx = stft(X, nperseg=8, axis="t")
        assert [a.name for a in zxx.axes] == [None, None, None, "t"]
        _, back = istft(zxx, nperseg=8, time_axis=3, freq_axis=1)
        assert [a.name for a in back.axes] == [None, None, "t"]
        np.testing.assert_allclose(jnp.transpose(back.array, (0, 2, 1))[:, :24], x, atol=1e-5)

    def test_named_windows_other_than_hann_need_scipy(self):
        pytest.importorskip("scipy")
        x = _signal(40)
        X = array(jnp.asarray(x), (Axis(40, "t"),))
        for window in ["hamming", ("kaiser", 4.0)]:
            _, result = welch(X, window=window, nperseg=8)
            np.testing.assert_allclose(
                result.array,
                jsignal.welch(x, window=window, nperseg=8)[1],  # ty: ignore[invalid-argument-type]
                rtol=1e-4,
                atol=1e-6,
            )

    def test_works_under_jit_and_grad(self):
        x = array(jnp.asarray(_signal(3, 24), dtype=jnp.float32), (Axis(3, "b"), Axis(24, "t")))
        psd = jax.jit(lambda a: welch(a, nperseg=8, axis="t")[1])(x)
        np.testing.assert_allclose(psd.array, jsignal.welch(x.array, nperseg=8)[1], rtol=1e-3, atol=1e-5)

        grad = jax.grad(lambda a: welch(a, nperseg=8, axis="t")[1].array.sum())(x)
        assert grad.axes == x.axes

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"average": "mode"}, "average"),
            ({"scaling": "power"}, "scaling"),
            ({"detrend": "quadratic"}, "trend type"),
            ({"detrend": True}, "detrend"),
            ({"nperseg": 0}, "nperseg"),
            ({"nperseg": 8, "nfft": 4}, "nfft"),
            ({"nperseg": 8, "noverlap": 8}, "noverlap"),
        ],
    )
    def test_invalid_arguments_raise(self, kwargs, match):
        x = array(jnp.arange(40.0), (Axis(40, "t"),))
        with pytest.raises(ValueError, match=match):
            welch(x, **kwargs)

    def test_invalid_stft_arguments_raise(self):
        x = array(jnp.arange(40.0), (Axis(40, "t"),))
        with pytest.raises(ValueError, match="boundary"):
            stft(x, nperseg=8, boundary="wrap")  # pyrefly: ignore[bad-argument-type]
        with pytest.raises(ValueError, match="at least 2d"):
            istft(x)
        zxx = stft(x, nperseg=8)[2]
        with pytest.raises(ValueError, match="differ"):
            istft(zxx, time_axis=0, freq_axis=0)
        with pytest.raises(ValueError, match="FFT length"):
            istft(zxx, nperseg=8, nfft=4, time_axis=1, freq_axis=0)
