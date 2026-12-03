import warnings
from typing import Any, Literal, NamedTuple

import jax.numpy as jnp
import jax.scipy.signal as jsignal
from jax import lax
from jax.lax import PrecisionLike
from jax.typing import DTypeLike

from ainmax._src.axis import Axis, AxisLike, AxisSelector
from ainmax._src.axis_util import axis_indices, axis_names, check_unique_axis_names, replace_axes
from ainmax._src.feidhm import constructors, creation, fft, indexing, operations, reductions, ufuncs, util
from ainmax._src.typing import NamedArray, NamedArrayLike


def _align_signals(name: str, a: NamedArray, b: NamedArray) -> tuple[NamedArray, NamedArray]:
    """Pair the axes of two signals.

    Axes are paired by position, as in `scipy.signal`. The one exception is when every axis of both signals is named
    and ``b`` has the same names as ``a`` in a different order: ``b`` is then transposed to ``a``'s order.
    """
    if a.ndim != b.ndim:
        raise ValueError(f"{name}: inputs must have the same number of dimensions, got {a.ndim} and {b.ndim}")

    a_names = axis_names(a.axes)
    b_names = axis_names(b.axes)
    if None not in a_names and None not in b_names and a_names != b_names and set(a_names) == set(b_names):
        perm = [b_names.index(n) for n in a_names]
        b = constructors.array(jnp.transpose(b.array, perm), tuple(b.axes[i] for i in perm))

    return a, b


def _merge_names(name: str, a: NamedArray, b: NamedArray) -> tuple[str | None, ...]:
    """Combine the axis names of two aligned signals: they must agree wherever both are named."""
    names = []
    for ax, bx in zip(a.axes, b.axes):
        if ax.name is not None and bx.name is not None and ax.name != bx.name:
            raise ValueError(f"{name}: input axes have incompatible names {ax.name!r} and {bx.name!r}")
        names.append(ax.name if ax.name is not None else bx.name)
    return tuple(names)


def unwrap(
    p: NamedArrayLike,
    discont: Any = None,
    axis: AxisSelector = -1,
    period: Any = 2 * jnp.pi,
) -> NamedArray:
    """Unwrap a periodic signal along an axis."""
    named = util.ensure_named("unwrap", p)
    (idx,) = axis_indices(named.axes, axis)

    result = jnp.unwrap(
        named.array,
        discont=discont,
        axis=idx,
        period=period,
    )

    return constructors.array(result, named.axes)


def _convolve_direct(
    x: Any,
    kernel: Any,
    mode: str,
    precision: PrecisionLike,
    preferred_element_type: DTypeLike | None,
) -> Any:
    """N-dimensional direct convolution, lowered to `jax.lax.conv_general_dilated`.

    This is `jax.scipy.signal.convolve` with ``method="direct"``, except that ``preferred_element_type`` can be
    passed through (``jax.scipy.signal`` doesn't expose it).
    """
    dtype = jnp.result_type(x, kernel)
    if preferred_element_type is None and not jnp.issubdtype(dtype, jnp.inexact):
        # Like `jnp.convolve`: promote to a floating type unless the caller says how to accumulate.
        dtype = jnp.result_type(dtype, float)
    x, kernel = x.astype(dtype), kernel.astype(dtype)

    if mode == "valid":
        # Convolution commutes, so the smaller input can always play the kernel.
        if all(s >= k for s, k in zip(x.shape, kernel.shape)):
            pass
        elif all(s <= k for s, k in zip(x.shape, kernel.shape)):
            x, kernel = kernel, x
        else:
            raise ValueError("mode 'valid' requires one input to be at least as large as the other in every dimension")
        padding = [(0, 0)] * x.ndim
    elif mode == "same":
        # Centered slice of the full result, with the size of the first input.
        padding = [(k - 1 - (k - 1) // 2, (k - 1) // 2) for k in kernel.shape]
    else:
        padding = [(k - 1, k - 1) for k in kernel.shape]

    result = lax.conv_general_dilated(
        x[None, None],
        jnp.flip(kernel)[None, None],
        (1,) * x.ndim,
        padding,
        precision=precision,
        preferred_element_type=preferred_element_type,
    )
    return result[0, 0]


ModeStr = Literal["full", "same", "valid"]


def _check_mode(fn: str, mode: str) -> None:
    if mode not in ("full", "same", "valid"):
        raise ValueError(f"{fn}: mode must be one of ['full', 'same', 'valid'], got {mode}")


def _fftconvolve_arrays(fn: str, a: Any, v: Any, names: tuple[str | None, ...], mode: str) -> NamedArray:
    """Convolve two arrays with the FFT, pairing their axes by position and naming them ``names``."""
    _check_mode(fn, mode)

    def named(arr: Any) -> NamedArray:
        return constructors.array(arr, tuple(Axis(size, n) for size, n in zip(arr.shape, names)))

    a, v = util.promote_dtypes_inexact(named(a), named(v))
    a_shape, v_shape = a.array.shape, v.array.shape
    full = tuple(sa + sv - 1 for sa, sv in zip(a_shape, v_shape))

    if mode == "valid":
        if all(sa >= sv for sa, sv in zip(a_shape, v_shape)):
            pass
        elif all(sa <= sv for sa, sv in zip(a_shape, v_shape)):
            # Convolution commutes, so the smaller input can always play the kernel.
            a, v = v, a
            a_shape, v_shape = v_shape, a_shape
        else:
            raise ValueError(f"{fn}: for mode 'valid' one input must be at least as large as the other in every axis")

    if all(sa == 1 or sv == 1 for sa, sv in zip(a_shape, v_shape)):
        # Every axis of one input is trivial, so the convolution is a product.
        product = a.array * v.array
        conv = constructors.array(product, tuple(Axis(size, n) for size, n in zip(product.shape, names)))
    else:
        positions = tuple(range(len(names)))
        forward, inverse = (fft.fftn, fft.ifftn) if operations.iscomplexobj(a) else (fft.rfftn, fft.irfftn)
        spectrum_a = forward(a, s=full, axes=positions)
        spectrum_v = forward(v, s=full, axes=positions)
        # Both spectra have the same axes by construction, so the product is elementwise.
        product = constructors.array(spectrum_a.array * spectrum_v.array, spectrum_a.axes)
        conv = inverse(product, s=full, axes=positions)

    if mode == "full":
        return conv

    out_shape = a_shape if mode == "same" else tuple(sa - sv + 1 for sa, sv in zip(a_shape, v_shape))
    window = {
        i: slice((size - out) // 2, (size - out) // 2 + out) for i, (size, out) in enumerate(zip(full, out_shape))
    }
    return conv[window]


def _convolve_named(
    fn: str,
    a: NamedArrayLike,
    v: NamedArrayLike,
    mode: ModeStr,
    method: str,
    precision: PrecisionLike,
    preferred_element_type: DTypeLike | None,
    *,
    conjugate_flip: bool,
) -> NamedArray:
    """Shared implementation of `convolve` and `correlate` (``conjugate_flip=True``)."""
    _check_mode(fn, mode)

    a, v = util.ensure_named(fn, a, v)
    a, v = _align_signals(fn, a, v)
    names = _merge_names(fn, a, v)

    kernel = jnp.flip(jnp.conj(v.array)) if conjugate_flip else v.array

    if method == "fft":
        if precision is not None or preferred_element_type is not None:
            raise ValueError(f"{fn}: precision and preferred_element_type are not supported with method='fft'")
        return _fftconvolve_arrays(fn, a.array, kernel, names, mode)

    result = _convolve_direct(a.array, kernel, mode, precision, preferred_element_type)

    return constructors.array(result, tuple(Axis(size, n) for size, n in zip(result.shape, names)))


def convolve(
    a: NamedArrayLike,
    v: NamedArrayLike,
    mode: ModeStr = "full",
    method: str = "auto",
    *,
    precision: PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
) -> NamedArray:
    """Convolve two N-dimensional signals.

    This follows `scipy.signal.convolve`: the inputs must have the same number of dimensions and the axes are
    convolved pairwise by position. Axis names must agree wherever both inputs are named, and the result takes the name
    from whichever input has one. If every axis of both inputs is named and ``v`` has the same names as ``a`` in a
    different order, ``v`` is transposed to match ``a``.

    Args:
        a: The first signal.
        v: The second signal, with ``v.ndim == a.ndim``.
        mode: ``"full"`` for the full convolution, ``"same"`` for the centered part of it with the shape of ``a``, or
            ``"valid"`` for the part that doesn't depend on zero-padding. ``"valid"`` requires one input to be at
            least as large as the other in every dimension.
        method: ``"direct"`` (``"auto"`` also selects this) lowers to `jax.lax.conv_general_dilated`; ``"fft"`` uses
            `fftconvolve`, which doesn't support ``precision`` or ``preferred_element_type``.
        precision: The precision of the direct computation.
        preferred_element_type: The element type used to accumulate and return the result. When given, integer inputs
            are not promoted to floating point.

    Returns:
        The convolution as a `NamedArray`.

    Note:
        For one-dimensional inputs this agrees with `jax.numpy.convolve` except that ``mode="same"`` always has the
        size of ``a``, where NumPy returns the size of the larger input.
    """
    return _convolve_named("convolve", a, v, mode, method, precision, preferred_element_type, conjugate_flip=False)


def correlate(
    a: NamedArrayLike,
    v: NamedArrayLike,
    mode: ModeStr = "valid",
    method: str = "auto",
    *,
    precision: PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
) -> NamedArray:
    """Cross-correlate two N-dimensional signals.

    Equivalent to ``convolve(a, flip(conj(v)), ...)``: in one dimension, ``c[k] = sum_n a[n + k] * conj(v[n])``. The
    pairing of axes and the handling of names are as for `convolve`.

    Args:
        a: The first signal.
        v: The second signal, with ``v.ndim == a.ndim``.
        mode: ``"full"``, ``"same"`` or ``"valid"``, as for `convolve`.
        method: ``"direct"`` (also ``"auto"``) or ``"fft"``, as for `convolve`.
        precision: The precision of the direct computation.
        preferred_element_type: The element type used to accumulate and return the result.

    Returns:
        The cross-correlation as a `NamedArray`.
    """
    return _convolve_named("correlate", a, v, mode, method, precision, preferred_element_type, conjugate_flip=True)


def fftconvolve(a: NamedArrayLike, v: NamedArrayLike, mode: ModeStr = "full") -> NamedArray:
    """Convolve two N-dimensional signals with the FFT.

    The inputs are paired and named as in `convolve`, and all axes are convolved. To convolve only some axes, map over
    the others. Real inputs are transformed with `rfftn` / `irfftn` and complex inputs with `fftn` / `ifftn`.

    Args:
        a: The first signal.
        v: The second signal, with ``v.ndim == a.ndim``.
        mode: ``"full"``, ``"same"`` or ``"valid"``, as for `convolve`.

    Returns:
        The convolution as a `NamedArray`.
    """
    a, v = util.ensure_named("fftconvolve", a, v)
    a, v = _align_signals("fftconvolve", a, v)
    names = _merge_names("fftconvolve", a, v)

    return _fftconvolve_arrays("fftconvolve", a.array, v.array, names, mode)


def detrend(
    data: NamedArrayLike,
    axis: AxisSelector = -1,
    type: str = "linear",
    bp: int | tuple[int, ...] = 0,
) -> NamedArray:
    """Remove a linear or constant trend along an axis.

    Args:
        data: The signal.
        axis: The axis to detrend.
        type: ``"linear"`` subtracts a least-squares line, ``"constant"`` subtracts the mean.
        bp: Breakpoints (positions along ``axis``) at which a separate line is fitted to each piece.

    Returns:
        The detrended signal, with the axes of ``data``.
    """
    named = util.ensure_named("detrend", data)
    (idx,) = axis_indices(named.axes, axis)
    return constructors.array(jsignal.detrend(named.array, axis=idx, type=type, bp=bp), named.axes)


# Spectral analysis
#
# In the signal's own units the transforms replace ``axis`` by a frequency axis (in place) and, for `stft`, append a
# segment axis. The new axes are anonymous unless named through ``freq_axis`` / ``time_axis``.
#
# The estimators are built from the named `fft` transforms: the signal is cut into overlapping segments by gathering
# with a (segment, sample) index, the samples of each segment are windowed, detrended and transformed along their own
# axis, and the result is averaged (`csd`, `welch`) or kept (`stft`) over the segment axis. `istft` is the transpose:
# an inverse transform of each segment followed by a scatter-add of the overlapping segments. While they are being
# processed the segment, sample and frequency axes carry private names that cannot collide with the caller's.

_BOUNDARIES = (None, "even", "odd", "constant", "zeros")


def _fresh_name(taken: set[str], base: str) -> str:
    name = base
    while name in taken:
        name = "_" + name
    return name


def _renamed(a: NamedArray, names: tuple[str | None, ...]) -> NamedArray:
    return constructors.array(a.array, tuple(Axis(ax.size, n) for ax, n in zip(a.axes, names)))


def _window_values(
    fn: str, window: Any, nperseg: int | None, input_length: int | None, dtype: DTypeLike
) -> tuple[Any, int]:
    """The window as an array, and the segment length.

    A window given by name or as a ``(name, *parameters)`` tuple is generated at length ``nperseg`` (256 by default,
    and at most the length of the signal). The default ``"hann"`` is computed directly; other names need `scipy`.
    A window given as an array fixes the segment length.
    """
    if isinstance(window, (str, tuple)):
        n = 256 if nperseg is None else nperseg
        if input_length is not None and n > input_length:
            warnings.warn(f"nperseg={n} is greater than {input_length=}, using nperseg={input_length}")
            n = input_length
        if window == "hann":
            values = jnp.ones(1) if n == 1 else lax.sinpi(jnp.linspace(0, 1, n, endpoint=False)) ** 2
        else:
            try:
                from scipy.signal import get_window
            except ImportError as err:
                raise ImportError(f"{fn}: scipy must be available to use {window=}") from err
            values = get_window(window, n)
        return jnp.asarray(values, dtype=dtype), n

    values = jnp.asarray(window.array if isinstance(window, NamedArray) else window, dtype=dtype)
    if values.ndim != 1:
        raise ValueError(f"{fn}: window must be 1-D")
    if input_length is not None and input_length < values.size:
        raise ValueError(f"{fn}: window is longer than input signal")
    n = values.size if nperseg is None else nperseg
    if n != values.size:
        raise ValueError(f"{fn}: value specified for nperseg is different from length of window")
    return values, n


def _segment_index(n_samples: int, nperseg: int, nstep: int, segment: str, sample: str) -> NamedArray:
    """The positions, along a signal of ``n_samples``, of the samples of each segment."""
    n_segments = (n_samples - nperseg) // nstep + 1
    positions = jnp.arange(n_segments)[:, None] * nstep + jnp.arange(nperseg)[None, :]
    return constructors.array(positions, (Axis(n_segments, segment), Axis(nperseg, sample)))


def _odd_extend(fn: str, a: NamedArray, idx: int, n: int) -> NamedArray:
    """Extend ``a`` at both ends of axis ``idx`` by ``n`` points, by odd (point) reflection about the end points."""
    size = a.axes[idx].size
    if n < 1:
        return a
    if n > size - 1:
        raise ValueError(f"{fn}: the extension length n ({n}) is too big; it must not exceed {size - 1}")
    left_end = a[{idx: slice(0, 1)}]
    left_ext = operations.flip(a[{idx: slice(1, n + 1)}], idx)
    right_end = a[{idx: slice(size - 1, size)}]
    right_ext = operations.flip(a[{idx: slice(size - n - 1, size - 1)}], idx)
    return operations.concatenate([2 * left_end - left_ext, a, 2 * right_end - right_ext], axis=idx)


def _extend(fn: str, a: NamedArray, idx: int, n: int, boundary: str | None) -> NamedArray:
    if boundary is None:
        return a
    if boundary == "odd":
        return _odd_extend(fn, a, idx, n)
    mode, kwargs = {
        "even": ("reflect", {}),
        "constant": ("edge", {}),
        "zeros": ("constant", {"constant_values": 0.0}),
    }[boundary]
    return operations.pad(a, {idx: (n, n)}, mode=mode, **kwargs)


def _median_bias(n: int) -> Any:
    """The bias of the median of ``n`` periodograms relative to their mean (Allen et al., gr-qc/0509116)."""
    ii_2 = jnp.arange(2.0, n, 2)
    return 1 + jnp.sum(1.0 / (ii_2 + 1) - 1.0 / ii_2)


class _Spectrum(NamedTuple):
    freqs: NamedArray
    times: Any
    # The axes of the signal, with the signal axis replaced by the segment axis (named `segment`) and then the
    # frequency axis.
    spectrum: NamedArray
    segment: str


def _spectral_helper(
    fn: str,
    x: NamedArrayLike,
    y: NamedArrayLike | None,
    *,
    fs: NamedArrayLike,
    window: Any,
    nperseg: int | None,
    noverlap: int | None,
    nfft: int | None,
    detrend_type: str | bool,
    return_onesided: bool,
    scaling: str,
    axis: AxisSelector,
    mode: str,
    boundary: str | None,
    padded: bool,
    freq_axis: AxisLike | None,
) -> _Spectrum:
    """Windowed, segmented spectra of one signal (``y=None``) or of a pair, as used by `csd` and `stft`."""
    if boundary not in _BOUNDARIES:
        raise ValueError(f"{fn}: unknown boundary option {boundary!r}, must be one of {list(_BOUNDARIES)}")
    if scaling not in ("density", "spectrum"):
        raise ValueError(f"{fn}: unknown scaling {scaling!r}, must be one of ['density', 'spectrum']")
    if isinstance(detrend_type, str):
        if detrend_type not in ("constant", "linear"):
            raise ValueError(f"{fn}: trend type must be 'linear' or 'constant', got {detrend_type!r}")
    elif detrend_type:
        raise ValueError(f"{fn}: unsupported detrend type {detrend_type!r}")

    if y is None:
        x = util.ensure_named(fn, x)
    else:
        x, y = util.ensure_named(fn, x, y)

    (idx,) = axis_indices(x.axes, axis)
    names = axis_names(x.axes)
    if y is None:
        (x,) = util.promote_dtypes_inexact(x)
    else:
        y = util.ensure_named(fn, y)
        x, y = _align_signals(fn, x, y)
        names = _merge_names(fn, x, y)
        x, y = util.promote_dtypes_inexact(x, y)
        y = _renamed(y, names)
    x = _renamed(x, names)

    fs_value = util.ensure_scalar(fn, fs)
    result_dtype = jnp.result_type(x.array.dtype, jnp.complex64)
    freq_dtype = jnp.finfo(result_dtype).dtype

    if nperseg is not None and nperseg < 1:
        raise ValueError(f"{fn}: nperseg must be a positive integer")
    win, nperseg_i = _window_values(fn, window, nperseg, x.axes[idx].size, x.array.dtype)
    noverlap_i = nperseg_i // 2 if noverlap is None else noverlap
    nfft_i = nperseg_i if nfft is None else nfft
    if nfft_i < nperseg_i:
        raise ValueError(f"{fn}: nfft must be greater than or equal to nperseg")
    if noverlap_i >= nperseg_i:
        raise ValueError(f"{fn}: noverlap must be less than nperseg")
    nstep = nperseg_i - noverlap_i

    taken = {n for n in names if n is not None}
    segment = _fresh_name(taken, "_segment")
    sample = _fresh_name(taken, "_sample")
    frequency = _fresh_name(taken, "_frequency")
    window_axis = constructors.array(win, (Axis(nperseg_i, sample),))

    # Make the signals the same length, extend them at the ends and pad them to a whole number of segments.
    if y is not None:
        missing = x.axes[idx].size - y.axes[idx].size
        if missing > 0:
            y = operations.pad(y, {idx: (0, missing)})
        elif missing < 0:
            x = operations.pad(x, {idx: (0, -missing)})
    x = _extend(fn, x, idx, nperseg_i // 2, boundary)
    if y is not None:
        y = _extend(fn, y, idx, nperseg_i // 2, boundary)
    if padded:
        extra = (-(x.axes[idx].size - nperseg_i) % nstep) % nperseg_i
        if extra:
            x = operations.pad(x, {idx: (0, extra)})
            if y is not None:
                y = operations.pad(y, {idx: (0, extra)})
    n_samples = x.axes[idx].size

    if scaling == "density":
        scale = 1.0 / (fs_value * reductions.sum(window_axis * window_axis))
    else:
        scale = 1.0 / reductions.sum(window_axis) ** 2
    if mode == "stft":
        scale = ufuncs.sqrt(scale)

    onesided = return_onesided
    if return_onesided and (operations.iscomplexobj(x) or (y is not None and operations.iscomplexobj(y))):
        warnings.warn("Input data is complex, switching to return_onesided=False")
        onesided = False

    index = _segment_index(n_samples, nperseg_i, nstep, segment, sample)

    def transform(a: NamedArray) -> NamedArray:
        frames = indexing.take(a, idx, index)
        if isinstance(detrend_type, str):
            frames = detrend(frames, axis=sample, type=detrend_type)
        frames = frames * window_axis
        if onesided:
            return fft.rfft(ufuncs.real(frames), n=nfft_i, axis=sample, out_axis=frequency)
        return fft.fft(frames, n=nfft_i, axis=sample, out_axis=frequency)

    spectrum = transform(x)
    if y is not None:
        spectrum = ufuncs.conj(spectrum) * transform(y)
    elif mode == "psd":
        spectrum = ufuncs.conj(spectrum) * spectrum
    spectrum = spectrum * scale

    n_freqs = nfft_i // 2 + 1 if onesided else nfft_i
    if onesided and mode == "psd":
        # Fold the negative frequencies onto the positive ones; the zero and (for even `nfft`) Nyquist bins have no
        # partner.
        end = None if nfft_i % 2 else -1
        weights = jnp.ones(n_freqs, dtype=freq_dtype).at[1:end].set(2)
        spectrum = spectrum * constructors.array(weights, (Axis(n_freqs, frequency),))

    spectrum = operations.astype(spectrum, result_dtype)
    if y is None and mode != "stft":
        # All imaginary parts are zero anyway.
        spectrum = ufuncs.real(spectrum)

    freq = util.resolve_new_axis(freq_axis, n_freqs, fn, "freq_axis")
    spectrum = constructors.array(spectrum.array, replace_axes(spectrum.axes, frequency, freq))
    spacing = constructors.array(1.0 / fs_value.array, ())
    freqs = (fft.rfftfreq if onesided else fft.fftfreq)(Axis(nfft_i), spacing, dtype=freq_dtype, out_axis=freq)

    times = jnp.arange(nperseg_i / 2, n_samples - nperseg_i / 2 + 1, nstep, dtype=freq_dtype) / fs_value.array
    if boundary is not None:
        times = times - (nperseg_i / 2) / fs_value.array
    return _Spectrum(freqs, times, spectrum, segment)


def csd(
    x: NamedArrayLike,
    y: NamedArrayLike | None = None,
    fs: NamedArrayLike = 1.0,
    window: str | tuple | NamedArrayLike = "hann",
    nperseg: int | None = None,
    noverlap: int | None = None,
    nfft: int | None = None,
    detrend: str | bool = "constant",
    return_onesided: bool = True,
    scaling: str = "density",
    axis: AxisSelector = -1,
    average: str = "mean",
    *,
    freq_axis: AxisLike | None = None,
) -> tuple[NamedArray, NamedArray]:
    """Estimate the cross power spectral density with Welch's method.

    The signal is cut into overlapping segments, each is detrended, windowed and transformed with `fft` / `rfft`, and
    the cross periodograms are averaged.

    Args:
        x: The first signal.
        y: The second signal. If ``None``, the power spectral density of ``x`` is computed. ``x`` and ``y`` are paired
            as in `convolve`, except that axes of size one broadcast.
        fs: The sampling frequency.
        window: A window name, a ``(name, *parameters)`` tuple, or a window array of length ``nperseg``. Names other
            than ``"hann"`` need `scipy`.
        nperseg: The length of each segment.
        noverlap: The number of points shared by adjacent segments.
        nfft: The FFT length.
        detrend: How each segment is detrended (``"constant"``, ``"linear"`` or ``False``).
        return_onesided: Return only the non-negative frequencies of a real signal.
        scaling: ``"density"`` or ``"spectrum"``.
        axis: The axis of the signal along which to compute the spectrum.
        average: ``"mean"`` or ``"median"``, how the segments are averaged.
        freq_axis: The name of the output frequency axis, or an `Axis` of the right size.

    Returns:
        The frequencies, on the frequency axis, and the cross spectral density, which has the axes of ``x`` with
        ``axis`` replaced by the frequency axis.
    """
    if average not in ("mean", "median"):
        raise ValueError(f'csd: average must be "median" or "mean", got {average!r}')

    out = _spectral_helper(
        "csd",
        x,
        y,
        fs=fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=detrend,  # pyrefly: ignore[bad-argument-type]  # ty: ignore[invalid-argument-type]
        return_onesided=return_onesided,
        scaling=scaling,
        axis=axis,
        mode="psd",
        boundary=None,
        padded=False,
        freq_axis=freq_axis,
    )
    spectrum = out.spectrum

    if average == "mean":
        spectrum = reductions.mean(spectrum, axis=out.segment)
    else:
        bias = _median_bias(spectrum.axes[axis_indices(spectrum.axes, out.segment)[0]].size)
        if operations.iscomplexobj(spectrum):
            real = reductions.median(ufuncs.real(spectrum), axis=out.segment)
            imag = reductions.median(ufuncs.imag(spectrum), axis=out.segment)
            spectrum = real + 1j * imag
        else:
            spectrum = reductions.median(spectrum, axis=out.segment)
        spectrum = spectrum / constructors.array(bias.astype(spectrum.array.dtype), ())
    return out.freqs, spectrum


def welch(
    x: NamedArrayLike,
    fs: NamedArrayLike = 1.0,
    window: str | tuple | NamedArrayLike = "hann",
    nperseg: int | None = None,
    noverlap: int | None = None,
    nfft: int | None = None,
    detrend: str | bool = "constant",
    return_onesided: bool = True,
    scaling: str = "density",
    axis: AxisSelector = -1,
    average: str = "mean",
    *,
    freq_axis: AxisLike | None = None,
) -> tuple[NamedArray, NamedArray]:
    """Estimate the power spectral density with Welch's method.

    The arguments are those of `csd`.

    Returns:
        The frequencies, on the frequency axis, and the power spectral density, which has the axes of ``x`` with
        ``axis`` replaced by the frequency axis.
    """
    return csd(
        x,
        None,
        fs=fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=detrend,  # pyrefly: ignore[bad-argument-type]  # ty: ignore[invalid-argument-type]
        return_onesided=return_onesided,
        scaling=scaling,
        axis=axis,
        average=average,
        freq_axis=freq_axis,
    )


def stft(
    x: NamedArrayLike,
    fs: NamedArrayLike = 1.0,
    window: str | tuple | NamedArrayLike = "hann",
    nperseg: int = 256,
    noverlap: int | None = None,
    nfft: int | None = None,
    detrend: str | bool = False,
    return_onesided: bool = True,
    boundary: str | None = "zeros",
    padded: bool = True,
    axis: AxisSelector = -1,
    *,
    freq_axis: AxisLike | None = None,
    time_axis: AxisLike | None = None,
) -> tuple[NamedArray, NamedArray, NamedArray]:
    """Compute the short-time Fourier transform.

    Args:
        x: The signal.
        fs: The sampling frequency.
        window: A window name, a ``(name, *parameters)`` tuple, or a window array of length ``nperseg``. Names other
            than ``"hann"`` need `scipy`.
        nperseg: The length of each segment.
        noverlap: The number of points shared by adjacent segments.
        nfft: The FFT length.
        detrend: How each segment is detrended (``"constant"``, ``"linear"`` or ``False``).
        return_onesided: Return only the non-negative frequencies of a real signal.
        boundary: How the signal is extended at both ends (``"zeros"``, ``"even"``, ``"odd"``, ``"constant"``) or
            ``None`` for no extension.
        padded: Zero-pad the signal so that it fits a whole number of segments.
        axis: The axis of the signal along which to transform.
        freq_axis: The name of the output frequency axis, or an `Axis` of the right size.
        time_axis: The name of the output segment axis, or an `Axis` of the right size. Defaults to the name of
            ``axis``.

    Returns:
        The frequencies, the segment times and the transform. The transform has the axes of ``x`` with ``axis``
        replaced by the frequency axis, followed by the segment axis.
    """
    x = util.ensure_named("stft", x)
    (idx,) = axis_indices(x.axes, axis)

    out = _spectral_helper(
        "stft",
        x,
        None,
        fs=fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=detrend,  # ty: ignore[invalid-argument-type]
        return_onesided=return_onesided,
        scaling="spectrum",
        axis=idx,
        mode="stft",
        boundary=boundary,
        padded=padded,
        freq_axis=freq_axis,
    )

    spectrum = operations.moveaxis(out.spectrum, out.segment, -1)
    segments = util.resolve_new_axis(
        time_axis if time_axis is not None else x.axes[idx].name, spectrum.axes[-1].size, "stft", "time_axis"
    )
    axes = spectrum.axes[:-1] + (segments,)
    check_unique_axis_names(axes)
    return out.freqs, constructors.array(out.times, (segments,)), constructors.array(spectrum.array, axes)


# TODO: remove ignore when NamedIndexUpdateHelper is fixed
def istft(
    Zxx: NamedArrayLike,
    fs: NamedArrayLike = 1.0,
    window: str | tuple | NamedArrayLike = "hann",
    nperseg: int | None = None,
    noverlap: int | None = None,
    nfft: int | None = None,
    input_onesided: bool = True,
    boundary: bool = True,
    time_axis: AxisSelector = -1,
    freq_axis: AxisSelector = -2,
) -> tuple[NamedArray, NamedArray]:
    """Invert a short-time Fourier transform.

    Each segment is inverse transformed with `ifft` / `irfft`, windowed, and the overlapping segments are added and
    divided by the sum of the squared windows.

    Args:
        Zxx: The transform, such as that returned by `stft`.
        fs: The sampling frequency.
        window: A window name, a ``(name, *parameters)`` tuple, or a window array of length ``nperseg``. Names other
            than ``"hann"`` need `scipy`.
        nperseg: The length of each segment.
        noverlap: The number of points shared by adjacent segments.
        nfft: The FFT length.
        input_onesided: Whether ``Zxx`` holds only the non-negative frequencies.
        boundary: Whether the signal was extended at both ends when transformed.
        time_axis: The segment axis of ``Zxx``.
        freq_axis: The frequency axis of ``Zxx``.

    Returns:
        The times and the reconstructed signal. The signal has the axes of ``Zxx`` without the frequency axis, and the
        segment axis, in its position and with its name, now holds the time samples.
    """
    Zxx = util.ensure_named("istft", Zxx)
    if Zxx.ndim < 2:
        raise ValueError("istft: input stft must be at least 2d")
    (t_idx,) = axis_indices(Zxx.axes, time_axis)
    (f_idx,) = axis_indices(Zxx.axes, freq_axis)
    if t_idx == f_idx:
        raise ValueError("istft: time_axis and freq_axis must differ")

    n_freqs = Zxx.axes[f_idx].size
    n_segments = Zxx.axes[t_idx].size
    n_default = 2 * (n_freqs - 1) if input_onesided else n_freqs
    nperseg_i = nperseg or n_default
    if nperseg_i < 1:
        raise ValueError("istft: nperseg must be a positive integer")
    if nfft is None:
        nfft_i = n_default
        if input_onesided and nperseg_i == n_default + 1:
            nfft_i += 1  # Odd nperseg, no FFT padding
    else:
        nfft_i = nfft
    if nfft_i < nperseg_i:
        raise ValueError(f"istft: FFT length ({nfft_i}) must be at least nperseg ({nperseg_i})")
    noverlap_i = nperseg_i // 2 if noverlap is None else noverlap
    if noverlap_i >= nperseg_i:
        raise ValueError("istft: noverlap must be less than nperseg")
    nstep = nperseg_i - noverlap_i

    kept = tuple(ax for i, ax in enumerate(Zxx.axes) if i != f_idx)
    out_idx = t_idx - 1 if f_idx < t_idx else t_idx

    # Give the segment and sample axes private names and put them last: (..., segment, sample).
    taken = {n for n in axis_names(Zxx.axes) if n is not None}
    segment = _fresh_name(taken, "_segment")
    sample = _fresh_name(taken, "_sample")
    position = _fresh_name(taken, "_position")
    Zxx = operations.astype(Zxx, jnp.result_type(Zxx.array.dtype, jnp.complex64))
    Zxx = operations.rename(operations.rename(Zxx, t_idx, segment), f_idx, sample)
    Zxx = operations.moveaxis(Zxx, (segment, sample), (-2, -1))

    inverse = fft.irfft if input_onesided else fft.ifft
    frames = inverse(Zxx, n=nfft_i, axis=sample)[{sample: slice(0, nperseg_i)}]

    win, _ = _window_values("istft", window, nperseg_i, None, frames.array.dtype)
    window_axis = constructors.array(win, (Axis(nperseg_i, sample),))
    # The `scaling='spectrum'` of `stft` divides by `sum(win)`, which is undone here.
    frames = frames * constructors.array(jnp.sum(win), ()) * window_axis

    # Overlap-add the segments, and the squared windows to normalize them.
    length = nstep * (n_segments - 1) + nperseg_i
    index = _segment_index(length, nperseg_i, nstep, segment, sample)
    outer = frames.axes[:-2]
    reconstructed = (
        creation.zeros((*outer, Axis(length, position)), dtype=frames.array.dtype).at[{position: index}].add(frames)  # ty: ignore[invalid-argument-type]
    )
    squares = operations.broadcast_to(window_axis * window_axis, index.axes)
    norm = creation.zeros((Axis(length, position),), dtype=win.dtype).at[{position: index}].add(squares)  # ty: ignore[invalid-argument-type]

    if boundary:
        trim = {position: slice(nperseg_i // 2, length - nperseg_i // 2)}
        reconstructed, norm = reconstructed[trim], norm[trim]
    reconstructed = reconstructed / operations.where(norm > 1e-10, norm, 1.0)

    # Put the time axis back in the position of the segment axis.
    reconstructed = operations.moveaxis(reconstructed, position, out_idx)
    time = Axis(reconstructed.axes[out_idx].size, kept[out_idx].name)
    axes = kept[:out_idx] + (time,) + kept[out_idx + 1 :]
    fs_value = util.ensure_scalar("istft", fs)
    times = jnp.arange(time.size, dtype=jnp.finfo(reconstructed.array.dtype).dtype) / fs_value.array
    return constructors.array(times, (time,)), constructors.array(reconstructed.array, axes)


# Window functions


def bartlett(M: Axis) -> NamedArray:
    """Return the Bartlett window of length ``M.size`` on axis ``M``.

    Args:
        M: The axis of the window.

    Returns:
        A `NamedArray` of length ``M.size`` on axis ``M``.
    """
    return constructors.array(jnp.bartlett(M.size), M)


def blackman(M: Axis) -> NamedArray:
    """Return the Blackman window of length ``M.size`` on axis ``M``.

    Args:
        M: The axis of the window.

    Returns:
        A `NamedArray` of length ``M.size`` on axis ``M``.
    """
    return constructors.array(jnp.blackman(M.size), M)


def hanning(M: Axis) -> NamedArray:
    """Return the Hann window of length ``M.size`` on axis ``M``.

    Args:
        M: The axis of the window.

    Returns:
        A `NamedArray` of length ``M.size`` on axis ``M``.
    """
    return constructors.array(jnp.hanning(M.size), M)


def hamming(M: Axis) -> NamedArray:
    """Return a Hamming window of size M.

    Args:
        M: The axis of the window.

    Returns:
        An array of size M containing the Hamming window.
    """

    return constructors.array(jnp.hamming(M.size), M)


def kaiser(M: Axis, beta: NamedArrayLike) -> NamedArray:
    """Return the Kaiser window of length ``M.size`` on axis ``M``.

    Args:
        M: The axis of the window.
        beta: The shape parameter of the window.

    Returns:
        A `NamedArray` of length ``M.size`` on axis ``M``.
    """
    beta = util.ensure_named("kaiser", beta)
    return constructors.array(jnp.kaiser(M.size, beta.array), M)
