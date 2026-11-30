from collections.abc import Callable, Sequence
from typing import Any, Literal

import jax.numpy as jnp
from jax.typing import DTypeLike

from ainmax._src.axis import Axis, AxisLike, AxisSelection, AxisSelector, AxisSpec
from ainmax._src.axis_util import axis_indices, axis_spec_to_tuple, replace_axes
from ainmax._src.feidhm import constructors, util
from ainmax._src.typing import NamedArray, NamedArrayLike


NormStr = Literal["backward", "ortho", "forward"]

# Naming of transformed axes
#
# A transform replaces each transformed axis in place. By default the replacement keeps the name of the axis it
# replaces, so that ``ifft(fft(x, axis="x"), axis="x")`` round-trips by name and the result still broadcasts against
# ``x``. The size follows the underlying `jax.numpy.fft` function (`n` / `s`, or the half spectrum of the real
# transforms). The ``out_axis`` / ``out_axes`` arguments rename the result, or pass an `Axis` whose size is checked.


def _resolve(fn: str, x: NamedArray, axes: AxisSelection) -> tuple[int, ...]:
    """Positions of ``axes`` in ``x``; each axis may be selected only once."""
    indices = axis_indices(x.axes, axes)
    if len(set(indices)) != len(indices):
        raise ValueError(f"{fn}: axes {axes!r} select the same axis more than once in {x.axes}")
    return indices


def _output_axes(
    fn: str,
    x: NamedArray,
    result: Any,
    indices: tuple[int, ...],
    out_axes: AxisSpec | None,
    param: str,
) -> tuple[Axis, ...]:
    """The axes of ``result``: those of ``x`` with the transformed axes replaced, in place, at their new size."""
    if out_axes is None:
        specs: tuple[AxisLike | None, ...] = tuple(x.axes[i].name for i in indices)
    else:
        # A bare int is not an `AxisSpec`; wrap it so that `resolve_new_axis` reports it clearly.
        specs = (out_axes,) if isinstance(out_axes, int) else axis_spec_to_tuple(out_axes)
        if len(specs) != len(indices):
            raise ValueError(f"{fn}: `{param}` has {len(specs)} entries but {len(indices)} axes are transformed")

    new = tuple(util.resolve_new_axis(spec, result.shape[i], fn, param) for spec, i in zip(specs, indices))
    return replace_axes(x.axes, indices, new)


def _transform(
    fn: str,
    jfn: Callable[..., Any],
    x: NamedArrayLike,
    n: int | None,
    axis: AxisSelector,
    norm: NormStr | None,
    out_axis: AxisLike | None,
) -> NamedArray:
    """Shared implementation of the one-dimensional transforms."""
    x = util.ensure_named(fn, x)
    indices = _resolve(fn, x, axis)
    if len(indices) != 1:
        raise TypeError(f"{fn}: `axis` must select a single axis, got {axis!r}")

    result = jfn(x.array, n=n, axis=indices[0], norm=norm)
    return constructors.array(result, _output_axes(fn, x, result, indices, out_axis, "out_axis"))


def _transform_n(
    fn: str,
    jfn: Callable[..., Any],
    x: NamedArrayLike,
    s: Sequence[int] | None,
    axes: AxisSelection | None,
    norm: NormStr | None,
    out_axes: AxisSpec | None,
    *,
    n_axes: int | None = None,
) -> NamedArray:
    """Shared implementation of the multi-dimensional transforms.

    ``axes=None`` means every axis, or the last ``len(s)`` axes when ``s`` is given, as in `jax.numpy.fft.fftn`.
    ``n_axes`` is the number of axes the transform requires (two for the ``*2`` variants).
    """
    x = util.ensure_named(fn, x)
    if axes is None:
        count = x.ndim if s is None else len(s)
        if count > x.ndim:
            raise ValueError(f"{fn}: `s` has {count} entries but the input has only {x.ndim} axes")
        indices = tuple(range(x.ndim - count, x.ndim))
    else:
        indices = _resolve(fn, x, axes)

    if n_axes is not None and len(indices) != n_axes:
        raise ValueError(f"{fn}: `axes` must select exactly {n_axes} axes, got {axes!r}")

    result = jfn(x.array, s=None if s is None else tuple(s), axes=indices, norm=norm)
    return constructors.array(result, _output_axes(fn, x, result, indices, out_axes, "out_axes"))


def _shift(fn: str, jfn: Callable[..., Any], x: NamedArrayLike, axes: AxisSelection | None) -> NamedArray:
    x = util.ensure_named(fn, x)
    indices = None if axes is None else _resolve(fn, x, axes)
    return constructors.array(jfn(x.array, axes=indices), x.axes)


# One-dimensional transforms


def fft(
    a: NamedArrayLike,
    n: int | None = None,
    axis: AxisSelector = -1,
    norm: NormStr | None = None,
    *,
    out_axis: AxisLike | None = None,
) -> NamedArray:
    """Compute the one-dimensional discrete Fourier transform along an axis.

    Args:
        a: The input.
        n: The length of the transformed axis. The input is cropped or zero-padded to this length. Defaults to the
            size of ``axis``.
        axis: The axis to transform.
        norm: ``"backward"`` (the default) applies no scaling to the forward transform, ``"ortho"`` scales by
            ``1 / sqrt(n)`` in both directions and ``"forward"`` scales the forward transform by ``1 / n``.
        out_axis: The name of the transformed axis, or an `Axis` of the right size. By default the axis keeps its
            name.

    Returns:
        The transform, with the axes of ``a`` and ``axis`` of size ``n``.
    """
    return _transform("fft", jnp.fft.fft, a, n, axis, norm, out_axis)


def ifft(
    a: NamedArrayLike,
    n: int | None = None,
    axis: AxisSelector = -1,
    norm: NormStr | None = None,
    *,
    out_axis: AxisLike | None = None,
) -> NamedArray:
    """Compute the one-dimensional inverse discrete Fourier transform along an axis.

    The arguments are those of `fft`.

    Returns:
        The inverse transform, with the axes of ``a`` and ``axis`` of size ``n``.
    """
    return _transform("ifft", jnp.fft.ifft, a, n, axis, norm, out_axis)


def rfft(
    a: NamedArrayLike,
    n: int | None = None,
    axis: AxisSelector = -1,
    norm: NormStr | None = None,
    *,
    out_axis: AxisLike | None = None,
) -> NamedArray:
    """Compute the one-dimensional discrete Fourier transform of a real input.

    Only the non-negative frequencies are returned, since the rest follow by conjugate symmetry. The arguments are
    those of `fft`.

    Returns:
        The transform, with the axes of ``a`` and ``axis`` of size ``n // 2 + 1``.
    """
    return _transform("rfft", jnp.fft.rfft, a, n, axis, norm, out_axis)


def irfft(
    a: NamedArrayLike,
    n: int | None = None,
    axis: AxisSelector = -1,
    norm: NormStr | None = None,
    *,
    out_axis: AxisLike | None = None,
) -> NamedArray:
    """Invert `rfft`: compute the inverse transform of a half spectrum, giving a real output.

    Args:
        a: The half spectrum.
        n: The length of the output axis. Defaults to ``2 * (m - 1)`` where ``m`` is the size of ``axis``. Pass ``n``
            explicitly to recover an odd length.
        axis: The axis to transform.
        norm: The normalization, as for `fft`.
        out_axis: The name of the transformed axis, or an `Axis` of the right size. By default the axis keeps its
            name.

    Returns:
        The real signal, with the axes of ``a`` and ``axis`` of size ``n``.
    """
    return _transform("irfft", jnp.fft.irfft, a, n, axis, norm, out_axis)


def hfft(
    a: NamedArrayLike,
    n: int | None = None,
    axis: AxisSelector = -1,
    norm: NormStr | None = None,
    *,
    out_axis: AxisLike | None = None,
) -> NamedArray:
    """Compute the transform of a signal with Hermitian symmetry, giving a real spectrum.

    The input is the non-negative-frequency half of a Hermitian signal. The arguments are those of `irfft`.

    Returns:
        The real spectrum, with the axes of ``a`` and ``axis`` of size ``n``.
    """
    return _transform("hfft", jnp.fft.hfft, a, n, axis, norm, out_axis)


def ihfft(
    a: NamedArrayLike,
    n: int | None = None,
    axis: AxisSelector = -1,
    norm: NormStr | None = None,
    *,
    out_axis: AxisLike | None = None,
) -> NamedArray:
    """Invert `hfft`: compute the inverse transform of a real spectrum.

    Only the non-negative-frequency half of the Hermitian result is returned. The arguments are those of `fft`.

    Returns:
        The half signal, with the axes of ``a`` and ``axis`` of size ``n // 2 + 1``.
    """
    return _transform("ihfft", jnp.fft.ihfft, a, n, axis, norm, out_axis)


# Multi-dimensional transforms


def fftn(
    a: NamedArrayLike,
    s: Sequence[int] | None = None,
    axes: AxisSelection | None = None,
    norm: NormStr | None = None,
    *,
    out_axes: AxisSpec | None = None,
) -> NamedArray:
    """Compute the N-dimensional discrete Fourier transform.

    Args:
        a: The input.
        s: The sizes of the transformed axes, one per entry of ``axes``. Each axis is cropped or zero-padded to its
            size. Defaults to the current sizes.
        axes: The axes to transform, in order. ``None`` selects every axis, or the last ``len(s)`` axes if ``s`` is
            given (positionally, as in `jax.numpy.fft.fftn`).
        norm: The normalization, as for `fft`.
        out_axes: The names of the transformed axes, one per entry of ``axes`` (each a name or an `Axis` of the right
            size). By default each axis keeps its name.

    Returns:
        The transform, with the axes of ``a`` and each transformed axis at its new size.
    """
    return _transform_n("fftn", jnp.fft.fftn, a, s, axes, norm, out_axes)


def ifftn(
    a: NamedArrayLike,
    s: Sequence[int] | None = None,
    axes: AxisSelection | None = None,
    norm: NormStr | None = None,
    *,
    out_axes: AxisSpec | None = None,
) -> NamedArray:
    """Compute the N-dimensional inverse discrete Fourier transform.

    The arguments are those of `fftn`.

    Returns:
        The inverse transform, with the axes of ``a`` and each transformed axis at its new size.
    """
    return _transform_n("ifftn", jnp.fft.ifftn, a, s, axes, norm, out_axes)


def rfftn(
    a: NamedArrayLike,
    s: Sequence[int] | None = None,
    axes: AxisSelection | None = None,
    norm: NormStr | None = None,
    *,
    out_axes: AxisSpec | None = None,
) -> NamedArray:
    """Compute the N-dimensional discrete Fourier transform of a real input.

    The last axis in ``axes`` is transformed with `rfft` and so holds only the non-negative frequencies; the others
    are transformed with `fft`. The arguments are those of `fftn`.

    Returns:
        The transform. The last transformed axis has size ``s[-1] // 2 + 1``.
    """
    return _transform_n("rfftn", jnp.fft.rfftn, a, s, axes, norm, out_axes)


def irfftn(
    a: NamedArrayLike,
    s: Sequence[int] | None = None,
    axes: AxisSelection | None = None,
    norm: NormStr | None = None,
    *,
    out_axes: AxisSpec | None = None,
) -> NamedArray:
    """Invert `rfftn`, giving a real output.

    The last axis in ``axes`` is the half-spectrum axis. Its output size defaults to ``2 * (m - 1)`` for input size
    ``m``; pass ``s`` to recover an odd length. The other arguments are those of `fftn`.

    Returns:
        The real signal.
    """
    return _transform_n("irfftn", jnp.fft.irfftn, a, s, axes, norm, out_axes)


def fft2(
    a: NamedArrayLike,
    s: Sequence[int] | None = None,
    axes: AxisSelection = (-2, -1),
    norm: NormStr | None = None,
    *,
    out_axes: AxisSpec | None = None,
) -> NamedArray:
    """Compute the two-dimensional discrete Fourier transform.

    This is `fftn` restricted to exactly two axes, which default to the last two. The arguments are those of `fftn`.

    Returns:
        The transform, with the axes of ``a`` and each transformed axis at its new size.
    """
    return _transform_n("fft2", jnp.fft.fft2, a, s, axes, norm, out_axes, n_axes=2)


def ifft2(
    a: NamedArrayLike,
    s: Sequence[int] | None = None,
    axes: AxisSelection = (-2, -1),
    norm: NormStr | None = None,
    *,
    out_axes: AxisSpec | None = None,
) -> NamedArray:
    """Compute the two-dimensional inverse discrete Fourier transform.

    This is `ifftn` restricted to exactly two axes, which default to the last two. The arguments are those of `fftn`.

    Returns:
        The inverse transform, with the axes of ``a`` and each transformed axis at its new size.
    """
    return _transform_n("ifft2", jnp.fft.ifft2, a, s, axes, norm, out_axes, n_axes=2)


def rfft2(
    a: NamedArrayLike,
    s: Sequence[int] | None = None,
    axes: AxisSelection = (-2, -1),
    norm: NormStr | None = None,
    *,
    out_axes: AxisSpec | None = None,
) -> NamedArray:
    """Compute the two-dimensional discrete Fourier transform of a real input.

    This is `rfftn` restricted to exactly two axes, which default to the last two. The arguments are those of `fftn`.

    Returns:
        The transform. The last transformed axis has size ``s[-1] // 2 + 1``.
    """
    return _transform_n("rfft2", jnp.fft.rfft2, a, s, axes, norm, out_axes, n_axes=2)


def irfft2(
    a: NamedArrayLike,
    s: Sequence[int] | None = None,
    axes: AxisSelection = (-2, -1),
    norm: NormStr | None = None,
    *,
    out_axes: AxisSpec | None = None,
) -> NamedArray:
    """Invert `rfft2`, giving a real output.

    This is `irfftn` restricted to exactly two axes, which default to the last two. The arguments are those of `fftn`.

    Returns:
        The real signal.
    """
    return _transform_n("irfft2", jnp.fft.irfft2, a, s, axes, norm, out_axes, n_axes=2)


# Frequencies and shifts


def _frequency_axis(fn: str, n: Axis, size: int, out_axis: AxisLike | None) -> Axis:
    return util.resolve_new_axis(n.name if out_axis is None else out_axis, size, fn, "out_axis")


def fftfreq(
    n: Axis,
    d: NamedArrayLike = 1.0,
    *,
    dtype: DTypeLike | None = None,
    out_axis: AxisLike | None = None,
) -> NamedArray:
    """Return the frequencies of the discrete Fourier transform of a signal on axis ``n``, in cycles per unit.

    The frequencies are in the order that `fft` produces: zero first, then the positive frequencies, then the
    negative ones.

    Args:
        n: The axis of the signal that is transformed. Its size is the window length.
        d: The sample spacing.
        dtype: The dtype of the result.
        out_axis: The name of the frequency axis, or an `Axis` of size ``n.size``. By default it has the name of
            ``n``, matching the axis that `fft` returns.

    Returns:
        The frequencies, on the frequency axis.
    """
    d = util.ensure_scalar("fftfreq", d)
    axis = _frequency_axis("fftfreq", n, n.size, out_axis)
    return constructors.array(jnp.fft.fftfreq(n.size, d.array, dtype=dtype), axis)


def rfftfreq(
    n: Axis,
    d: NamedArrayLike = 1.0,
    *,
    dtype: DTypeLike | None = None,
    out_axis: AxisLike | None = None,
) -> NamedArray:
    """Return the non-negative frequencies of the discrete Fourier transform of a real signal on axis ``n``.

    Args:
        n: The axis of the signal that is transformed. Its size is the window length.
        d: The sample spacing.
        dtype: The dtype of the result.
        out_axis: The name of the frequency axis, or an `Axis` of size ``n.size // 2 + 1``. By default it has the
            name of ``n``, matching the axis that `rfft` returns.

    Returns:
        The frequencies, on a frequency axis of size ``n.size // 2 + 1``.
    """
    d = util.ensure_scalar("rfftfreq", d)
    axis = _frequency_axis("rfftfreq", n, n.size // 2 + 1, out_axis)
    return constructors.array(jnp.fft.rfftfreq(n.size, d.array, dtype=dtype), axis)


def fftshift(x: NamedArrayLike, axes: AxisSelection | None = None) -> NamedArray:
    """Shift the zero-frequency component to the center of the given axes.

    Args:
        x: The input.
        axes: The axes to shift. Defaults to all axes.

    Returns:
        The shifted array, with the axes of ``x``.
    """
    return _shift("fftshift", jnp.fft.fftshift, x, axes)


def ifftshift(x: NamedArrayLike, axes: AxisSelection | None = None) -> NamedArray:
    """Invert `fftshift`.

    Args:
        x: The input.
        axes: The axes to shift. Defaults to all axes.

    Returns:
        The shifted array, with the axes of ``x``.
    """
    return _shift("ifftshift", jnp.fft.ifftshift, x, axes)
