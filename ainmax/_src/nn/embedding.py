"""Learned and rotary embedding layers for named arrays."""

from collections.abc import Callable, Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from ainmax._src.axis import Axis, AxisSelector
from ainmax._src.axis_util import axis_index
from ainmax._src.feidhm import ensure_named
from ainmax._src.random import normal, PRNGKey
from ainmax._src.typing import NamedArray, NamedArrayLike
from ainmax._src.util import default_floating_dtype
from ainmax.feidhm import array, broadcast_to, dot, linalg, take, transpose, where


def _default_dtype():
    return default_floating_dtype().floating


class Embedding(eqx.Module):
    """A lookup table of `embed_axis`-sized vectors, one per entry of `vocab_axis`.

    Superset of `torch.nn.Embedding` and `eqx.nn.Embedding`: the index array may have *any* named axes (no `vmap` over
    a scalar index needed), the output is `x.axes + (embed_axis,)`, and the PyTorch options `padding_idx`, `max_norm`,
    `norm_type` and `scale_grad_by_freq` are supported. (`sparse` has no JAX equivalent.) Axes are resolved by name, so
    the weight may carry extra leading axes (e.g. a stacked layer axis when scanning over layers).

    Attributes:
        vocab_axis: the axis indexed by the lookup.
        embed_axis: the axis of the embedding vectors.
        weight: the table, with axes `{vocab_axis, embed_axis}` in either order.
        padding_idx: lookups of this index receive no gradient (as in PyTorch), and its row is zero at initialization.
        max_norm: if set, looked-up vectors with `norm_type`-norm above `max_norm` are rescaled to it.
        norm_type: the `p` of the p-norm used by `max_norm`.
        scale_grad_by_freq: scale the gradient of each row by the inverse of its number of occurrences in the *call*.
    """

    vocab_axis: Axis = eqx.field(static=True)
    embed_axis: Axis = eqx.field(static=True)
    weight: NamedArray
    padding_idx: int | None = eqx.field(static=True)
    max_norm: float | None = eqx.field(static=True)
    norm_type: float = eqx.field(static=True)
    scale_grad_by_freq: bool = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey | None,
        vocab_axis: Axis,
        embed_axis: Axis,
        weight: NamedArrayLike | None = None,
        dtype: DTypeLike | None = None,
        *,
        init: Callable[[PRNGKey, tuple[Axis, Axis], DTypeLike], NamedArray] | None = None,
        padding_idx: int | None = None,
        max_norm: float | None = None,
        norm_type: float = 2.0,
        scale_grad_by_freq: bool = False,
    ):
        """
        Args:
            key: PRNG key for the initialization; may be `None` if `weight` is given.
            vocab_axis: named axis whose size is the number of embeddings.
            embed_axis: named axis whose size is the embedding dimension.
            weight: optional pre-existing table with exactly the axes `vocab_axis` and `embed_axis`.
            dtype: weight dtype (default floating dtype if omitted). Casts `weight` if both are given.
            init: `init(key, (vocab_axis, embed_axis), dtype) -> NamedArray`, default standard normal (as PyTorch).
            padding_idx: index (negative counts from the end) that does not receive gradients.
            max_norm: maximum `norm_type`-norm of the returned vectors.
            norm_type: `p` for the `max_norm` p-norm.
            scale_grad_by_freq: see the class docstring.
        """
        name = type(self).__name__
        if vocab_axis.name is None or embed_axis.name is None:
            raise ValueError(f"{name}: vocab_axis and embed_axis must be named, got {vocab_axis}, {embed_axis}")
        if vocab_axis.name == embed_axis.name:
            raise ValueError(f"{name}: vocab_axis and embed_axis need different names, got {vocab_axis.name!r}")
        if max_norm is not None and max_norm <= 0:
            raise ValueError(f"{name}: max_norm must be positive, got {max_norm}")
        if padding_idx is not None:
            if not -vocab_axis.size <= padding_idx < vocab_axis.size:
                raise ValueError(f"{name}: padding_idx {padding_idx} out of range for vocabulary {vocab_axis.size}")
            padding_idx = padding_idx % vocab_axis.size

        if weight is None:
            if key is None:
                raise ValueError(f"{name}: a PRNG `key` is required when `weight` is not given")
            dtype = _default_dtype() if dtype is None else dtype
            weight = (init or _normal_init)(key, (vocab_axis, embed_axis), dtype)
            if padding_idx is not None:
                weight = weight.at[{vocab_axis.name: padding_idx}].set(0)
        else:
            weight = ensure_named(name, weight)
            expected, actual = {vocab_axis, embed_axis}, set(weight.axes)
            if actual != expected or len(weight.axes) != 2:
                raise ValueError(
                    f"{name} expected axes {sorted(expected, key=str)}, got {sorted(actual, key=str)}; "
                    f"missing={sorted(expected - actual, key=str)}, extra={sorted(actual - expected, key=str)}"
                )
            if dtype is not None:
                weight = weight.astype(dtype)

        self.vocab_axis = vocab_axis
        self.embed_axis = embed_axis
        self.weight = weight
        self.padding_idx = padding_idx
        self.max_norm = None if max_norm is None else float(max_norm)
        self.norm_type = float(norm_type)
        self.scale_grad_by_freq = scale_grad_by_freq

    def __call__(self, x: NamedArrayLike, *, mode: str | None = None) -> NamedArray:
        """Look up the embeddings of integer indices `x` (any axes, including none).

        Args:
            x: integer indices into `vocab_axis`.
            mode: out-of-range handling, as in `jnp.take` (`None`/`"fill"` gives NaN rows, `"clip"` clamps). JAX
                cannot raise on traced out-of-range indices as PyTorch does.

        Returns:
            Array with the axes of `x` followed by `embed_axis`.
        """
        x = ensure_named(type(self).__name__, x)
        if not jnp.issubdtype(x.dtype, jnp.integer):
            raise TypeError(f"{type(self).__name__} requires integer indices, got dtype {x.dtype}")

        rows = take(self.weight, self.vocab_axis, x, mode=mode)
        embed = self.embed_axis
        if rows.axes[-1] != embed:
            rows = transpose(rows, tuple(ax for ax in rows.axes if ax != embed) + (embed,))

        if self.padding_idx is not None:
            rows = where(x == self.padding_idx, jax.lax.stop_gradient(rows), rows)

        if self.scale_grad_by_freq:
            counts = jnp.zeros(self.vocab_axis.size, jnp.float32).at[x.array.reshape(-1)].add(1.0)
            inv = array(1.0 / jnp.maximum(jnp.take(counts, x.array, mode="clip"), 1.0), x.axes)
            inv = inv.astype(rows.dtype)
            # forward value is unchanged; only the gradient flowing into the table is scaled by `inv`
            rows = rows * inv + jax.lax.stop_gradient(rows * (1 - inv))

        if self.max_norm is not None:
            norm = linalg.vector_norm(rows, embed, ord=self.norm_type)
            scale = where(norm > self.max_norm, self.max_norm / (norm + 1e-7), 1.0)
            # as in PyTorch the renormalization is not differentiated through
            rows = rows * jax.lax.stop_gradient(scale)
        return rows

    def unembed(self, x: NamedArrayLike) -> NamedArray:
        """Project `embed_axis` back onto the vocabulary with the (tied) table: `logits[..., v] = x[..., :] @ W[v]`."""
        x = ensure_named(type(self).__name__, x)
        e = self.embed_axis
        return dot(x, self.weight, (((e,), (e,)), ((), ())))


def _normal_init(key: PRNGKey, axes: tuple[Axis, Axis], dtype: DTypeLike) -> NamedArray:
    return normal(key, axes, dtype)


class RotaryPositionalEmbedding(eqx.Module):
    """Rotary position embedding (RoFormer) applied along a named feature axis.

    Rotates feature pairs by an angle `position * inv_freq[i]`. It generalizes `eqx.nn.RotaryPositionalEmbedding`
    (which is the default configuration of this layer): the input may have any axes, positions can be given
    explicitly (packed sequences, KV-cache decoding) or offset, only the first `rotary_dim` features may be
    rotated, both pairings used in the wild are available, and the usual long-context schemes are expressible.

    Attributes:
        embed_axis: the feature axis that is rotated (resolved by name; its size is validated).
        position_axis: axis of `x` holding the sequence positions when `positions` is not passed to the call.
        theta: base of the geometric frequency schedule, `inv_freq[i] = theta ** (-2i / rotary_dim)`.
        rotary_dim: number of leading features rotated (even, `<= embed_axis.size`); default all of them.
        interleaved: `False` pairs feature `i` with `i + rotary_dim/2` (GPT-NeoX/Llama/HF, equinox); `True` pairs
            `2i` with `2i + 1` (GPT-J, torchtune, original RoFormer).
        linear_scale: positions are divided by this (linear position interpolation).
        ntk_alpha: NTK-aware scaling, `theta -> theta * ntk_alpha ** (d / (d - 2))`.
        inv_freq: explicit `rotary_dim // 2` inverse frequencies, overriding `theta`/`ntk_alpha` (for YaRN, Llama-3,
            LongRoPE, ... schedules computed elsewhere).
        attention_factor: multiplies cos and sin (YaRN's attention temperature `mscale`).
        dtype: precision of the angles (default floating dtype). The result has the dtype of `x`.
    """

    embed_axis: Axis = eqx.field(static=True)
    position_axis: str | None = eqx.field(static=True, default=None)
    theta: float = eqx.field(static=True, default=10_000.0)
    rotary_dim: int | None = eqx.field(static=True, default=None)
    interleaved: bool = eqx.field(static=True, default=False)
    linear_scale: float = eqx.field(static=True, default=1.0)
    ntk_alpha: float = eqx.field(static=True, default=1.0)
    inv_freq: tuple[float, ...] | None = eqx.field(static=True, default=None)
    attention_factor: float = eqx.field(static=True, default=1.0)
    dtype: Any = eqx.field(static=True, default_factory=_default_dtype)

    def __init__(
        self,
        embed_axis: Axis,
        position_axis: AxisSelector | None = None,
        theta: float = 10_000.0,
        rotary_dim: int | None = None,
        interleaved: bool = False,
        linear_scale: float = 1.0,
        ntk_alpha: float = 1.0,
        inv_freq: Sequence[float] | None = None,
        attention_factor: float = 1.0,
        dtype: DTypeLike | None = None,
    ):
        name = type(self).__name__
        if embed_axis.name is None:
            raise ValueError(f"{name}: embed_axis must be named, got {embed_axis}")
        if isinstance(position_axis, Axis):
            position_axis = position_axis.name
        if position_axis is not None and not isinstance(position_axis, str):
            raise TypeError(f"{name}: position_axis must be an axis name, got {position_axis!r}")
        if position_axis == embed_axis.name:
            raise ValueError(f"{name}: position_axis and embed_axis must differ")
        rot = embed_axis.size if rotary_dim is None else rotary_dim
        if rot <= 0 or rot % 2 or rot > embed_axis.size:
            raise ValueError(f"{name}: rotary_dim must be a positive even number <= {embed_axis.size}, got {rot}")
        if theta <= 0 or linear_scale <= 0 or ntk_alpha <= 0:
            raise ValueError(f"{name}: theta, linear_scale and ntk_alpha must be positive")
        if inv_freq is not None:
            inv_freq = tuple(float(f) for f in inv_freq)
            if len(inv_freq) != rot // 2:
                raise ValueError(f"{name}: inv_freq needs rotary_dim // 2 = {rot // 2} entries, got {len(inv_freq)}")

        self.embed_axis = embed_axis
        self.position_axis = position_axis
        self.theta = float(theta)
        self.rotary_dim = rotary_dim
        self.interleaved = interleaved
        self.linear_scale = float(linear_scale)
        self.ntk_alpha = float(ntk_alpha)
        self.inv_freq = inv_freq
        self.attention_factor = float(attention_factor)
        self.dtype = _default_dtype() if dtype is None else dtype

    def _inv_freq(self, rot: int) -> jax.Array:
        if self.inv_freq is not None:
            return jnp.asarray(self.inv_freq, self.dtype)
        theta = self.theta * self.ntk_alpha ** (rot / (rot - 2) if rot > 2 else 1.0)
        return 1.0 / theta ** (jnp.arange(0, rot, 2, dtype=self.dtype) / rot)

    def __call__(self, x: NamedArrayLike, positions: NamedArrayLike | None = None, *, offset: Any = 0) -> NamedArray:
        """Rotate the features of `x` according to token positions.

        Args:
            x: floating array containing `embed_axis` (e.g. queries or keys, with any batch/head axes).
            positions: token positions, with axes that are a subset of the axes of `x` (so they may differ per batch
                element). Defaults to `0, 1, ...` along `position_axis`.
            offset: added to the positions; may be traced (e.g. the current length of a KV cache).

        Returns:
            Array with the axes and dtype of `x`.
        """
        name = type(self).__name__
        x = ensure_named(name, x)
        if not jnp.issubdtype(x.dtype, jnp.floating):
            raise TypeError(f"{name} requires a floating input, got dtype {x.dtype}")
        ei = axis_index(x.axes, self.embed_axis.name)
        if ei is None:
            raise ValueError(f"{name}: embed axis {self.embed_axis.name!r} not found in {x.axes}")
        if x.axes[ei].size != self.embed_axis.size:
            raise ValueError(f"{name}: embed axis has size {x.axes[ei].size}, expected {self.embed_axis.size}")

        if positions is None:
            if self.position_axis is None:
                raise ValueError(f"{name}: pass `positions` or construct with a `position_axis`")
            pi = axis_index(x.axes, self.position_axis)
            if pi is None:
                raise ValueError(f"{name}: position axis {self.position_axis!r} not found in {x.axes}")
            pax = x.axes[pi]
            positions = array(jnp.arange(pax.size), pax)
        else:
            positions = ensure_named(name, positions)
        pos = positions.array.astype(self.dtype) + jnp.asarray(offset, self.dtype)
        pos = pos / self.linear_scale

        size = self.embed_axis.size
        rot = size if self.rotary_dim is None else self.rotary_dim
        half = rot // 2
        used = {ax.name for ax in x.axes}
        fname = "rope_freq"
        while fname in used:
            fname += "_"
        fax = Axis(half, fname)
        others = tuple(ax for i, ax in enumerate(x.axes) if i != ei)
        target = (*others, fax)

        angles = array(pos[..., None] * self._inv_freq(rot), (*positions.axes, fax))
        try:
            cos = broadcast_to(array(jnp.cos(angles.array), angles.axes), target).array * self.attention_factor
            sin = broadcast_to(array(jnp.sin(angles.array), angles.axes), target).array * self.attention_factor
        except ValueError as e:
            raise ValueError(f"{name}: axes of positions {positions.axes} must be a subset of those of x") from e

        compute = jnp.promote_types(x.dtype, self.dtype)
        xt = jnp.moveaxis(x.array, ei, -1).astype(compute)
        xr, rest = xt[..., :rot], xt[..., rot:]
        if self.interleaved:
            x1, x2 = xr[..., 0::2], xr[..., 1::2]
        else:
            x1, x2 = xr[..., :half], xr[..., half:]
        r1 = x1 * cos - x2 * sin
        r2 = x2 * cos + x1 * sin
        if self.interleaved:
            rotated = jnp.stack([r1, r2], axis=-1).reshape(*r1.shape[:-1], rot)
        else:
            rotated = jnp.concatenate([r1, r2], axis=-1)
        out = jnp.moveaxis(jnp.concatenate([rotated, rest], axis=-1), -1, ei)
        return array(out.astype(x.dtype), x.axes)
