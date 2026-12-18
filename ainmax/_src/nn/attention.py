from math import sqrt
from typing import Literal

import equinox as eqx
from jax.typing import DTypeLike

from ainmax._src.axis import Axis, AxisSelector
from ainmax._src.axis_util import axis_index
from ainmax._src.feidhm.operations import rename, transpose
from ainmax._src.feidhm.tensor_contractions import tensordot
from ainmax._src.feidhm.util import ensure_named
from ainmax._src.nn.misc import default_rand_init, dot_product_attention
from ainmax._src.random import PRNGKey, split
from ainmax._src.typing import NamedArray, NamedArrayLike
from ainmax._src.util import default_floating_dtype


_KEY_PREFIX = "_mha_key_"  # private name for the key sequence axis in self-attention


def _feature_axis(fn: str, x: NamedArray, feature: Axis, role: str) -> None:
    i = axis_index(x.axes, feature.name)
    if i is None:
        raise ValueError(f"{fn}: {role} has no feature axis {feature.name!r}, got axes {x.axes}")
    if x.axes[i].size != feature.size:
        size = x.axes[i].size
        raise ValueError(f"{fn}: {role} feature axis {feature.name!r} has size {size}, expected {feature.size}")


class MultiheadAttention(eqx.Module):
    """Multi-head attention with learned query, key, value and output projections.

    `query` is projected from `query_features` to `(head_axis, head_feature_axis)` and `key`/`value` from
    `key_features`/`value_features` to `(key_value_head_axis, head_feature_axis)`; the heads are combined with
    :func:`dot_product_attention` and projected back onto `output_features`. Any axis other than the sequence and
    feature axes is a batch axis, so the module applies to batched inputs without `vmap`.

    With `num_key_value_heads < num_heads` this is grouped-query attention (multi-query attention for 1); the key and
    value heads then live on a separate `"kv_" + head_axis` axis.

    There is no dropout on the attention weights (it is not supported by `jax.nn.dot_product_attention`); apply
    `Dropout` to the output instead.

    Attributes:
        query_proj: weight with axes `(head_axis, head_feature_axis, query_features)`.
        key_proj: weight with axes `(key_value_head_axis, head_feature_axis, key_features)`.
        value_proj: weight with axes `(key_value_head_axis, head_feature_axis, value_features)`.
        output_proj: weight with axes `(output_features, head_axis, head_feature_axis)`.
        query_bias, key_bias, value_bias, output_bias: optional biases over the projection outputs.
    """

    query_features: Axis = eqx.field(static=True)
    key_features: Axis = eqx.field(static=True)
    value_features: Axis = eqx.field(static=True)
    output_features: Axis = eqx.field(static=True)
    head_axis: Axis = eqx.field(static=True)
    key_value_head_axis: Axis = eqx.field(static=True)
    head_feature_axis: Axis = eqx.field(static=True)
    query_proj: NamedArray
    key_proj: NamedArray
    value_proj: NamedArray
    output_proj: NamedArray
    query_bias: NamedArray | None
    key_bias: NamedArray | None
    value_bias: NamedArray | None
    output_bias: NamedArray | None

    def __init__(
        self,
        key: PRNGKey,
        num_heads: int,
        query_features: Axis,
        key_features: Axis | None = None,
        value_features: Axis | None = None,
        output_features: Axis | None = None,
        head_size: int | None = None,
        num_key_value_heads: int | None = None,
        use_query_bias: bool = False,
        use_key_bias: bool = False,
        use_value_bias: bool = False,
        use_output_bias: bool = False,
        head_axis: str = "head",
        head_feature_axis: str = "head_features",
        dtype: DTypeLike | None = None,
    ):
        """Create and initialize a multi-head attention layer.

        Args:
            key: JAX PRNG key used to initialize parameters.
            num_heads: number of query heads.
            query_features: feature axis of the query input.
            key_features: feature axis of the key input; defaults to `query_features`.
            value_features: feature axis of the value input; defaults to `key_features`.
            output_features: feature axis of the output; defaults to `query_features`.
            head_size: size of each head (shared by queries, keys and values); defaults to
                `query_features.size // num_heads`.
            num_key_value_heads: number of key/value heads, dividing `num_heads`; defaults to `num_heads`.
            use_query_bias, use_key_bias, use_value_bias, use_output_bias: whether each projection has a bias.
            head_axis: name of the head axis of the projections.
            head_feature_axis: name of the per-head feature axis of the projections.
            dtype: parameter dtype, defaulting to the configured floating dtype.

        All weights and biases are drawn uniformly from `[-1/sqrt(fan_in), 1/sqrt(fan_in)]`, as in `Linear`.
        """
        fn = type(self).__name__
        key_features = query_features if key_features is None else key_features
        value_features = key_features if value_features is None else value_features
        output_features = query_features if output_features is None else output_features
        num_key_value_heads = num_heads if num_key_value_heads is None else num_key_value_heads
        head_size = query_features.size // num_heads if head_size is None else head_size

        if num_heads < 1 or num_key_value_heads < 1 or num_heads % num_key_value_heads:
            raise ValueError(
                f"{fn}: need num_heads >= 1 divisible by num_key_value_heads >= 1, got {num_heads} and "
                f"{num_key_value_heads}"
            )
        if head_size < 1:
            raise ValueError(f"{fn}: head_size must be positive, got {head_size}")
        features = (query_features, key_features, value_features, output_features)
        if any(ax.name is None for ax in features):
            raise ValueError(f"{fn}: feature axes must be named, got {features}")
        kv_head_name = head_axis if num_key_value_heads == num_heads else f"kv_{head_axis}"
        structural = {head_axis, kv_head_name, head_feature_axis}
        if len({head_axis, head_feature_axis}) != 2 or structural & {ax.name for ax in features}:
            raise ValueError(
                f"{fn}: head axis {head_axis!r}, key/value head axis {kv_head_name!r} and head feature axis "
                f"{head_feature_axis!r} must be distinct and differ from the feature axes {features}"
            )

        dtype = default_floating_dtype().floating if dtype is None else dtype
        self.query_features, self.key_features = query_features, key_features
        self.value_features, self.output_features = value_features, output_features
        self.head_axis = h = Axis(num_heads, head_axis)
        self.key_value_head_axis = kh = Axis(num_key_value_heads, kv_head_name)
        self.head_feature_axis = f = Axis(head_size, head_feature_axis)

        keys = split(key, 8)
        lim_q, lim_k, lim_v = (1 / sqrt(ax.size) for ax in (query_features, key_features, value_features))
        lim_o = 1 / sqrt(num_heads * head_size)
        self.query_proj = default_rand_init(keys[0], (h, f, query_features), dtype, lim_q)
        self.key_proj = default_rand_init(keys[1], (kh, f, key_features), dtype, lim_k)
        self.value_proj = default_rand_init(keys[2], (kh, f, value_features), dtype, lim_v)
        self.output_proj = default_rand_init(keys[3], (output_features, h, f), dtype, lim_o)
        self.query_bias = default_rand_init(keys[4], (h, f), dtype, lim_q) if use_query_bias else None
        self.key_bias = default_rand_init(keys[5], (kh, f), dtype, lim_k) if use_key_bias else None
        self.value_bias = default_rand_init(keys[6], (kh, f), dtype, lim_v) if use_value_bias else None
        self.output_bias = default_rand_init(keys[7], output_features, dtype, lim_o) if use_output_bias else None

    def __call__(
        self,
        query: NamedArrayLike,
        key: NamedArrayLike,
        value: NamedArrayLike,
        mask: NamedArrayLike | None = None,
        bias: NamedArrayLike | None = None,
        *,
        query_axis: AxisSelector,
        key_axis: AxisSelector | None = None,
        scale: float | None = None,
        is_causal: bool = False,
        query_seq_lengths: NamedArrayLike | None = None,
        key_value_seq_lengths: NamedArrayLike | None = None,
        local_window_size: int | tuple[int, int] | None = None,
        implementation: Literal["xla", "cudnn"] | None = None,
    ) -> NamedArray:
        """Attend from `query` to `key`/`value`.

        Args:
            query: array with `query_axis` and `query_features`; every other axis is a batch axis.
            key: array with `key_axis` and `key_features`, plus batch axes.
            value: array with `key_axis` and `value_features`, plus batch axes.
            mask: optional boolean mask (`True` = attend) over any subset of `query_axis`, `key_axis`, the head axis
                and the batch axes; see :func:`dot_product_attention`.
            bias: optional additive logit bias, with the same axis rules as `mask`.
            query_axis: sequence axis of `query`.
            key_axis: sequence axis of `key` and `value`, defaulting to `query_axis`. When both have the same name
                (self-attention) the key sequence axis is renamed internally, so `mask` and `bias` cannot refer to it;
                give `key`/`value` a differently named sequence axis to pass a mask over keys, or use
                `key_value_seq_lengths` for padding.
            scale, is_causal, query_seq_lengths, key_value_seq_lengths, local_window_size, implementation: as in
                :func:`dot_product_attention`.

        Returns:
            An array with the axes of `query`, `query_features` replaced in place by `output_features`.
        """
        fn = type(self).__name__
        query, key, value = ensure_named(fn, query, key, value)
        mask = None if mask is None else ensure_named(fn, mask)
        bias = None if bias is None else ensure_named(fn, bias)
        _feature_axis(fn, query, self.query_features, "query")
        _feature_axis(fn, key, self.key_features, "key")
        _feature_axis(fn, value, self.value_features, "value")

        def seq_name(x: NamedArray, axis: AxisSelector, role: str) -> str:
            i = axis_index(x.axes, axis)
            if i is None:
                raise ValueError(f"{fn}: {role} axis {axis!r} not found in {x.axes}")
            name = x.axes[i].name
            if name is None:
                raise ValueError(f"{fn}: {role} axis must be named, got {x.axes[i]}")
            return name

        q_name = seq_name(query, query_axis, "query")
        k_name = seq_name(key, query_axis if key_axis is None else key_axis, "key")
        seq_name(value, k_name, "value")
        if k_name == q_name:
            for what, extra in (("mask", mask), ("bias", bias)):
                if extra is not None and axis_index(extra.axes, q_name) is not None:
                    raise ValueError(
                        f"{fn}: in self-attention {what} cannot have the shared sequence axis {q_name!r}; give "
                        "key/value a differently named sequence axis and use that name for the key positions"
                    )
            k_name = _KEY_PREFIX + q_name
            key, value = rename(key, q_name, k_name), rename(value, q_name, k_name)

        h, kh, f = self.head_axis, self.key_value_head_axis, self.head_feature_axis
        q = tensordot(query, self.query_proj, self.query_features)
        k = tensordot(key, self.key_proj, self.key_features)
        v = tensordot(value, self.value_proj, self.value_features)
        if self.query_bias is not None:
            q = q + self.query_bias
        if self.key_bias is not None:
            k = k + self.key_bias
        if self.value_bias is not None:
            v = v + self.value_bias

        attended = dot_product_attention(
            q,
            k,
            v,
            bias,
            mask,
            query_axis=q_name,
            key_axis=k_name,
            head_axis=h,
            key_value_head_axis=kh,
            feature_axis=f,
            scale=scale,
            is_causal=is_causal,
            query_seq_lengths=query_seq_lengths,
            key_value_seq_lengths=key_value_seq_lengths,
            local_window_size=local_window_size,
            implementation=implementation,
        )
        out = tensordot(attended, self.output_proj, (h, f))
        if self.output_bias is not None:
            out = out + self.output_bias

        # Put the output features where the query features were.
        q_feat = self.query_features.name
        order = tuple(self.output_features if ax.name == q_feat else ax for ax in query.axes)
        return transpose(out, order)
