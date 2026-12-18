import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, feidhm, nn


KEY = jax.random.key(0)
B, S, E = Axis(2, "batch"), Axis(5, "seq"), Axis(16, "embed")


def _x(key=1, axes=(B, S, E)):
    return feidhm.array(jax.random.normal(jax.random.key(key), tuple(ax.size for ax in axes)), axes)


def _to_equinox(m: nn.MultiheadAttention) -> eqx.nn.MultiheadAttention:
    h, f = m.head_axis.size, m.head_feature_axis.size
    ref = eqx.nn.MultiheadAttention(
        h,
        m.query_features.size,
        use_query_bias=m.query_bias is not None,
        use_output_bias=m.output_bias is not None,
        key=KEY,
    )
    flat = lambda w: w.array.reshape(h * f, -1)
    leaves = (flat(m.query_proj), flat(m.key_proj), flat(m.value_proj), m.output_proj.array.reshape(-1, h * f))
    ref = eqx.tree_at(
        lambda e: (e.query_proj.weight, e.key_proj.weight, e.value_proj.weight, e.output_proj.weight), ref, leaves
    )
    if m.query_bias is not None:
        ref = eqx.tree_at(lambda e: e.query_proj.bias, ref, m.query_bias.array.reshape(-1))
    if m.output_bias is not None:
        ref = eqx.tree_at(lambda e: e.output_proj.bias, ref, m.output_bias.array)
    return ref


@pytest.mark.parametrize("biases", [False, True])
def test_self_attention_matches_equinox(biases):
    m = nn.MultiheadAttention(KEY, 4, E, use_query_bias=biases, use_output_bias=biases)
    x = _x()

    got = m(x, x, x, query_axis="seq")
    want = jax.vmap(lambda a: _to_equinox(m)(a, a, a))(x.array)

    assert got.axes == x.axes
    np.testing.assert_allclose(got.array, want, rtol=1e-5, atol=1e-5)


def test_parameter_axes():
    m = nn.MultiheadAttention(
        KEY, 4, E, key_features=Axis(10, "mem"), output_features=Axis(6, "o"), head_size=8, num_key_value_heads=2
    )
    h, kh, f = Axis(4, "head"), Axis(2, "kv_head"), Axis(8, "head_features")
    assert m.query_proj.axes == (h, f, E)
    assert m.key_proj.axes == (kh, f, Axis(10, "mem"))
    assert m.value_proj.axes == (kh, f, Axis(10, "mem"))
    assert m.output_proj.axes == (Axis(6, "o"), h, f)
    assert m.query_bias is None and m.output_bias is None


def test_cross_attention_with_key_mask_and_grouped_heads_matches_manual_computation():
    T, F = Axis(7, "mem_seq"), Axis(10, "mem")
    m = nn.MultiheadAttention(KEY, 4, E, key_features=F, num_key_value_heads=2, head_size=8)
    q, kv = _x(1), _x(2, (T, B, F))
    mask = feidhm.array(jnp.arange(7) < 5, (T,))

    got = m(q, kv, kv, mask, query_axis="seq", key_axis="mem_seq")

    qp = jnp.einsum("bse,hfe->bshf", q.array, m.query_proj.array)
    kp = jnp.einsum("tbe,kfe->btkf", kv.array, m.key_proj.array)
    vp = jnp.einsum("tbe,kfe->btkf", kv.array, m.value_proj.array)
    kp, vp = jnp.repeat(kp, 2, axis=2), jnp.repeat(vp, 2, axis=2)
    logits = jnp.einsum("bshf,bthf->bhst", qp, kp) / jnp.sqrt(8.0)
    logits = jnp.where(mask.array, logits, -jnp.inf)
    att = jnp.einsum("bhst,bthf->bshf", jax.nn.softmax(logits, -1), vp)
    want = jnp.einsum("bshf,ohf->bso", att, m.output_proj.array)

    assert got.axes == (B, S, E)
    np.testing.assert_allclose(got.array, want, rtol=1e-5, atol=1e-5)


def test_output_features_replace_query_features_in_place():
    m = nn.MultiheadAttention(KEY, 2, E, output_features=Axis(3, "out"))
    x = _x(axes=(E, S, B))
    assert m(x, x, x, query_axis="seq").axes == (Axis(3, "out"), S, B)


def test_causal_attention_ignores_future_positions():
    m = nn.MultiheadAttention(KEY, 2, E)
    x = _x()
    full = m(x, x, x, query_axis="seq", is_causal=True)
    prefix = feidhm.array(x.array[:, :3], (B, Axis(3, "seq"), E))
    head = m(prefix, prefix, prefix, query_axis="seq", is_causal=True)
    np.testing.assert_allclose(full.array[:, :3], head.array, rtol=1e-5, atol=1e-5)


def test_module_is_jittable_and_differentiable():
    m = nn.MultiheadAttention(KEY, 2, E)
    x = _x()
    loss = lambda m: jnp.sum(m(x, x, x, query_axis="seq").array ** 2)
    grads = eqx.filter_jit(eqx.filter_grad(loss))(m)
    assert grads.query_proj.axes == m.query_proj.axes


def test_self_attention_mask_on_shared_sequence_axis_raises():
    m = nn.MultiheadAttention(KEY, 2, E)
    x = _x()
    with pytest.raises(ValueError, match="shared sequence axis 'seq'"):
        m(x, x, x, feidhm.array(jnp.ones(5, bool), (S,)), query_axis="seq")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_heads": 3, "num_key_value_heads": 2}, "divisible"),
        ({"num_heads": 2, "head_axis": "embed"}, "must be distinct"),
        ({"num_heads": 2, "head_size": 0}, "head_size must be positive"),
    ],
)
def test_invalid_configuration_raises(kwargs, match):
    with pytest.raises(ValueError, match=match):
        nn.MultiheadAttention(KEY, query_features=E, **kwargs)


def test_wrong_feature_size_raises():
    m = nn.MultiheadAttention(KEY, 2, E)
    x = _x(axes=(B, S, Axis(8, "embed")))
    with pytest.raises(ValueError, match="has size 8, expected 16"):
        m(x, x, x, query_axis="seq")
