import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, feidhm, nn
from ainmax._src.nn.misc import inverse_softplus, log1mexp, logmeanexp


def _named(values, *axes):
    return feidhm.array(jnp.asarray(values), axes)


@pytest.mark.parametrize(("name", "reference"), [("softmax", jnn.softmax), ("log_softmax", jnn.log_softmax)])
def test_axiswise_normalizations_match_jax(name, reference):
    axes = (Axis(2, "batch"), Axis(3, "category"))
    x = _named([[1.0, 2.0, 3.0], [-1.0, 0.0, 2.0]], *axes)

    out = getattr(nn, name)(x, "category")

    np.testing.assert_allclose(out.array, reference(x.array, axis=1), rtol=1e-6, atol=1e-6)
    assert out.axes == x.axes


def test_softmax_where_masks_entries_and_keeps_named_axes():
    axes = (Axis(2, "batch"), Axis(3, "category"))
    x = _named([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], *axes)
    mask = _named([[True, False, True], [False, True, True]], *axes)

    out = nn.softmax(x, "category", where=mask)

    np.testing.assert_allclose(out.array, jnn.softmax(x.array, axis=1, where=mask.array), rtol=1e-6, atol=1e-6)
    assert out.axes == x.axes


def test_logsumexp_and_logmeanexp_match_jax_and_preserve_remaining_axes():
    axes = (Axis(2, "batch"), Axis(3, "category"))
    x = _named([[1.0, 2.0, 3.0], [-1.0, 0.0, 2.0]], *axes)

    summed = nn.logsumexp(x, "category")
    averaged = logmeanexp(x, "category", keepdims=True)

    np.testing.assert_allclose(summed.array, jnn.logsumexp(x.array, axis=1), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(averaged.array, jnn.logmeanexp(x.array, axis=1, keepdims=True), rtol=1e-6, atol=1e-6)
    assert summed.axes == (axes[0],)
    assert averaged.axes == (axes[0], axes[1].resize(1))


def test_logsumexp_signed_result_matches_jax():
    x = _named([1.0, 2.0, 3.0], Axis(3, "term"))
    signs = _named([1.0, -2.0, 0.5], Axis(3, "term"))

    logabs, sign = nn.logsumexp(x, "term", b=signs, return_sign=True)
    expected_logabs, expected_sign = jnn.logsumexp(x.array, b=signs.array, return_sign=True)

    np.testing.assert_allclose(logabs.array, expected_logabs)
    np.testing.assert_allclose(sign.array, expected_sign)
    assert logabs.axes == sign.axes == ()


def test_stable_elementwise_log_helpers_match_jax_and_invert_softplus():
    values = _named([-10.0, -1.0, -0.1], Axis(3, "value"))

    np.testing.assert_allclose(log1mexp(values).array, jnn.log1mexp(values.array), rtol=1e-6, atol=1e-6)
    positive = _named([0.01, 1.0, 20.0], Axis(3, "positive"))
    softplus_values = feidhm.array(jnn.softplus(positive.array), positive.axes)
    np.testing.assert_allclose(inverse_softplus(softplus_values).array, positive.array, rtol=1e-5, atol=1e-5)
    with pytest.raises(TypeError, match="complex"):
        inverse_softplus(_named([1 + 1j], Axis(1, "complex_value")))
    with pytest.raises(eqx.EquinoxRuntimeError, match="strictly positive"):
        inverse_softplus(_named([0.0], Axis(1, "nonpositive")))


@pytest.mark.parametrize("algorithm", ["stable", "fast"])
def test_standardize_matches_explicit_statistics(algorithm):
    axes = (Axis(2, "batch"), Axis(4, "feature"))
    x = _named([[1.0, 3.0, 4.0, 8.0], [2.0, 5.0, 6.0, 9.0]], *axes)
    mean = jnp.mean(x.array, axis=1)
    variance = jnp.var(x.array, axis=1)

    out = nn.standardize(x, "feature", algorithm=algorithm)

    expected = (x.array - mean[:, None]) / jnp.sqrt(variance[:, None] + 1e-5)
    np.testing.assert_allclose(out.array, expected, rtol=1e-5, atol=1e-5)
    assert out.axes == x.axes


def test_standardize_uses_mask_for_statistics_and_supports_supplied_statistics():
    axes = (Axis(2, "batch"), Axis(3, "feature"))
    x = _named([[1.0, 2.0, 10.0], [2.0, 4.0, 8.0]], *axes)
    mask = _named([[True, True, False], [True, False, False]], *axes)
    selected_mean = _named([1.5, 2.0], axes[0])
    selected_variance = _named([0.25, 0.0], axes[0])

    masked = nn.standardize(x, "feature", where=mask)
    supplied = nn.standardize(x, "feature", mean=selected_mean, variance=selected_variance, epsilon=0.1)

    expected_mean = jnp.array([1.5, 2.0])[:, None]
    expected_var = jnp.array([0.25, 0.0])[:, None]
    np.testing.assert_allclose(masked.array[:, 0], [(-0.5) / jnp.sqrt(0.25 + 1e-5), 0.0], atol=1e-5)
    np.testing.assert_allclose(supplied.array, (x.array - expected_mean) / jnp.sqrt(expected_var + 0.1))


def test_standardize_rejects_unknown_algorithm():
    x = _named([1.0, 2.0], Axis(2, "feature"))

    with pytest.raises(ValueError, match="unknown"):
        nn.standardize(x, "feature", algorithm="invalid")  # ty: ignore[invalid-argument-type]


def test_one_hot_encodes_named_labels_and_zeroes_out_of_range_values():
    labels = _named([2, 0, 4], Axis(3, "token"))

    out = nn.one_hot(labels, Axis(4, "category"))

    np.testing.assert_array_equal(out.array, jnn.one_hot(labels.array, 4))
    assert out.axes == (labels.axes[0], Axis(4, "category"))


@pytest.mark.parametrize(
    ("labels", "axis", "error"),
    [
        (_named([0, 1], Axis(2, "category")), Axis(3, "category"), "already exists"),
        (_named([0, 1], Axis(2, "token")), Axis(3), "must be named"),
    ],
)
def test_one_hot_rejects_conflicting_or_anonymous_class_axes(labels, axis, error):
    with pytest.raises(ValueError, match=error):
        nn.one_hot(labels, axis)


def test_attention_matches_jax_with_named_sequence_head_and_feature_axes():
    query_axis, key_axis = Axis(2, "query"), Axis(3, "key")
    heads, feature = Axis(2, "head"), Axis(4, "feature")
    q = _named(jnp.arange(16, dtype=jnp.float32).reshape(2, 2, 4) / 10, query_axis, heads, feature)
    k = _named(jnp.arange(24, dtype=jnp.float32).reshape(3, 2, 4) / 10, key_axis, heads, feature)
    v = _named(jnp.arange(24, dtype=jnp.float32).reshape(3, 2, 4), key_axis, heads, feature)

    out = nn.dot_product_attention(
        q,
        k,
        v,
        query_axis="query",
        key_axis="key",
        head_axis="head",
        key_value_head_axis="head",
        feature_axis="feature",
    )
    expected = jnn.dot_product_attention(q.array[None], k.array[None], v.array[None])[0]

    np.testing.assert_allclose(out.array, expected, rtol=1e-5, atol=1e-5)
    assert out.axes == (query_axis, heads, feature)


def test_attention_handles_batch_axes_and_returns_residuals():
    batch, query_axis, key_axis = Axis(2, "batch"), Axis(2, "query"), Axis(3, "key")
    heads, feature = Axis(1, "head"), Axis(2, "feature")
    q = _named(jnp.ones((2, 2, 1, 2), dtype=jnp.float32), batch, query_axis, heads, feature)
    k = _named(jnp.ones((2, 3, 1, 2), dtype=jnp.float32), batch, key_axis, heads, feature)
    v = _named(jnp.arange(12, dtype=jnp.float32).reshape(2, 3, 1, 2), batch, key_axis, heads, feature)

    out, residual = nn.dot_product_attention(
        q,
        k,
        v,
        query_axis="query",
        key_axis="key",
        head_axis="head",
        key_value_head_axis="head",
        feature_axis="feature",
        return_residual=True,
    )

    assert out.axes == (batch, query_axis, heads, feature)
    assert residual.axes == (batch, query_axis, heads)
    assert out.shape == (2, 2, 1, 2)
    assert jnp.isfinite(out.array).all()


def test_attention_supports_grouped_heads_and_named_mask():
    query_axis, key_axis = Axis(2, "query"), Axis(3, "key")
    heads, kv_heads, feature = Axis(2, "head"), Axis(1, "kv_head"), Axis(2, "feature")
    q = _named(jnp.arange(8, dtype=jnp.float32).reshape(2, 2, 2), query_axis, heads, feature)
    k = _named(jnp.arange(6, dtype=jnp.float32).reshape(3, 1, 2), key_axis, kv_heads, feature)
    v = _named(jnp.arange(6, dtype=jnp.float32).reshape(3, 1, 2), key_axis, kv_heads, feature)
    mask = _named([[True, False, True], [False, True, True]], query_axis, key_axis)

    out = nn.dot_product_attention(
        q,
        k,
        v,
        mask=mask,
        query_axis=query_axis,
        key_axis=key_axis,
        head_axis=heads,
        key_value_head_axis=kv_heads,
        feature_axis=feature,
    )
    expected = jnn.dot_product_attention(q.array[None], k.array[None], v.array[None], mask=mask.array[None])[0]

    np.testing.assert_allclose(out.array, expected, rtol=1e-5, atol=1e-5)
    assert out.axes == (query_axis, heads, feature)


def test_attention_rejects_missing_axes():
    q = _named(jnp.ones((2, 1, 2)), Axis(2, "query"), Axis(1, "head"), Axis(2, "feature"))
    k = _named(jnp.ones((3, 1, 2)), Axis(3, "key"), Axis(1, "head"), Axis(2, "feature"))
    v = k

    with pytest.raises(ValueError, match="query_axis"):
        nn.dot_product_attention(
            q,
            k,
            v,
            query_axis="missing",
            key_axis="key",
            head_axis="head",
            key_value_head_axis="head",
            feature_axis="feature",
        )


def test_attention_is_jittable():
    query_axis, key_axis = Axis(2, "query"), Axis(3, "key")
    heads, feature = Axis(1, "head"), Axis(2, "feature")
    q = _named(jnp.ones((2, 1, 2), dtype=jnp.float32), query_axis, heads, feature)
    k = _named(jnp.ones((3, 1, 2), dtype=jnp.float32), key_axis, heads, feature)
    v = _named(jnp.arange(6, dtype=jnp.float32).reshape(3, 1, 2), key_axis, heads, feature)
    fn = lambda q, k, v: nn.dot_product_attention(
        q,
        k,
        v,
        query_axis="query",
        key_axis="key",
        head_axis="head",
        key_value_head_axis="head",
        feature_axis="feature",
    )

    eager, compiled = fn(q, k, v), jax.jit(fn)(q, k, v)

    np.testing.assert_allclose(compiled.array, eager.array, rtol=1e-6, atol=1e-6)
    assert compiled.axes == eager.axes
