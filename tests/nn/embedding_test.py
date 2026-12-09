import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, feidhm, nn
from ainmax._src.nn.embedding import RotaryPositionalEmbedding


def _named(values, *axes):
    return feidhm.array(jnp.asarray(values), axes)


@pytest.fixture
def embedding():
    vocab, embed = Axis(4, "vocab"), Axis(3, "embed")
    weight = _named(jnp.arange(12, dtype=jnp.float32).reshape(4, 3), vocab, embed)
    return nn.Embedding(None, vocab, embed, weight=weight), weight


def test_embedding_gathers_named_indices_and_appends_embedding_axis(embedding):
    layer, weight = embedding
    batch, token = Axis(2, "batch"), Axis(3, "token")
    indices = _named([[3, 0, 2], [1, 2, 0]], batch, token)

    out = layer(indices)

    np.testing.assert_array_equal(out.array, weight.array[indices.array])
    assert out.axes == (batch, token, layer.embed_axis)


def test_embedding_unembed_uses_tied_weight_table(embedding):
    layer, weight = embedding
    token, embed = Axis(2, "token"), layer.embed_axis
    vectors = _named([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]], token, embed)

    logits = layer.unembed(vectors)

    np.testing.assert_allclose(logits.array, vectors.array @ weight.array.T)
    assert logits.axes == (token, layer.vocab_axis)


def test_padding_index_is_zero_at_initialization_and_has_no_gradient():
    vocab, embed = Axis(4, "vocab"), Axis(2, "embed")
    layer = nn.Embedding(jax.random.key(0), vocab, embed, padding_idx=-1)
    indices = _named([3, 1, 3], Axis(3, "token"))

    np.testing.assert_array_equal(layer.weight.array[-1], jnp.zeros(2))
    grads = jax.grad(
        lambda weight: nn.Embedding(
            None,
            vocab,
            embed,
            weight=feidhm.array(weight, layer.weight.axes),
            padding_idx=-1,
        )(indices).array.sum()
    )(layer.weight.array)
    np.testing.assert_array_equal(grads[-1], jnp.zeros(2))


def test_frequency_scaling_keeps_forward_values_but_scales_repeated_row_gradient():
    vocab, embed = Axis(4, "vocab"), Axis(2, "embed")
    weight = _named(jnp.arange(8, dtype=jnp.float32).reshape(4, 2), vocab, embed)
    layer = nn.Embedding(None, vocab, embed, weight=weight, scale_grad_by_freq=True)
    indices = _named([1, 1, 1, 2], Axis(4, "token"))

    out = layer(indices)
    grads = jax.grad(
        lambda table: nn.Embedding(
            None, vocab, embed, weight=feidhm.array(table, weight.axes), scale_grad_by_freq=True
        )(indices).array.sum()
    )(weight.array)

    np.testing.assert_array_equal(out.array, weight.array[indices.array])
    np.testing.assert_array_equal(grads[1], jnp.ones(embed.size))
    np.testing.assert_array_equal(grads[2], jnp.ones(embed.size))


def test_max_norm_clips_only_looked_up_vectors():
    vocab, embed = Axis(3, "vocab"), Axis(2, "embed")
    weight = _named([[3.0, 4.0], [0.0, 2.0], [1.0, 0.0]], vocab, embed)
    layer = nn.Embedding(None, vocab, embed, weight=weight, max_norm=2.0)
    indices = _named([0, 1], Axis(2, "token"))

    out = layer(indices)

    np.testing.assert_allclose(jnp.linalg.norm(out.array, axis=-1), [2.0, 2.0], rtol=1e-6)
    np.testing.assert_array_equal(layer.weight.array, weight.array)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"key": None}, "key"),
        ({"padding_idx": 4}, "out of range"),
        ({"max_norm": 0}, "max_norm"),
    ],
)
def test_embedding_rejects_invalid_initialization(kwargs, error):
    vocab, embed = Axis(4, "vocab"), Axis(2, "embed")
    options = {"key": jax.random.key(1), "vocab_axis": vocab, "embed_axis": embed}
    options.update(kwargs)

    with pytest.raises(ValueError, match=error):
        nn.Embedding(**options)  # ty: ignore[invalid-argument-type]


def test_embedding_rejects_non_integer_indices():
    layer, _ = _embedding_for_error()
    indices = _named([0.0, 1.0], Axis(2, "token"))

    with pytest.raises(TypeError, match="integer"):
        layer(indices)


def _embedding_for_error():
    vocab, embed = Axis(3, "vocab"), Axis(2, "embed")
    weight = _named(jnp.ones((3, 2)), vocab, embed)
    return nn.Embedding(None, vocab, embed, weight=weight), weight


@pytest.mark.parametrize("interleaved", [False, True])
def test_rotary_embedding_and_inverse_preserve_axes_and_values(interleaved):
    position, features = Axis(3, "position"), Axis(6, "feature")
    x = _named(jnp.arange(18, dtype=jnp.float32).reshape(3, 6), position, features)
    positions = _named([0, 2, 5], position)
    rope = RotaryPositionalEmbedding(features, interleaved=interleaved)

    rotated = rope(x, positions)
    recovered = rope(rotated, positions * -1)

    assert rotated.axes == x.axes
    np.testing.assert_allclose(recovered.array, x.array, rtol=1e-6, atol=1e-6)


def test_rotary_embedding_leaves_unrotated_suffix_unchanged():
    position, features = Axis(2, "position"), Axis(6, "feature")
    x = _named(jnp.arange(12, dtype=jnp.float32).reshape(2, 6), position, features)
    rope = RotaryPositionalEmbedding(features, rotary_dim=4)

    out = rope(x, _named([1, 2], position))

    np.testing.assert_array_equal(out.array[:, 4:], x.array[:, 4:])


def test_rotary_embedding_requires_positions_or_a_position_axis():
    features = Axis(4, "feature")
    rope = RotaryPositionalEmbedding(features)
    x = _named(jnp.ones(4), features)

    with pytest.raises(ValueError, match="positions"):
        rope(x)
