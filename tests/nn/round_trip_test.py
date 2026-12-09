import jax
import jax.numpy as jnp
import numpy as np
from ainmax import Axis, feidhm, nn
from ainmax._src.nn.embedding import RotaryPositionalEmbedding


def _named(values, *axes):
    return feidhm.array(jnp.asarray(values), axes)


def test_rotary_embedding_can_be_undone_by_applying_negative_positions():
    batch, time, feature = Axis(2, "batch"), Axis(4, "time"), Axis(8, "feature")
    x = _named(jax.random.normal(jax.random.key(0), (2, 4, 8)), batch, time, feature)
    positions = _named(jnp.arange(time.size), time)
    rope = RotaryPositionalEmbedding(feature, position_axis=time)

    rotated = rope(x, positions, offset=3)
    recovered = rope(rotated, positions * -1, offset=-3)

    np.testing.assert_allclose(recovered.array, x.array, rtol=1e-6, atol=1e-6)
    assert recovered.axes == x.axes


def test_one_hot_round_trip_recovers_in_range_labels():
    token, classes = Axis(5, "token"), Axis(7, "category")
    labels = _named([6, 0, 3, 1, 5], token)

    encoded = nn.one_hot(labels, classes)
    recovered = feidhm.argmax(encoded, "category")

    np.testing.assert_array_equal(recovered.array, labels.array)
    assert recovered.axes == labels.axes


def test_tied_embedding_and_unembedding_match_direct_projection():
    vocab, embed, token = Axis(5, "vocab"), Axis(3, "embed"), Axis(2, "token")
    table = _named(jnp.arange(15, dtype=jnp.float32).reshape(5, 3), vocab, embed)
    layer = nn.Embedding(None, vocab, embed, weight=table)
    indices = _named([1, 4], token)

    looked_up = layer(indices)
    projected = layer.unembed(looked_up)

    np.testing.assert_allclose(projected.array, table.array[indices.array] @ table.array.T)
    assert looked_up.axes == (token, embed)
    assert projected.axes == (token, vocab)


def test_composed_named_linear_layers_match_eager_and_jitted_execution():
    source, hidden, target = Axis(3, "source"), Axis(4, "hidden"), Axis(2, "target")
    first = nn.Linear(jax.random.key(1), source, hidden)
    second = nn.Linear(jax.random.key(2), hidden, target)
    x = _named(jnp.arange(6, dtype=jnp.float32).reshape(2, 3), Axis(2, "batch"), source)
    composed = lambda value: second(nn.gelu(first(value)))

    eager, compiled = composed(x), jax.jit(composed)(x)

    np.testing.assert_allclose(compiled.array, eager.array, rtol=1e-6, atol=1e-6)
    assert compiled.axes == eager.axes == (target, x.axes[0])
