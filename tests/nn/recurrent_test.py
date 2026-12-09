import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, feidhm
from ainmax._src.nn.recurrent import GRU, GRUCell, LSTM, LSTMCell, RNN, RNNCell


def _named(values, *axes):
    return feidhm.array(jnp.asarray(values), axes)


def _assert_same_tree(actual, expected):
    actual_leaves = jax.tree_util.tree_leaves(actual)
    expected_leaves = jax.tree_util.tree_leaves(expected)
    assert len(actual_leaves) == len(expected_leaves)
    for actual_leaf, expected_leaf in zip(actual_leaves, expected_leaves, strict=True):
        np.testing.assert_allclose(actual_leaf, expected_leaf, rtol=1e-6, atol=1e-6)


def test_rnn_cell_matches_explicit_affine_equation_with_custom_activation():
    feature, hidden = Axis(3, "feature"), Axis(2, "hidden")
    cell = RNNCell(jax.random.key(0), feature, hidden, nonlinearity=lambda x: x)
    x = _named([1.0, -2.0, 0.5], feature)
    h = _named([0.25, -0.5], hidden)

    y = cell(x, h)

    assert cell.weight_ih is not None
    assert cell.bias_ih is not None
    assert cell.weight_hh is not None
    assert cell.bias_hh is not None
    expected = cell.weight_ih.array @ x.array + cell.bias_ih.array
    expected += cell.weight_hh.array @ h.array + cell.bias_hh.array
    np.testing.assert_allclose(y.array, expected, rtol=1e-6, atol=1e-6)
    assert y.axes == h.axes


def test_gru_and_lstm_cells_return_hidden_state_on_original_axis_order():
    batch, feature, hidden = Axis(2, "batch"), Axis(3, "feature"), Axis(4, "hidden")
    x = _named(jnp.arange(6, dtype=jnp.float32).reshape(2, 3), batch, feature)
    h = _named(jnp.zeros((2, 4), dtype=jnp.float32), batch, hidden)

    gru_y = GRUCell(jax.random.key(1), feature, hidden)(x, h)
    lstm_h, lstm_c = LSTMCell(jax.random.key(2), feature, hidden)(x, (h, h))

    assert gru_y.axes == lstm_h.axes == lstm_c.axes == h.axes
    assert jnp.isfinite(gru_y.array).all()
    assert jnp.isfinite(lstm_h.array).all()
    assert jnp.isfinite(lstm_c.array).all()


@pytest.mark.parametrize("model_type", [RNN, GRU, LSTM])
@pytest.mark.parametrize("scan", [False, True])
@pytest.mark.parametrize("num_layers", [1, 3])
def test_recurrent_stacks_match_across_layer_storage_modes(model_type, scan, num_layers):
    batch, time, feature, hidden = Axis(2, "batch"), Axis(4, "time"), Axis(3, "feature"), Axis(5, "hidden")
    xs = _named(jnp.arange(24, dtype=jnp.float32).reshape(2, 4, 3) / 10, batch, time, feature)
    model = model_type(jax.random.key(3), feature, hidden, num_layers=num_layers, scan=scan)

    ys, final_state = model(xs, "time")

    assert ys.axes == (time, batch, hidden)
    assert ys.shape == (time.size, batch.size, hidden.size)
    if model_type is LSTM:
        assert jnp.isfinite(ys.array).all()
    first_state = final_state[0]
    if model_type is LSTM:
        assert first_state[0].axes == first_state[1].axes == (batch, hidden)
    else:
        assert first_state.axes == (batch, hidden)


@pytest.mark.parametrize("model_type", [RNN, GRU, LSTM])
def test_scanned_and_unscanned_recurrent_stacks_are_equivalent(model_type):
    batch, time, feature, hidden = Axis(2, "batch"), Axis(3, "time"), Axis(2, "feature"), Axis(3, "hidden")
    xs = _named(jnp.arange(12, dtype=jnp.float32).reshape(2, 3, 2) / 5, batch, time, feature)
    unscanned = model_type(jax.random.key(5), feature, hidden, num_layers=3, scan=False)
    scanned = model_type(jax.random.key(5), feature, hidden, num_layers=3, scan=True)

    eager = unscanned(xs, "time")
    compact = scanned(xs, "time")

    assert eager[0].axes == compact[0].axes
    np.testing.assert_allclose(eager[0].array, compact[0].array, rtol=1e-5, atol=1e-5)
    if model_type is LSTM:
        for component in range(2):
            np.testing.assert_allclose(compact[1][0][component].array, eager[1][0][component].array)
            expected = jnp.stack([state[component].array for state in eager[1][1]], axis=0)
            np.testing.assert_allclose(compact[1][1][component].array, expected, rtol=1e-6, atol=1e-6)
    else:
        np.testing.assert_allclose(compact[1][0].array, eager[1][0].array)
        expected = jnp.stack([state.array for state in eager[1][1]], axis=0)
        np.testing.assert_allclose(compact[1][1].array, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("model_type", [RNN, GRU, LSTM])
def test_recurrent_models_accept_explicit_initial_state(model_type):
    batch, time, feature, hidden = Axis(2, "batch"), Axis(3, "time"), Axis(2, "feature"), Axis(3, "hidden")
    xs = _named(jnp.ones((2, 3, 2)), batch, time, feature)
    model = model_type(jax.random.key(6), feature, hidden)
    state = model.init_state((batch,))

    ys, final_state = model(xs, "time", state=state)

    assert ys.axes == (time, batch, hidden)
    assert final_state is not state


@pytest.mark.parametrize("model_type", [RNN, GRU, LSTM])
def test_recurrent_models_compose_with_jit(model_type):
    batch, time, feature, hidden = Axis(1, "batch"), Axis(3, "time"), Axis(2, "feature"), Axis(4, "hidden")
    xs = _named(jnp.arange(6, dtype=jnp.float32).reshape(1, 3, 2), batch, time, feature)
    model = model_type(jax.random.key(7), feature, hidden, num_layers=2, scan=True)
    run = lambda x: model(x, "time")

    eager = run(xs)
    compiled = jax.jit(run)(xs)

    np.testing.assert_allclose(compiled[0].array, eager[0].array, rtol=1e-5, atol=1e-5)
    assert compiled[0].axes == eager[0].axes
    _assert_same_tree(compiled[1], eager[1])


@pytest.mark.parametrize("model_type", [RNN, GRU, LSTM])
def test_recurrent_stacks_require_at_least_one_layer(model_type):
    with pytest.raises(ValueError, match="num_layers"):
        model_type(jax.random.key(8), Axis(2, "feature"), Axis(3, "hidden"), num_layers=0)


def test_recurrent_initial_state_has_requested_batch_and_layer_axes():
    batch, feature, hidden = Axis(2, "batch"), Axis(3, "feature"), Axis(4, "hidden")
    model = GRU(jax.random.key(9), feature, hidden, num_layers=3, scan=True)

    first, rest = model.init_state((batch,))

    assert first.axes == (batch, hidden)
    assert rest.axes == (Axis(2, "layer"), batch, hidden)
