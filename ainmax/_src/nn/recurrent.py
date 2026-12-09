import math
from collections.abc import Callable

import equinox as eqx
import jax
from jax.typing import DTypeLike

from ainmax._src.axis import Axis, AxisSelector, AxisShape
from ainmax._src.axis_util import axis_shape_to_tuple, remove_axes
from ainmax._src.feidhm import array, matmul, transpose
from ainmax._src.feidhm.creation import zeros
from ainmax._src.feidhm.operations import split as ax_split
from ainmax._src.filters import is_named_array
from ainmax._src.hof import scan, vmap
from ainmax._src.nn.activations import relu, sigmoid, tanh
from ainmax._src.nn.misc import default_rand_init
from ainmax._src.random import PRNGKey, split as prng_split
from ainmax._src.typing import NamedArray
from ainmax._src.util import default_floating_dtype


GATED_AXIS = "gated"  # private name of the (stacked) gate axis on cell weights
_LAYER = "layer"  # private name of the stack axis on scanned layers


class GRUCell(eqx.Module):
    """A gated recurrent unit cell for one named input and hidden state."""

    weight_ih: NamedArray
    weight_hh: NamedArray
    bias_ih: NamedArray | None
    bias_hh: NamedArray | None
    feature_axis: Axis = eqx.field(static=True)
    hidden_axis: Axis = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        feature_axis: Axis,
        hidden_axis: Axis,
        use_bias: bool = True,
        dtype: DTypeLike | None = None,
    ):
        """Create and initialize a GRU cell.

        Args:
            key: JAX PRNG key used to initialize parameters.
            feature_axis: Input feature axis and size.
            hidden_axis: Hidden-state axis and size.
            use_bias: Whether to include input and hidden biases.
            dtype: Parameter dtype, defaulting to the configured floating dtype.
        """
        dtype = default_floating_dtype().floating if dtype is None else dtype
        ih_key, hh_key, bih_key, bhh_key = prng_split(key, 4)

        lim = math.sqrt(1 / hidden_axis.size)
        gated_axis = Axis(3 * hidden_axis.size, GATED_AXIS)

        self.weight_ih = default_rand_init(ih_key, (gated_axis, feature_axis), dtype, lim)
        self.weight_hh = default_rand_init(hh_key, (gated_axis, hidden_axis), dtype, lim)

        if use_bias:
            self.bias_ih = default_rand_init(bih_key, gated_axis, dtype, lim)
            self.bias_hh = default_rand_init(bhh_key, gated_axis, dtype, lim)
        else:
            self.bias_ih, self.bias_hh = None, None

        self.feature_axis = feature_axis
        self.hidden_axis = hidden_axis

    def __call__(self, x: NamedArray, hidden: NamedArray) -> NamedArray:
        """Advance the cell and return the next hidden state."""
        i_gates = matmul(self.weight_ih, x, ((self.feature_axis,), (self.feature_axis,)))
        h_gates = matmul(self.weight_hh, hidden, ((self.hidden_axis,), (self.hidden_axis,)))

        if self.bias_ih is not None:
            i_gates = i_gates + self.bias_ih
        if self.bias_hh is not None:
            h_gates = h_gates + self.bias_hh

        i_r, i_z, i_n = [i.rename(GATED_AXIS, self.hidden_axis.name) for i in ax_split(i_gates, 3, GATED_AXIS)]
        h_r, h_z, h_n = [h.rename(GATED_AXIS, self.hidden_axis.name) for h in ax_split(h_gates, 3, GATED_AXIS)]

        reset = sigmoid(i_r + h_r)
        update = sigmoid(i_z + h_z)
        new = tanh(i_n + reset * h_n)  # h_n already contains b_hn, which the reset gate must scale
        out = new + update * (hidden - new)  # (1 - update) * new + update * hidden
        return transpose(out, hidden.axes)


class LSTMCell(eqx.Module):
    """A long short-term memory cell for named input and hidden states."""

    weight_ih: NamedArray
    weight_hh: NamedArray
    bias: NamedArray | None
    feature_axis: Axis = eqx.field(static=True)
    hidden_axis: Axis = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        feature_axis: Axis,
        hidden_axis: Axis,
        use_bias: bool = True,
        dtype: DTypeLike | None = None,
    ):
        """Create and initialize an LSTM cell.

        Args:
            key: JAX PRNG key used to initialize parameters.
            feature_axis: Input feature axis and size.
            hidden_axis: Hidden-state axis and size.
            use_bias: Whether to include a learned gate bias.
            dtype: Parameter dtype, defaulting to the configured floating dtype.
        """
        dtype = default_floating_dtype().floating if dtype is None else dtype
        ih_key, hh_key, b_key = prng_split(key, 3)

        lim = math.sqrt(1 / hidden_axis.size)
        gated_axis = Axis(4 * hidden_axis.size, GATED_AXIS)

        self.weight_ih = default_rand_init(ih_key, (gated_axis, feature_axis), dtype, lim)
        self.weight_hh = default_rand_init(hh_key, (gated_axis, hidden_axis), dtype, lim)
        self.bias = default_rand_init(b_key, gated_axis, dtype, lim) if use_bias else None

        self.feature_axis = feature_axis
        self.hidden_axis = hidden_axis

    def __call__(self, x: NamedArray, hidden: tuple[NamedArray, NamedArray]) -> tuple[NamedArray, NamedArray]:
        """Advance the cell and return the next ``(hidden, cell)`` state."""
        h, c = hidden
        gates = matmul(self.weight_ih, x, ((self.feature_axis,), (self.feature_axis,)))
        gates = gates + matmul(self.weight_hh, h, ((self.hidden_axis,), (self.hidden_axis,)))
        if self.bias is not None:
            gates = gates + self.bias

        i, f, g, o = [gate.rename(GATED_AXIS, self.hidden_axis.name) for gate in ax_split(gates, 4, GATED_AXIS)]
        i = sigmoid(i)
        f = sigmoid(f)
        g = tanh(g)
        o = sigmoid(o)
        c = f * c + i * g
        h = o * tanh(c)
        return transpose(h, hidden[0].axes), transpose(c, hidden[1].axes)


class RNNCell(eqx.Module):
    """An Elman RNN cell: ``h' = nonlinearity(W_ih x + b_ih + W_hh h + b_hh)``."""

    weight_ih: NamedArray
    weight_hh: NamedArray
    bias_ih: NamedArray | None
    bias_hh: NamedArray | None
    # Static so that a stack of cells (``scan=True``) has no non-array leaves to slice.
    nonlinearity: Callable = eqx.field(static=True)
    feature_axis: Axis = eqx.field(static=True)
    hidden_axis: Axis = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        feature_axis: Axis,
        hidden_axis: Axis,
        use_bias: bool = True,
        nonlinearity: Callable = relu,
        dtype: DTypeLike | None = None,
    ):
        """Create and initialize an Elman RNN cell.

        Args:
            key: JAX PRNG key used to initialize parameters.
            feature_axis: Input feature axis and size.
            hidden_axis: Hidden-state axis and size.
            use_bias: Whether to include input and hidden biases.
            nonlinearity: Elementwise activation applied to the pre-activation.
            dtype: Parameter dtype, defaulting to the configured floating dtype.
        """
        dtype = default_floating_dtype().floating if dtype is None else dtype
        ih_key, hh_key, bih_key, bhh_key = prng_split(key, 4)

        lim = math.sqrt(1 / hidden_axis.size)
        # A weight cannot carry two axes of the same name, so the output axis is the private
        # `GATED_AXIS` (size == hidden size) and is renamed to the hidden axis in `__call__`.
        out_axis = Axis(hidden_axis.size, GATED_AXIS)

        self.weight_ih = default_rand_init(ih_key, (out_axis, feature_axis), dtype, lim)
        self.weight_hh = default_rand_init(hh_key, (out_axis, hidden_axis), dtype, lim)

        if use_bias:
            self.bias_ih = default_rand_init(bih_key, out_axis, dtype, lim)
            self.bias_hh = default_rand_init(bhh_key, out_axis, dtype, lim)
        else:
            self.bias_ih, self.bias_hh = None, None

        self.nonlinearity = nonlinearity
        self.feature_axis = feature_axis
        self.hidden_axis = hidden_axis

    def __call__(self, x: NamedArray, hidden: NamedArray) -> NamedArray:
        """Advance the cell and return the next hidden state."""
        i = matmul(self.weight_ih, x, ((self.feature_axis,), (self.feature_axis,)))
        h = matmul(self.weight_hh, hidden, ((self.hidden_axis,), (self.hidden_axis,)))

        if self.bias_ih is not None:
            i = i + self.bias_ih
        if self.bias_hh is not None:
            h = h + self.bias_hh

        out = self.nonlinearity((i + h).rename(GATED_AXIS, self.hidden_axis.name))
        return transpose(out, hidden.axes)


def _match_axes(new, old):
    """Transpose every `NamedArray` leaf of `new` to the axis order of the matching leaf of `old`."""
    return jax.tree.map(lambda n, o: transpose(n, o.axes), new, old, is_leaf=is_named_array)


def _make_cells[C](
    make: Callable[[PRNGKey, Axis], C], key: PRNGKey, feature: Axis, hidden: Axis, count: int, stacked: bool
) -> tuple[C, tuple[C, ...] | C | None]:
    if count < 1:
        raise ValueError(f"`num_layers` must be positive, got {count}")
    keys = prng_split(key, count)
    first = make(keys[0], feature)
    if count == 1:
        return first, None
    if stacked:
        layer_keys = array(keys[1:], (Axis(count - 1, _LAYER),))
        return first, vmap(lambda k: make(k.array, hidden), _LAYER)(layer_keys)
    return first, tuple(make(k, hidden) for k in keys[1:])


def _initial_states[S](
    make: Callable[[tuple[Axis, ...]], S], axes: tuple[Axis, ...], count: int, stacked: bool
) -> tuple[S, tuple[S, ...] | S | None]:
    first = make(axes)
    if count == 1:
        return first, None
    if stacked:
        return first, make((Axis(count - 1, _LAYER), *axes))
    return first, tuple(make(axes) for _ in range(count - 1))


class GRU(eqx.Module):
    """Stack of GRU cells over a named time axis.

    State is `(first, rest)`; each layer carries one hidden array.
    For one layer, `rest` is None. Otherwise it is a tuple of layer states,
    or, with `scan=True`, a state stacked along the leading "layer" axis.
    """

    first: GRUCell
    rest: tuple[GRUCell, ...] | GRUCell | None
    feature_axis: Axis = eqx.field(static=True)
    hidden_axis: Axis = eqx.field(static=True)
    num_layers: int = eqx.field(static=True)
    scan: bool = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        feature_axis: Axis,
        hidden_axis: Axis,
        num_layers: int = 1,
        use_bias: bool = True,
        dtype: DTypeLike | None = None,
        *,
        scan: bool = False,
    ):
        def make(k: PRNGKey, axis: Axis):
            return GRUCell(k, axis, hidden_axis, use_bias=use_bias, dtype=dtype)

        self.first, self.rest = _make_cells(make, key, feature_axis, hidden_axis, num_layers, scan)
        self.feature_axis = feature_axis
        self.hidden_axis = hidden_axis
        self.num_layers = num_layers
        self.scan = scan

    def init_state(self, shape: AxisShape = ()):
        """Create zero hidden states with batch axes before the hidden axis."""

        def make(axes: tuple[Axis, ...]):
            return zeros(axes, self.first.weight_ih.dtype)

        axes = (*axis_shape_to_tuple(shape), self.hidden_axis)
        return _initial_states(make, axes, self.num_layers, self.scan)

    def _step(self, state, x: NamedArray):
        first_state, rest_state = state
        first = self.first(x, first_state)
        h = first
        if self.rest is None:
            return (first, None), h
        if isinstance(self.rest, tuple):
            states = []
            for cell, previous in zip(self.rest, rest_state):
                h = cell(h, previous)
                states.append(h)
            return (first, tuple(states)), h

        def layer(h, cell: GRUCell, previous):
            new = cell(h, previous)
            return new, new

        h, rest = scan(layer, _LAYER)(h, self.rest, rest_state)
        return (first, _match_axes(rest, rest_state)), h

    def __call__(self, xs: NamedArray, time_axis: AxisSelector, state=None):
        """Return the top layer's hidden sequence and final state. Non-time, non-feature axes are batch axes."""
        if state is None:
            state = self.init_state(remove_axes(xs.axes, (time_axis, self.feature_axis)))
        final_state, ys = scan(self._step, time_axis)(state, xs)
        return ys, final_state


class LSTM(eqx.Module):
    """Stack of LSTM cells over a named time axis.

    State is `(first, rest)`; each layer carries a (hidden, cell) pair.
    For one layer, `rest` is None. Otherwise it is a tuple of layer states,
    or, with `scan=True`, a state stacked along the leading "layer" axis.
    """

    first: LSTMCell
    rest: tuple[LSTMCell, ...] | LSTMCell | None
    feature_axis: Axis = eqx.field(static=True)
    hidden_axis: Axis = eqx.field(static=True)
    num_layers: int = eqx.field(static=True)
    scan: bool = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        feature_axis: Axis,
        hidden_axis: Axis,
        num_layers: int = 1,
        use_bias: bool = True,
        dtype: DTypeLike | None = None,
        *,
        scan: bool = False,
    ):
        def make(k: PRNGKey, axis: Axis):
            return LSTMCell(k, axis, hidden_axis, use_bias=use_bias, dtype=dtype)

        self.first, self.rest = _make_cells(make, key, feature_axis, hidden_axis, num_layers, scan)
        self.feature_axis = feature_axis
        self.hidden_axis = hidden_axis
        self.num_layers = num_layers
        self.scan = scan

    def init_state(self, shape: AxisShape = ()):
        """Create zero hidden and cell states with batch axes before the hidden axis."""

        def make(axes: tuple[Axis, ...]):
            return zeros(axes, self.first.weight_ih.dtype), zeros(axes, self.first.weight_ih.dtype)

        axes = (*axis_shape_to_tuple(shape), self.hidden_axis)
        return _initial_states(make, axes, self.num_layers, self.scan)

    def _step(self, state, x: NamedArray):
        first_state, rest_state = state
        first = self.first(x, first_state)
        h = first[0]
        if self.rest is None:
            return (first, None), h
        if isinstance(self.rest, tuple):
            states = []
            for cell, previous in zip(self.rest, rest_state):
                new = cell(h, previous)
                h = new[0]
                states.append(new)
            return (first, tuple(states)), h

        def layer(h, cell: LSTMCell, previous):
            new = cell(h, previous)
            return new[0], new

        h, rest = scan(layer, _LAYER)(h, self.rest, rest_state)
        return (first, _match_axes(rest, rest_state)), h

    def __call__(self, xs: NamedArray, time_axis: AxisSelector, state=None):
        """Return the top layer's hidden sequence and final state. Non-time, non-feature axes are batch axes."""
        if state is None:
            state = self.init_state(remove_axes(xs.axes, (time_axis, self.feature_axis)))
        final_state, ys = scan(self._step, time_axis)(state, xs)
        return ys, final_state


class RNN(eqx.Module):
    """Stack of RNN cells over a named time axis.

    State is `(first, rest)`; each layer carries one hidden array.
    For one layer, `rest` is None. Otherwise it is a tuple of layer states,
    or, with `scan=True`, a state stacked along the leading "layer" axis.
    """

    first: RNNCell
    rest: tuple[RNNCell, ...] | RNNCell | None
    feature_axis: Axis = eqx.field(static=True)
    hidden_axis: Axis = eqx.field(static=True)
    num_layers: int = eqx.field(static=True)
    scan: bool = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        feature_axis: Axis,
        hidden_axis: Axis,
        num_layers: int = 1,
        use_bias: bool = True,
        dtype: DTypeLike | None = None,
        *,
        scan: bool = False,
        nonlinearity: Callable = relu,
    ):
        def make(k: PRNGKey, axis: Axis):
            return RNNCell(k, axis, hidden_axis, use_bias=use_bias, nonlinearity=nonlinearity, dtype=dtype)

        self.first, self.rest = _make_cells(make, key, feature_axis, hidden_axis, num_layers, scan)
        self.feature_axis = feature_axis
        self.hidden_axis = hidden_axis
        self.num_layers = num_layers
        self.scan = scan

    def init_state(self, shape: AxisShape = ()):
        """Create zero hidden states with batch axes before the hidden axis."""

        def make(axes: tuple[Axis, ...]):
            return zeros(axes, self.first.weight_ih.dtype)

        axes = (*axis_shape_to_tuple(shape), self.hidden_axis)
        return _initial_states(make, axes, self.num_layers, self.scan)

    def _step(self, state, x: NamedArray):
        first_state, rest_state = state
        first = self.first(x, first_state)
        h = first
        if self.rest is None:
            return (first, None), h
        if isinstance(self.rest, tuple):
            states = []
            for cell, previous in zip(self.rest, rest_state):
                h = cell(h, previous)
                states.append(h)
            return (first, tuple(states)), h

        def layer(h, cell: RNNCell, previous):
            new = cell(h, previous)
            return new, new

        h, rest = scan(layer, _LAYER)(h, self.rest, rest_state)
        return (first, _match_axes(rest, rest_state)), h

    def __call__(self, xs: NamedArray, time_axis: AxisSelector, state=None):
        """Return the top layer's hidden sequence and final state. Non-time, non-feature axes are batch axes."""
        if state is None:
            state = self.init_state(remove_axes(xs.axes, (time_axis, self.feature_axis)))
        final_state, ys = scan(self._step, time_axis)(state, xs)
        return ys, final_state
