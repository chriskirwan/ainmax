from collections.abc import Callable
from math import sqrt

import equinox as eqx
from jax.typing import DTypeLike

from ainmax._src.axis import Axis
from ainmax._src.feidhm import array, matmul, transpose
from ainmax._src.hof import fold, vmap
from ainmax._src.nn.activations import identity, relu
from ainmax._src.nn.misc import default_rand_init
from ainmax._src.random import PRNGKey, split
from ainmax._src.typing import NamedArray
from ainmax._src.util import default_floating_dtype


class Linear(eqx.Module):
    """An affine transformation from one named feature axis to another."""

    in_features: Axis = eqx.field(static=True)
    out_features: Axis = eqx.field(static=True)
    weight: NamedArray
    bias: NamedArray | None

    def __init__(
        self,
        key: PRNGKey,
        in_features: Axis,
        out_features: Axis,
        use_bias: bool = True,
        dtype: DTypeLike | None = None,
    ):
        """Create and initialize a linear layer.

        Args:
            key: JAX PRNG key used to initialize parameters.
            in_features: Input feature axis and size.
            out_features: Output feature axis and size.
            use_bias: Whether to include a learned output bias.
            dtype: Parameter dtype, defaulting to the configured floating dtype.
        """
        dtype = default_floating_dtype().floating if dtype is None else dtype
        w_key, b_key = split(key)

        self.in_features = in_features
        self.out_features = out_features

        lim = 1 / sqrt(in_features.size)
        self.weight = default_rand_init(w_key, (out_features, in_features), dtype, lim)
        self.bias = default_rand_init(b_key, out_features, dtype, lim) if use_bias else None

    def __call__(self, x: NamedArray) -> NamedArray:
        """Apply the affine transformation, replacing ``in_features`` with ``out_features``."""
        x = matmul(self.weight, x, ((self.in_features,), (self.in_features,)))
        if self.bias is not None:
            x = x + self.bias

        return x


class Bilinear(eqx.Module):
    """Applies a bilinear transformation to the incoming data"""

    left_in_features: Axis
    right_in_features: Axis
    out_features: Axis
    weight: NamedArray
    bias: NamedArray | None

    def __init__(
        self,
        key: PRNGKey,
        left_in_features: Axis,
        right_in_features: Axis,
        out_features: Axis,
        use_bias: bool = True,
        dtype: DTypeLike | None = None,
    ):
        dtype = default_floating_dtype().floating if dtype is None else dtype
        w_key, b_key = split(key)

        self.left_in_features = left_in_features
        self.right_in_features = right_in_features
        self.out_features = out_features

        lim = 1 / sqrt(left_in_features.size)
        self.weight = default_rand_init(w_key, (out_features, left_in_features, right_in_features), dtype, lim)
        self.bias = default_rand_init(b_key, out_features, dtype, lim) if use_bias else None

    def __call__(self, x1: NamedArray, x2: NamedArray):
        x1_dot_w = matmul(x1, self.weight, ((self.left_in_features,), (self.left_in_features,)))
        y = matmul(x1_dot_w, x2, ((self.right_in_features,), (self.right_in_features,)))

        if self.bias is not None:
            y = y + self.bias
        return y


class Identity(eqx.Module):
    """A module that returns its input unchanged."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__[T](self, x: T) -> T:
        """Return ``x`` unchanged."""
        return x


_HIDDEN_IN = "in_hidden"
_HIDDEN_OUT = "out_hidden"
_LAYER = "layer"  # private name of the stack axis on scanned hidden layers


def _to_hidden(y: NamedArray) -> NamedArray:
    """Rename the `out_hidden` axis of a hidden layer's output back to `in_hidden`."""
    axes = tuple(Axis(a.size, _HIDDEN_IN) if a.name == _HIDDEN_OUT else a for a in y.axes)
    return array(y.array, axes)


class MLP(eqx.Module):
    """Multi-layer perceptron on named axes; `__call__` takes one unbatched sample.

    `depth` is the number of hidden layers, so the network has `depth + 1` linear layers:
    `in -> hidden -> (depth - 1) x hidden -> out`; `depth=0` is a single `Linear(in, out)`.

    Layers are stored as

    - `lead`: `in_features -> in_hidden` (or the whole network if `depth == 0`),
    - `hidden`: the `depth - 1` hidden-to-hidden layers, `None` if `depth < 2`. With `scan=False` a tuple of `Linear`;
      with `scan=True` a single `Linear` whose weight/bias carry an extra leading `"layer"` axis,
    - `end`: `in_hidden -> out_features`, `None` if `depth == 0`.

    Hidden activations always live on the `in_hidden` axis; hidden-to-hidden layers map `in_hidden -> out_hidden`
    (a weight cannot have two axes of the same name) and the output is renamed back.
    """

    lead: Linear
    hidden: tuple[Linear, ...] | Linear | None
    end: Linear | None
    lead_activation: Callable
    hidden_activation: Callable
    end_activation: Callable
    scan: bool = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        in_features: Axis,
        out_features: Axis,
        hidden_features: int,
        depth: int,
        lead_activation: Callable = relu,
        hidden_activation: Callable = relu,
        end_activation: Callable = identity,
        use_lead_bias: bool = True,
        use_hidden_bias: bool = True,
        use_end_bias: bool = True,
        dtype: DTypeLike | None = None,
        *,
        scan: bool = False,
    ):
        """Create a multilayer perceptron.

        Args:
            key: JAX PRNG key used to initialize all linear layers.
            in_features: Input feature axis and size.
            out_features: Output feature axis and size.
            hidden_features: Size of each hidden layer.
            depth: Number of hidden layers; zero creates one linear layer.
            lead_activation: Activation after the input layer.
            hidden_activation: Activation between hidden layers.
            end_activation: Activation after the output layer.
            use_lead_bias: Whether the input layer has a bias.
            use_hidden_bias: Whether hidden layers have a bias.
            use_end_bias: Whether the output layer has a bias.
            dtype: Parameter dtype, defaulting to the configured floating dtype.
            scan: Store hidden layers as a scanned layer stack when true.
        """
        if depth < 0:
            raise ValueError(f"`depth` must be non-negative, got {depth}")
        if depth > 0 and hidden_features < 1:
            raise ValueError(f"`hidden_features` must be positive, got {hidden_features}")

        dtype = default_floating_dtype().floating if dtype is None else dtype
        keys = split(key, depth + 1)

        self.lead_activation = lead_activation
        self.hidden_activation = hidden_activation
        self.end_activation = end_activation
        self.scan = scan

        if depth == 0:
            self.lead = Linear(keys[0], in_features, out_features, use_lead_bias, dtype)
            self.hidden = None
            self.end = None
            return

        hin, hout = Axis(hidden_features, _HIDDEN_IN), Axis(hidden_features, _HIDDEN_OUT)
        self.lead = Linear(keys[0], in_features, hin, use_lead_bias, dtype)

        make_hidden = lambda k: Linear(k, hin, hout, use_hidden_bias, dtype)
        if depth < 2:
            self.hidden = None
        elif scan:
            # Stack the hidden layers along a new named axis: `vmap` over a keys array that carries that axis.
            layer_keys = array(keys[1:depth], (Axis(depth - 1, _LAYER),))
            self.hidden = vmap(lambda k: make_hidden(k.array), _LAYER)(layer_keys)
        else:
            self.hidden = tuple(make_hidden(keys[i]) for i in range(1, depth))

        self.end = Linear(keys[depth], hin, out_features, use_end_bias, dtype)

    def _hidden_step(self, h: NamedArray, layer: Linear) -> NamedArray:
        y = self.hidden_activation(_to_hidden(layer(h)))
        # `scan` needs the carry's axes (including their order) to be unchanged by a step.
        return transpose(y, h.axes)

    def __call__(self, x: NamedArray) -> NamedArray:
        """Apply the MLP to one unbatched named sample."""
        x = self.lead(x)
        if self.end is None:
            return x

        x = self.lead_activation(x)
        if self.hidden is not None:
            step = lambda h, layer: self._hidden_step(h, layer)
            if self.scan:
                assert isinstance(self.hidden, Linear)
                x = fold(step, _LAYER)(x, self.hidden)
            else:
                assert isinstance(self.hidden, tuple)
                for layer in self.hidden:
                    x = step(x, layer)

        return self.end_activation(self.end(x))
