import equinox as eqx
import jax.lax

from ainmax._src.feidhm import where
from ainmax._src.random import bernoulli, PRNGKey
from ainmax._src.typing import NamedArray


class Dropout(eqx.Module):
    """Randomly zero entries of a named array during training.

    Note that this layer behaves differently during training and inference. During training then dropout is randomly
    applied; during inference this layer does nothing. Whether the model is in training or inference mode should be
    toggled using ``equinox.nn.inference_mode``

    The remaining entries are scaled by ``1 / (1 - p)`` so that the expected output equals the input.
    """

    # Note: not static fields
    p: float
    inference: bool

    def __init__(self, p: float = 0.5, inference: bool = False):
        """Create a dropout layer.

        Args:
            p: Fraction of entries set to zero. Must be in ``[0, 1]``.
            inference: Whether to actually apply dropout at all. If `True` then dropout is *not* applied. If `False`
                then dropout is applied. This may be toggled with [`equinox.nn.inference_mode`][] or overridden during
                [`ainmax.nn.Dropout.__call__`][].
        """
        if not 0 <= p <= 1:
            raise ValueError(f"`p` must be between 0 and 1, got {p}")
        self.p = p
        self.inference = inference

    def __call__(self, x: NamedArray, *, key: PRNGKey | None = None, inference: bool | None = None) -> NamedArray:
        """Apply dropout elementwise to ``x``.

        Args:
            x: Named input array.
            key: PRNG key used to sample the dropout mask when training.
            inference: Optional per-call override of :attr:`inference`.

        Returns:
            ``x`` unchanged in inference mode; otherwise an inverted-dropout
            sample with the same axes and expected value as ``x``.
        """
        if inference is None:
            inference = self.inference
        if isinstance(self.p, (int, float)) and self.p == 0:
            inference = True
        if inference:
            return x
        elif key is None:
            raise RuntimeError("Dropout requires a key when running in non-deterministic mode.")
        else:
            q = 1 - jax.lax.stop_gradient(self.p)
            mask = bernoulli(key, x.axes, q)
            return where(mask, x / q, 0)
