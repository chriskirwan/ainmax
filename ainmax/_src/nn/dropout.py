import equinox as eqx

from ainmax._src.random import bernoulli, PRNGKey
from ainmax._src.typing import NamedArray


class Dropout(eqx.Module):
    """Randomly zero entries of a named array during training.

    The remaining entries are scaled by ``1 / (1 - p)`` so that the expected output equals the input.
    """

    p: float = eqx.field(static=True)
    inference: bool = eqx.field(static=True)

    def __init__(self, p: float = 0.5, inference: bool = False):
        if not 0 <= p <= 1:
            raise ValueError(f"`p` must be between 0 and 1, got {p}")
        self.p = p
        self.inference = inference

    def __call__(self, x: NamedArray, *, key: PRNGKey | None = None, inference: bool | None = None) -> NamedArray:
        if self.inference if inference is None else inference:
            return x
        if key is None:
            raise ValueError("`key` must be provided when applying dropout")
        if self.p == 0:
            return x
        if self.p == 1:
            return x * 0
        keep = bernoulli(key, x.axes, 1 - self.p)
        return x * keep / (1 - self.p)
