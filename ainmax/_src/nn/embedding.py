from math import sqrt

import equinox as eqx
from jax.typing import DTypeLike

from ainmax._src.axis import Axis
from ainmax._src.feidhm.indexing import take
from ainmax._src.nn.misc import default_rand_init
from ainmax._src.random import PRNGKey
from ainmax._src.typing import NamedArray, NamedArrayLike
from ainmax._src.util import default_floating_dtype


class Embedding(eqx.Module):
    """A learned lookup table mapping integer indices to vectors on a named feature axis."""

    num_embeddings: Axis = eqx.field(static=True)
    embedding_size: Axis = eqx.field(static=True)
    weight: NamedArray

    def __init__(
        self,
        key: PRNGKey,
        num_embeddings: Axis,
        embedding_size: Axis,
        dtype: DTypeLike | None = None,
    ):
        dtype = default_floating_dtype().floating if dtype is None else dtype
        limit = 1 / sqrt(embedding_size.size)
        self.num_embeddings = num_embeddings
        self.embedding_size = embedding_size
        self.weight = default_rand_init(key, (num_embeddings, embedding_size), dtype, limit)

    def __call__(self, x: NamedArrayLike) -> NamedArray:
        return take(self.weight, self.num_embeddings, x)
