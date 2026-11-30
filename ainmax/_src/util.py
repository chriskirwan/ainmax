from typing import NamedTuple

import jax.numpy as jnp
from jax.typing import DTypeLike

from ainmax._src.config import config


class FloatingDTypes(NamedTuple):
    floating: DTypeLike
    complex: DTypeLike


def default_floating_dtype() -> FloatingDTypes:
    if config.enable_x64:
        return FloatingDTypes(jnp.float64, jnp.complex128)
    return FloatingDTypes(jnp.float32, jnp.complex64)
