from collections.abc import Callable
from typing import Any, overload

import jax.sharding
import jax.tree
from jax import Device, NamedSharding, P
from jax.api_util import flatten_axes

from ainmax._src.axis import AxisSpec
from ainmax._src.axis_util import axis_spec_to_tuple
from ainmax._src.basearray import NamedArray
from ainmax._src.filters import assert_single_array_leaf, is_named_array
from ainmax._src.sharding.partition import LogicalAxis, PM, ShardingLike


PyTree = Any


@overload
def resolve_sharding(axes: AxisSpec, sharding: NamedSharding, fn_name: str) -> NamedSharding: ...


@overload
def resolve_sharding(axes: AxisSpec, sharding: P, fn_name: str) -> P: ...


@overload
def resolve_sharding(axes: AxisSpec, sharding: PM, fn_name: str) -> P: ...


@overload
def resolve_sharding(axes: AxisSpec, sharding: None, fn_name: str) -> None: ...


def resolve_sharding(axes: AxisSpec, sharding: ShardingLike | None, fn_name: str) -> NamedSharding | P | None:
    """Convert an ainmax sharding specification to a JAX sharding specification.

    ``PM`` specifications are resolved against the current JAX mesh and the
    supplied logical axes.
    """
    if sharding is None:
        return None

    if isinstance(sharding, (NamedSharding, P)):
        return sharding

    if not isinstance(sharding, ShardingLike):
        raise TypeError(
            f"`out_sharding` argument of {fn_name} only supports instances of "
            f"`NamedSharding`, `PartitionSpec`, or `PM`. Got {sharding} of type: {type(sharding)}"
        )

    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty:
        raise ValueError(
            "Using `PM` when you are not inside a mesh context is not allowed. Please pass a "
            "`NamedSharding` instance or enter into a mesh context via `jax.set_mesh`"
        )

    partition_spec = sharding.partition_spec(axes)
    return partition_spec


def has_pm(sharding: Any) -> bool:
    return any(isinstance(leaf, PM) for leaf in jax.tree.leaves(sharding, is_leaf=lambda x: isinstance(x, PM)))


def shape_dtype_struct(tree: PyTree) -> PyTree:
    """Replace array leaves by ``ShapeDtypeStruct``"""

    def leaf(x):
        return jax.ShapeDtypeStruct(x.shape, x.dtype) if hasattr(x, "shape") and hasattr(x, "dtype") else x

    return jax.tree.map(leaf, tree)


def resolve_leaf_sharding(
    fn_name: str, x: PyTree, sharding: Device | ShardingLike | None
) -> Device | NamedSharding | P | None:
    """Canonicalize a per-leaf sharding, resolving PM for NamedArray leaves."""
    if isinstance(x, NamedArray):
        return resolve_sharding(x.axes, sharding, fn_name)
    if isinstance(sharding, PM):
        raise TypeError(
            f"{fn_name}: `PM` PartitionSpec supplied for a non-NamedArray leaf "
            f"(type {type(x).__name__}); use `jax.P` or `jax.NamedSharding` instead."
        )
    return sharding


def flatten_pytree_shardings(
    fn_name: str,
    xs: PyTree,
    shardings: PyTree,
) -> tuple[list[PyTree], list[Device | NamedSharding | P | None], PyTree]:
    flat_xs, treedef = jax.tree.flatten(xs, is_leaf=is_named_array)
    for x in flat_xs:
        assert_single_array_leaf(x, fn_name)
    flat_shardings = flatten_axes(fn_name, treedef, shardings)
    canonical_shardings = [resolve_leaf_sharding(fn_name, x, shard) for x, shard in zip(flat_xs, flat_shardings)]
    return flat_xs, canonical_shardings, treedef


def _map_canonicalized(fn_name: str, xs: PyTree, shardings: PyTree, op: Callable[[Any, Any], Any]) -> PyTree:
    flat_xs, canonical, treedef = flatten_pytree_shardings(fn_name, xs, shardings)
    flat_out = [op(xi, c) for xi, c in zip(flat_xs, canonical)]
    return jax.tree.unflatten(treedef, flat_out)


# --- sharding propagation in JAX's explicit sharding mode ------------------------------------------------------------
#
# In explicit mode an array carries its sharding in its type, and some primitives (notably `select`) require all their
# operands to be sharded alike. Arrays created while tracing, scalars and `iota` masks are replicated, so they must be
# given the sharding of the arrays they are combined with. These helpers read that sharding by axis name.


def _explicit_spec(x: NamedArray) -> P | None:
    """The partition spec of ``x`` if it is sharded over explicit axes of the current mesh, else ``None``."""
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty or not mesh.explicit_axes:
        return None
    sharding = getattr(jax.typeof(x.array), "sharding", None)
    if not isinstance(sharding, NamedSharding) or sharding.mesh.empty:
        return None
    explicit = set(mesh.explicit_axes)

    def keep(entry):
        names = entry if isinstance(entry, tuple) else (entry,)
        return entry is not None and entry is not P.UNCONSTRAINED and all(n in explicit for n in names)

    spec = tuple(entry if keep(entry) else None for entry in sharding.spec)
    return P(*spec) if any(entry is not None for entry in spec) else None


def named_mesh_axes(x: NamedArray) -> dict[LogicalAxis, Any]:
    """The explicit mesh axes that ``x`` is sharded over, keyed by axis name.

    Empty outside a mesh, for unsharded arrays, and for anonymous axes (which cannot be matched by name).
    """
    spec = _explicit_spec(x)
    if spec is None:
        return {}
    return {axis.name: entry for axis, entry in zip(x.axes, spec) if entry is not None and axis.name is not None}


def inherited_sharding(prototype: NamedArray, axes: AxisSpec | None = None) -> P | PM | None:
    """The sharding an array created from ``prototype`` with ``axes`` should have.

    With no ``axes`` (or the prototype's own axes) this is the prototype's exact partition spec. Otherwise it is the
    prototype's mesh axes matched to ``axes`` by name; axes the prototype lacks are replicated. ``None`` when the
    prototype is not explicitly sharded.
    """
    if axes is None or axis_spec_to_tuple(axes) == prototype.axes:
        return _explicit_spec(prototype)
    mapping = named_mesh_axes(prototype)
    return PM(mapping) if mapping else None


def common_sharding(fn_name: str, *arrays: NamedArray) -> PM | None:
    """A single sharding, by axis name, under which ``arrays`` can be combined elementwise.

    Every axis that is sharded in some array is sharded the same way in all of them. Since the result only ever adds
    mesh axes to an operand's sharding, resharding to it slices local data and needs no communication. Returns ``None``
    when no array is explicitly sharded.

    Raises:
        ValueError: If one axis is sharded over different mesh axes in different arrays, or two axes over the same mesh
            axis. Resolving that needs communication, which explicit mode leaves to the caller.
    """
    mapping: dict[LogicalAxis, Any] = {}
    for array in arrays:
        for name, entry in named_mesh_axes(array).items():
            if mapping.setdefault(name, entry) != entry:
                raise ValueError(
                    f"{fn_name}: axis {name!r} is sharded over {mapping[name]!r} in one operand and {entry!r} in "
                    f"another; reshard the operands to agree first"
                )
    used: dict[str, LogicalAxis] = {}
    for name, entry in mapping.items():
        for mesh_axis in entry if isinstance(entry, tuple) else (entry,):
            if used.setdefault(mesh_axis, name) != name:
                raise ValueError(
                    f"{fn_name}: mesh axis {mesh_axis!r} shards both axis {used[mesh_axis]!r} and axis {name!r} "
                    f"across the operands; reshard the operands to agree first"
                )
    return PM(mapping) if mapping else None
