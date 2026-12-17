from abc import abstractmethod
from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any

import equinox as eqx
import jax.tree
from jax.tree_util import PyTreeDef

from ainmax._src.axis import Axis, AxisLike
from ainmax._src.axis_util import axis_index
from ainmax._src.feidhm import stack as _stack_arrays, transpose, unstack as _unstack_array
from ainmax._src.filters import is_inexact_arrayish, is_jax_array, is_named_array


# NamedArray-aware pytree utilities

type IsLeaf = Callable[[Any], bool] | None


def _named_is_leaf(is_leaf: IsLeaf) -> Callable[[Any], bool]:
    if is_leaf is None:
        return is_named_array
    return lambda node: is_named_array(node) or is_leaf(node)


def map(f: Callable[..., Any], tree: Any, *rest: Any, is_leaf: IsLeaf = None) -> Any:
    """`jax.tree.map`, treating each `NamedArray` as a single leaf.

    `f` receives whole `NamedArray`s rather than their raw arrays. `is_leaf` marks further nodes as leaves.
    """
    return jax.tree.map(f, tree, *rest, is_leaf=_named_is_leaf(is_leaf))


def leaves(tree: Any, is_leaf: IsLeaf = None) -> list[Any]:
    """`jax.tree.leaves`, treating each `NamedArray` as a single leaf."""
    return jax.tree.leaves(tree, is_leaf=_named_is_leaf(is_leaf))


def flatten(tree: Any, is_leaf: IsLeaf = None) -> tuple[list[Any], PyTreeDef]:
    """`jax.tree.flatten`, treating each `NamedArray` as a single leaf. Invert with `jax.tree.unflatten`."""
    return jax.tree.flatten(tree, is_leaf=_named_is_leaf(is_leaf))


def structure(tree: Any, is_leaf: IsLeaf = None) -> PyTreeDef:
    """`jax.tree.structure`, treating each `NamedArray` as a single leaf."""
    return jax.tree.structure(tree, is_leaf=_named_is_leaf(is_leaf))


def axes(tree: Any) -> Any:
    """Replace every `NamedArray` in `tree` with its axes, and every other leaf with `None`.

    Useful for inspecting a model and for comparing the axes of two trees, e.g. `axes(a) == axes(b)`.
    """
    return map(lambda leaf: leaf.axes if is_named_array(leaf) else None, tree)


def _align_leaf(who: str, what: str, ref: Any, leaf: Any) -> Any:
    """Transpose `leaf` to `ref`'s axis order when both are `NamedArray`s over the same axes."""
    if not (is_named_array(ref) and is_named_array(leaf)) or ref.axes == leaf.axes:
        return leaf
    if ref.ndim == leaf.ndim and set(ref.axes) == set(leaf.axes) and all(ax.name is not None for ax in ref.axes):
        return transpose(leaf, tuple(ax.name for ax in ref.axes))
    raise ValueError(f"{who}: {what} has axes {leaf.axes}, expected {ref.axes} (in any order)")


def _align_like(who: str, what: str, ref: Any, tree: Any) -> Any:
    """`align_like` with `who` and `what` naming the caller and the aligned value in error messages."""
    ref_leaves, ref_def = flatten(ref)
    tree_leaves, tree_def = flatten(tree)
    if ref_def != tree_def:
        raise TypeError(f"{who}: {what} must have the structure {ref_def}, got {tree_def}")
    return jax.tree.unflatten(tree_def, [_align_leaf(who, what, r, l) for r, l in zip(ref_leaves, tree_leaves)])


def align_like(ref: Any, tree: Any) -> Any:
    """Transpose every `NamedArray` in `tree` to the axis order of its counterpart in `ref`.

    `ref` and `tree` must have the same pytree structure, with `NamedArray`s as leaves. Each `NamedArray` in `tree`
    must have the same axes as its counterpart, in any order; only fully named axes are reordered. Other leaves are
    returned unchanged.

    Raises:
        TypeError: If the structures differ.
        ValueError: If a `NamedArray` cannot be aligned to its counterpart.
    """
    return _align_like("align_like", "tree", ref, tree)


def stack(trees: Sequence[Any], axis: AxisLike, *, index: int = 0) -> Any:
    """Stack trees of the same structure into one tree, adding `axis` to every `NamedArray`.

    The inverse of `unstack`. Each `NamedArray` leaf is combined with `ainmax.feidhm.stack`, so named axes are matched
    by name and the result uses the axis order of the first tree. Other non-array leaves (and static fields) are taken
    from the first tree. Plain JAX arrays are rejected, since they have no name for the new axis to join.

    Args:
        trees: the trees to stack; at least one, all with the same structure.
        axis: the new axis. A string creates an axis of that name with size `len(trees)`; an `Axis` must have that
            size.
        index: position of the new axis in each `NamedArray`, as in `ainmax.feidhm.stack`.

    Returns:
        A tree with the structure of `trees[0]`.
    """
    trees = list(trees)
    if not trees:
        raise ValueError("stack: `trees` must contain at least one tree")
    first_leaves, treedef = flatten(trees[0])
    columns = [first_leaves]
    for k, tree in enumerate(trees[1:], 1):
        tree_leaves, tree_def = flatten(tree)
        if tree_def != treedef:
            raise TypeError(f"stack: tree {k} has structure {tree_def}, expected {treedef}")
        columns.append(tree_leaves)

    def stack_leaf(i: int) -> Any:
        leaf = first_leaves[i]
        if is_named_array(leaf):
            return _stack_arrays([column[i] for column in columns], axis, index=index)
        if is_jax_array(leaf):
            raise TypeError(
                f"stack: cannot stack a plain array leaf of shape {leaf.shape}; wrap it as a NamedArray with "
                "`ainmax.array` or partition it out first"
            )
        return leaf

    return jax.tree.unflatten(treedef, [stack_leaf(i) for i in range(len(first_leaves))])


def unstack(tree: Any, axis: AxisLike) -> list[Any]:
    """Split a tree along a named axis into a list of trees, removing the axis.

    The inverse of `stack`. Every `NamedArray` with the axis is split with `ainmax.feidhm.unstack`; every other leaf,
    including a `NamedArray` without the axis, is shared by all the results (as `scan` and `vmap` treat arguments
    without the mapped axis).

    Args:
        tree: the tree to split.
        axis: the axis to split along, by name or `Axis`. At least one `NamedArray` must have it, and all that have it
            must agree on its size (and on the `Axis` itself, if one is given).

    Returns:
        A list of `size` trees with the structure of `tree`.
    """
    if not isinstance(axis, (str, Axis)) or (isinstance(axis, Axis) and axis.name is None):
        raise TypeError(f"unstack: `axis` must be an axis name or a named `Axis`, got {axis!r}")
    name = axis if isinstance(axis, str) else axis.name
    assert name is not None
    tree_leaves, treedef = flatten(tree)

    split: dict[int, tuple[Any, ...]] = {}
    size = axis.size if isinstance(axis, Axis) else None
    for i, leaf in enumerate(tree_leaves):
        position = axis_index(leaf.axes, name) if is_named_array(leaf) else None
        if position is None:
            continue
        found = leaf.axes[position]
        if size is not None and found.size != size:
            raise ValueError(f"unstack: axis {name!r} has size {found.size} in {leaf.axes}, expected size {size}")
        size = found.size
        split[i] = _unstack_array(leaf, name)
    if not split:
        raise ValueError(f"unstack: no NamedArray in the tree has axis {name!r}")
    assert size is not None

    return [
        jax.tree.unflatten(treedef, [split[i][k] if i in split else leaf for i, leaf in enumerate(tree_leaves)])
        for k in range(size)
    ]


# Deferred values


class Deferred[T](eqx.Module):
    """A pytree node that computes its value when realized."""

    @abstractmethod
    def realize(self) -> T:
        """Compute the value after any deferred descendants have been realized."""


def is_deferred(value: Any) -> bool:
    """Return whether the value is a deferred pytree node."""
    return isinstance(value, Deferred)


class Parameterized[T](Deferred[T]):
    """A value computed by calling a function with stored arguments.

    `fn` is an ordinary (non-static) field, so a callable pytree such as an `eqx.Module` or `jax.tree_util.Partial`
    contributes its arrays as leaves: they are differentiated and traced rather than baked into the compiled function.
    A plain function is a non-array leaf, which `eqx.filter_jit` and friends treat as static; use the `eqx.filter_*`
    transformations (or partition the tree first) rather than bare `jax.jit`.
    """

    fn: Callable[..., T]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]

    def __init__(self, fn: Callable[..., T], /, *args: Any, **kwargs: Any):
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def realize(self) -> T:
        return self.fn(*self.args, **self.kwargs)


class NonTrainable[T](Deferred[T]):
    """A value whose inexact array leaves receive zero gradients on realization.

    A zero gradient does not stop every optimizer from changing the value: weight decay, for example, does not depend
    on the gradient. Use `partition_trainable` to keep `NonTrainable` values away from the optimizer.
    """

    value: T

    def realize(self) -> T:
        return jax.tree.map(
            lambda leaf: jax.lax.stop_gradient(leaf) if is_inexact_arrayish(leaf) else leaf,
            self.value,
        )


def parameterize[T](fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> Parameterized[T]:
    """Defer calling a function with the given arguments until realization."""
    return Parameterized(fn, *args, **kwargs)


def non_trainable(tree: Any) -> Any:
    """Wrap inexact arrays, treating each NamedArray as a single node.

    Realize the result inside the differentiated function to stop gradients, and use `partition_trainable` to keep the
    wrapped values out of the optimizer.
    """

    def wrap(leaf):
        return NonTrainable(leaf) if is_inexact_arrayish(leaf) else leaf

    return jax.tree.map(
        wrap,
        tree,
        is_leaf=lambda node: is_named_array(node) or isinstance(node, NonTrainable),
    )


def _is_trainable_leaf(node: Any) -> bool:
    return is_named_array(node) or isinstance(node, NonTrainable)


def is_trainable(node: Any) -> bool:
    """Return whether `node` is an inexact array or `NamedArray` that is not wrapped in `NonTrainable`.

    A `NonTrainable` is a pytree, so a filter only sees it whole when it is a leaf. Prefer `partition_trainable`; when
    filtering directly, also pass `is_leaf=lambda x: isinstance(x, NonTrainable) or is_named_array(x)`, otherwise the
    arrays inside a `NonTrainable` are visited on their own and look trainable.
    """
    return not isinstance(node, NonTrainable) and is_inexact_arrayish(node)


def partition_trainable(tree: Any) -> tuple[Any, Any]:
    """Split `tree` into `(trainable, frozen)` with `eqx.partition`; recombine them with `combine_trainable`.

    `trainable` holds the inexact arrays and `NamedArray`s outside any `NonTrainable`, and is what should be passed to
    the optimizer. `frozen` holds everything else, including every `NonTrainable` whole. Each `NamedArray` is kept or
    dropped as a unit.
    """
    return eqx.partition(tree, is_trainable, is_leaf=_is_trainable_leaf)


def combine_trainable(trainable: Any, frozen: Any) -> Any:
    """Inverse of `partition_trainable`: merge the two parts back into one tree."""
    return eqx.combine(trainable, frozen, is_leaf=_is_trainable_leaf)


def realize(tree: Any) -> Any:
    """Replace deferred nodes with their values, processing descendants first.

    A deferred node whose `realize` returns another deferred value is realized again until a non-deferred value is
    produced.
    """

    def visit(node):
        while is_deferred(node):
            inner = jax.tree.map(visit, node, is_leaf=lambda x, node=node: x is not node and is_deferred(x))
            node = inner.realize()
        return node

    return jax.tree.map(visit, tree, is_leaf=is_deferred)


def realizable[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Realize positional and keyword arguments, including method receivers."""

    @wraps(fn)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        realized_args, realized_kwargs = realize((args, kwargs))
        return fn(*realized_args, **realized_kwargs)

    return wrapped
