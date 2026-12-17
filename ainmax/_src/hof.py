from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial, wraps
from math import isqrt
from typing import Any, Literal, overload, ParamSpec

import jax
import jax.numpy as jnp
from jax import Array

from ainmax._src.axis import Axis, AxisSelection
from ainmax._src.axis_util import axis_index, axis_selection_to_tuple, check_unique_axis_names
from ainmax._src.feidhm import array, transpose
from ainmax._src.filters import is_named_array
from ainmax._src.tree import _align_like
from ainmax._src.typing import NamedArray


P = ParamSpec("P")


def _resolve_positions(leaf: NamedArray, refs) -> tuple[int | None, ...]:
    positions = []
    for r in refs:
        p = axis_index(leaf.axes, r)  # raises on ambiguous names
        if p is None and isinstance(r, int):
            raise ValueError(f"vmap: positional axis {r} is out of range for axes {leaf.axes}")
        positions.append(p)
    found = [p for p in positions if p is not None]
    if len(found) != len(set(found)):
        raise ValueError(f"vmap: several selectors in {refs} resolve to the same axis of {leaf.axes}")
    return tuple(positions)


def _level_in_axis(positions, k):
    """in_axes entry for level k: outer levels have already stripped their axes."""
    p = positions[k]
    if p is None:
        return None
    return p - sum(q is not None and q < p for q in positions[:k])


def _unify_mapped_axes(leaves, all_positions, refs) -> tuple[Axis, ...]:
    mapped: list[Axis | None] = [None] * len(refs)
    for leaf, positions in zip(leaves, all_positions):
        if positions is None:
            continue
        for k, p in enumerate(positions):
            if p is None:
                continue
            ax, cur = leaf.axes[p], mapped[k]
            if cur is None:
                mapped[k] = ax
                continue
            if cur.size != ax.size:
                raise ValueError(f"vmap: axis {refs[k]!r} has inconsistent sizes: {cur.size} vs {ax.size}")
            if cur.name is not None and ax.name is not None and cur.name != ax.name:
                raise ValueError(f"vmap: selector {refs[k]!r} hits differently named axes {cur.name!r}/{ax.name!r}")
            if cur.name is None:
                mapped[k] = ax

    result: list[Axis] = []
    for k, m in enumerate(mapped):
        if m is None:
            raise ValueError(f"vmap: no argument has axis {refs[k]!r}")
        result.append(m)
    return tuple(result)


@overload
def vmap(
    fn: Callable[P, Array],
    in_axes: AxisSelection,
    out_axes: AxisSelection | None = None,
) -> Callable[P, NamedArray]: ...


@overload
def vmap(
    fn: Callable[P, NamedArray],
    in_axes: AxisSelection,
    out_axes: AxisSelection | None = None,
) -> Callable[P, NamedArray]: ...


@overload
def vmap(
    fn: Callable[P, Any],
    in_axes: AxisSelection,
    out_axes: AxisSelection | None = None,
) -> Callable[P, Any]: ...


def vmap(fn: Callable[..., Any], in_axes: AxisSelection, out_axes: AxisSelection | None = None) -> Callable[..., Any]:
    """Vectorize `fn` over one or more axes of its `NamedArray` arguments.

    Every array leaf returned by `fn` is wrapped as a `NamedArray` after mapping. Existing `NamedArray` outputs
    retain their non-mapped axes, with the mapped axes prepended. Plain array outputs receive anonymous axes for
    their unmapped dimensions. Consequently, this transformation changes the callable's return type: a function
    returning an `Array` produces a `NamedArray` when vectorized.

    Args:
        fn: function to vectorize. Arguments and outputs may be arbitrary pytrees whose leaves are array-like or
            `NamedArray` values.
        in_axes: axes to map over, selected by name, `Axis` or position. The first selector becomes the outermost
            mapped axis in the output.
        out_axes: optional reordering of each `NamedArray` output's axes, applied via `transpose` after mapping.
            Unlike `jax.vmap`, this is *not* the position at which the mapped axes are inserted.

    Note:
        The overloads precisely cover single `Array` and `NamedArray` returns. Arbitrary output pytrees fall back
        to `Any`, because Python's type system cannot currently express a recursive type-level mapping over an
        arbitrary pytree.
    """

    if not callable(fn):
        raise TypeError(f"vmap: expected a callable, got {type(fn).__name__}")
    refs = axis_selection_to_tuple(in_axes)
    if not refs:
        raise ValueError("vmap: `axis` must select at least one axis")

    @wraps(fn)
    def wrapped(*args, **kwargs):
        leaves, treedef = jax.tree.flatten((args, kwargs), is_leaf=is_named_array)
        positions = [_resolve_positions(l, refs) if is_named_array(l) else None for l in leaves]
        mapped = _unify_mapped_axes(leaves, positions, refs)
        raw_leaves = [l.array if is_named_array(l) else l for l in leaves]
        out_cell: list = []

        def core(*raw):
            rebuilt = []
            for leaf, pos, r in zip(leaves, positions, raw):
                if pos is None:
                    rebuilt.append(r)
                    continue
                drop = {p for p in pos if p is not None}
                rebuilt.append(array(r, tuple(a for i, a in enumerate(leaf.axes) if i not in drop)))
            a, kw = jax.tree.unflatten(treedef, rebuilt)
            out_leaves, out_def = jax.tree.flatten(fn(*a, **kw), is_leaf=is_named_array)
            out_cell[:] = [out_def, [o.axes if is_named_array(o) else None for o in out_leaves]]
            return [o.array if is_named_array(o) else o for o in out_leaves]

        f = core
        for k in reversed(range(len(refs))):
            in_axes = tuple(None if pos is None else _level_in_axis(pos, k) for pos in positions)
            f = jax.vmap(f, in_axes=in_axes, out_axes=0, axis_name=mapped[k].name)
        raw_out = f(*raw_leaves)

        out_def, out_axes_info = out_cell
        wrapped_out = []
        for o, info in zip(raw_out, out_axes_info):
            if info is None:  # plain array: mapped axes named, the rest anonymous
                info = tuple(Axis(s) for s in o.shape[len(mapped) :])
            axes = mapped + tuple(info)
            check_unique_axis_names(axes)
            wrapped_out.append(array(o, axes))
        out = jax.tree.unflatten(out_def, wrapped_out)

        if out_axes is not None:
            out = jax.tree.map(
                lambda l: transpose(l, out_axes) if is_named_array(l) else l, out, is_leaf=is_named_array
            )
        return out

    return wrapped


# scan / fold

CheckpointPolicy = Callable[..., bool]
"""A `jax.checkpoint_policies.*` policy (or any callable accepted by `jax.checkpoint(policy=...)`)."""


def _as_policy(remat: bool | CheckpointPolicy) -> CheckpointPolicy | None:
    return remat if callable(remat) else None


def _scan_length(xs, length: int | None) -> int:
    leaves = jax.tree.leaves(xs)
    if length is None:
        if not leaves:
            raise ValueError("checkpointed_scan: `length` is required when `xs` has no leaves")
        length = leaves[0].shape[0]
    for leaf in leaves:
        if leaf.shape[:1] != (length,):
            raise ValueError(f"checkpointed_scan: expected leading dimension {length}, got shape {leaf.shape}")
    return int(length)


def checkpointed_scan(
    f: Callable,
    init: Any,
    xs: Any = None,
    length: int | None = None,
    *,
    block_size: int | Literal["sqrt"] = "sqrt",
    policy: CheckpointPolicy | None = None,
    reverse: bool = False,
    unroll: int = 1,
):
    """`jax.lax.scan` that stores one carry per block of `block_size` steps and recomputes the rest.

    The scan is split into blocks. An outer `lax.scan` runs over the blocks with a `jax.checkpoint`-ed body, and an
    inner `lax.scan` runs over the steps of one block. In reverse mode only the carries at block boundaries are kept;
    each block is recomputed once when its cotangent is needed. With `block_size ~ sqrt(n)` that is O(sqrt(n)) stored
    carries plus O(sqrt(n)) live residuals during the recompute, for about one extra forward pass. If `block_size`
    does not divide `n`, the remaining `n % block_size` steps run in a plain, uncheckpointed scan.

    Args:
        f, init, xs, length, reverse, unroll: as in `jax.lax.scan`. `unroll` applies to the inner scan.
        block_size: steps per checkpointed block, or `"sqrt"` for `isqrt(n)`. A value `>= n` degrades to
            checkpointing every step.
        policy: a `jax.checkpoint_policies` policy for what to save *inside* a block (default: save nothing).
    """
    n = _scan_length(xs, length)
    b = isqrt(n) if block_size == "sqrt" else block_size
    if not isinstance(b, int) or (n > 0 and b < 1):
        raise ValueError(f"checkpointed_scan: block_size must be a positive int or 'sqrt', got {block_size!r}")

    ckpt = partial(jax.checkpoint, policy=policy, prevent_cse=False)  # scan already prevents CSE
    if n == 0 or b >= n:
        return jax.lax.scan(ckpt(f), init, xs, length=n, reverse=reverse, unroll=unroll)

    n_blocks, rem = divmod(n, b)
    main = n_blocks * b
    head = jax.tree.map(lambda x: x[:main].reshape(n_blocks, b, *x.shape[1:]), xs)
    tail = jax.tree.map(lambda x: x[main:], xs)

    @ckpt
    def block(carry, xb):
        return jax.lax.scan(f, carry, xb, length=b, reverse=reverse, unroll=unroll)

    def run_head(carry):
        carry, ys = jax.lax.scan(block, carry, head, length=n_blocks, reverse=reverse)
        return carry, jax.tree.map(lambda y: y.reshape(main, *y.shape[2:]), ys)

    def run_tail(carry):
        return jax.lax.scan(f, carry, tail, length=rem, reverse=reverse, unroll=unroll)

    if rem == 0:
        return run_head(init)
    if reverse:  # the tail holds the *last* steps, which a reverse scan visits first
        carry, ys_tail = run_tail(init)
        carry, ys_head = run_head(carry)
    else:
        carry, ys_head = run_head(init)
        carry, ys_tail = run_tail(carry)
    return carry, jax.tree.map(lambda h, t: jnp.concatenate([h, t]), ys_head, ys_tail)


@partial(jax.tree_util.register_dataclass, data_fields=["array"], meta_fields=["axes"])
@dataclass(frozen=True)
class _Staged:
    """An array plus its axes, as a pytree node that does *not* validate shape against axes.

    `jax.lax.scan` stacks `ys` along a new leading dimension that the body's `NamedArray` axes do not describe. Staged
    values travel through JAX with their axes intact, and get the scanned axis prepended once the scan is done.
    """

    array: Any
    axes: tuple[Axis, ...]


def _is_staged(x) -> bool:
    return isinstance(x, _Staged)


def _stage(leaf) -> _Staged:
    if is_named_array(leaf):
        return _Staged(leaf.array, leaf.axes)
    leaf = jnp.asarray(leaf)
    return _Staged(leaf, tuple(Axis(s) for s in leaf.shape))


def _unstage(ys, mapped: Axis, out_axes: AxisSelection | None):
    """Turn stacked `_Staged` outputs into `NamedArray`s with `mapped` prepended, then apply `out_axes`."""

    def finish(s: _Staged):
        axes = (mapped, *s.axes)
        check_unique_axis_names(axes)
        return array(s.array, axes)

    ys = jax.tree.map(finish, ys, is_leaf=_is_staged)
    if out_axes is not None:
        ys = jax.tree.map(lambda l: transpose(l, out_axes) if is_named_array(l) else l, ys, is_leaf=is_named_array)
    return ys


@dataclass(frozen=True)
class _SequenceSplit:
    """The arguments of a sequential map (`scan`, `map`) split into the per-step slices and everything else.

    `xs` holds the raw arrays of every `NamedArray` argument that has the selected axis, with that axis moved to the
    front. `rebuild` turns one step's slices back into `(args, kwargs)`, leaving all other arguments unchanged.
    """

    leaves: list[Any]
    treedef: Any
    positions: list[int]
    scanned: list[int]
    mapped: Axis
    xs: list[Array]

    @classmethod
    def of(cls, who: str, ref, args: tuple, kwargs: dict) -> "_SequenceSplit":
        leaves, treedef = jax.tree.flatten((args, kwargs), is_leaf=is_named_array)
        all_positions = [_resolve_positions(l, (ref,)) if is_named_array(l) else None for l in leaves]
        scanned = [i for i, p in enumerate(all_positions) if p is not None and p[0] is not None]
        if scanned:
            (mapped,) = _unify_mapped_axes(leaves, all_positions, (ref,))
        elif isinstance(ref, Axis):
            mapped = ref
        else:
            raise ValueError(f"{who}: no argument has axis {ref!r}; pass an `Axis` to run without inputs")

        positions = []
        for i in scanned:
            position = all_positions[i]
            assert position is not None and position[0] is not None
            positions.append(position[0])
        xs = [jnp.moveaxis(leaves[i].array, p, 0) for i, p in zip(scanned, positions)]
        return cls(leaves, treedef, positions, scanned, mapped, xs)

    def rebuild(self, x_slices) -> tuple[tuple, dict]:
        rebuilt = list(self.leaves)
        for i, p, x in zip(self.scanned, self.positions, x_slices):
            axes = self.leaves[i].axes
            rebuilt[i] = array(x, axes[:p] + axes[p + 1 :])
        return jax.tree.unflatten(self.treedef, rebuilt)


def _unwrap_scalar(who: str, what: str, x):
    """The raw value of a 0-d `NamedArray`; other values are returned unchanged."""
    if not is_named_array(x):
        return x
    if x.ndim != 0:
        raise ValueError(f"{who}: {what} must be a scalar, got a NamedArray with axes {x.axes}")
    return x.array


def scan(
    fn: Callable,
    axis: AxisSelection,
    *,
    remat: bool | CheckpointPolicy = False,
    block_size: int | Literal["sqrt"] | None = None,
    reverse: bool = False,
    unroll: int = 1,
    out_axes: AxisSelection | None = None,
) -> Callable:
    """Scan `fn` over one axis of its `NamedArray` arguments. Curried: `scan(fn, axis)(init, *xs, **kw)`.

    `fn(carry, *x, **kw) -> (carry, y)`, with the scanned axis removed from every `NamedArray` that had it. As in
    `vmap`, arguments without the axis (including plain arrays) are not scanned; they are passed to every step
    unchanged. The carry's pytree structure and axes must be the same on input and output; a `NamedArray` carry
    returned with its (fully named) axes in a different order is transposed back to the order of `init`.
    Every `NamedArray` (and plain array) in `y` is stacked with the scanned axis first.

    Args:
        fn: step function.
        axis: the axis to scan over, by name, `Axis` or position. Pass an `Axis` (not a name) to scan with no scanned
            inputs, like `lax.scan(..., length=n)`.
        remat: `False`: save everything JAX would save. `True`: `jax.checkpoint` each step, so only the step inputs
            (carry and `x`) are stored. A `jax.checkpoint_policies` policy: `jax.checkpoint` each step with that
            policy. Policies that refer to names can use `jax.ad_checkpoint.checkpoint_name` inside `fn`.
        block_size: if set, checkpoint blocks of this many steps instead of single steps (see `checkpointed_scan`);
            `"sqrt"` picks `isqrt(n)`. Implies checkpointing; `remat` then only chooses the policy used within a block.
        reverse, unroll: as in `jax.lax.scan`.
        out_axes: optional reordering of every `NamedArray` in `ys`, applied with `transpose` after scanning.
    """
    if not callable(fn):
        raise TypeError(f"scan: expected a callable, got {type(fn).__name__}")
    refs = axis_selection_to_tuple(axis)
    if len(refs) != 1:
        raise ValueError(f"scan: expected exactly one axis, got {refs}; nest scans to scan over several axes")
    (ref,) = refs

    @wraps(fn)
    def wrapped(init, *args, **kwargs):
        split = _SequenceSplit.of("scan", ref, args, kwargs)
        mapped, xs = split.mapped, split.xs

        def step(carry, x_slices):
            a, kw = split.rebuild(x_slices)
            new_carry, y = fn(carry, *a, **kw)
            new_carry = _align_like("scan", "the carry returned by `fn`", carry, new_carry)
            return new_carry, jax.tree.map(_stage, y, is_leaf=is_named_array)

        policy = _as_policy(remat)
        if block_size is not None:
            carry, ys = checkpointed_scan(
                step, init, xs, mapped.size, block_size=block_size, policy=policy, reverse=reverse, unroll=unroll
            )
        else:
            body = jax.checkpoint(step, policy=policy, prevent_cse=False) if remat is not False else step
            carry, ys = jax.lax.scan(body, init, xs, length=mapped.size, reverse=reverse, unroll=unroll)

        return carry, _unstage(ys, mapped, out_axes)

    return wrapped


def fold(
    fn: Callable,
    axis: AxisSelection,
    *,
    remat: bool | CheckpointPolicy = False,
    block_size: int | Literal["sqrt"] | None = None,
    reverse: bool = False,
    unroll: int = 1,
) -> Callable:
    """Like `scan`, but `fn(carry, *x, **kw) -> carry` and only the final carry is returned (no `ys`)."""

    def step(carry, *args, **kwargs):
        return fn(carry, *args, **kwargs), None

    scanned = scan(step, axis, remat=remat, block_size=block_size, reverse=reverse, unroll=unroll)

    @wraps(fn)
    def wrapped(init, *args, **kwargs):
        return scanned(init, *args, **kwargs)[0]

    return wrapped


# map / associative_scan


def map(
    fn: Callable,
    axis: AxisSelection,
    *,
    batch_size: int | None = None,
    out_axes: AxisSelection | None = None,
) -> Callable:
    """Map `fn` sequentially over one axis of its `NamedArray` arguments. Curried: `map(fn, axis)(*xs, **kw)`.

    The sequential counterpart of `vmap`, built on `jax.lax.map`: `fn(*x, **kw) -> y` is called once per index of the
    axis (or once per batch, with `batch_size`), trading parallelism for memory. Argument handling is as in `scan`:
    the axis is removed from every `NamedArray` that has it, and other arguments are passed to every call unchanged.
    Every `NamedArray` (and plain array) in `y` is stacked with the mapped axis first.

    Args:
        fn: function to map.
        axis: the axis to map over, by name, `Axis` or position. Pass an `Axis` to call `fn` `axis.size` times with no
            mapped inputs.
        batch_size: as in `jax.lax.map`: if set, `fn` is `jax.vmap`-ed over batches of this many indices, and any
            remainder is handled by a separate call.
        out_axes: optional reordering of every `NamedArray` in the output, applied with `transpose` after mapping.

    Note:
        Shadows the builtin `map` inside `ainmax`; import it qualified (`ainmax.map`) to avoid confusion.
    """
    if not callable(fn):
        raise TypeError(f"map: expected a callable, got {type(fn).__name__}")
    refs = axis_selection_to_tuple(axis)
    if len(refs) != 1:
        raise ValueError(f"map: expected exactly one axis, got {refs}; use `vmap` or nest maps for several axes")
    (ref,) = refs

    @wraps(fn)
    def wrapped(*args, **kwargs):
        split = _SequenceSplit.of("map", ref, args, kwargs)
        # `lax.map` takes its length from `xs`; a placeholder stands in when nothing is mapped.
        xs = split.xs or [jnp.zeros((split.mapped.size,), dtype=bool)]

        def step(x_slices):
            a, kw = split.rebuild(x_slices)
            return jax.tree.map(_stage, fn(*a, **kw), is_leaf=is_named_array)

        return _unstage(jax.lax.map(step, xs, batch_size=batch_size), split.mapped, out_axes)

    return wrapped


def associative_scan(fn: Callable, axis: AxisSelection, *, reverse: bool = False) -> Callable:
    """Parallel prefix scan of an associative `fn` along one named axis. Curried: `associative_scan(fn, axis)(elems)`.

    Built on `jax.lax.associative_scan`. `fn(a, b) -> c` combines two pytrees with the structure of `elems`, in which
    each `NamedArray` still has the scanned axis (in its original position) but with some shared length `k`; `fn` must
    act elementwise along that axis and be associative. Its outputs must have the same axes as its inputs, in any order
    if the axes are fully named. The result has the structure, axes and axis order of `elems`.

    Args:
        fn: associative combining function.
        axis: the axis to scan along, by name, `Axis` or position. Every leaf of `elems` must be a `NamedArray`
            with this axis.
        reverse: scan from the end of the axis instead of the start.

    Example:
        A cumulative sum is `associative_scan(lambda a, b: a + b, "time")(x)`; a first-order linear recurrence
        `h_t = a_t * h_{t-1} + b_t` is
        `associative_scan(lambda l, r: (l[0] * r[0], r[0] * l[1] + r[1]), "time")((a, b))[1]`.
    """
    if not callable(fn):
        raise TypeError(f"associative_scan: expected a callable, got {type(fn).__name__}")
    refs = axis_selection_to_tuple(axis)
    if len(refs) != 1:
        raise ValueError(f"associative_scan: expected exactly one axis, got {refs}")
    (ref,) = refs

    def wrapped(elems):
        leaves, treedef = jax.tree.flatten(elems, is_leaf=is_named_array)
        if not leaves:
            raise ValueError("associative_scan: `elems` has no leaves")
        positions = []
        for leaf in leaves:
            if not is_named_array(leaf):
                raise TypeError(
                    f"associative_scan: every leaf of `elems` must be a NamedArray, got {type(leaf).__name__}"
                )
            (p,) = _resolve_positions(leaf, refs)
            if p is None:
                raise ValueError(f"associative_scan: every leaf must have axis {ref!r}, got axes {leaf.axes}")
            positions.append(p)
        _unify_mapped_axes(leaves, [(p,) for p in positions], refs)  # validates sizes and names agree

        def wrap(raw: list[Array], n: int):
            out = []
            for leaf, p, x in zip(leaves, positions, raw):
                axes = leaf.axes[:p] + (leaf.axes[p].resize(n),) + leaf.axes[p + 1 :]
                out.append(array(jnp.moveaxis(x, 0, p), axes))
            return jax.tree.unflatten(treedef, out)

        def combine(a_raw: list[Array], b_raw: list[Array]) -> list[Array]:
            n = a_raw[0].shape[0]
            if n == 0:  # `lax.associative_scan` may combine empty slices; `Axis` cannot describe them
                return a_raw
            a = wrap(a_raw, n)
            out = _align_like("associative_scan", "the output of `fn`", a, fn(a, wrap(b_raw, n)))
            out_leaves = jax.tree.leaves(out, is_leaf=is_named_array)
            if not all(is_named_array(o) for o in out_leaves):
                raise TypeError("associative_scan: every leaf returned by `fn` must be a NamedArray")
            return [jnp.moveaxis(o.array, p, 0) for o, p in zip(out_leaves, positions)]

        raw = [jnp.moveaxis(leaf.array, p, 0) for leaf, p in zip(leaves, positions)]
        result = jax.lax.associative_scan(combine, raw, reverse=reverse, axis=0)
        out = [array(jnp.moveaxis(r, 0, p), leaf.axes) for leaf, p, r in zip(leaves, positions, result)]
        return jax.tree.unflatten(treedef, out)

    return wrapped


# cond / switch / while_loop / fori_loop


def cond(pred, true_fn: Callable, false_fn: Callable, *operands):
    """`jax.lax.cond` for `NamedArray`s.

    `pred` may be a scalar `NamedArray`. Both branches must return the same pytree structure and the same axes; a
    `NamedArray` from `false_fn` whose (fully named) axes are a permutation of `true_fn`'s is transposed to match
    `true_fn`'s axis order, rather than rejected.
    """
    pred = _unwrap_scalar("cond", "`pred`", pred)
    ref = jax.eval_shape(true_fn, *operands)

    def aligned_false_fn(*ops):
        return _align_like("cond", "the output of `false_fn`", ref, false_fn(*ops))

    return jax.lax.cond(pred, true_fn, aligned_false_fn, *operands)


def switch(index, branches: Sequence[Callable], *operands):
    """`jax.lax.switch` for `NamedArray`s.

    `index` may be a scalar `NamedArray`; as in `jax.lax.switch` it is clamped to `[0, len(branches) - 1]`. Every
    branch must return the same pytree structure and axes as `branches[0]`, up to the order of fully named axes, which
    is aligned to that of `branches[0]`.
    """
    branches = tuple(branches)
    if not branches:
        raise ValueError("switch: `branches` must contain at least one callable")
    index = _unwrap_scalar("switch", "`index`", index)
    ref = jax.eval_shape(branches[0], *operands)

    def aligned(k: int, branch: Callable) -> Callable:
        def run(*ops):
            return _align_like("switch", f"the output of branch {k}", ref, branch(*ops))

        return run

    return jax.lax.switch(index, [branches[0], *(aligned(k, b) for k, b in enumerate(branches[1:], 1))], *operands)


def while_loop(cond_fun: Callable, body_fun: Callable, init_val):
    """`jax.lax.while_loop` for `NamedArray`s.

    `cond_fun` may return a scalar `NamedArray`. `body_fun` must return a value with the structure and axes of
    `init_val`; fully named axes returned in a different order are transposed back to the order of `init_val`.
    """

    def cond_wrapped(val):
        return _unwrap_scalar("while_loop", "the output of `cond_fun`", cond_fun(val))

    def body_wrapped(val):
        return _align_like("while_loop", "the output of `body_fun`", val, body_fun(val))

    return jax.lax.while_loop(cond_wrapped, body_wrapped, init_val)


def fori_loop(lower, upper, body_fun: Callable, init_val, *, unroll: int | bool | None = None):
    """`jax.lax.fori_loop` for `NamedArray`s.

    `lower` and `upper` may be scalar `NamedArray`s. `body_fun(i, val)` must return a value with the structure and axes
    of `init_val`; fully named axes returned in a different order are transposed back to the order of `init_val`.
    """
    lower = _unwrap_scalar("fori_loop", "`lower`", lower)
    upper = _unwrap_scalar("fori_loop", "`upper`", upper)

    def body_wrapped(i, val):
        return _align_like("fori_loop", "the output of `body_fun`", val, body_fun(i, val))

    return jax.lax.fori_loop(lower, upper, body_wrapped, init_val, unroll=unroll)
