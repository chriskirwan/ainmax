import math
import operator
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from equinox import filter_jit
from jax.lax import PrecisionLike
from jax.typing import DTypeLike

from ainmax._src.axis import Axis, validate_axis_name
from ainmax._src.feidhm import array, ensure_named, ensure_named_tuple
from ainmax._src.sharding import resolve_sharding, ShardingLike
from ainmax._src.typing import NamedArray, NamedArrayLike


class SubscriptError(ValueError):
    """Invalid pattern, or pattern/operand mismatch. Points at the offending character when known."""

    def __init__(self, message: str, text: str, pos: int | None = None):
        if pos is None:
            full = f"{message}\n  in pattern: {text!r}"
        else:
            full = f"{message}\n  {text}\n  {' ' * pos}^"
        super().__init__(full)
        self._init_args = (message, text, pos)

    def __reduce__(self):  # keeps the exception picklable (multiprocessing, pytest-xdist)
        return type(self), self._init_args


@dataclass(frozen=True)
class AxisSubscript:
    name: str
    alias: str | None = None
    pos: int = field(default=0, compare=False)

    @property
    def label(self) -> str:
        return self.alias if self.alias is not None else self.name


@dataclass(frozen=True)
class EllipsisSubscript:
    pos: int = field(default=0, compare=False)


@dataclass(frozen=True)
class GroupSubscript:
    axes: tuple[AxisSubscript | EllipsisSubscript, ...]
    pos: int = field(default=0, compare=False)
    name: str | None = None


EinopsSubscript = AxisSubscript | EllipsisSubscript | GroupSubscript


@dataclass(frozen=True)
class EinopsPattern:
    text: str
    lhs: tuple[tuple[EinopsSubscript, ...], ...]
    rhs: tuple[EinopsSubscript, ...] | None  # no "->" given


_NAME_START = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_NAME_CHARS = _NAME_START | frozenset("0123456789")
_PUNCTUATION = frozenset("(),:")


@dataclass(frozen=True, slots=True)
class SubscriptToken:
    kind: str  # "name", "...", "->", or the punctuation character itself
    value: str
    pos: int


def tokenize_subscripts(subscripts: str) -> tuple[SubscriptToken, ...]:
    tokens: list[SubscriptToken] = []
    i, n = 0, len(subscripts)
    while i < n:
        ch = subscripts[i]
        if ch.isspace():
            i += 1
        elif ch in _NAME_START:
            end = i + 1
            while end < n and subscripts[end] in _NAME_CHARS:
                end += 1
            word = subscripts[i:end]
            try:
                validate_axis_name(word)
            except ValueError as exc:
                raise SubscriptError(str(exc), subscripts, i) from exc
            tokens.append(SubscriptToken("name", word, i))
            i = end
        elif ch in _PUNCTUATION:
            tokens.append(SubscriptToken(ch, ch, i))
            i += 1
        elif subscripts.startswith("...", i):
            tokens.append(SubscriptToken("...", "...", i))
            i += 3
        elif subscripts.startswith("->", i):
            tokens.append(SubscriptToken("->", "->", i))
            i += 2
        elif ch == "-":
            raise SubscriptError("unexpected '-' (did you mean '->'?)", subscripts, i)
        elif ch == ".":
            raise SubscriptError("unexpected '.' (did you mean '...'?)", subscripts, i)
        elif ch.isdigit():
            raise SubscriptError(
                "axis names cannot start with a digit (write '()' for a size-1 axis in `rearrange`)", subscripts, i
            )
        else:
            raise SubscriptError(f"unexpected character {ch!r}", subscripts, i)
    return tuple(tokens)


class SubscriptParser:
    """Recursive-descent parser for the grammar::

    pattern := term (',' term)* ['->' term]
    term    := item*
    item    := NAME [':' NAME] | [NAME ':'] group | '...'
    group   := '(' (NAME | '...')* ')'
    """

    def __init__(self, subscripts: str):
        self.text = subscripts
        self.tokens = tokenize_subscripts(subscripts)
        self.index = 0
        self.ellipsis_seen = False  # reset at the start of every term

    def peek(self) -> SubscriptToken | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self) -> SubscriptToken:
        token = self.peek()
        if token is None:
            raise self.error("unexpected end of pattern")
        self.index += 1
        return token

    def accept(self, kind: str) -> bool:
        token = self.peek()
        if token is not None and token.kind == kind:
            self.index += 1
            return True
        return False

    def error(self, message: str, pos: int | None = None) -> SubscriptError:
        if pos is None:
            token = self.peek()
            pos = len(self.text) if token is None else token.pos
        return SubscriptError(message, self.text, pos)

    def read_name(self) -> str:
        token = self.peek()
        if token is None or token.kind != "name":
            raise self.error("expected an axis name")
        self.index += 1
        return token.value

    def ellipsis(self, token: SubscriptToken) -> EllipsisSubscript:
        if self.ellipsis_seen:
            raise self.error("at most one '...' per term", token.pos)
        self.ellipsis_seen = True
        return EllipsisSubscript(token.pos)

    def parse_term(self) -> tuple[EinopsSubscript, ...]:
        self.ellipsis_seen = False
        items: list[EinopsSubscript] = []
        while (token := self.peek()) is not None and token.kind not in (",", "->", ")"):
            items.append(self.parse_item())
        return tuple(items)

    def parse_item(self) -> EinopsSubscript:
        token = self.take()
        match token.kind:
            case "...":
                return self.ellipsis(token)
            case "(":
                return self.parse_group(token.pos, None, token.pos)
            case "name":
                if not self.accept(":"):
                    return AxisSubscript(token.value, None, token.pos)
                follower = self.peek()
                if follower is not None and follower.kind == "(":
                    self.take()
                    return self.parse_group(follower.pos, token.value, token.pos)
                return AxisSubscript(token.value, self.read_name(), token.pos)
            case _:
                raise self.error(f"expected an axis name, got {token.value!r}", token.pos)

    def parse_group(self, open_pos: int, name: str | None, start: int) -> GroupSubscript:
        """Parse a group whose '(' has just been consumed."""
        members: list[AxisSubscript | EllipsisSubscript] = []
        while (token := self.peek()) is not None and token.kind != ")":
            self.take()
            if token.kind == "name":
                if (follower := self.peek()) is not None and follower.kind == ":":
                    raise self.error("aliases are not allowed inside a group", follower.pos)
                members.append(AxisSubscript(token.value, None, token.pos))
            elif token.kind == "...":
                members.append(self.ellipsis(token))
            elif token.kind == "(":
                raise self.error("nested groups are not allowed", token.pos)
            else:
                raise self.error(f"unexpected {token.value!r} inside a group", token.pos)
        if not self.accept(")"):
            raise self.error("unclosed '('", open_pos)
        return GroupSubscript(tuple(members), start, name)


@lru_cache(maxsize=1024)
def parse_subscripts(subscripts: str) -> EinopsPattern:
    parser = SubscriptParser(subscripts)
    inputs = [parser.parse_term()]
    while parser.accept(","):
        inputs.append(parser.parse_term())
    output = parser.parse_term() if parser.accept("->") else None
    if (token := parser.peek()) is not None:
        raise parser.error(f"unexpected {token.value!r}")
    return EinopsPattern(subscripts, tuple(inputs), output)


@dataclass(frozen=True, repr=False)
class _EllipsisLabel:
    """Implicit label of an anonymous axis covered by '...': distance from the end of the ellipsis axes."""

    dist: int

    def __repr__(self) -> str:
        return f"...[-{self.dist + 1}]"


Label = str | _EllipsisLabel


class _Bound(NamedTuple):
    labels: tuple[tuple[Label, ...], ...]  # per operand axis: one label, or several if a group splits the axis
    ellipsis: tuple[Label, ...]  # the labels covered by '...', in operand axis order


def _describe(axes: tuple[Axis, ...]) -> str:
    return "(" + ", ".join(f"{ax.name or '?'}={ax.size}" for ax in axes) + ")"


def _show(item: AxisSubscript | GroupSubscript) -> str:
    if isinstance(item, GroupSubscript):
        return "(" + " ".join(m.name if isinstance(m, AxisSubscript) else "..." for m in item.axes) + ")"
    return repr(item.name)


def bind_pattern(
    pattern: EinopsPattern,
    term: tuple[EinopsSubscript, ...],
    axes: tuple[Axis, ...],
    operand: int,
    *,
    allow_groups: bool = False,
) -> _Bound:
    """Bind one input term to the axes of one operand. Reusable by every einops-style op."""
    text = pattern.text
    where = f"operand {operand} {_describe(axes)}"
    by_name = {ax.name: i for i, ax in enumerate(axes) if ax.name is not None}
    anonymous = [i for i, ax in enumerate(axes) if ax.name is None]

    bound: list[tuple[Label, ...] | None] = [None] * len(axes)
    pending: list[tuple[AxisSubscript | GroupSubscript, tuple[Label, ...]]] = []  # bind to anonymous axes, in order
    n_before = 0  # of those, how many come before '...'
    has_ellipsis = False

    for item in term:
        if isinstance(item, EllipsisSubscript):
            has_ellipsis = True
            continue
        if isinstance(item, GroupSubscript):
            if not allow_groups:
                raise SubscriptError("axis groups '( )' are not supported here", text, item.pos)
            group_labels: list[Label] = []
            for member in item.axes:
                if isinstance(member, EllipsisSubscript):
                    raise SubscriptError("'...' is not allowed inside an input group", text, member.pos)
                group_labels.append(member.name)
            labels = tuple(group_labels)
            must_exist = item.name is not None
        else:
            labels = (item.label,)
            must_exist = item.alias is not None
        pos = by_name.get(item.name) if item.name is not None else None
        if pos is not None:
            if bound[pos] is not None:
                raise SubscriptError(f"axis {item.name!r} of {where} is bound twice", text, item.pos)
            bound[pos] = labels
        elif must_exist:
            raise SubscriptError(f"{where} has no axis named {item.name!r}", text, item.pos)
        else:
            pending.append((item, labels))
            n_before += int(not has_ellipsis)

    too_many = len(pending) > len(anonymous)
    if too_many if has_ellipsis else len(pending) != len(anonymous):
        raise SubscriptError(
            f"{where}: {len(pending)} item(s) do not name an axis ({', '.join(_show(i) for i, _ in pending)}) "
            f"but there are {len(anonymous)} anonymous axes to bind them to",
            text,
        )

    # Pending items fill the anonymous axes from both ends; what is left in the middle is covered by '...'.
    n_after = len(pending) - n_before
    head = anonymous[:n_before]
    tail = anonymous[len(anonymous) - n_after :]
    middle = anonymous[n_before : len(anonymous) - n_after]
    for (_, labels), pos in zip(pending, head + tail, strict=False):
        bound[pos] = labels
    ellipsis_axes = list(middle)
    for j, pos in enumerate(middle):
        bound[pos] = (_EllipsisLabel(len(middle) - 1 - j),)

    for i, ax in enumerate(axes):
        if bound[i] is None:
            assert ax.name is not None  # anonymous axes were all bound above
            if not has_ellipsis:
                raise SubscriptError(f"{where}: axis {ax.name!r} is not covered; name it or add '...'", text)
            bound[i] = (ax.name,)
            ellipsis_axes.append(i)

    final = tuple(b for b in bound if b is not None)
    seen: set[Label] = set()
    for labels in final:
        for lab in labels:
            if lab in seen:
                raise SubscriptError(
                    f"label {lab!r} appears twice in {where} (repeated labels are not supported)", text
                )
            seen.add(lab)
    return _Bound(final, tuple(final[i][0] for i in sorted(ellipsis_axes)))


def _ellipsis_labels(bounds: Sequence[_Bound]) -> tuple[Label, ...]:
    """The axes a '...' in the output stands for.

    With one operand: its '...' axes in their original order. With several: named axes first (first appearance), then
    anonymous axes from the leading to the trailing dimension (they are matched across operands by that distance).
    """
    if len(bounds) == 1:
        return bounds[0].ellipsis
    named = dict.fromkeys(lab for b in bounds for lab in b.ellipsis if isinstance(lab, str))
    dists = {lab.dist for b in bounds for lab in b.ellipsis if isinstance(lab, _EllipsisLabel)}
    return (*named, *(_EllipsisLabel(d) for d in sorted(dists, reverse=True)))


@dataclass(frozen=True)
class _OutAxis:
    name: str | None  # explicitly requested name; None means inherit (single labels) or anonymous (groups)
    labels: tuple[Label, ...]
    grouped: bool


def _output_axes(
    pattern: EinopsPattern,
    rhs: tuple[EinopsSubscript, ...],
    ellipsis: tuple[Label, ...],
    known: Collection[Label],
    *,
    allow_groups: bool,
) -> list[_OutAxis]:
    """Expand the output term into axes made of labels, checking that every label exists in the input."""
    text = pattern.text
    input_has_ellipsis = any(isinstance(i, EllipsisSubscript) for term in pattern.lhs for i in term)

    # A '...' in the output stands for the ellipsis axes the output does not already list explicitly.
    explicit: set[Label] = set()
    for item in rhs:
        members = item.axes if isinstance(item, GroupSubscript) else (item,)
        explicit.update(m.label for m in members if isinstance(m, AxisSubscript))
    expansion = tuple(lab for lab in ellipsis if lab not in explicit)

    def expand(item: EllipsisSubscript) -> tuple[Label, ...]:
        if not input_has_ellipsis:
            raise SubscriptError("output has '...' but no input term does", text, item.pos)
        return expansion

    def label_of(item: AxisSubscript) -> Label:
        if item.label not in known:
            raise SubscriptError(f"output label {item.label!r} does not appear in any input", text, item.pos)
        return item.label

    out: list[_OutAxis] = []
    for item in rhs:
        if isinstance(item, EllipsisSubscript):
            out.extend(_OutAxis(None, (lab,), False) for lab in expand(item))
        elif isinstance(item, GroupSubscript):
            if not allow_groups:
                raise SubscriptError("axis groups '( )' are not supported here", text, item.pos)
            labels: list[Label] = []
            for member in item.axes:
                if isinstance(member, EllipsisSubscript):
                    labels.extend(expand(member))
                else:
                    labels.append(label_of(member))
            out.append(_OutAxis(item.name, tuple(labels), True))
        else:
            name = item.name if item.alias is not None else None
            out.append(_OutAxis(name, (label_of(item),), False))
    return out


def _inherited_name(lab: Label, names: Mapping[Label, Mapping[str, None]], pattern: str) -> str | None:
    bound_names = names.get(lab, {})
    if len(bound_names) > 1:
        raise SubscriptError(
            f"label {lab!r} binds axes with different names {list(bound_names)}; write `<name>:{lab}` in the output",
            pattern,
        )
    return next(iter(bound_names), None)


def _check_unique_names(axes: Sequence[Axis], pattern: str) -> None:
    names = [ax.name for ax in axes if ax.name is not None]
    if dupes := sorted({n for n in names if names.count(n) > 1}):
        raise SubscriptError(f"output axis names are not unique: {dupes}", pattern)


def _check_no_repeats(labels: Sequence[Label], pattern: str) -> None:
    seen: set[Label] = set()
    for lab in labels:
        if lab in seen:
            raise SubscriptError(f"label {lab!r} appears twice in the output", pattern)
        seen.add(lab)


@dataclass(frozen=True)
class EinopsSignature:
    input_labels: tuple[tuple[Label, ...], ...]
    output_labels: tuple[Label, ...]
    # The same contraction in `einsum`'s interleaved form (``op0, sublist0, op1, sublist1, ..., out_sublist``).
    input_sublists: tuple[tuple[int, ...], ...]
    output_sublist: tuple[int, ...]
    output_axes: tuple[Axis, ...]


@lru_cache(maxsize=1024)
def einsum_signature(pattern: str, operand_axes: tuple[tuple[Axis, ...], ...]) -> EinopsSignature:
    parsed = parse_subscripts(pattern)
    if len(parsed.lhs) != len(operand_axes):
        raise SubscriptError(
            f"pattern has {len(parsed.lhs)} input term(s) but {len(operand_axes)} operand(s) were given", pattern
        )

    bound = [
        bind_pattern(parsed, term, axes, k)
        for k, (term, axes) in enumerate(zip(parsed.lhs, operand_axes, strict=False))
    ]
    input_labels = tuple(tuple(lab for (lab,) in b.labels) for b in bound)  # no groups: one label per axis

    sizes: dict[Label, int] = {}
    first_axis: dict[Label, Axis] = {}
    names: dict[Label, dict[str, None]] = {}  # label -> ordered set of bound axis names
    counts: dict[Label, int] = {}
    for labels, axes in zip(input_labels, operand_axes, strict=False):
        for lab, ax in zip(labels, axes, strict=False):
            if sizes.setdefault(lab, ax.size) != ax.size:
                raise SubscriptError(f"size mismatch for label {lab!r}: {sizes[lab]} vs {ax.size}", pattern)
            first_axis.setdefault(lab, ax)
            counts[lab] = counts.get(lab, 0) + 1
            if ax.name is not None:
                names.setdefault(lab, {})[ax.name] = None

    ellipsis = _ellipsis_labels(bound)
    if parsed.rhs is None:  # implicit output: the '...' axes, then every label that occurs in a single operand
        covered = set(ellipsis)
        implicit = [*ellipsis, *(lab for lab in sizes if lab not in covered and counts[lab] == 1)]
        items = [_OutAxis(None, (lab,), False) for lab in implicit]
    else:
        items = _output_axes(parsed, parsed.rhs, ellipsis, sizes, allow_groups=False)

    out_labels = tuple(lab for (lab,) in (item.labels for item in items))
    _check_no_repeats(out_labels, pattern)
    out_axes: list[Axis] = []
    for item, lab in zip(items, out_labels, strict=False):
        name = item.name if item.name is not None else _inherited_name(lab, names, pattern)
        ax = first_axis[lab]
        out_axes.append(ax if ax.name == name else replace(ax, name=name))
    _check_unique_names(out_axes, pattern)

    ids: dict[Label, int] = {}
    input_sublists = tuple(tuple(ids.setdefault(lab, len(ids)) for lab in labels) for labels in input_labels)
    return EinopsSignature(
        input_labels=input_labels,
        output_labels=out_labels,
        input_sublists=input_sublists,
        output_sublist=tuple(ids[lab] for lab in out_labels),
        output_axes=tuple(out_axes),
    )


@filter_jit
def _einsum(
    arrays: tuple[NamedArray, ...],
    pattern: str,
    optimize: str | tuple[tuple[int, ...], ...],
    precision: PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
    *,
    out_sharding: ShardingLike | None = None,
) -> NamedArray:
    signature = einsum_signature(pattern, tuple(a.axes for a in arrays))
    canonical_sharding = resolve_sharding(signature.output_axes, out_sharding, "einsum")
    path = optimize if isinstance(optimize, str) else list(optimize)
    # Interleaved operand/sublist form: no subscript string, and no limit on the number of distinct labels.
    operands = [x for a, sublist in zip(arrays, signature.input_sublists, strict=False) for x in (a.array, sublist)]
    jax_array = jnp.einsum(
        *operands,
        signature.output_sublist,
        optimize=path,
        precision=precision,
        preferred_element_type=preferred_element_type,
        out_sharding=canonical_sharding,
    )
    return array(jax_array, signature.output_axes)


def einsum(
    pattern: str,
    *operands: NamedArrayLike,
    optimize: str | Sequence[tuple[int, ...]] = "auto",
    precision: PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
    out_sharding: ShardingLike | None = None,
) -> NamedArray:
    """Einstein summation with named axes, label aliasing and anonymous-axis fallback."""
    named = ensure_named_tuple("einsum", operands)
    opt = optimize if isinstance(optimize, str) else tuple(tuple(p) for p in optimize)
    return _einsum(named, pattern, opt, precision, preferred_element_type, out_sharding=out_sharding)


_REDUCTIONS: dict[str, Callable[..., jax.Array]] = {
    "sum": jnp.sum,
    "mean": jnp.mean,
    "prod": jnp.prod,
    "max": jnp.max,
    "min": jnp.min,
    "any": jnp.any,
    "all": jnp.all,
}

Reduction = Literal["sum", "mean", "prod", "max", "min", "any", "all"] | Callable[..., jax.Array]


@dataclass(frozen=True)
class LayoutPlan:
    """How `rearrange`, `reduce` and `repeat` move the data, as a fixed sequence of `jax.numpy` steps.

    ``reshape(split_shape)`` -> ``transpose(perm)`` -> reduce the trailing `n_reduced` axes ->
    ``reshape(expand_shape)`` -> ``broadcast_to(broadcast_shape)`` -> ``reshape(output_shape)``, labelled with
    `output_axes`. Steps that would not change the array are skipped.
    """

    split_shape: tuple[int, ...]  # input with every group split into its atoms (size-1 groups dropped)
    perm: tuple[int, ...]  # kept atoms in output order, then the atoms to reduce
    n_reduced: int  # `reduce` only
    expand_shape: tuple[int, ...]  # output atoms, with 1 for each atom `repeat` adds
    broadcast_shape: tuple[int, ...]  # output atoms
    output_shape: tuple[int, ...]
    output_axes: tuple[Axis, ...]


def _split_axis(ax: Axis, labels: tuple[Label, ...], given: Mapping[str, int], text: str) -> tuple[int, ...]:
    """Sizes of the atoms `labels` that together make up `ax`; at most one may be missing from `given`."""
    known = [given.get(lab) if isinstance(lab, str) else None for lab in labels]
    missing = [lab for lab, size in zip(labels, known, strict=False) if size is None]
    rest = math.prod(size for size in known if size is not None)
    desc = f"axis {ax.name or '?'}={ax.size}"
    shown = " ".join(map(str, labels))
    if len(missing) > 1:
        raise SubscriptError(
            f"cannot infer the sizes of {missing} in ({shown}) for {desc}; give all but one as keyword arguments", text
        )
    if missing:
        if ax.size % rest:
            raise SubscriptError(f"{desc} cannot be split into ({shown}): {ax.size} is not divisible by {rest}", text)
        return tuple(size if size is not None else ax.size // rest for size in known)
    if rest != ax.size:
        raise SubscriptError(f"sizes of ({shown}) multiply to {rest} but {desc} was given", text)
    return tuple(size for size in known if size is not None)


def _new_atoms(parsed: EinopsPattern, existing: Collection[Label], given: Mapping[str, int]) -> dict[Label, int]:
    """`repeat`: the output labels that are not in the input, with their sizes (which must be given)."""
    new: dict[Label, int] = {}
    for item in parsed.rhs or ():
        members = item.axes if isinstance(item, GroupSubscript) else (item,)
        for m in members:
            if isinstance(m, AxisSubscript) and m.label not in existing and m.label not in new:
                if m.label not in given:
                    raise SubscriptError(
                        f"new axis {m.label!r} is not in the input; give its size as a keyword argument",
                        parsed.text,
                        m.pos,
                    )
                new[m.label] = given[m.label]
    return new


@lru_cache(maxsize=1024)
def layout_signature(
    op: Literal["rearrange", "reduce", "repeat"],
    pattern: str,
    axes: tuple[Axis, ...],
    sizes: tuple[tuple[str, int], ...] = (),
) -> LayoutPlan:
    """Plan a single-operand pattern op. Every input atom must appear in the output, except that `reduce` reduces the
    ones that do not; every output atom must come from the input, except that `repeat` adds the ones that do not."""
    parsed = parse_subscripts(pattern)
    if len(parsed.lhs) != 1:
        raise SubscriptError(f"{op} takes exactly one input term, got {len(parsed.lhs)}", pattern)
    if parsed.rhs is None:
        raise SubscriptError(f"{op} needs an explicit output: add '->' and the output axes", pattern)
    bound = bind_pattern(parsed, parsed.lhs[0], axes, 0, allow_groups=True)

    given = dict(sizes)
    atom_size: dict[Label, int] = {}  # every atom of the split input
    split_atoms: list[Label] = []
    plain: dict[Label, Axis] = {}  # atoms that are a whole input axis
    for ax, labels in zip(axes, bound.labels, strict=False):
        for lab, size in zip(labels, _split_axis(ax, labels, given, pattern), strict=False):
            atom_size[lab] = size
            split_atoms.append(lab)
        if len(labels) == 1:
            plain[labels[0]] = ax
    new_atoms = _new_atoms(parsed, atom_size, given) if op == "repeat" else {}
    if unused := sorted(set(given) - set(atom_size) - set(new_atoms)):
        raise SubscriptError(f"sizes were given for {unused}, which do not appear in the pattern", pattern)
    known = {**atom_size, **new_atoms}

    items = _output_axes(parsed, parsed.rhs, _ellipsis_labels([bound]), known, allow_groups=True)
    out_atoms = [lab for item in items for lab in item.labels]
    _check_no_repeats(out_atoms, pattern)
    kept = set(out_atoms)
    dropped = [lab for lab in split_atoms if lab not in kept]
    if dropped and op != "reduce":
        raise SubscriptError(
            f"input label(s) {dropped} are missing from the output; {op} cannot drop axes (use `reduce`)", pattern
        )

    names = {lab: {ax.name: None} for lab, ax in plain.items() if ax.name is not None}
    # A piece of a split axis that reuses the axis's name as its label (``h:(h a)``) inherits that name.
    names.update(
        {ax.name: {ax.name: None} for ax, labels in zip(axes, bound.labels, strict=True) if ax.name in labels}
    )
    out_axes: list[Axis] = []
    for item in items:
        size = math.prod(known[lab] for lab in item.labels)
        if item.name is not None:
            name = item.name
        elif not item.grouped:
            name = _inherited_name(item.labels[0], names, pattern)
        else:
            name = None
        template = plain.get(item.labels[0]) if not item.grouped else None
        out_axes.append(replace(template, name=name) if template is not None else Axis(size=size, name=name))
    _check_unique_names(out_axes, pattern)

    position = {lab: i for i, lab in enumerate(split_atoms)}
    return LayoutPlan(
        split_shape=tuple(atom_size[lab] for lab in split_atoms),
        perm=tuple(position[lab] for lab in (*(lab for lab in out_atoms if lab in position), *dropped)),
        n_reduced=len(dropped),
        expand_shape=tuple(atom_size.get(lab, 1) for lab in out_atoms),
        broadcast_shape=tuple(known[lab] for lab in out_atoms),
        output_shape=tuple(ax.size for ax in out_axes),
        output_axes=tuple(out_axes),
    )


@filter_jit
def _apply_layout(
    a: NamedArray,
    op: Literal["rearrange", "reduce", "repeat"],
    pattern: str,
    sizes: tuple[tuple[str, int], ...],
    reduction: Reduction | None = None,
    *,
    out_sharding: ShardingLike | None = None,
) -> NamedArray:
    plan = layout_signature(op, pattern, a.axes, sizes)
    canonical_sharding = resolve_sharding(plan.output_axes, out_sharding, op)

    x = a.array
    if x.shape != plan.split_shape:
        x = jnp.reshape(x, plan.split_shape)
    if plan.perm != tuple(range(len(plan.perm))):
        x = jnp.transpose(x, plan.perm)
    if plan.n_reduced:
        assert reduction is not None
        fn = _REDUCTIONS[reduction] if isinstance(reduction, str) else reduction
        expected = x.shape[: x.ndim - plan.n_reduced]
        x = jnp.asarray(fn(x, axis=tuple(range(x.ndim - plan.n_reduced, x.ndim))))
        if x.shape != expected:
            raise ValueError(
                f"reduction {reduction!r} must remove exactly the axes it is given: expected shape {expected}, "
                f"got {x.shape}"
            )
    if x.shape != plan.expand_shape:
        x = jnp.reshape(x, plan.expand_shape)
    if plan.expand_shape != plan.broadcast_shape:
        x = jnp.broadcast_to(x, plan.broadcast_shape)
    if x.shape != plan.output_shape or canonical_sharding is not None:
        x = jnp.reshape(x, plan.output_shape, out_sharding=canonical_sharding)
    return array(x, plan.output_axes)


def rearrange(
    array: NamedArrayLike,
    pattern: str,
    /,
    *,
    out_sharding: ShardingLike | None = None,
    **sizes: int,
) -> NamedArray:
    """Transpose, split, merge, rename and add or remove size-1 axes in one step.

    Every label of the input must appear exactly once in the output: `rearrange` never changes the data, only its
    layout (use `reduce` to drop axes and `repeat` to add them). See `ainmax.einops` for the pattern language. Sizes
    of the pieces of a split axis are given as keyword arguments (all but one; the last is inferred).

    Examples::

        # anonymous axes, positional binding
        rearrange(x, "b c h w -> b (h w) c")
        rearrange(x, "... c -> c ...")

        # named axes keep their names; merged axes need one
        rearrange(U, "x y z t -> site:(x y z t)")
        rearrange(U, "t x ... -> x t ...")

        # split the axis called `t` into two anonymous pieces, then name them
        rearrange(U, "t:(even two) ... -> ... even two", two=2)
        rearrange(U, "t:(a b) ... -> block:a cell:b ...", b=2)
        # a piece labelled like the axis it came from keeps its name
        rearrange(U, "t:(t two) ... -> t ... two", two=2)

        # flatten all trailing axes; add and remove size-1 axes
        rearrange(x, "b ... -> b (...)")
        rearrange(x, "a b -> a () b")
        rearrange(x, "a () b -> a b")
    """
    named = ensure_named("rearrange", array)
    return _apply_layout(named, "rearrange", pattern, _normalize_sizes(sizes), out_sharding=out_sharding)


def reduce(
    array: NamedArrayLike,
    pattern: str,
    reduction: Reduction,
    /,
    *,
    out_sharding: ShardingLike | None = None,
    **sizes: int,
) -> NamedArray:
    """`rearrange` that reduces every input label missing from the output, instead of raising.

    Axes can be split, merged, reordered and renamed exactly as in `rearrange`; the pieces left out of the output are
    then reduced with `reduction`. That is one of ``"sum"``, ``"mean"``, ``"prod"``, ``"max"``, ``"min"``, ``"any"``,
    ``"all"`` (the `jax.numpy` function of that name), or any callable with their signature, called as
    ``reduction(x, axis=tuple_of_ints)``. The result dtype is the reduction's (``"mean"`` of integers is a float).

    Examples::

        # reduce named axes away; '...' reduces everything it covers
        reduce(x, "batch time feature -> batch feature", "mean")
        reduce(x, "batch ... -> batch", "sum")

        # keep reduced axes as size 1
        reduce(x, "batch time feature -> batch () feature", "mean")

        # 2x2 max-pooling of anonymous (h, w, c) axes, and of named ones (the pooled axes keep their names)
        reduce(img, "(h a) (w b) c -> h w c", "max", a=2, b=2)
        reduce(img, "height:(height a) width:(width b) c -> height width c", "max", a=2, b=2)
    """
    named = ensure_named("reduce", array)
    if isinstance(reduction, str):
        if reduction not in _REDUCTIONS:
            raise ValueError(f"unknown reduction {reduction!r}; expected one of {sorted(_REDUCTIONS)} or a callable")
    elif not callable(reduction):
        raise TypeError(f"reduction must be a string or a callable, got {type(reduction).__name__}")
    return _apply_layout(named, "reduce", pattern, _normalize_sizes(sizes), reduction, out_sharding=out_sharding)


def repeat(
    array: NamedArrayLike,
    pattern: str,
    /,
    *,
    out_sharding: ShardingLike | None = None,
    **sizes: int,
) -> NamedArray:
    """`rearrange` that adds every output label missing from the input as a new axis, repeating the data along it.

    The size of each new label must be given as a keyword argument. A new label is an anonymous axis unless named with
    ``name:label``; inside a group it repeats elements (``(w r)``, like `numpy.repeat`) or tiles them (``(r w)``, like
    `numpy.tile`).

    Examples::

        repeat(x, "h w -> h w c", c=3)                # new anonymous axis
        repeat(x, "h w -> batch:b h w", b=8)          # new axis named `batch`
        repeat(x, "h w -> h w:(w r)", r=2)            # repeat each element of `w` twice
        repeat(x, "h w -> h w:(r w)", r=2)            # tile `w` twice
        repeat(x, "h w -> h:(h a) w:(w b)", a=2, b=2)  # nearest-neighbour upsampling
    """
    named = ensure_named("repeat", array)
    return _apply_layout(named, "repeat", pattern, _normalize_sizes(sizes), out_sharding=out_sharding)


def _normalize_sizes(sizes: Mapping[str, object]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((label, _as_size(label, size)) for label, size in sizes.items()))


def _as_size(label: str, size: object) -> int:
    try:
        n = operator.index(size)  # ty: ignore[invalid-argument-type]
    except TypeError:
        raise TypeError(f"size of {label!r} must be an integer, got {type(size).__name__}") from None
    if n < 1:
        raise ValueError(f"size of {label!r} must be positive, got {n}")
    return n
