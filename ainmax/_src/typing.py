import re
import weakref
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import (
    Any,
    ClassVar,
    NamedTuple,
    Protocol,
    TYPE_CHECKING,
)

import numpy as np
from jaxtyping import AnnotationError, ScalarLike, Shaped


try:
    # Private API, used only to resolve `$name` references in specs (see `_call_arguments`).
    from jaxtyping._storage import get_shape_memo as _get_shape_memo
except ImportError:  # pragma: no cover - depends on the installed jaxtyping
    _get_shape_memo = None

from ainmax._src.axis import Axis, validate_axis_name
from ainmax._src.basearray import NamedArray, NamedArrayLike as NamedArrayLike


class NamedArrayCheckError(TypeError):
    """Base class for all NamedArray type/axis check errors."""

    pass


class NamedArrayDTypeError(NamedArrayCheckError):
    """Raised when a NamedArray has an incompatible dtype."""

    pass


class NamedArrayAxisError(NamedArrayCheckError):
    """Raised when NamedArray axes or sizes do not satisfy the specification."""

    pass


@dataclass(frozen=True, slots=True)
class NamedAxis:
    """A pattern describing a single axis (name and optional size/symbol)."""

    name: str | None = None
    size: int | str | None = None

    def __post_init__(self) -> None:
        if self.name is not None:
            validate_axis_name(self.name)
        if isinstance(self.size, str) and not self.size.isidentifier():
            raise ValueError(f"Symbolic size must be an identifier, got {self.size!r}")
        if isinstance(self.size, int) and self.size <= 0:
            raise ValueError(f"NamedAxis size must be a positive int, got {self.size!r}")

    @classmethod
    def of(cls, value: "NamedAxis | Axis | str | int") -> "NamedAxis":
        if isinstance(value, cls):
            return value
        if isinstance(value, Axis):
            return cls(value.name, value.size)
        if isinstance(value, str):
            return _parse_string_token(value.strip())
        if isinstance(value, int) and not isinstance(value, bool):
            return cls(None, value)
        raise TypeError(f"Cannot interpret {value!r} as an axis specification")


class _AxisToken(NamedTuple):
    name: str | None
    size: int | str | None


_SIZE_RE = re.compile(r"[1-9][0-9]*")


def _parse_string_token(tok: str) -> NamedAxis:
    name, sep, size_str = tok.partition(":")
    if sep == "" and name.isdigit():
        if not _SIZE_RE.fullmatch(name):
            raise ValueError(f"Invalid size {name!r}")
        return NamedAxis(None, int(name))

    if name == "_" or not name:
        parsed_name = None
    else:
        try:
            validate_axis_name(name)
        except ValueError as exc:
            raise ValueError(f"Invalid axis token {tok!r}") from exc
        parsed_name = name

    parsed_size = _parse_size(size_str, tok) if sep == ":" else None
    return NamedAxis(parsed_name, parsed_size)


def _parse_size(size_str: str, tok: str) -> int | str | None:
    if size_str == "*":
        return None
    if _SIZE_RE.fullmatch(size_str):
        return int(size_str)
    if size_str.isidentifier():
        return size_str
    raise ValueError(f"Invalid size {size_str!r} in token {tok!r}")


class _NameRef(NamedTuple):
    """A ``$argument.attr[0]`` token: axis names taken from an argument of the call being checked."""

    argument: str
    steps: tuple[str | int, ...]  # attribute names (str) and subscripts (int), applied in order
    size: int | str | None
    raw: str


_NAME_REF_RE = re.compile(r"\$([^\W\d]\w*)((?:\.[^\W\d]\w*|\[-?\d+\])*)(?::(.*))?")
_NAME_REF_STEP_RE = re.compile(r"\.([^\W\d]\w*)|\[(-?\d+)\]")


def _parse_name_ref(tok: str) -> _NameRef:
    match = _NAME_REF_RE.fullmatch(tok)
    if match is None:
        raise ValueError(f"Invalid name reference {tok!r}; expected $argument(.attribute | [int])*[:size]")
    argument, steps, size_str = match.groups()
    parsed_steps = tuple(attr if attr else int(index) for attr, index in _NAME_REF_STEP_RE.findall(steps))
    size = _parse_size(size_str, tok) if size_str is not None else None
    return _NameRef(argument, parsed_steps, size, tok)


def _parse_word(word: str) -> "NamedAxis | _NameRef":
    return _parse_name_ref(word) if word.startswith("$") else _parse_string_token(word)


_Member = _AxisToken | _NameRef


class _AxisGroup(NamedTuple):
    """A brace group inside an ordered spec: a contiguous block of named axes, in any order."""

    members: tuple[_Member, ...]  # sorted (see `_member_key`) so that equal groups compare equal


_Segment = _AxisToken | _NameRef | _AxisGroup


def _member_key(member: _Member) -> tuple[int, str]:
    return (1, member.raw) if isinstance(member, _NameRef) else (0, member.name or "")


def _segment_width(seg: _Segment) -> int:
    return len(seg.members) if isinstance(seg, _AxisGroup) else 1


def _flatten(segments: Iterable[_Segment]) -> tuple[_Member, ...]:
    return tuple(t for seg in segments for t in (seg.members if isinstance(seg, _AxisGroup) else (seg,)))


def _fmt_token(token: _Member) -> str:
    if isinstance(token, _NameRef):
        return token.raw
    return (token.name if token.name is not None else "_") + (f":{token.size}" if token.size is not None else "")


def _fmt_segment(seg: _Segment) -> str:
    if isinstance(seg, _AxisGroup):
        return "{" + " ".join(_fmt_token(t) for t in seg.members) + "}"
    return _fmt_token(seg)


def _split_braces(rest: str) -> list[str | list[str]]:
    """Split a spec into top-level words and ``{...}`` groups (each a list of words)."""
    items: list[str | list[str]] = []
    group: list[str] | None = None
    for word in rest.replace("{", " { ").replace("}", " } ").split():
        if word == "{":
            if group is not None:
                raise ValueError(f"Nested braces are not supported in {rest!r}")
            group = []
        elif word == "}":
            if group is None:
                raise ValueError(f"Invalid braced axis specification {rest!r}")
            items.append(group)
            group = None
        elif group is not None:
            group.append(word)
        else:
            items.append(word)
    if group is not None:
        raise ValueError(f"Invalid braced axis specification {rest!r}")
    return items


def _parse_group_tokens(words: list[str], *, context: str) -> list[NamedAxis | _NameRef]:
    if "..." in words:
        raise ValueError("Ellipsis is not meaningful inside a braced axis specification")
    axes = [_parse_word(w) for w in words]
    if any(isinstance(a, NamedAxis) and a.name is None for a in axes):
        raise ValueError(f"{context} cannot contain an anonymous axis")
    return axes


def _as_member(axis: NamedAxis | _NameRef) -> _Member:
    return axis if isinstance(axis, _NameRef) else _AxisToken(axis.name, axis.size)


class NamedAxisSpec:
    """Parsed, hashable specification for NamedArray axes supporting strings and NamedAxis objects.

    String grammar (whitespace separated)::

        ""                  scalar
        "..."  / "{...}"    any axes (dtype-only wildcard)
        "a _ b:4 c:N 3"     ordered, exact (``_`` anonymous, ``:4`` fixed size, ``:N`` symbolic size, ``3`` = ``_:3``)
        "... a b"           ordered, axes must END with ``a b``
        "a b ..."           ordered, axes must START with ``a b``
        "{a b}"             unordered, open: ``a`` and ``b`` present anywhere
        "x {a b} y"         ordered, where ``{a b}`` is a *contiguous* block holding ``a`` and ``b`` in either order
        "... {a b}"         braced groups combine with a leading or trailing ``...``
        "... $self.axes[0]" name reference (see below), usable wherever a named token is

    A token starting with ``$`` is a *name reference*, ``$<argument>(.<attribute> | [<int>])*[:<size>]``: an
    argument of the ``@jaxtyped`` call being checked (``self`` for methods, the ``__init__`` parameters for
    dataclasses), followed by attribute accesses and integer subscripts. It is resolved each time the check runs:

    * an ``Axis`` becomes one token with that name and size (the size is checked);
    * a ``str`` becomes one token with that name and the reference's ``:<size>``, if any;
    * a sequence of ``Axis`` / ``str`` becomes one token per element, in order: adjacent tokens in an ordered
      spec, members of the group inside ``{...}``.

    Name references need the arguments of a ``@jaxtyped`` call; checking one elsewhere, or one that does not
    resolve to named axes, raises ``jaxtyping.AnnotationError``.
    """

    __slots__ = (
        "tokens",
        "segments",
        "width",
        "ordered",
        "leading_extra",
        "trailing_extra",
        "is_wildcard",
        "has_refs",
        "_raw",
        "_key",
        "_describe",
    )

    tokens: tuple[_Member, ...]
    segments: tuple[_Segment, ...]
    width: int | None  # None while the spec holds name references, whose width is only known once resolved
    ordered: bool
    leading_extra: bool
    trailing_extra: bool
    is_wildcard: bool
    has_refs: bool

    def __init__(self, spec: Any) -> None:
        if isinstance(spec, NamedAxisSpec):
            # Copy constructor
            for slot in self.__slots__:
                setattr(self, slot, getattr(spec, slot))
            return

        if isinstance(spec, str):
            self._raw = spec.strip()
            segments, ordered, leading, trailing, wildcard = self._parse_string_spec(spec)
        elif isinstance(spec, (tuple, list, set, frozenset)):
            ordered = not isinstance(spec, (set, frozenset))
            named_axes = [NamedAxis.of(x) for x in spec]
            if not ordered and any(axis.name is None for axis in named_axes):
                raise ValueError("An unordered specification cannot contain an anonymous axis")
            _validate_unique_axis_names(named_axes)
            segments = tuple(_AxisToken(a.name, a.size) for a in named_axes)
            leading = trailing = not ordered
            wildcard = False
            self._raw = str(spec)
        else:
            single = NamedAxis.of(spec)
            segments = (_AxisToken(single.name, single.size),)
            ordered = True
            leading = trailing = wildcard = False
            self._raw = str(spec)

        self._set(segments, ordered, leading, trailing, wildcard)

    @classmethod
    def _from_parts(
        cls, raw: str, segments: tuple[_Segment, ...], ordered: bool, leading: bool, trailing: bool
    ) -> "NamedAxisSpec":
        spec = cls.__new__(cls)
        spec._raw = raw
        spec._set(segments, ordered, leading, trailing, False)
        return spec

    def _set(
        self, segments: tuple[_Segment, ...], ordered: bool, leading: bool, trailing: bool, wildcard: bool
    ) -> None:
        self.segments = segments
        self.tokens = _flatten(segments)
        self.has_refs = any(isinstance(t, _NameRef) for t in self.tokens)
        self.width = None if self.has_refs else sum(_segment_width(s) for s in segments)
        self.ordered = ordered
        self.leading_extra = leading
        self.trailing_extra = trailing
        self.is_wildcard = wildcard
        self._finalize()

    @staticmethod
    def _parse_string_spec(dim_str: str) -> tuple[tuple[_Segment, ...], bool, bool, bool, bool]:
        if dim_str.strip() == "...":
            return (), False, True, True, True
        if dim_str == "":
            return (), True, False, False, False
        if not dim_str.strip():
            return (), False, True, True, False

        items = _split_braces(dim_str.strip())

        # A single top-level brace group is the legacy unordered-open form.
        if len(items) == 1 and isinstance(items[0], list):
            inner = items[0]
            if inner == ["..."]:
                return (), False, True, True, True
            axes = _parse_group_tokens(inner, context="An unordered specification")
            _validate_unique_axis_names(axes)
            return tuple(_as_member(a) for a in axes), False, True, True, False

        # Otherwise: ordered, with optional leading/trailing ellipsis and optional contiguous groups.
        leading = items[0] == "..."
        if leading:
            items = items[1:]
        trailing = bool(items) and items[-1] == "..."
        if trailing:
            items = items[:-1]
        if leading and trailing:
            raise ValueError(
                "An ordered spec cannot allow extra axes on both ends; use a contiguous-subsequence-anywhere spec"
            )
        if "..." in items:
            raise ValueError("Ellipsis may only appear at the very start or end of an ordered spec")

        segments: list[_Segment] = []
        all_axes: list[NamedAxis | _NameRef] = []
        for item in items:
            if isinstance(item, list):
                if not item:
                    raise ValueError("Empty braced group in axis specification")
                axes = _parse_group_tokens(item, context="A braced group")
                all_axes += axes
                members = tuple(sorted((_as_member(a) for a in axes), key=_member_key))
                # A one-element group is just a token, unless it is a name reference, which may expand to several
                # axes that keep the group's any-order semantics.
                single = len(members) == 1 and isinstance(members[0], _AxisToken)
                segments.append(members[0] if single else _AxisGroup(members))
            else:
                axis = _parse_word(item)
                all_axes.append(axis)
                segments.append(_as_member(axis))
        _validate_unique_axis_names(all_axes)
        return tuple(segments), True, leading, trailing, False

    def _finalize(self) -> None:
        self._key = (self.ordered, self.leading_extra, self.trailing_extra, self.is_wildcard, self.segments)
        if self.is_wildcard:
            self._describe = "any axes (wildcard)"
        elif not self.tokens and self.ordered:
            self._describe = "scalar (no axes)"
        elif not self.ordered:
            self._describe = "any axes (unordered, open)"
        else:
            axes = " ".join(_fmt_segment(s) for s in self.segments)
            if self.leading_extra:
                self._describe = f"ordered axes that end with {axes}"
            elif self.trailing_extra:
                self._describe = f"ordered axes that start with {axes}"
            else:
                self._describe = f"ordered, exact axes {axes}"

    def resolve(self, arguments: Mapping[str, Any] | None) -> "tuple[NamedAxisSpec, list[tuple[str, int]]]":
        """Replace every name reference by the axes it names in ``arguments`` (``None``: arguments unavailable).

        Returns the concrete spec and the ``(symbol, size)`` bindings that references to ``Axis`` values with a
        symbolic ``:<size>`` imply once the spec matches.
        """
        if not self.has_refs:
            return self, []
        binds: list[tuple[str, int]] = []
        segments: list[_Segment] = []
        for seg in self.segments:
            if isinstance(seg, _NameRef):
                segments += _resolve_ref(seg, arguments, binds)
            elif isinstance(seg, _AxisGroup):
                members = tuple(
                    t
                    for m in seg.members
                    for t in (_resolve_ref(m, arguments, binds) if isinstance(m, _NameRef) else (m,))
                )
                if len(members) == 1:
                    segments.append(members[0])
                elif members:
                    segments.append(_AxisGroup(tuple(sorted(members, key=_member_key))))
            else:
                segments.append(seg)
        try:
            _validate_unique_axis_names(t for t in _flatten(segments) if isinstance(t, _AxisToken))
        except ValueError as exc:
            raise AnnotationError(f"Axis spec {self._raw!r} names an axis twice after resolving: {exc}") from None
        words = [_fmt_segment(s) for s in segments]
        if not self.ordered:
            resolved = "{" + " ".join(words) + "}"
        else:
            resolved = " ".join(["..."] * self.leading_extra + words + ["..."] * self.trailing_extra)
        raw = f"{self._raw} (resolved to {resolved!r})"
        return self._from_parts(raw, tuple(segments), self.ordered, self.leading_extra, self.trailing_extra), binds

    def describe(self) -> str:
        return self._describe

    def __repr__(self) -> str:
        return f"NamedAxisSpec({self._raw!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, NamedAxisSpec) and self._key == other._key

    def __hash__(self) -> int:
        return hash(self._key)


def _call_arguments() -> Mapping[str, Any] | None:
    """The bound arguments of the innermost ``@jaxtyped`` call (empty outside one).

    jaxtyping has no public accessor for these, so this reads its private memo stack. Returns ``None`` if the
    installed jaxtyping no longer exposes them as expected; only specs with name references are affected.
    """
    if _get_shape_memo is None:
        return None
    try:
        arguments = _get_shape_memo()[3]
    except (IndexError, TypeError):
        return None
    return arguments if isinstance(arguments, Mapping) else None


def _resolve_ref(ref: _NameRef, arguments: Mapping[str, Any] | None, binds: list[tuple[str, int]]) -> list[_AxisToken]:
    if arguments is None:
        raise AnnotationError(
            f"Cannot resolve the name reference {ref.raw!r}: the installed jaxtyping does not expose the arguments "
            "of `@jaxtyped` calls in the way ainmax expects. Name references are unavailable with this version."
        )
    if not arguments:
        raise AnnotationError(
            f"Cannot resolve the name reference {ref.raw!r}: name references in axis specs need the arguments of a "
            "`@jaxtyped` call. Have you applied the `jaxtyped` decorator?"
        )
    if ref.argument not in arguments:
        raise AnnotationError(
            f"Cannot resolve the name reference {ref.raw!r}: the call has no argument {ref.argument!r} "
            f"(arguments: {', '.join(map(repr, arguments))})"
        )
    value = arguments[ref.argument]
    for step in ref.steps:
        try:
            value = value[step] if isinstance(step, int) else getattr(value, step)
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            access = f"[{step}]" if isinstance(step, int) else f".{step}"
            raise AnnotationError(
                f"Cannot resolve the name reference {ref.raw!r}: {access} failed on a {type(value).__name__} ({exc})"
            ) from None

    items = value if isinstance(value, Sequence) and not isinstance(value, str) else (value,)
    tokens: list[_AxisToken] = []
    for item in items:
        if isinstance(item, Axis):
            if item.name is None:
                raise AnnotationError(f"The name reference {ref.raw!r} resolved to an anonymous axis {item!r}")
            if isinstance(ref.size, int) and ref.size != item.size:
                raise AnnotationError(
                    f"The name reference {ref.raw!r} requires size {ref.size}, but resolved to {item!r}"
                )
            if isinstance(ref.size, str):
                binds.append((ref.size, item.size))
            tokens.append(_AxisToken(item.name, item.size))
        elif isinstance(item, str):
            try:
                validate_axis_name(item)
            except ValueError as exc:
                raise AnnotationError(
                    f"The name reference {ref.raw!r} resolved to an invalid axis name {item!r}"
                ) from exc
            tokens.append(_AxisToken(item, ref.size))
        else:
            raise AnnotationError(
                f"The name reference {ref.raw!r} must resolve to an Axis, a str or a sequence of them, got {value!r}"
            )
    return tokens


class _SizeProbe:
    """A 1-D stand-in whose only job is to carry one axis size into jaxtyping's dimension memo."""

    __slots__ = ("shape", "dtype")

    def __init__(self, size: int) -> None:
        self.shape = (size,)
        self.dtype = np.dtype("float32")


@lru_cache(maxsize=None)
def _probe_type(symbol: str) -> Any:
    return Shaped[_SizeProbe, symbol]


def _bind_axis(symbol: str, size: int) -> None:
    """Bind ``symbol`` to ``size`` in the active jaxtyping memo (same one `jaxtyped` and plain arrays use)."""
    if not isinstance(_SizeProbe(size), _probe_type(symbol)):
        raise NamedArrayAxisError(
            f"Size mismatch for axis {symbol!r}: got {size}, which conflicts with a size bound by an earlier argument"
        )


def _validate_unique_axis_names(axes: Iterable[NamedAxis | _AxisToken | _NameRef]) -> None:
    seen: set[str] = set()
    for axis in axes:
        if not isinstance(axis, _NameRef) and axis.name is not None:
            if axis.name in seen:
                raise ValueError(f"Duplicate named axis {axis.name!r}")
            seen.add(axis.name)


def _concrete(token: _Member) -> _AxisToken:
    if isinstance(token, _NameRef):
        raise AssertionError(f"Unresolved name reference {token.raw!r}; call NamedAxisSpec.resolve first")
    return token


def _token_matches(axis: Axis, token: _AxisToken) -> bool:
    if (axis.name is None) != (token.name is None):
        return False
    if token.name is not None and axis.name != token.name:
        return False
    if token.size is None:
        return True
    if isinstance(token.size, int):
        return axis.size == token.size
    # Symbolic sizes are checked by binding (see `_bind_token`)
    return True


def _bind_token(axis: Axis, token: _AxisToken) -> None:
    if isinstance(token.size, str):
        _bind_axis(token.size, axis.size)
    if token.name is not None:
        _bind_axis(token.name, axis.size)


def _match_segments(window: tuple[Axis, ...], segments: tuple[_Segment, ...]) -> list[tuple[Axis, _AxisToken]] | None:
    """Pair every axis in ``window`` with the token it satisfies, or return None on mismatch."""
    pairs: list[tuple[Axis, _AxisToken]] = []
    i = 0
    for seg in segments:
        if isinstance(seg, _AxisGroup):
            chunk = window[i : i + len(seg.members)]
            by_name = {t.name: t for t in map(_concrete, seg.members)}
            if len(chunk) != len(seg.members) or {a.name for a in chunk} != by_name.keys():
                return None
            for a in chunk:
                if not _token_matches(a, by_name[a.name]):
                    return None
                pairs.append((a, by_name[a.name]))
            i += len(chunk)
        else:
            token = _concrete(seg)
            if i >= len(window) or not _token_matches(window[i], token):
                return None
            pairs.append((window[i], token))
            i += 1
    return pairs


def _validate_ordered(axes: tuple[Axis, ...], spec: NamedAxisSpec) -> None:
    n = spec.width
    if n is None:
        raise AssertionError(f"Unresolved name references in {spec._raw!r}; call NamedAxisSpec.resolve first")
    if not spec.leading_extra and not spec.trailing_extra:
        window, ok = axes, len(axes) == n
    elif spec.leading_extra:
        window, ok = (axes[-n:] if n else ()), len(axes) >= n
    else:
        window, ok = axes[:n], len(axes) >= n

    pairs = _match_segments(window, spec.segments) if ok else None
    if pairs is None:
        raise NamedArrayAxisError(f"NamedArray axes {list(axes)} do not satisfy spec {spec._raw!r}")

    for a, t in pairs:
        _bind_token(a, t)


def _validate_unordered(axes: tuple[Axis, ...], spec: NamedAxisSpec) -> None:
    named = {a.name: a for a in axes if a.name is not None}
    for t in map(_concrete, spec.tokens):
        if t.name not in named:
            raise NamedArrayAxisError(f"NamedArray missing axis {t.name!r} for spec {spec._raw!r}")
        axis = named[t.name]
        if isinstance(t.size, int) and axis.size != t.size:
            raise NamedArrayAxisError(f"Axis {t.name!r} has size {axis.size}, expected {t.size}")
        _bind_token(axis, t)


def _validate(instance: Any, valid_dtypes: frozenset[np.dtype] | None, spec: NamedAxisSpec) -> None:
    if valid_dtypes is not None:
        try:
            actual_dtype = np.dtype(instance.dtype)
        except Exception as exc:
            raise NamedArrayDTypeError(f"Could not resolve dtype: {exc}") from exc
        if actual_dtype not in valid_dtypes:
            raise NamedArrayDTypeError(f"NamedArray dtype mismatch: got {actual_dtype!r}")

    if spec.is_wildcard:
        return

    if not hasattr(instance, "axes"):
        raise NamedArrayAxisError(f"Expected NamedArray with .axes attribute, got {type(instance)}")

    binds: list[tuple[str, int]] = []
    if spec.has_refs:
        spec, binds = spec.resolve(_call_arguments())

    axes: tuple[Axis, ...] = instance.axes
    if spec.ordered:
        _validate_ordered(axes, spec)
    else:
        _validate_unordered(axes, spec)
    for symbol, size in binds:
        _bind_axis(symbol, size)


# ---------------------------------------------------------------------------
# Dtype annotations
# ---------------------------------------------------------------------------


class _MetaNamedArrayType(type):
    _dtype_name: str
    _valid_dtypes: frozenset[np.dtype] | None
    _axis_spec: NamedAxisSpec

    def __instancecheck__(cls, instance: Any) -> bool:
        if not isinstance(instance, NamedArray):
            return False
        try:
            _validate(instance, cls._valid_dtypes, cls._axis_spec)
        except NamedArrayCheckError:
            return False
        return True

    def __repr__(cls) -> str:
        return f"<{cls.__name__} — {cls._axis_spec._raw!r}>"


_type_cache: weakref.WeakValueDictionary[tuple[type, NamedAxisSpec], type] = weakref.WeakValueDictionary()


def _make_named_array_type(dtype_class: Any, axis_spec_input: Any) -> type:
    axis_spec = NamedAxisSpec(axis_spec_input)
    cache_key = (dtype_class, axis_spec)
    if (cached := _type_cache.get(cache_key)) is not None:
        return cached

    raw_dtypes = getattr(dtype_class, "dtypes", None)
    valid_dtypes = (
        frozenset(np.dtype(d) for d in raw_dtypes)
        if isinstance(raw_dtypes, Iterable) and not isinstance(raw_dtypes, (str, bytes))
        else None
    )

    new_type = _MetaNamedArrayType(
        f"{dtype_class.__name__}[NamedArray, {axis_spec._raw!r}]",
        (NamedArray,),
        {
            "__module__": __name__,
            "_dtype_name": dtype_class.__name__,
            "_valid_dtypes": valid_dtypes,
            "_axis_spec": axis_spec,
        },
    )
    _type_cache[cache_key] = new_type
    return new_type


_specifier_cache: weakref.WeakValueDictionary[type, type] = weakref.WeakValueDictionary()


def _make_dtype(jt_dtype: Any) -> type:
    if (cached := _specifier_cache.get(jt_dtype)) is not None:
        return cached

    class _NamedAwareDtype:
        dtypes: ClassVar[Any] = getattr(jt_dtype, "dtypes", None)

        def __class_getitem__(cls, item: tuple[type, Any]) -> Any:
            array_type, spec_input = item
            is_named = array_type is NamedArray or (
                isinstance(array_type, type) and issubclass(array_type, NamedArray)
            )
            if is_named:
                return _make_named_array_type(jt_dtype, spec_input)
            if isinstance(spec_input, str) and ("{" in spec_input or "}" in spec_input):
                raise TypeError("Braced axis syntax is only valid for NamedArray")
            if isinstance(spec_input, str) and "$" in spec_input:
                raise TypeError("Name references ($...) are only valid for NamedArray")
            return jt_dtype[array_type, spec_input]

    _NamedAwareDtype.__name__ = jt_dtype.__name__
    _specifier_cache[jt_dtype] = _NamedAwareDtype
    return _NamedAwareDtype


if TYPE_CHECKING:
    from jaxtyping import (
        BFloat16 as BFloat16,
        Bool as Bool,
        Complex as Complex,
        Complex64 as Complex64,
        Complex128 as Complex128,
        Float as Float,
        Float8e4m3b11fnuz as Float8e4m3b11fnuz,
        Float8e4m3fn as Float8e4m3fn,
        Float8e4m3fnuz as Float8e4m3fnuz,
        Float8e5m2 as Float8e5m2,
        Float8e5m2fnuz as Float8e5m2fnuz,
        Float16 as Float16,
        Float32 as Float32,
        Float64 as Float64,
        Inexact as Inexact,
        Int as Int,
        Int2 as Int2,
        Int4 as Int4,
        Int8 as Int8,
        Int16 as Int16,
        Int32 as Int32,
        Int64 as Int64,
        Integer as Integer,
        Key as Key,
        Num as Num,
        Real as Real,
        Scalar as Scalar,
        ScalarLike as ScalarLike,
        Shaped as Shaped,
        UInt as UInt,
        UInt2 as UInt2,
        UInt4 as UInt4,
        UInt8 as UInt8,
        UInt16 as UInt16,
        UInt32 as UInt32,
        UInt64 as UInt64,
    )

else:
    import jaxtyping as jt

    Bool = _make_dtype(jt.Bool)

    Int = _make_dtype(jt.Int)
    Integer = _make_dtype(jt.Integer)
    Int2 = _make_dtype(jt.Int2)
    Int4 = _make_dtype(jt.Int4)
    Int8 = _make_dtype(jt.Int8)
    Int16 = _make_dtype(jt.Int16)
    Int32 = _make_dtype(jt.Int32)
    Int64 = _make_dtype(jt.Int64)
    UInt = _make_dtype(jt.UInt)
    UInt2 = _make_dtype(jt.UInt2)
    UInt4 = _make_dtype(jt.UInt4)
    UInt8 = _make_dtype(jt.UInt8)
    UInt16 = _make_dtype(jt.UInt16)
    UInt32 = _make_dtype(jt.UInt32)
    UInt64 = _make_dtype(jt.UInt64)

    BFloat16 = _make_dtype(jt.BFloat16)
    Float = _make_dtype(jt.Float)
    Float8e4m3b11fnuz = _make_dtype(jt.Float8e4m3b11fnuz)
    Float8e4m3fnuz = _make_dtype(jt.Float8e4m3fnuz)
    Float8e4m3fn = _make_dtype(jt.Float8e4m3fn)
    Float8e5m2 = _make_dtype(jt.Float8e5m2)
    Float8e5m2fnuz = _make_dtype(jt.Float8e5m2fnuz)
    Float16 = _make_dtype(jt.Float16)
    Float32 = _make_dtype(jt.Float32)
    Float64 = _make_dtype(jt.Float64)

    Complex = _make_dtype(jt.Complex)
    Complex64 = _make_dtype(jt.Complex64)
    Complex128 = _make_dtype(jt.Complex128)

    Inexact = _make_dtype(jt.Inexact)
    Real = _make_dtype(jt.Real)
    Num = _make_dtype(jt.Num)
    Shaped = _make_dtype(jt.Shaped)

    Key = _make_dtype(jt.Key)


class DuckTypedNamedArray(Protocol):
    @property
    def dtype(self) -> np.dtype: ...

    @property
    def shape(self) -> Sequence[Axis | Any]: ...


NamedScalar = Shaped[NamedArray, ""]
NamedScalarLike = NamedScalar | ScalarLike
