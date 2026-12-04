from typing import Any

import ainmax as anx
import pytest
from ainmax._src.typing import (
    _make_dtype,
    _make_named_array_type,
    _validate_ordered,
    _validate_unordered,
    Complex,
    Float,
    Int,
    NamedArrayAxisError,
    NamedAxisSpec,
    Shaped,
)
from ainmax.feidhm import ones
from beartype import beartype
from jaxtyping import jaxtyped, TypeCheckError


def instance_of(obj: object, annotation: Any) -> bool:
    """`isinstance` for jaxtyping-style annotations (which type checkers model as `Annotated`, not a class)."""
    return isinstance(obj, annotation)


@pytest.fixture
def memo():
    """A fresh jaxtyping dimension memo, as inside a `@jaxtyped` call."""
    with jaxtyped("context"):
        yield


class TestNamedAxisSpecGrammar:
    def test_scalar(self):
        spec = NamedAxisSpec("")
        assert spec.tokens == ()
        assert spec.ordered
        assert not spec.leading_extra
        assert not spec.trailing_extra
        assert not spec.is_wildcard
        assert spec.describe() == "scalar (no axes)"

    def test_wildcard(self):
        spec = NamedAxisSpec("...")
        assert spec.is_wildcard
        assert spec.describe() == "any axes (wildcard)"

    def test_unordered_open(self):
        spec = NamedAxisSpec("{a b:3}")
        assert not spec.ordered
        names = [t.name for t in spec.tokens]
        sizes = [t.size for t in spec.tokens]
        assert names == ["a", "b"]
        assert sizes == [None, 3]
        assert "unordered, open" in spec.describe()

    def test_unordered_with_no_tokens(self):
        # Whitespace-only unbraced spec: no tokens, unordered, open.
        spec = NamedAxisSpec("   ")
        assert spec.tokens == ()
        assert not spec.ordered
        assert spec.describe() == "any axes (unordered, open)"

    def test_ordered_exact(self):
        spec = NamedAxisSpec("a _ b:4")
        assert spec.ordered
        assert not spec.leading_extra
        assert not spec.trailing_extra
        assert [t.name for t in spec.tokens] == ["a", None, "b"]
        assert spec.tokens[2].size == 4
        assert "ordered, exact" in spec.describe()

    def test_ordered_suffix(self):
        spec = NamedAxisSpec("... a b")
        assert spec.ordered
        assert spec.leading_extra
        assert not spec.trailing_extra
        assert [t.name for t in spec.tokens] == ["a", "b"]
        assert "end with" in spec.describe()

    def test_ordered_prefix(self):
        spec = NamedAxisSpec("a b ...")
        assert spec.ordered
        assert not spec.leading_extra
        assert spec.trailing_extra
        assert [t.name for t in spec.tokens] == ["a", "b"]
        assert "start with" in spec.describe()

    def test_braced_wildcard_is_dtype_only_wildcard(self):
        spec = NamedAxisSpec("{...}")
        assert spec.is_wildcard
        assert not spec.ordered
        assert spec.leading_extra
        assert spec.trailing_extra
        assert spec.tokens == ()
        assert spec.describe() == "any axes (wildcard)"

    def test_ellipsis_rejected_inside_braces(self):
        with pytest.raises(ValueError, match="not meaningful inside a braced"):
            NamedAxisSpec("{a ... b}")

    def test_parentheses_are_no_longer_special_syntax(self):
        with pytest.raises(ValueError, match="Invalid axis token"):
            NamedAxisSpec("(a b)")

    def test_both_leading_and_trailing_extra_rejected(self):
        with pytest.raises(ValueError, match="contiguous-subsequence-anywhere"):
            NamedAxisSpec("... a ...")

    def test_ellipsis_only_valid_at_start_or_end(self):
        with pytest.raises(ValueError, match="only appear at the very start or end"):
            NamedAxisSpec("a ... b")

    def test_anonymous_axis_rejected_in_unordered(self):
        with pytest.raises(ValueError, match="anonymous axis"):
            NamedAxisSpec("{a _ b}")

    def test_invalid_identifier_rejected(self):
        with pytest.raises(ValueError, match="Invalid axis token"):
            NamedAxisSpec("1bad")

    def test_invalid_size_rejected(self):
        for bad in ["a:0", "a:-1", "a:01", "a: 3", "a:3.0"]:
            with pytest.raises(ValueError, match="Invalid size"):
                NamedAxisSpec(bad)

    def test_bare_digit_token_is_shorthand_for_anonymous_axis_with_size(self):
        spec = NamedAxisSpec("x y 3")
        assert [t.name for t in spec.tokens] == ["x", "y", None]
        assert [t.size for t in spec.tokens] == [None, None, 3]
        assert spec.tokens[2] == NamedAxisSpec("x y _:3").tokens[2]

    def test_bare_digit_token_matches_explicit_underscore_colon_form(self):
        assert NamedAxisSpec("x 3") == NamedAxisSpec("x _:3")

    def test_bare_digit_token_rejected_in_unordered_spec(self):
        with pytest.raises(ValueError, match="anonymous axis"):
            NamedAxisSpec("{a 3}")

    def test_invalid_bare_digit_size_rejected(self):
        for bad in ["0", "01"]:
            with pytest.raises(ValueError, match="Invalid size"):
                NamedAxisSpec(bad)

    def test_duplicate_named_axis_rejected(self):
        with pytest.raises(ValueError, match="Duplicate named axis"):
            NamedAxisSpec("a a")

    def test_duplicate_named_axis_rejected_in_braces(self):
        with pytest.raises(ValueError, match="Duplicate named axis"):
            NamedAxisSpec("{a a}")

    def test_equality_and_hash(self):
        assert NamedAxisSpec("a b:3") == NamedAxisSpec("a b:3")
        assert hash(NamedAxisSpec("a b:3")) == hash(NamedAxisSpec("a b:3"))
        assert NamedAxisSpec("a b:3") != NamedAxisSpec("a b:4")
        assert NamedAxisSpec("a b") != NamedAxisSpec("{a b}")  # ordered vs unordered

    def test_repr(self):
        assert repr(NamedAxisSpec("a b")) == "NamedAxisSpec('a b')"


@pytest.mark.usefixtures("memo")
class TestAxisValidationUnordered:
    def test_exact_named_axes_pass(self):
        spec = NamedAxisSpec("{a b}")
        axes = (anx.Axis(2, "a"), anx.Axis(3, "b"))
        _validate_unordered(axes, spec)

    def test_extra_axes_on_instance_are_allowed(self):
        spec = NamedAxisSpec("{a}")
        axes = (anx.Axis(2, "a"), anx.Axis(3, "b"), anx.Axis(4, None))
        _validate_unordered(axes, spec)

    def test_missing_axis_raises(self):
        spec = NamedAxisSpec("{a b}")
        axes = (anx.Axis(2, "a"),)
        with pytest.raises(NamedArrayAxisError, match="missing axis 'b'"):
            _validate_unordered(axes, spec)

    def test_wrong_explicit_size_raises(self):
        spec = NamedAxisSpec("{a:3}")
        axes = (anx.Axis(5, "a"),)
        with pytest.raises(NamedArrayAxisError, match="has size 5, expected 3"):
            _validate_unordered(axes, spec)

    def test_anonymous_axes_on_instance_are_ignored(self):
        spec = NamedAxisSpec("{a}")
        axes = (anx.Axis(2, "a"), anx.Axis(99, None))
        _validate_unordered(axes, spec)


@pytest.mark.usefixtures("memo")
class TestAxisValidationOrdered:
    def test_exact_match_passes(self):
        spec = NamedAxisSpec("a b")
        axes = (anx.Axis(2, "a"), anx.Axis(3, "b"))
        _validate_ordered(axes, spec)

    def test_wrong_order_fails(self):
        spec = NamedAxisSpec("a b")
        axes = (anx.Axis(3, "b"), anx.Axis(2, "a"))
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered(axes, spec)

    def test_exact_wrong_length_fails(self):
        spec = NamedAxisSpec("a b")
        axes = (anx.Axis(2, "a"), anx.Axis(3, "b"), anx.Axis(4, "c"))
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered(axes, spec)

    def test_anonymous_token_matches_any_anonymous_axis(self):
        spec = NamedAxisSpec("a _ b")
        axes = (anx.Axis(2, "a"), anx.Axis(999, None), anx.Axis(3, "b"))
        _validate_ordered(axes, spec)

    def test_anonymous_token_rejects_named_axis(self):
        spec = NamedAxisSpec("a _ b")
        axes = (anx.Axis(2, "a"), anx.Axis(999, "oops"), anx.Axis(3, "b"))
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered(axes, spec)

    def test_anonymous_token_with_size_checks_size(self):
        spec = NamedAxisSpec("a _:5 b")
        ok_axes = (anx.Axis(2, "a"), anx.Axis(5, None), anx.Axis(3, "b"))
        bad_axes = (anx.Axis(2, "a"), anx.Axis(6, None), anx.Axis(3, "b"))
        _validate_ordered(ok_axes, spec)
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered(bad_axes, spec)

    def test_bare_digit_token_checks_size_same_as_underscore_colon_form(self):
        spec = NamedAxisSpec("x y 3")
        ok_axes = (anx.Axis(32, "x"), anx.Axis(32, "y"), anx.Axis(3, None))
        bad_axes = (anx.Axis(32, "x"), anx.Axis(32, "y"), anx.Axis(4, None))
        _validate_ordered(ok_axes, spec)
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered(bad_axes, spec)

    def test_suffix_allows_leading_extra_axes(self):
        spec = NamedAxisSpec("... a b")
        axes = (anx.Axis(9, "extra1"), anx.Axis(9, "extra2"), anx.Axis(2, "a"), anx.Axis(3, "b"))
        _validate_ordered(axes, spec)

    def test_suffix_fails_if_too_short(self):
        spec = NamedAxisSpec("... a b")
        axes = (anx.Axis(2, "a"),)
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered(axes, spec)

    def test_prefix_allows_trailing_extra_axes(self):
        spec = NamedAxisSpec("a b ...")
        axes = (anx.Axis(2, "a"), anx.Axis(3, "b"), anx.Axis(9, "extra"))
        _validate_ordered(axes, spec)

    def test_scalar_spec_requires_zero_axes(self):
        spec = NamedAxisSpec("")
        _validate_ordered((), spec)
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered((anx.Axis(1, "a"),), spec)

    def test_wildcard_matches_any_axes_via_validate_ordered(self):
        spec = NamedAxisSpec("...")
        _validate_ordered((), spec)
        _validate_ordered((anx.Axis(1, "a"), anx.Axis(2, None)), spec)


class TestDtypeAndInstanceValidation:
    def test_matching_dtype_and_axes_passes(self):
        chain = anx.Axis(4, "chain")
        arr = ones(chain, dtype="csingle")
        assert instance_of(arr, Complex[anx.NamedArray, "chain"])

    def test_wrong_dtype_fails(self):
        chain = anx.Axis(4, "chain")
        arr = ones(chain, dtype="csingle")
        assert not instance_of(arr, Int[anx.NamedArray, "chain"])

    def test_wrong_axis_name_fails(self):
        chain = anx.Axis(4, "chain")
        arr = ones(chain, dtype="csingle")
        assert not instance_of(arr, Complex[anx.NamedArray, "batch"])

    def test_wildcard_ignores_axes_but_checks_dtype(self):
        chain = anx.Axis(4, "chain")
        arr = ones(chain, dtype="csingle")
        assert instance_of(arr, Complex[anx.NamedArray, "..."])
        assert not instance_of(arr, Int[anx.NamedArray, "..."])

    def test_shaped_accepts_any_dtype(self):
        chain = anx.Axis(4, "chain")
        arr = ones(chain, dtype="csingle")
        assert instance_of(arr, Shaped[anx.NamedArray, "chain"])

    def test_scalar_spec_on_scalar_array(self):
        scalar = ones((), dtype="float32")
        assert instance_of(scalar, Float[anx.NamedArray, ""])

    def test_plain_array_type_falls_through_to_stock_jaxtyping(self):
        import jax.numpy as jnp

        x = jnp.zeros((3, 4), dtype=jnp.float32)
        assert instance_of(x, Float[jnp.ndarray, "a b"])
        assert not instance_of(x, Int[jnp.ndarray, "a b"])

    def test_brace_syntax_rejected_for_plain_arrays(self):
        import jax.numpy as jnp

        with pytest.raises(TypeError, match="only valid for NamedArray"):
            Float[jnp.ndarray, "{a b}"]


class TestCaching:
    def test_same_dtype_and_dim_str_returns_identical_type(self):
        t1 = _make_named_array_type(Float, NamedAxisSpec("chain"))
        t2 = _make_named_array_type(Float, NamedAxisSpec("chain"))
        assert t1 is t2

    def test_equal_but_distinct_spec_instances_share_cache_entry(self):
        spec_a = NamedAxisSpec("a b:3")
        spec_b = NamedAxisSpec("a b:3")
        assert spec_a is not spec_b
        t1 = _make_named_array_type(Float, spec_a)
        t2 = _make_named_array_type(Float, spec_b)
        assert t1 is t2

    def test_different_dim_str_returns_different_type(self):
        t1 = _make_named_array_type(Float, NamedAxisSpec("chain"))
        t2 = _make_named_array_type(Float, NamedAxisSpec("batch"))
        assert t1 is not t2

    def test_dtype_specifier_is_cached_per_jt_dtype(self):
        import jaxtyping as jt

        s1 = _make_dtype(jt.Float)
        s2 = _make_dtype(jt.Float)
        assert s1 is s2

    def test_repeated_annotation_syntax_reuses_cache(self):
        c1 = Complex[anx.NamedArray, "chain"]
        c2 = Complex[anx.NamedArray, "chain"]
        assert c1 is c2


@pytest.mark.usefixtures("memo")
class TestBindAxisUnordered:
    def test_first_occurrence_binds(self):
        spec = NamedAxisSpec("{chain}")
        _validate_unordered((anx.Axis(4, "chain"),), spec)

    def test_consistent_second_occurrence_passes(self):
        spec = NamedAxisSpec("{chain}")
        _validate_unordered((anx.Axis(4, "chain"),), spec)
        _validate_unordered((anx.Axis(4, "chain"),), spec)

    def test_inconsistent_second_occurrence_raises(self):
        spec = NamedAxisSpec("{chain}")
        _validate_unordered((anx.Axis(4, "chain"),), spec)
        with pytest.raises(NamedArrayAxisError, match="chain"):
            _validate_unordered((anx.Axis(8, "chain"),), spec)

    def test_unrelated_axis_names_do_not_interact(self):
        _validate_unordered((anx.Axis(4, "chain"),), NamedAxisSpec("{chain}"))
        _validate_unordered((anx.Axis(99, "batch"),), NamedAxisSpec("{batch}"))


@pytest.mark.usefixtures("memo")
class TestBindAxisOrdered:
    def test_anonymous_axes_are_not_bound(self):
        spec = NamedAxisSpec("batch _ chain")
        axes_a = (anx.Axis(2, "batch"), anx.Axis(5, None), anx.Axis(4, "chain"))
        axes_b = (anx.Axis(2, "batch"), anx.Axis(999, None), anx.Axis(4, "chain"))
        _validate_ordered(axes_a, spec)
        _validate_ordered(axes_b, spec)

    def test_named_axis_mismatch_across_calls_raises(self):
        spec = NamedAxisSpec("batch _ chain")
        axes_a = (anx.Axis(2, "batch"), anx.Axis(5, None), anx.Axis(4, "chain"))
        axes_b = (anx.Axis(2, "batch"), anx.Axis(5, None), anx.Axis(7, "chain"))
        _validate_ordered(axes_a, spec)
        with pytest.raises(NamedArrayAxisError, match="chain"):
            _validate_ordered(axes_b, spec)


class TestMemoResetsBetweenCalls:
    def test_fresh_push_pop_clears_bindings(self):
        spec = NamedAxisSpec("chain")

        with jaxtyped("context"):
            _validate_ordered((anx.Axis(4, "chain"),), spec)

        with jaxtyped("context"):
            _validate_ordered((anx.Axis(8, "chain"),), spec)


class TestEndToEndJaxtyped:
    def test_matching_chain_sizes_succeed(self):
        c_chain = Complex[anx.NamedArray, "chain"]

        @jaxtyped(typechecker=beartype)
        def run_chains(fields: c_chain, keys: c_chain) -> c_chain:
            return fields * keys

        chain = anx.Axis(4, "chain")
        u = ones(chain, dtype="csingle")
        v = ones(chain, dtype="csingle")

        out = run_chains(u, v)
        assert out.axes == (chain,)

    def test_mismatched_chain_sizes_raise_type_violation_not_internal_error(self):
        c_chain = Complex[anx.NamedArray, "chain"]

        @jaxtyped(typechecker=beartype)
        def run_chains(fields: c_chain, keys: c_chain) -> c_chain:
            return fields * keys

        chain_a = anx.Axis(4, "chain")
        chain_b = anx.Axis(8, "chain")
        u = ones(chain_a, dtype="csingle")
        v = ones(chain_b, dtype="csingle")

        with pytest.raises(TypeCheckError):
            run_chains(u, v)

    def test_binding_crosses_named_and_plain_array_arguments(self):
        import jax.numpy as jnp
        from jaxtyping import Int as PlainInt

        c_chain = Complex[anx.NamedArray, "chain"]

        @jaxtyped(typechecker=beartype)
        def combine(fields: c_chain, indices: PlainInt[jnp.ndarray, "chain"]) -> c_chain:
            return fields

        chain = anx.Axis(4, "chain")
        fields = ones(chain, dtype="csingle")

        combine(fields, jnp.zeros((4,), dtype=jnp.int32))

        with pytest.raises(TypeCheckError):
            combine(fields, jnp.zeros((7,), dtype=jnp.int32))


class TestBracedGroupsInOrderedSpecs:
    def test_suffix_group_parses(self):
        spec = NamedAxisSpec("... {a b}")
        assert spec.ordered and spec.leading_extra and not spec.trailing_extra
        assert [t.name for t in spec.tokens] == ["a", "b"]
        assert spec.width == 2
        assert "end with {a b}" in spec.describe()

    def test_whitespace_inside_and_around_braces_is_free(self):
        assert NamedAxisSpec("... {a b  }") == NamedAxisSpec("...{ a b }") == NamedAxisSpec("...   {a   b}")

    def test_group_is_order_insensitive_for_equality(self):
        assert NamedAxisSpec("x {a b}") == NamedAxisSpec("x {b a}")
        assert hash(NamedAxisSpec("x {a b}")) == hash(NamedAxisSpec("x {b a}"))

    def test_group_differs_from_ordered_tokens(self):
        assert NamedAxisSpec("x {a b}") != NamedAxisSpec("x a b")

    def test_single_member_group_is_a_plain_token(self):
        assert NamedAxisSpec("x {a}") == NamedAxisSpec("x a")

    def test_top_level_single_group_is_still_unordered_open(self):
        assert not NamedAxisSpec("{a b}").ordered

    def test_two_groups_are_ordered(self):
        spec = NamedAxisSpec("{a b} {c d}")
        assert spec.ordered and spec.width == 4

    def test_group_with_prefix_ellipsis(self):
        assert NamedAxisSpec("{a b} ...").trailing_extra

    @pytest.mark.parametrize(
        "bad, match",
        [
            ("x {a b", "Invalid braced"),
            ("x a} b", "Invalid braced"),
            ("x {a {b}}", "Nested braces"),
            ("x {}", "Empty braced group"),
            ("x {a ... b}", "not meaningful inside a braced"),
            ("x {a _}", "anonymous axis"),
            ("x {a 3}", "anonymous axis"),
            ("x {a b} a", "Duplicate named axis"),
            ("{a b} ... {c d} ...", "only appear at the very start or end|both ends"),
        ],
    )
    def test_invalid_group_specs(self, bad, match):
        with pytest.raises(ValueError, match=match):
            NamedAxisSpec(bad)

    @pytest.mark.usefixtures("memo")
    def test_group_matches_either_order(self):
        spec = NamedAxisSpec("... {a b}")
        _validate_ordered((anx.Axis(9, "x"), anx.Axis(2, "a"), anx.Axis(3, "b")), spec)
        _validate_ordered((anx.Axis(9, "x"), anx.Axis(3, "b"), anx.Axis(2, "a")), spec)

    @pytest.mark.usefixtures("memo")
    def test_group_must_be_contiguous(self):
        spec = NamedAxisSpec("x {a b} y")
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered(
                (anx.Axis(1, "x"), anx.Axis(2, "a"), anx.Axis(5, "z"), anx.Axis(3, "b"), anx.Axis(1, "y")), spec
            )

    @pytest.mark.usefixtures("memo")
    def test_group_in_the_middle(self):
        spec = NamedAxisSpec("x {a b} y")
        for pair in [("a", "b"), ("b", "a")]:
            sizes = {"a": 2, "b": 3}
            axes = (anx.Axis(1, "x"), *(anx.Axis(sizes[n], n) for n in pair), anx.Axis(1, "y"))
            _validate_ordered(axes, spec)

    @pytest.mark.usefixtures("memo")
    def test_group_rejects_extra_or_missing_members(self):
        spec = NamedAxisSpec("{a b} c")
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered((anx.Axis(2, "a"), anx.Axis(3, "q"), anx.Axis(1, "c")), spec)
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered((anx.Axis(2, "a"), anx.Axis(1, "c")), spec)

    @pytest.mark.usefixtures("memo")
    def test_group_rejects_anonymous_axis(self):
        spec = NamedAxisSpec("{a b}  ...")
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered((anx.Axis(2, "a"), anx.Axis(3, None)), spec)

    @pytest.mark.usefixtures("memo")
    def test_group_member_sizes_checked_and_bound(self):
        spec = NamedAxisSpec("... {a:2 b}")
        _validate_ordered((anx.Axis(3, "b"), anx.Axis(2, "a")), spec)
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered((anx.Axis(3, "a"), anx.Axis(3, "b")), spec)

    @pytest.mark.usefixtures("memo")
    def test_group_binds_across_calls(self):
        spec = NamedAxisSpec("... {a b}")
        _validate_ordered((anx.Axis(2, "a"), anx.Axis(3, "b")), spec)
        with pytest.raises(NamedArrayAxisError, match="'b'"):
            _validate_ordered((anx.Axis(2, "a"), anx.Axis(4, "b")), spec)

    def test_isinstance_with_group_annotation(self):
        arr = ones((anx.Axis(5, "t"), anx.Axis(2, "a"), anx.Axis(3, "b")), dtype="float32")
        assert instance_of(arr, Float[anx.NamedArray, "... {a b}"])
        assert instance_of(arr, Float[anx.NamedArray, "... {b a}"])
        assert not instance_of(arr, Float[anx.NamedArray, "... {a t}"])


@pytest.mark.usefixtures("memo")
class TestSymbolicSizes:
    def test_symbolic_size_binds_on_anonymous_axes_too(self):
        spec = NamedAxisSpec("_:N")
        _validate_ordered((anx.Axis(4, None),), spec)
        with pytest.raises(NamedArrayAxisError):
            _validate_ordered((anx.Axis(5, None),), spec)
