import pickle

import jax
import jax.numpy as jnp
import pytest
from ainmax import Axis, einops, NamedArray, random
from ainmax._src.einops import (
    AxisSubscript,
    einsum,
    EllipsisSubscript,
    GroupSubscript,
    parse_subscripts,
    rearrange,
    SubscriptError,
)
from ainmax.feidhm import arange, array, ones
from ainmax.sharding import PM
from jax import NamedSharding, P
from util import assert_close as _assert_close


def _named_rand(seed, *axes):
    return random.normal(jax.random.key(seed), axes)


def _iota(*axes):
    size = 1
    for axis in axes:
        size *= axis.size
    return array(jnp.arange(size, dtype=jnp.float32).reshape(tuple(a.size for a in axes)), axes)


def _spec_of(x: NamedArray) -> P:
    sharding = x.array.sharding
    assert isinstance(sharding, NamedSharding), f"expected NamedSharding, got {type(sharding).__name__}"
    return sharding.spec


class TestPublicApi:
    def test_einops_module_and_feidhm_export_the_same_functions(self):
        assert einops.einsum is einsum
        assert einops.rearrange is rearrange


class TestParseSubscripts:
    def test_parses_names_aliases_groups_and_ellipsis(self):
        parsed = parse_subscripts("x:i (a b) ..., blk:(c d) -> i ...")

        assert parsed.lhs == (
            (AxisSubscript("x", "i"), GroupSubscript((AxisSubscript("a"), AxisSubscript("b"))), EllipsisSubscript()),
            (GroupSubscript((AxisSubscript("c"), AxisSubscript("d")), name="blk"),),
        )
        assert parsed.rhs == (AxisSubscript("i"), EllipsisSubscript())

    def test_missing_arrow_leaves_output_unset(self):
        parsed = parse_subscripts("i j, j k")

        assert len(parsed.lhs) == 2
        assert parsed.rhs is None

    def test_whitespace_is_insignificant_between_tokens(self):
        spaced, compact = parse_subscripts("  i   j->j i "), parse_subscripts("i j -> j i")

        assert (spaced.lhs, spaced.rhs) == (compact.lhs, compact.rhs)

    def test_alias_label_is_used_as_label(self):
        (item,) = parse_subscripts("x:i").lhs[0]

        assert isinstance(item, AxisSubscript)
        assert item.label == "i"
        assert AxisSubscript("x").label == "x"

    @pytest.mark.parametrize(
        "pattern,match",
        [
            ("a - b", "did you mean '->'"),
            ("a . b", r"did you mean '\.\.\.'"),
            ("a 1 b", "cannot start with a digit"),
            ("a $ b", "unexpected character"),
            ("a (b c", r"unclosed '\('"),
            ("a (b (c))", "nested groups"),
            ("a (b:c)", "aliases are not allowed inside a group"),
            ("a (b ->) c", "unexpected '->' inside a group"),
            ("... a ...", r"at most one '\.\.\.' per term"),
            ("a -> b -> c", "unexpected '->'"),
            ("a ) b", r"unexpected '\)'"),
            ("a: -> a", "expected an axis name"),
            ("a b:", "expected an axis name"),
            ("class -> class", "keyword"),
        ],
    )
    def test_malformed_patterns_raise(self, pattern, match):
        with pytest.raises(ValueError, match=match):
            parse_subscripts(pattern)

    def test_error_points_at_offending_character(self):
        with pytest.raises(SubscriptError) as info:
            parse_subscripts("a b $")

        assert str(info.value).splitlines()[1:] == ["  a b $", "      ^"]

    def test_subscript_error_is_picklable(self):
        error = SubscriptError("bad", "a b", 2)

        restored = pickle.loads(pickle.dumps(error))

        assert type(restored) is SubscriptError
        assert str(restored) == str(error)


class TestEinsum:
    def test_reduces_named_axis(self):
        row, col = Axis(2, "row"), Axis(3, "col")
        data = jnp.arange(6).reshape(2, 3)

        result = einsum("row col -> row", array(data, (row, col)))

        assert result.axes == (row,)
        _assert_close(result.array, data.sum(axis=1))

    def test_matrix_product_matches_jnp(self):
        i, j, k = Axis(3, "i"), Axis(4, "j"), Axis(5, "k")
        a = _named_rand(0, i, j)
        b = _named_rand(1, j, k)

        result = einsum("i j, j k -> i k", a, b)

        assert result.axes == (i, k)
        _assert_close(result.array, a.array @ b.array)

    def test_pattern_order_binds_by_name_not_position(self):
        i, j, k = Axis(3, "i"), Axis(4, "j"), Axis(5, "k")
        a = _named_rand(0, i, j)
        b = _named_rand(1, k, j)

        result = einsum("j i, j k -> k i", a, b)

        assert result.axes == (k, i)
        _assert_close(result.array, jnp.einsum("ij,kj->ki", a.array, b.array))

    def test_implicit_output_keeps_labels_that_occur_once(self):
        i, j, k = Axis(3, "i"), Axis(4, "j"), Axis(5, "k")
        a = _named_rand(0, i, j)
        b = _named_rand(1, j, k)

        result = einsum("i j, j k", a, b)

        assert result.axes == (i, k)
        _assert_close(result.array, a.array @ b.array)

    def test_alias_contracts_differently_named_axes(self):
        i, j, l, k = Axis(3, "i"), Axis(4, "j"), Axis(4, "l"), Axis(5, "k")
        a = _named_rand(0, i, j)
        b = _named_rand(1, l, k)

        result = einsum("i j:c, l:c k -> i k", a, b)

        assert result.axes == (i, k)
        _assert_close(result.array, a.array @ b.array)

    def test_output_alias_renames_the_axis(self):
        i, j = Axis(3, "i"), Axis(4, "j")
        a = _named_rand(0, i, j)

        result = einsum("i j -> rows:i", a)

        assert result.axes == (Axis(3, "rows"),)
        _assert_close(result.array, a.array.sum(axis=1))

    def test_output_alias_resolves_conflicting_names(self):
        a = _named_rand(0, Axis(3, "x"))
        b = _named_rand(1, Axis(3, "y"))

        with pytest.raises(ValueError, match="binds axes with different names"):
            einsum("x:i, y:i -> i", a, b)
        result = einsum("x:i, y:i -> z:i", a, b)

        assert result.axes == (Axis(3, "z"),)
        _assert_close(result.array, a.array * b.array)

    def test_anonymous_axes_bind_positionally(self):
        a = _named_rand(0, Axis(3), Axis(4))
        b = _named_rand(1, Axis(4), Axis(5))

        result = einsum("i j, j k -> i k", a, b)

        assert result.axes == (Axis(3), Axis(5))
        _assert_close(result.array, a.array @ b.array)

    def test_names_take_precedence_and_remaining_items_bind_anonymous_axes(self):
        batch = Axis(2, "batch")
        a = _named_rand(0, Axis(3), batch, Axis(4))

        result = einsum("p batch q -> q p", a)

        assert result.axes == (Axis(4), Axis(3))
        _assert_close(result.array, a.array.sum(axis=1).T)

    def test_ellipsis_covers_unmentioned_named_axes_in_input_order(self):
        x, y, z = Axis(2, "x"), Axis(3, "y"), Axis(4, "z")
        a = _named_rand(0, x, y, z)

        result = einsum("y ... -> ...", a)

        assert result.axes == (x, z)
        _assert_close(result.array, a.array.sum(axis=1))

    def test_ellipsis_in_output_skips_labels_listed_explicitly(self):
        x, y, z = Axis(2, "x"), Axis(3, "y"), Axis(4, "z")
        a = _named_rand(0, x, y, z)

        result = einsum("... -> z ...", a)

        assert result.axes == (z, x, y)
        _assert_close(result.array, jnp.moveaxis(a.array, 2, 0))

    def test_ellipsis_matches_anonymous_axes_from_the_trailing_end(self):
        i = Axis(5, "i")
        a = _named_rand(0, Axis(2), Axis(3), i)
        b = _named_rand(1, Axis(3), i)

        result = einsum("... i, ... i -> ...", a, b)

        assert result.axes == (Axis(2), Axis(3))
        _assert_close(result.array, jnp.einsum("abi,bi->ab", a.array, b.array))

    def test_ellipsis_with_several_operands_puts_named_axes_first(self):
        x, i = Axis(2, "x"), Axis(4, "i")
        a = _named_rand(0, Axis(3), x, i)
        b = _named_rand(1, i)

        result = einsum("... i, i -> ...", a, b)

        assert result.axes == (x, Axis(3))
        _assert_close(result.array, jnp.einsum("axi,i->xa", a.array, b.array))

    def test_implicit_output_puts_ellipsis_axes_first(self):
        x, i, j = Axis(2, "x"), Axis(3, "i"), Axis(4, "j")
        a = _named_rand(0, i, x, j)

        result = einsum("j ...", a)

        assert result.axes == (i, x, j)
        _assert_close(result.array, a.array)

    def test_scalar_result(self):
        x = Axis(4, "x")
        a = _named_rand(0, x)
        b = _named_rand(1, x)

        result = einsum("x, x ->", a, b)

        assert result.axes == ()
        _assert_close(result.array, a.array @ b.array)

    def test_outer_product_of_three_operands(self):
        i, j, k = Axis(2, "i"), Axis(3, "j"), Axis(4, "k")
        a, b, c = _named_rand(0, i), _named_rand(1, j), _named_rand(2, k)

        result = einsum("i, j, k -> k j i", a, b, c)

        assert result.axes == (k, j, i)
        _assert_close(result.array, jnp.einsum("i,j,k->kji", a.array, b.array, c.array))

    def test_supports_more_labels_than_letters(self):
        axes = tuple(Axis(1, f"a{n}") for n in range(60))
        a = ones(axes)

        result = einsum(" ".join(str(ax.name) for ax in axes) + " -> a59 a0", a)

        assert result.axes == (axes[59], axes[0])

    def test_preferred_element_type_controls_output_dtype(self):
        i, j, k = Axis(3, "i"), Axis(4, "j"), Axis(5, "k")
        a = ones((i, j), dtype=jnp.int8)
        b = ones((j, k), dtype=jnp.int8)

        result = einsum("i j, j k -> i k", a, b, preferred_element_type=jnp.int32)

        assert result.dtype == jnp.int32
        assert jnp.array_equal(result.array, jnp.full((3, 5), 4, dtype=jnp.int32))

    def test_precision_is_forwarded(self):
        i, j, k = Axis(3, "i"), Axis(4, "j"), Axis(5, "k")
        a = _named_rand(0, i, j)
        b = _named_rand(1, j, k)

        result = einsum("i j, j k -> i k", a, b, precision=jax.lax.Precision.HIGHEST)

        _assert_close(result.array, jnp.matmul(a.array, b.array, precision=jax.lax.Precision.HIGHEST))

    @pytest.mark.parametrize("optimize", ["auto", "greedy", [(0, 1), (0, 1)]])
    def test_optimize_strategies_and_explicit_paths_agree(self, optimize):
        i, j, k, l = Axis(2, "i"), Axis(3, "j"), Axis(4, "k"), Axis(5, "l")
        a, b, c = _named_rand(0, i, j), _named_rand(1, j, k), _named_rand(2, k, l)

        result = einsum("i j, j k, k l -> i l", a, b, c, optimize=optimize)

        assert result.axes == (i, l)
        _assert_close(result.array, a.array @ b.array @ c.array)

    def test_composes_with_jit_and_grad(self):
        i, j = Axis(3, "i"), Axis(4, "j")
        a = _named_rand(0, i, j)
        b = _named_rand(1, j)

        result = jax.jit(lambda x, y: einsum("i j, j -> i", x, y))(a, b)
        grad = jax.grad(lambda x: einsum("i j, j ->", x, b).array)(a)

        assert result.axes == (i,)
        _assert_close(result.array, a.array @ b.array)
        assert grad.axes == (i, j)
        _assert_close(grad.array, jnp.broadcast_to(b.array, (3, 4)))

    def test_out_sharding_is_applied_inside_a_mesh(self, mesh_1d):
        x, j = Axis(2 * mesh_1d.size, "x"), Axis(3, "j")
        a = _named_rand(0, x, j)
        b = _named_rand(1, j)

        with jax.set_mesh(mesh_1d):
            result = einsum("x j, j -> x", a, b, out_sharding=PM({"x": "x"}))

        assert result.axes == (x,)
        assert _spec_of(result) == P("x")
        _assert_close(result.array, a.array @ b.array)

    def test_non_namedarray_operand_raises_type_error(self):
        with pytest.raises(TypeError, match="einsum"):
            einsum("i ->", object())  # ty: ignore[invalid-argument-type]

    @pytest.mark.parametrize(
        "pattern,match",
        [
            ("i j, j k, k -> i", r"3 input term\(s\) but 2 operand\(s\)"),
            ("i -> i", "axis 'j' is not covered"),
            ("i j k -> i", r"1 item\(s\) do not name an axis \('k'\)"),
            ("i j -> m", "output label 'm' does not appear in any input"),
            ("i j -> i i", "label 'i' appears twice in the output"),
            ("i i:j -> i", "bound twice"),
            ("i:a j:a -> a", "repeated labels are not supported"),
            ("q:a j -> a", "has no axis named 'q'"),
            ("(i j) -> i", "axis groups"),
            ("i j -> (i j)", "axis groups"),
            ("i j -> ...", "output has '...' but no input term does"),
        ],
    )
    def test_invalid_patterns_raise(self, pattern, match):
        a = _named_rand(0, Axis(3, "i"), Axis(4, "j"))
        operands = (a, a) if pattern.count(",") else (a,)

        with pytest.raises(ValueError, match=match):
            einsum(pattern, *operands)

    def test_size_mismatch_raises(self):
        a = _named_rand(0, Axis(3, "i"), Axis(4, "j"))
        b = _named_rand(1, Axis(5, "j"))

        with pytest.raises(ValueError, match="size mismatch for label 'j': 4 vs 5"):
            einsum("i j, j -> i", a, b)

    def test_anonymous_axis_count_mismatch_raises(self):
        a = _named_rand(0, Axis(3), Axis(4))

        with pytest.raises(ValueError, match="2 anonymous axes"):
            einsum("i -> i", a)

    def test_duplicate_output_names_raise(self):
        a = _named_rand(0, Axis(3, "i"), Axis(4, "j"))

        with pytest.raises(ValueError, match=r"output axis names are not unique: \['i'\]"):
            einsum("i j -> i i:j", a)


class TestRearrange:
    def test_transposes_named_axes(self):
        row, col = Axis(2, "row"), Axis(3, "col")
        data = jnp.arange(6).reshape(2, 3)

        result = rearrange(array(data, (row, col)), "row col -> col row")

        assert result.axes == (col, row)
        _assert_close(result.array, data.T)

    def test_identity_pattern_returns_equal_array(self):
        x, y = Axis(2, "x"), Axis(3, "y")
        a = _iota(x, y)

        result = rearrange(a, "x y -> x y")

        assert result.axes == (x, y)
        _assert_close(result.array, a.array)

    def test_anonymous_axes_transpose_and_merge_like_einops(self):
        b, c, h, w = Axis(2), Axis(3), Axis(4), Axis(5)
        a = _iota(b, c, h, w)

        result = rearrange(a, "b c h w -> b (h w) c")

        assert result.axes == (Axis(2), Axis(20), Axis(3))
        _assert_close(result.array, a.array.transpose(0, 2, 3, 1).reshape(2, 20, 3))

    def test_merged_named_axes_need_a_name_or_become_anonymous(self):
        x, y = Axis(2, "x"), Axis(3, "y")
        a = _iota(x, y)

        named = rearrange(a, "x y -> site:(x y)")
        anonymous = rearrange(a, "x y -> (y x)")

        assert named.axes == (Axis(6, "site"),)
        _assert_close(named.array, a.array.reshape(6))
        assert anonymous.axes == (Axis(6),)
        _assert_close(anonymous.array, a.array.T.reshape(6))

    def test_split_named_axis_with_one_inferred_size(self):
        t, x = Axis(6, "t"), Axis(4, "x")
        a = _iota(t, x)

        result = rearrange(a, "t:(blk two) ... -> ... block:blk cell:two", two=2)

        assert result.axes == (x, Axis(3, "block"), Axis(2, "cell"))
        _assert_close(result.array, a.array.reshape(3, 2, 4).transpose(2, 0, 1))

    def test_split_anonymous_axis_with_all_sizes_given(self):
        a = _iota(Axis(12))

        result = rearrange(a, "(p q r) -> r q p", p=2, q=3, r=2)

        assert result.axes == (Axis(2), Axis(3), Axis(2))
        _assert_close(result.array, a.array.reshape(2, 3, 2).transpose(2, 1, 0))

    def test_split_pieces_can_be_regrouped(self):
        h, w = Axis(4, "h"), Axis(6, "w")
        a = _iota(h, w)

        result = rearrange(a, "h:(h1 h2) w:(w1 w2) -> patch:(h1 w1) pixel:(h2 w2)", h2=2, w2=3)

        expected = a.array.reshape(2, 2, 2, 3).transpose(0, 2, 1, 3).reshape(4, 6)
        assert result.axes == (Axis(4, "patch"), Axis(6, "pixel"))
        _assert_close(result.array, expected)

    def test_output_alias_renames_an_axis(self):
        x, y = Axis(2, "x"), Axis(3, "y")
        a = _iota(x, y)

        result = rearrange(a, "x y -> y renamed:x")

        assert result.axes == (y, Axis(2, "renamed"))
        _assert_close(result.array, a.array.T)

    def test_ellipsis_preserves_named_axis_order(self):
        t, x, y, z = Axis(2, "t"), Axis(3, "x"), Axis(4, "y"), Axis(5, "z")
        a = _iota(t, x, y, z)

        result = rearrange(a, "t x ... -> x t ...")

        assert result.axes == (x, t, y, z)
        _assert_close(result.array, a.array.transpose(1, 0, 2, 3))

    def test_flatten_ellipsis_into_one_axis(self):
        b, h, w = Axis(2, "b"), Axis(3, "h"), Axis(4, "w")
        a = _iota(b, h, w)

        result = rearrange(a, "b ... -> b flat:(...)")

        assert result.axes == (b, Axis(12, "flat"))
        _assert_close(result.array, a.array.reshape(2, 12))

    def test_add_and_remove_size_one_axes(self):
        x, y = Axis(2, "x"), Axis(3, "y")
        a = _iota(x, y)

        expanded = rearrange(a, "x y -> x () y")
        squeezed = rearrange(expanded, "x () y -> x y")

        assert expanded.axes == (x, Axis(1), y)
        _assert_close(expanded.array, a.array[:, None, :])
        assert squeezed.axes == (x, y)
        _assert_close(squeezed.array, a.array)

    def test_add_named_size_one_axis(self):
        x = Axis(3, "x")
        a = _iota(x)

        result = rearrange(a, "x -> batch:() x")

        assert result.axes == (Axis(1, "batch"), x)
        _assert_close(result.array, a.array[None])

    def test_preserves_dtype(self):
        a = arange(Axis(6), dtype=jnp.int16)

        result = rearrange(a, "(x y) -> y x", x=2)

        assert result.dtype == jnp.int16
        assert result.axes == (Axis(3), Axis(2))
        assert jnp.array_equal(result.array, jnp.arange(6, dtype=jnp.int16).reshape(2, 3).T)

    def test_composes_with_jit_and_grad(self):
        x, y = Axis(2, "x"), Axis(3, "y")
        a = _named_rand(0, x, y)
        weights = jnp.arange(6.0).reshape(3, 2)

        result = jax.jit(lambda v: rearrange(v, "x y -> y x"))(a)
        grad = jax.grad(lambda v: (rearrange(v, "x y -> y x").array * weights).sum())(a)

        assert result.axes == (y, x)
        _assert_close(result.array, a.array.T)
        assert grad.axes == (x, y)
        _assert_close(grad.array, weights.T)

    def test_out_sharding_is_applied_inside_a_mesh(self, mesh_1d):
        x, y = Axis(2 * mesh_1d.size, "x"), Axis(3, "y")
        a = _iota(x, y)

        with jax.set_mesh(mesh_1d):
            result = rearrange(a, "x y -> y x", out_sharding=P(None, "x"))

        assert result.axes == (y, x)
        assert _spec_of(result) == P(None, "x")
        _assert_close(result.array, a.array.T)

    def test_non_namedarray_operand_raises_type_error(self):
        with pytest.raises(TypeError, match="rearrange"):
            rearrange(object(), "a -> a")  # ty: ignore[invalid-argument-type]

    @pytest.mark.parametrize(
        "pattern,sizes,match",
        [
            ("x y, x -> x y", {}, "exactly one input term, got 2"),
            ("x y", {}, "needs an explicit output"),
            ("x y -> x", {}, r"missing from the output; rearrange cannot drop axes"),
            ("x y -> x y y", {}, "label 'y' appears twice in the output"),
            ("x y -> x y z", {}, "output label 'z' does not appear in any input"),
            ("x:(a b c) y -> a b c y", {"c": 2}, "cannot infer the sizes"),
            ("x:(a b) y -> a b y", {"b": 4}, "6 is not divisible by 4"),
            ("x:(a b) y -> a b y", {"a": 2, "b": 2}, "multiply to 4 but axis x=6"),
            ("x y -> y x", {"q": 2}, r"sizes were given for \['q'\]"),
            ("x:(a ...) y -> a y", {}, "not allowed inside an input group"),
            ("x y -> x y:x", {}, "label 'x' appears twice in the output"),
            ("x y -> x x:y", {}, r"output axis names are not unique: \['x'\]"),
        ],
    )
    def test_invalid_patterns_raise(self, pattern, sizes, match):
        a = _iota(Axis(6, "x"), Axis(3, "y"))

        with pytest.raises(ValueError, match=match):
            rearrange(a, pattern, **sizes)

    def test_size_keyword_must_be_a_positive_integer(self):
        a = _iota(Axis(6, "x"))

        with pytest.raises(TypeError, match="size of 'b' must be an integer, got float"):
            rearrange(a, "x:(a b) -> a b", b=2.0)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="size of 'b' must be positive, got 0"):
            rearrange(a, "x:(a b) -> a b", b=0)
