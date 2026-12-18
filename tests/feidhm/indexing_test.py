import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, axis_names, axis_sizes
from ainmax._src.feidhm.indexing import NamedIndexUpdateHelper
from ainmax._src.feidhm.methods import register_namedarray_methods
from ainmax.feidhm import (
    arange,
    array,
    choose,
    diag,
    diagonal,
    dynamic_slice,
    dynamic_update_slice,
    fill_diagonal,
    full,
    identity,
    ones,
    ravel_multi_index,
    reshape,
    take,
    take_along_axis,
    unravel_index,
    zeros,
)
from hypothesis import given, strategies as st
from util import assert_named


register_namedarray_methods()
del register_namedarray_methods


def _grid(*axes):
    size = int(np.prod(axis_sizes(axes)))
    return reshape(arange(Axis(size), dtype=jnp.float32), axes)


class TestBasicGetitem:
    def test_dict_form_by_name(self, named_3d, y8, z16):
        res = named_3d[{"x": 2}]
        assert res.axes == (y8, z16)
        assert jnp.array_equal(res.array, named_3d.array[2])

    def test_dict_form_slice_resizes_axis(self, named_3d, x4, z16):
        res = named_3d[{"y": slice(1, 4)}]
        assert res.axes == (x4, Axis(3, "y"), z16)
        assert jnp.array_equal(res.array, named_3d.array[:, 1:4, :])

    def test_dict_form_unmentioned_axes_pass_through(self, named_3d):
        res = named_3d[{"x": 1}]
        assert jnp.array_equal(res.array, named_3d.array[1, :, :])

    def test_dict_form_duplicate_target_raises(self, named_3d, x4):
        with pytest.raises(ValueError, match="only one index"):
            named_3d[{"x": 1, x4: 2}]

    def test_dict_form_bare_array_raises(self, named_3d):
        with pytest.raises(TypeError, match="NamedArray"):
            named_3d[{"x": jnp.array([0, 1])}]

    def test_dict_form_unresolved_axis_raises(self, named_3d):
        with pytest.raises(ValueError, match="not found"):
            named_3d[{"nope": 0}]

    def test_positional_tuple_matches_numpy_semantics(self, named_3d):
        res = named_3d[1, :, 2:5]
        assert jnp.array_equal(res.array, named_3d.array[1, :, 2:5])
        assert res.axes == (Axis(8, "y"), Axis(3, "z"))

    def test_bare_int_pads_remaining_axes_implicitly(self, named_3d, y8, z16):
        res = named_3d[1]
        assert res.axes == (y8, z16)
        assert jnp.array_equal(res.array, named_3d.array[1])

    def test_ellipsis_expands_to_fill_middle(self, named_3d, y8):
        res = named_3d[1, ..., 3]
        assert res.axes == (y8,)
        assert jnp.array_equal(res.array, named_3d.array[1, :, 3])

    def test_too_many_ellipses_raises(self, named_3d):
        with pytest.raises(IndexError, match="Ellipsis"):
            named_3d[..., ...]

    def test_too_many_indices_raises(self, named_3d):
        with pytest.raises(IndexError, match="too many"):
            named_3d[0, 0, 0, 0]

    def test_negative_int_index_consumes_axis(self, named_3d, x4, y8):
        res = named_3d[:, :, -1]
        assert res.axes == (x4, y8)
        assert jnp.array_equal(res.array, named_3d.array[:, :, -1])

    def test_traced_slice_bound_redirects_to_dynamic_slice_in_error(self, x4):
        a = arange(x4, dtype=jnp.float32)

        @jax.jit
        def f(start):
            return a[slice(start, start + 2)].array

        with pytest.raises(TypeError, match="dynamic_slice"):
            f(1)


class TestAt:
    def test_get_matches_getitem(self, named_3d):
        via_at = NamedIndexUpdateHelper(named_3d)[{"x": 1}].get()
        via_getitem = named_3d[{"x": 1}]
        assert via_at.axes == via_getitem.axes
        assert jnp.array_equal(via_at.array, via_getitem.array)

    def test_set_returns_full_source_axes(self, named_3d):
        ref = NamedIndexUpdateHelper(named_3d)[{"x": 1}]
        updated = ref.set(zeros(ref.output_axes))
        assert updated.axes == named_3d.axes
        assert jnp.array_equal(updated.array[1], jnp.zeros((8, 16)))
        assert jnp.array_equal(updated.array[0], named_3d.array[0])

    def test_set_broadcasts_a_smaller_named_value(self, x4, y8):
        a = ones((x4, y8))
        ref = NamedIndexUpdateHelper(a)[{"x": slice(1, 3)}]
        # value has only the "y" axis -- must broadcast across the sliced "x" axis
        value = arange(y8, dtype=jnp.float32)

        updated = ref.set(value)

        assert jnp.array_equal(updated.array[1], jnp.arange(8.0))
        assert jnp.array_equal(updated.array[2], jnp.arange(8.0))
        assert jnp.array_equal(updated.array[0], jnp.ones(8))

    def test_add_accumulates_rather_than_overwrites(self, x4):
        a = ones(x4)
        ref = NamedIndexUpdateHelper(a)[{"x": slice(0, 2)}]
        updated = ref.add(array([1.0, 1.0], (Axis(2, "x"),)))
        assert jnp.array_equal(updated.array, jnp.array([2.0, 2.0, 1.0, 1.0]))


class TestAdvancedIndexing:
    def test_bare_array_positionally_gives_anonymous_axis(self, x4, y8):
        a = _grid(x4, y8)
        res = a[jnp.array([0, 2]), :]
        assert res.axes == (Axis(2), y8)
        assert jnp.array_equal(res.array, a.array[jnp.array([0, 2]), :])

    def test_named_index_positionally_keeps_its_name(self, x4, y8):
        a = _grid(x4, y8)
        idx = array([0, 2], (Axis(2, "k"),))
        res = a[idx, :]
        assert res.axes == (Axis(2, "k"), y8)

    def test_contiguous_consumed_axes_insert_broadcast_axes_in_place(self, x4, y8, z16):
        a = _grid(x4, y8, z16)
        idx = array([0, 1], (Axis(2, "k"),))
        # consumed positions = {1} (just "y") -- trivially contiguous
        res = a[:, idx, :]
        assert res.axes == (x4, Axis(2, "k"), z16)

    def test_noncontiguous_consumed_axes_move_broadcast_axes_to_front(self, x4, y8, z16):
        a = _grid(x4, y8, z16)
        idx_x = array([0, 1], (Axis(2, "k"),))
        idx_z = array([0, 1], (Axis(2, "k"),))
        # consumed positions = {0, 2}, interleaved with the kept "y" axis at 1
        res = a[idx_x, :, idx_z]
        assert res.axes == (Axis(2, "k"), y8)
        expected = a.array[jnp.array([0, 1]), :, jnp.array([0, 1])]
        assert jnp.array_equal(res.array, expected)

    def test_named_batched_gather_injects_implicit_arange(self):
        # "batch" is shared between `weights`'s own axis and `idx`'s own axis,
        # and is left fully unconstrained on `weights` -- so it should be
        # promoted into an aligned gather, not broadcast as an independent axis.
        weights = _grid(Axis(3, "batch"), Axis(4, "vocab"))
        idx = array([[0, 1], [1, 2], [3, 0]], (Axis(3, "batch"), Axis(2, "k")))

        res = weights[{"vocab": idx}]

        expected = weights.array[jnp.arange(3)[:, None], idx.array]
        assert jnp.array_equal(res.array, expected)
        assert axis_names(res.axes) == ("batch", "k")

    def test_explicit_bound_on_a_colliding_name_raises_instead_of_overriding(self):
        # "batch" is shared, but the caller explicitly bounded `weights`'s own
        # "batch" axis -- that's a real conflict, not something to silently
        # resolve one way or the other.
        weights = _grid(Axis(3, "batch"), Axis(4, "vocab"))
        idx = array([[0, 1], [1, 0]], (Axis(2, "batch"), Axis(2, "k")))
        with pytest.raises(ValueError):
            weights[{"batch": slice(0, 2), "vocab": idx}]

    def test_dict_form_advanced_index_must_be_named_array(self, x4, y8):
        a = _grid(x4, y8)
        with pytest.raises(TypeError, match="NamedArray"):
            a[{"x": jnp.array([0, 1])}]


class TestGetitemAtParity:
    @pytest.mark.parametrize(
        "key",
        [
            {"x": 1},
            {"y": slice(1, 4)},
            (1, slice(None), slice(2, 5)),
        ],
    )
    def test_getitem_and_at_get_agree(self, named_3d, key):
        via_getitem = named_3d[key]
        via_at = NamedIndexUpdateHelper(named_3d)[key].get()
        assert via_getitem.axes == via_at.axes
        assert jnp.array_equal(via_getitem.array, via_at.array)


class TestDynamicSlice:
    def test_matches_lax_dynamic_slice(self, x4, y8):
        a = _grid(x4, y8)
        res = dynamic_slice(a, start={"y": 2}, length={"y": 3})
        assert res.axes == (x4, Axis(3, "y"))
        assert jnp.array_equal(res.array, jax.lax.dynamic_slice(a.array, (0, 2), (4, 3)))

    def test_unspecified_axes_read_in_full(self, x4, y8):
        a = _grid(x4, y8)
        res = dynamic_slice(a, start={"y": 0}, length={"y": 8})
        assert res.axes == (x4, y8)

    def test_mismatched_start_and_length_axes_raises(self, x4):
        a = arange(x4, dtype=jnp.float32)
        with pytest.raises(ValueError, match="same axes"):
            dynamic_slice(a, start={"x": 0}, length={})

    def test_out_of_bounds_start_is_clamped_not_raised(self, x4):
        a = arange(x4, dtype=jnp.float32)
        res = dynamic_slice(a, start={"x": 100}, length={"x": 2})
        # clamped to the last valid start (2), matching lax.dynamic_slice's own contract
        assert jnp.array_equal(res.array, jnp.array([2.0, 3.0]))

    def test_traced_start_works_under_jit(self, x4):
        a = arange(x4, dtype=jnp.float32)

        @jax.jit
        def f(start):
            return dynamic_slice(a, start={"x": start}, length={"x": 2}).array

        assert jnp.array_equal(f(1), jnp.array([1.0, 2.0]))


class TestDynamicUpdateSlice:
    def test_matches_lax_dynamic_update_slice(self, x4):
        a = zeros(x4)
        update = array([9.0, 9.0], (Axis(2, "x"),))
        res = dynamic_update_slice(a, update, start={"x": 1})
        assert jnp.array_equal(res.array, jnp.array([0.0, 9.0, 9.0, 0.0]))
        assert res.axes == a.axes

    def test_axis_name_mismatch_raises(self, x4):
        a = zeros(x4)
        update = array([9.0, 9.0], (Axis(2, "not_x"),))
        with pytest.raises(ValueError, match="names disagree"):
            dynamic_update_slice(a, update, start={"x": 0})


class TestTake:
    def test_named_index_axes_replace_the_gathered_axis(self, x4, y8):
        a = _grid(x4, y8)
        idx = array([[0, 1], [2, 3]], (Axis(2, "batch"), Axis(2, "k")))

        res = take(a, "x", idx)

        assert res.axes == (Axis(2, "batch"), Axis(2, "k"), y8)
        assert jnp.array_equal(res.array, jnp.take(a.array, idx.array, axis=0))

    def test_anonymous_index_gives_anonymous_output_axis(self, x4, y8):
        a = _grid(x4, y8)
        idx = array([0, 2], (Axis(2),))

        res = take(a, "x", idx)

        assert res.axes == (Axis(2), y8)

    def test_name_collision_with_surviving_axis_raises(self, x4, y8):
        a = _grid(x4, y8)
        idx = array([0, 1], (y8.resize(2),))  # named "y", collides with a's own "y"

        with pytest.raises(ValueError):
            take(a, "x", idx)


class TestTakeAlongAxis:
    def test_matches_jnp_reference(self, x4, y8):
        a = array([[3.0, 1.0, 2.0], [6.0, 5.0, 4.0]], (Axis(2, "batch"), Axis(3, "t")))
        order = array(jnp.argsort(a.array, axis=1), (Axis(2, "batch"), Axis(3, "t")))

        res = take_along_axis(a, order, axis="t")

        assert jnp.array_equal(res.array, jnp.take_along_axis(a.array, order.array, axis=1))
        assert res.axes == a.axes

    def test_axis_name_mismatch_at_a_shared_position_raises(self):
        a = ones((Axis(2, "batch"), Axis(3, "t")))
        bad_indices = zeros((Axis(2, "not_batch"), Axis(3, "t")), dtype=jnp.int32)
        with pytest.raises(ValueError, match="names disagree"):
            take_along_axis(a, bad_indices, axis="t")

    def test_gathered_axis_may_resize(self):
        a = _grid(Axis(2, "batch"), Axis(3, "t"))
        indices = zeros((Axis(2, "batch"), Axis(1, "t")), dtype=jnp.int32)
        res = take_along_axis(a, indices, axis="t")
        assert res.axes == (Axis(2, "batch"), Axis(1, "t"))


@st.composite
def _basic_or_advanced_3d_key(draw):
    """A random 3-axis array plus a key that mixes an advanced (array) index
    on one axis with plain slices/ints elsewhere -- exercising both the
    contiguous and non-contiguous placement branches across random shapes."""
    sizes = draw(st.lists(st.integers(min_value=1, max_value=6), min_size=3, max_size=3))
    axes = tuple(Axis(s, n) for s, n in zip(sizes, ("a", "b", "c")))
    adv_position = draw(st.integers(min_value=0, max_value=2))
    idx_len = draw(st.integers(min_value=1, max_value=4))
    idx_values = draw(
        st.lists(st.integers(min_value=0, max_value=sizes[adv_position] - 1), min_size=idx_len, max_size=idx_len)
    )

    key = []
    for i in range(3):
        if i == adv_position:
            key.append(jnp.array(idx_values))
        else:
            key.append(draw(st.sampled_from([slice(None), 0])))
    return axes, tuple(key)


class TestAdvancedIndexingShapeAgreement:
    @given(_basic_or_advanced_3d_key())
    def test_output_axes_shape_matches_real_array_indexing(self, case):
        axes, key = case
        a = _grid(*axes)

        result = a[key]
        real = a.array[key]

        assert result.shape == real.shape
        assert axis_sizes(result.axes) == real.shape


# Indexing and selection operations moved from operations.py


class TestDiagonal:
    def test_square_matches_jnp(self, square):
        res = diagonal(square, "x", "w")
        assert_named(res, (Axis(3),), jnp.diagonal(square.array))

    @pytest.mark.parametrize("offset", [-2, -1, 0, 1, 2])
    def test_square_offsets_match_jnp(self, square, offset):
        res = diagonal(square, "x", "w", offset=offset)
        np.testing.assert_array_equal(res.array, jnp.diagonal(square.array, offset))

    @pytest.mark.parametrize(
        ("shape", "offset"),
        [
            ((3, 4), 0),
            ((3, 4), -1),
            ((4, 3), 0),
            ((4, 3), 1),
            ((3, 4), 1),
            ((3, 4), 2),
            ((4, 3), -1),
        ],
    )
    def test_rectangular_offsets_match_jnp(self, shape, offset):
        a = _grid(Axis(shape[0], "x"), Axis(shape[1], "y"))
        res = diagonal(a, "x", "y", offset=offset)
        np.testing.assert_array_equal(res.array, jnp.diagonal(a.array, offset))

    def test_batch_axes_are_kept_and_diagonal_axis_is_last(self):
        a = _grid(Axis(2, "b"), Axis(3, "x"), Axis(3, "w"))
        res = diagonal(a, "x", "w", "d")
        assert_named(res, (Axis(2, "b"), Axis(3, "d")), jnp.diagonal(a.array, axis1=1, axis2=2))

    def test_diagonal_axis_may_be_an_axis_object(self, square):
        assert diagonal(square, "x", "w", Axis(3, "d")).axes == (Axis(3, "d"),)

    def test_axes_may_be_given_in_either_order_and_by_position(self, square):
        res = diagonal(square, 1, 0)
        np.testing.assert_array_equal(res.array, jnp.diagonal(square.array))

    def test_wrong_diagonal_axis_size_raises(self, square):
        with pytest.raises(ValueError):
            diagonal(square, "x", "w", Axis(5, "d"))

    @given(st.integers(min_value=1, max_value=8))
    def test_diagonal_of_identity_is_ones(self, n):
        res = diagonal(identity({"x": n, "y": n}), "x", "y")
        np.testing.assert_array_equal(res.array, jnp.ones(n))


class TestChoose:
    def test_matches_jnp(self):
        x = Axis(4, "x")
        idx = array([0, 1, 2, 1], (x,))
        choices = [full(x, float(i)) for i in range(3)]
        res = choose(idx, choices)
        assert_named(res, (x,), jnp.array([0.0, 1.0, 2.0, 1.0]))

    @pytest.mark.parametrize("mode", ["clip", "wrap"])
    def test_out_of_bounds_modes(self, mode):
        x = Axis(3, "x")
        idx = array([0, 5, -1], (x,))
        choices = [ones(x), zeros(x)]
        res = choose(idx, choices, mode=mode)
        expected = jnp.choose(jnp.array([0, 5, -1]), [jnp.ones(3), jnp.zeros(3)], mode=mode)
        np.testing.assert_array_equal(res.array, expected)

    def test_choices_with_other_axes_are_broadcast(self):
        idx = array([0, 1, 0], (Axis(3, "x"),))
        choices = [ones(Axis(4, "y")), zeros(Axis(4, "y"))]
        res = choose(idx, choices)
        assert res.axes == (Axis(3, "x"), Axis(4, "y"))
        np.testing.assert_array_equal(res.array, jnp.array([[1.0] * 4, [0.0] * 4, [1.0] * 4]))

    def test_python_scalar_choices(self):
        idx = array([1, 0], (Axis(2, "x"),))
        np.testing.assert_array_equal(choose(idx, [10.0, 20.0]).array, jnp.array([20.0, 10.0]))

    def test_no_choices_raises(self):
        with pytest.raises(ValueError, match="at least one choice"):
            choose(array([0], (Axis(1, "x"),)), [])


@pytest.fixture
def mixed(x4, y8):
    """``f32[x:4, ?:3, y:8]``: named axes interleaved with an anonymous one (selectable only by position)."""
    return _grid(x4, Axis(3), y8)


class TestMixedAxisSelectors:
    """Named (``str``), positional (``int``) and `Axis` selectors may be freely mixed in one mapping.

    ``Mapping`` is invariant in its key type, so these also pin the *static* typing of the mapping arguments: dict
    literals in a subscript and pre-built dict variables must type-check, not just run.
    """

    def test_getitem_mixed_name_and_position(self, mixed, y8):
        res = mixed[{"x": 1, 1: 2}]
        assert res.axes == (y8,)
        assert jnp.array_equal(res.array, mixed.array[1, 2, :])

    def test_getitem_mixed_axis_object_and_position(self, mixed, x4, y8):
        res = mixed[{x4: 3, 1: slice(0, 2)}]
        assert res.axes == (Axis(2), y8)
        assert jnp.array_equal(res.array, mixed.array[3, 0:2, :])

    def test_at_get_mixed_literal(self, mixed, y8):
        res = mixed.at[{"x": 1, 1: slice(0, 2)}].get()
        assert res.axes == (Axis(2), y8)
        assert jnp.array_equal(res.array, mixed.array[1, 0:2, :])

    def test_at_prebuilt_dict_variable(self, mixed, y8):
        index = {"x": 1, 1: slice(0, 2)}  # inferred as dict[str | int, int | slice]
        res = NamedIndexUpdateHelper(mixed)[index].get()
        assert res.axes == (Axis(2), y8)
        assert jnp.array_equal(res.array, mixed.array[1, 0:2, :])

    def test_at_prebuilt_str_only_dict_variable(self, named_3d):
        index = {"x": 1}  # dict[str, int]: not a Mapping[AxisSelector, ...] under key invariance
        res = NamedIndexUpdateHelper(named_3d)[index].get()
        assert jnp.array_equal(res.array, named_3d.array[1])

    def test_at_set_mixed(self, mixed):
        ref = NamedIndexUpdateHelper(mixed)[{"x": 0, 2: 7}]
        updated = ref.set(zeros(ref.output_axes))
        assert updated.axes == mixed.axes
        assert jnp.array_equal(updated.array[0, :, 7], jnp.zeros(3))
        assert jnp.array_equal(updated.array[1], mixed.array[1])

    def test_mixed_selectors_resolving_to_the_same_axis_raise(self, mixed, x4):
        # "x" and position 0 are the same axis
        with pytest.raises(ValueError, match="only one index"):
            mixed[{"x": 1, 0: 2}]
        with pytest.raises(ValueError, match="only one index"):
            mixed[{x4: 1, "x": 2}]

    def test_out_of_range_position_raises(self, mixed):
        with pytest.raises(ValueError, match="not found"):
            mixed[{9: 0}]

    def test_non_selector_key_raises_and_is_rejected_statically(self, mixed):
        # A float is not an axis selector. The checker must reject it (the `ty: ignore` would be flagged as unused
        # if the mapping type ever became too permissive, e.g. `Mapping[Any, ...]`) and so must the runtime.
        with pytest.raises(ValueError, match="not found"):
            NamedIndexUpdateHelper(mixed)[{3.5: 1}]  # ty: ignore[invalid-argument-type]

    def test_positional_and_tuple_forms_unaffected(self, mixed):
        assert jnp.array_equal(mixed[1].array, mixed.array[1])
        assert jnp.array_equal(mixed[1, ..., 2].array, mixed.array[1, ..., 2])
        assert jnp.array_equal(mixed[:, 0:2, 3].array, mixed.array[:, 0:2, 3])

    def test_dynamic_slice_mixed_keys(self, mixed):
        res = dynamic_slice(mixed, start={"x": 1, 1: 0}, length={"x": 2, 1: 2})
        assert res.axes == (Axis(2, "x"), Axis(2), mixed.axes[2])
        assert jnp.array_equal(res.array, jax.lax.dynamic_slice(mixed.array, (1, 0, 0), (2, 2, 8)))

    def test_dynamic_slice_different_key_styles_for_start_and_length(self, mixed, x4):
        # Start and length need not use the same selector spelling for an axis.
        res = dynamic_slice(mixed, start={x4: 1}, length={0: 2})
        assert res.axes[0] == Axis(2, "x")
        assert jnp.array_equal(res.array, mixed.array[1:3])

    def test_dynamic_slice_prebuilt_dict_variables(self, x4, y8):
        a = _grid(x4, y8)
        start = {"y": 2}  # dict[str, int]
        length = {"y": 3}
        res = dynamic_slice(a, start=start, length=length)
        assert jnp.array_equal(res.array, jax.lax.dynamic_slice(a.array, (0, 2), (4, 3)))

    def test_dynamic_slice_traced_start_in_mixed_dict_variable(self, mixed):
        @jax.jit
        def f(i, j):
            start = {"x": i, 1: j}  # dict[str | int, Array]
            return dynamic_slice(mixed, start=start, length={"x": 2, 1: 2}).array

        expected = jax.lax.dynamic_slice(mixed.array, (1, 1, 0), (2, 2, 8))
        assert jnp.array_equal(f(1, 1), expected)

    def test_dynamic_slice_numpy_integer_length(self, x4, y8):
        a = _grid(x4, y8)
        res = dynamic_slice(a, start={"y": 2}, length={"y": np.int64(3)})
        assert res.axes == (x4, Axis(3, "y"))
        assert isinstance(res.axes[1].size, int)

    def test_dynamic_slice_duplicate_mixed_selector_raises(self, mixed):
        with pytest.raises(ValueError, match="multiple selectors"):
            dynamic_slice(mixed, start={"x": 0, 0: 1}, length={"x": 2})

    def test_dynamic_update_slice_mixed_keys(self, mixed):
        update = ones((Axis(2, "x"), Axis(2), mixed.axes[2]), dtype=jnp.float32)
        res = dynamic_update_slice(mixed, update, start={"x": 1, 1: 1})
        expected = jax.lax.dynamic_update_slice(mixed.array, update.array, (1, 1, 0))
        assert res.axes == mixed.axes
        assert jnp.array_equal(res.array, expected)

    def test_dynamic_update_slice_prebuilt_dict_variable(self, x4):
        a = zeros(x4)
        update = array([9.0, 9.0], (Axis(2, "x"),))
        start = {"x": 1}  # dict[str, int]
        res = dynamic_update_slice(a, update, start=start)
        assert jnp.array_equal(res.array, jnp.array([0.0, 9.0, 9.0, 0.0]))

    def test_dynamic_update_slice_traced_start_in_mixed_dict_variable(self, mixed):
        update = ones((Axis(2, "x"), Axis(2), mixed.axes[2]), dtype=jnp.float32)

        @jax.jit
        def f(i, j):
            start = {"x": i, 1: j}
            return dynamic_update_slice(mixed, update, start=start).array

        expected = jax.lax.dynamic_update_slice(mixed.array, update.array, (1, 1, 0))
        assert jnp.array_equal(f(1, 1), expected)


class TestDiag:
    @pytest.mark.parametrize("offset", [0, 1, -2])
    def test_diag_inverts_diagonal_and_batches(self, offset):
        b, v = Axis(2, "b"), Axis(3, "v")
        x = array(jnp.arange(1.0, 7.0).reshape(2, 3), (b, v))
        n = 3 + abs(offset)

        got = diag(x, "v", ("r", "c"), offset)

        assert got.axes == (b, Axis(n, "r"), Axis(n, "c"))
        np.testing.assert_array_equal(got.array[1], np.diag(np.asarray(x.array[1]), offset))
        np.testing.assert_array_equal(diagonal(got, "r", "c", offset=offset).array, x.array)

    def test_diag_replaces_axis_in_place(self):
        v, b = Axis(3, "v"), Axis(2, "b")
        got = diag(array(jnp.ones((3, 2)), (v, b)), "v")
        assert got.axes == (Axis(3), Axis(3), b)

    def test_diag_validation(self):
        x = array(jnp.ones(3), Axis(3, "v"))
        with pytest.raises(ValueError, match="has size 2"):
            diag(x, "v", (Axis(2, "r"), None))
        with pytest.raises(ValueError, match="Duplicate axis names"):
            diag(x, "v", ("r", "r"))
        with pytest.raises(TypeError, match="must be an int"):
            diag(x, "v", offset=1.5)  # ty: ignore[invalid-argument-type]


class TestFillDiagonal:
    def test_fill_diagonal_with_batch_axis_between_and_named_values(self):
        r, b, c = Axis(4, "r"), Axis(2, "b"), Axis(3, "c")
        a = array(jnp.zeros((4, 2, 3), dtype=jnp.int32), (r, b, c))

        got = fill_diagonal(a, array(jnp.array([7.9, 9.0]), b), "r", "c")

        assert got.axes == a.axes and got.dtype == jnp.int32
        want = np.zeros((4, 2, 3), dtype=np.int32)
        for k, value in enumerate([7, 9]):
            np.fill_diagonal(want[:, k, :], value)
        np.testing.assert_array_equal(got.array, want)

    def test_fill_diagonal_wrap_matches_numpy(self):
        a = array(jnp.zeros((7, 3)), (Axis(7, "r"), Axis(3, "c")))
        want = np.zeros((7, 3))
        np.fill_diagonal(want, 1.0, wrap=True)

        np.testing.assert_array_equal(fill_diagonal(a, 1.0, "r", "c", wrap=True).array, want)

    def test_fill_diagonal_rejects_same_axis(self):
        with pytest.raises(ValueError, match="both select"):
            fill_diagonal(array(jnp.zeros((2, 2)), (Axis(2, "r"), Axis(2, "c"))), 1.0, "r", "r")


class TestRavelUnravel:
    def test_round_trip_keeps_index_axes(self):
        shape = (Axis(3, "p"), Axis(4, "q"))
        flat = array(jnp.array([[0, 5], [11, 7]]), (Axis(2, "b"), Axis(2, "k")))

        coords = unravel_index(flat, shape)

        assert [c.axes for c in coords] == [flat.axes, flat.axes]
        np.testing.assert_array_equal(coords[0].array, [[0, 1], [2, 1]])
        np.testing.assert_array_equal(ravel_multi_index(coords, shape).array, flat.array)

    def test_ravel_multi_index_broadcasts_coordinates(self):
        rows = array(jnp.array([0, 2]), Axis(2, "r"))
        cols = array(jnp.array([1, 3, 0]), Axis(3, "c"))

        got = ravel_multi_index((rows, cols), (3, 4), mode="clip")

        assert got.axes == (Axis(2, "r"), Axis(3, "c"))
        np.testing.assert_array_equal(got.array, np.ravel_multi_index(np.ix_([0, 2], [1, 3, 0]), (3, 4)))

    def test_ravel_multi_index_needs_one_array_per_axis(self):
        with pytest.raises(ValueError, match="1 coordinate arrays for 2 axes"):
            ravel_multi_index((array(jnp.array([0]), Axis(1, "r")),), (3, 4))
