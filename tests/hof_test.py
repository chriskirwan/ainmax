from collections.abc import Callable
from typing import Literal, TypedDict

import jax
import jax.numpy as jnp
import pytest
from ainmax import Axis, feidhm as axf
from ainmax._src.hof import (
    associative_scan,
    checkpointed_scan,
    cond,
    fold,
    fori_loop,
    map,
    scan,
    switch,
    vmap,
    while_loop,
)
from util import assert_close as _assert_close


def _grid(*axes):
    values = axf.zeros(axes)
    stride = 1
    for axis in reversed(axes):
        values = values + axf.iota(axes, axis) * stride
        stride *= axis.size
    return values


def _line(axis):
    return axf.astype(axf.arange(axis), jnp.float32)


class TestVmap:
    def test_maps_named_axis_and_preserves_output_axes(self):
        batch, feature = Axis(3, "batch"), Axis(2, "feature")
        x = _grid(batch, feature)

        result = vmap(lambda row: row * 2, "batch")(x)

        assert result.axes == (batch, feature)
        _assert_close(result.array, x.array * 2)

    def test_maps_multiple_named_axes_in_selector_order(self):
        batch, time, feature = Axis(2, "batch"), Axis(3, "time"), Axis(4, "feature")
        x = _grid(batch, time, feature)

        result = vmap(lambda value: value + 1, ("time", "batch"))(x)

        assert result.axes == (time, batch, feature)
        _assert_close(result.array, (axf.transpose(x, ("time", "batch", "feature")) + 1).array)

    def test_maps_nested_named_pytrees_and_reuses_unmapped_arguments(self):
        batch, feature = Axis(3, "batch"), Axis(2, "feature")
        x = _grid(batch, feature)
        y = x + 6
        bias = axf.array([10.0, 20.0], feature)

        result = vmap(lambda pair, offset: {"sum": pair[0] + pair[1] + offset}, "batch")((x, y), bias)

        assert result["sum"].axes == (batch, feature)
        _assert_close(result["sum"].array, x.array + y.array + bias.array)

    def test_unmapped_named_input_is_available_in_each_mapped_call(self):
        batch, feature = Axis(3, "batch"), Axis(2, "feature")
        x = _grid(batch, feature)
        offset = axf.array([5.0, 7.0], feature)

        result = vmap(lambda row, bias: row + bias, "batch")(x, offset)

        assert result.axes == (batch, feature)
        _assert_close(result.array, x.array + offset.array)

    def test_out_axes_reorders_named_result_axes(self):
        batch, feature = Axis(3, "batch"), Axis(2, "feature")
        x = _grid(batch, feature)

        result = vmap(lambda row: row, "batch", out_axes=("feature", "batch"))(x)

        assert result.axes == (feature, batch)
        _assert_close(result.array, x.array.T)

    def test_plain_array_output_gets_anonymous_unmapped_axes(self):
        batch = Axis(3, "batch")
        x = axf.arange(batch, dtype=jnp.float32)

        result = vmap(lambda item: jnp.array([item.array, item.array + 1]), "batch")(x)

        assert result.axes == (batch, Axis(2))
        _assert_close(result.array, jnp.stack((x.array, x.array + 1), axis=-1))

    def test_vmap_composes_with_jit_and_grad(self):
        batch, feature = Axis(3, "batch"), Axis(2, "feature")
        x = _grid(batch, feature)
        mapped = vmap(lambda row: (row**2).sum(), "batch")

        result = jax.jit(mapped)(x)
        grad = jax.grad(lambda value: mapped(value).sum().array)(x)

        assert result.axes == (batch,)
        assert grad.axes == x.axes
        _assert_close(result.array, axf.sum(x**2, "feature").array)
        _assert_close(grad.array, 2 * x.array)

    def test_invalid_callable_empty_axes_and_missing_axis_raise(self):
        with pytest.raises(TypeError, match="expected a callable"):
            vmap(1, "batch")  # ty: ignore[no-matching-overload]
        with pytest.raises(ValueError, match="at least one axis"):
            vmap(lambda x: x, ())
        with pytest.raises(ValueError, match="no argument has axis"):
            vmap(lambda x: x, "missing")(axf.ones(Axis(2, "feature")))

    def test_inconsistent_sizes_names_and_duplicate_selectors_raise(self):
        with pytest.raises(ValueError, match="inconsistent sizes"):
            vmap(lambda x, y: x + y, 0)(
                axf.ones((Axis(2, "batch"), Axis(3, "x"))),
                axf.ones((Axis(4, "batch"), Axis(3, "x"))),
            )
        with pytest.raises(ValueError, match="differently named"):
            vmap(lambda x, y: x + y, 0)(
                axf.ones(Axis(2, "batch")),
                axf.ones(Axis(2, "other")),
            )
        with pytest.raises(ValueError, match="same axis"):
            vmap(lambda x: x, ("batch", 0))(axf.ones((Axis(2, "batch"), Axis(3, "x"))))

    def test_positional_axis_out_of_range_raises(self):
        x = axf.ones(Axis(3, "feature"))
        with pytest.raises(ValueError, match="out of range"):
            vmap(lambda item: item, 1)(x)


class TestScan:
    def test_scan_accumulates_and_stacks_named_output(self):
        time, feature = Axis(4, "time"), Axis(2, "feature")
        xs = _grid(time, feature)
        init = axf.zeros(feature)

        carry, ys = scan(lambda carry, x: (carry + x, carry + x), "time")(init, xs)

        assert carry.axes == init.axes
        assert ys.axes == (time, feature)
        _assert_close(carry.array, axf.sum(xs, "time").array)
        _assert_close(ys.array, axf.cumsum(xs, "time").array)

    def test_scan_passes_unmapped_arguments_and_supports_kwargs(self):
        time, feature = Axis(3, "time"), Axis(2, "feature")
        xs = _grid(time, feature)
        offset = axf.array([2.0, 5.0], feature)

        carry, ys = scan(lambda c, x, bias: (c + x, x + bias), "time")(axf.zeros(feature), xs, bias=offset)

        assert ys.axes == (time, feature)
        _assert_close(carry.array, axf.sum(xs, "time").array)
        _assert_close(ys.array, xs.array + offset.array)

    def test_scan_stacks_pytrees_and_plain_array_outputs(self):
        time = Axis(3, "time")
        xs = axf.arange(time, dtype=jnp.float32)

        _, ys = scan(
            lambda carry, x: (carry + x.array, (x.array, {"plain": jnp.stack((x.array, x.array + 1))})),
            "time",
        )(jnp.array(0.0), xs)

        assert ys[0].axes == (time,)
        assert ys[1]["plain"].axes == (time, Axis(2))
        _assert_close(ys[0].array, xs.array)
        _assert_close(ys[1]["plain"].array, jnp.stack((xs.array, xs.array + 1), axis=-1))

    def test_scan_reverse_and_output_axis_reordering(self):
        time, feature = Axis(3, "time"), Axis(2, "feature")
        xs = _grid(time, feature)

        carry, ys = scan(
            lambda c, x: (c + x, x),
            "time",
            reverse=True,
            out_axes=("feature", "time"),
        )(axf.zeros(feature), xs)

        assert ys.axes == (feature, time)
        _assert_close(carry.array, xs.array.sum(axis=0))
        _assert_close(ys.array, xs.array.T)

    def test_scan_with_axis_only_runs_given_length(self):
        time = Axis(4, "time")
        carry, ys = scan(lambda c: (c + 1, c), time)(jnp.array(0))

        assert carry.shape == ()
        assert ys.axes == (time,)
        _assert_close(carry, 4)
        _assert_close(ys.array, jnp.arange(4))

    def test_scan_supports_remat_checkpoint_blocks_and_jit(self):
        time, feature = Axis(5, "time"), Axis(2, "feature")
        xs = _grid(time, feature)
        fn = lambda carry, x: (axf.sin(carry + x), carry + x)
        init = axf.ones(feature)

        baseline = scan(fn, "time")(init, xs)
        rematerialized = scan(fn, "time", remat=True)(init, xs)
        blocked = scan(fn, "time", block_size=2)(init, xs)
        sqrt_blocked = scan(fn, "time", block_size="sqrt")(init, xs)
        compiled = jax.jit(scan(fn, "time", block_size=2))(init, xs)

        for result in (rematerialized, blocked, sqrt_blocked, compiled):
            assert result[1].axes == baseline[1].axes
            _assert_close(result[0], baseline[0])
            _assert_close(result[1].array, baseline[1].array)

    def test_scan_gradients_match_uncheckpointed_scan(self):
        time = Axis(5, "time")
        xs = axf.arange(time, start=1.0)
        fn = lambda carry, x: (carry * 0.5 + x, carry * x)

        def loss(init, block_size):
            carry, ys = scan(fn, "time", block_size=block_size)(init, xs)
            return carry.array + ys.sum().array

        init = axf.array(1.0, ())
        expected = jax.grad(lambda init: loss(init, None))(init)
        actual = jax.grad(lambda init: loss(init, 2))(init)

        _assert_close(actual, expected)

    def test_scan_rejects_bad_callable_axis_and_missing_input_axis(self):
        with pytest.raises(TypeError, match="expected a callable"):
            scan(1, "time")  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="exactly one axis"):
            scan(lambda c, x: (c, x), ("time", "batch"))
        with pytest.raises(ValueError, match="no argument has axis"):
            scan(lambda c: (c, c), "time")(0)

    def test_scan_requires_carry_structure_and_axes_to_remain_stable(self):
        time = Axis(2, "time")
        xs = axf.ones(time)
        initial = axf.zeros(Axis(2, "feature"))
        with pytest.raises((TypeError, ValueError), match="carry"):
            scan(
                lambda carry, x: (axf.array(carry.array, Axis(2, "other")), x),
                "time",
            )(initial, xs)


class FoldOptions(TypedDict, total=False):
    remat: bool | Callable[..., bool]
    block_size: int | Literal["sqrt"] | None
    reverse: bool
    unroll: int


class TestFold:
    def test_fold_returns_only_final_carry(self):
        time, feature = Axis(4, "time"), Axis(2, "feature")
        xs = _grid(time, feature)
        init = axf.ones(feature)

        result = fold(lambda carry, x: carry + x, "time")(init, xs)

        assert result.axes == (feature,)
        _assert_close(result.array, init.array + axf.sum(xs, "time").array)

    def test_fold_supports_reverse_remat_and_blocking(self):
        time = Axis(5, "time")
        xs = axf.arange(time, dtype=jnp.float32)
        fn = lambda carry, x: carry * 2 + x

        init = axf.array(1.0, ())
        expected = fold(fn, "time", reverse=True)(init, xs)

        kwargs_list: tuple[FoldOptions, ...] = (
            {"remat": True},
            {"block_size": 2},
            {"block_size": "sqrt", "reverse": True},
        )

        for kwargs in kwargs_list:
            result = fold(fn, "time", **kwargs)(init, xs)
            reference = fold(fn, "time", reverse=kwargs.get("reverse", False))(init, xs)
            _assert_close(result, reference)
        _assert_close(expected, fold(fn, "time", block_size=2, reverse=True)(init, xs))

    def test_fold_without_scanned_inputs_and_invalid_multi_axis(self):
        time = Axis(3, "time")
        result = fold(lambda carry: carry + 2, time)(jnp.array(1))

        _assert_close(result, 7)
        with pytest.raises(ValueError, match="exactly one axis"):
            fold(lambda carry, x: carry + x, ("time", "batch"))


class TestCheckpointedScan:
    @pytest.mark.parametrize("block_size", [1, 2, 3, 5, 8, "sqrt"])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_checkpointed_scan_matches_lax_scan_with_tail(self, block_size, reverse):
        xs = jnp.arange(7.0)
        fn = lambda carry, x: (carry + x, carry - x)

        got = checkpointed_scan(fn, jnp.array(1.0), xs, block_size=block_size, reverse=reverse)
        want = jax.lax.scan(fn, jnp.array(1.0), xs, reverse=reverse)

        _assert_close(got[0], want[0])
        _assert_close(got[1], want[1])

    def test_checkpointed_scan_handles_pytrees_and_empty_sequences(self):
        xs = {"left": jnp.arange(4.0), "right": jnp.arange(4.0) + 10}
        fn = lambda carry, x: (carry + x["left"] + x["right"], x["left"] * x["right"])

        got = checkpointed_scan(fn, jnp.array(0.0), xs, block_size=3)
        want = jax.lax.scan(fn, jnp.array(0.0), xs)
        _assert_close(got[0], want[0])
        _assert_close(got[1], want[1])

        empty_carry, empty_ys = checkpointed_scan(lambda c, x: (c + x, x), 1.0, jnp.empty((0,)), block_size="sqrt")
        _assert_close(empty_carry, 1.0)
        assert empty_ys.shape == (0,)

    def test_checkpointed_scan_accepts_length_without_inputs(self):
        carry, ys = checkpointed_scan(lambda c, _: (c + 1, c), 0, length=3, block_size=2)

        _assert_close(carry, 3)
        _assert_close(ys, jnp.arange(3))

    def test_checkpointed_scan_validates_length_shapes_and_block_size(self):
        with pytest.raises(ValueError, match="length.*required"):
            checkpointed_scan(lambda c, x: (c, x), 0, xs=())
        with pytest.raises(ValueError, match="expected leading dimension"):
            checkpointed_scan(lambda c, x: (c, x), 0, jnp.ones((3,)), length=2)
        with pytest.raises(ValueError, match="positive int"):
            checkpointed_scan(lambda c, x: (c, x), 0, jnp.ones((3,)), block_size=0)


class TestScanCarryAlignment:
    def test_scan_transposes_permuted_carry_back_to_init_order(self):
        time, row, col = Axis(4, "time"), Axis(2, "row"), Axis(3, "col")
        init = _grid(row, col)
        xs = _grid(time, row, col)

        carry, _ = scan(lambda c, x: (axf.transpose(c + x, ("col", "row")), None), "time")(init, xs)

        assert carry.axes == (row, col)
        _assert_close(carry.array, init.array + xs.array.sum(axis=0))


class TestMap:
    @pytest.mark.parametrize("batch_size", [None, 1, 2, 5])
    def test_map_matches_vmap_and_stacks_mapped_axis_first(self, batch_size):
        feature, time = Axis(2, "feature"), Axis(5, "time")
        x = _grid(feature, time)

        result = map(lambda row: axf.sum(row**2), "time", batch_size=batch_size)(x)

        assert result.axes == (time,)
        _assert_close(result.array, vmap(lambda row: axf.sum(row**2), "time")(x).array)

    def test_map_passes_unmapped_arguments_kwargs_and_reorders_outputs(self):
        time, feature = Axis(3, "time"), Axis(2, "feature")
        x = _grid(time, feature)
        bias = axf.array([10.0, 20.0], feature)

        result = map(lambda row, *, offset: {"y": row + offset}, "time", out_axes=("feature", "time"))(x, offset=bias)

        assert result["y"].axes == (feature, time)
        _assert_close(result["y"].array, (x.array + bias.array).T)

    def test_map_with_axis_only_and_plain_outputs(self):
        time, feature = Axis(3, "time"), Axis(2, "feature")

        result = map(lambda: (axf.zeros(feature), jnp.ones(4)), time)()

        assert result[0].axes == (time, feature)
        assert result[1].axes == (time, Axis(4))

    def test_map_rejects_bad_callable_axes_and_missing_axis(self):
        with pytest.raises(TypeError, match="expected a callable"):
            map(1, "time")  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="exactly one axis"):
            map(lambda x: x, ("time", "batch"))
        with pytest.raises(ValueError, match="no argument has axis"):
            map(lambda x: x, "time")(axf.zeros(Axis(2, "feature")))


class TestAssociativeScan:
    @pytest.mark.parametrize("size", [1, 2, 3, 5, 8])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_cumulative_sum_preserves_axis_order(self, size, reverse):
        feature, time = Axis(2, "feature"), Axis(size, "time")
        x = _grid(feature, time)

        # `fn` returns its axes permuted; the result keeps the order of `elems`.
        result = associative_scan(lambda a, b: axf.transpose(a + b, ("time", "feature")), "time", reverse=reverse)(x)

        expected = jnp.flip(jnp.cumsum(jnp.flip(x.array, 1), 1), 1) if reverse else jnp.cumsum(x.array, 1)
        assert result.axes == (feature, time)
        _assert_close(result.array, expected)

    def test_linear_recurrence_over_pytree_with_axis_in_different_positions(self):
        time, feature = Axis(6, "time"), Axis(2, "feature")
        decay = axf.full(time, 0.5)
        inputs = _grid(feature, time)

        def combine(left, right):
            return right[0] * left[0], right[0] * left[1] + right[1]

        _, state = associative_scan(combine, "time")((decay, inputs))

        expected, h = [], jnp.zeros(2)
        for t in range(time.size):
            h = 0.5 * h + inputs.array[:, t]
            expected.append(h)
        assert state.axes == (feature, time)
        _assert_close(state.array, jnp.stack(expected, axis=1))

    def test_associative_scan_composes_with_jit_and_grad(self):
        time = Axis(4, "time")
        x = _line(time) + 1

        def loss(values):
            return axf.sum(associative_scan(lambda a, b: a * b, "time")(values)).array

        grad = jax.jit(jax.grad(loss))(x)
        expected = jax.grad(lambda v: jnp.cumprod(v).sum())(x.array)
        assert grad.axes == (time,)
        _assert_close(grad.array, expected)

    def test_associative_scan_validates_inputs(self):
        time = Axis(3, "time")
        x = axf.zeros(time)
        with pytest.raises(TypeError, match="expected a callable"):
            associative_scan(1, "time")  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="exactly one axis"):
            associative_scan(lambda a, b: a, ("time", "batch"))
        with pytest.raises(ValueError, match="no leaves"):
            associative_scan(lambda a, b: a, "time")(())
        with pytest.raises(TypeError, match="must be a NamedArray"):
            associative_scan(lambda a, b: a, "time")((x, jnp.zeros(3)))
        with pytest.raises(ValueError, match="must have axis"):
            associative_scan(lambda a, b: a, "time")((x, axf.zeros(Axis(3, "other"))))
        with pytest.raises(ValueError, match="inconsistent sizes"):
            associative_scan(lambda a, b: a, "time")((x, axf.zeros(Axis(4, "time"))))
        with pytest.raises(ValueError, match="output of `fn`"):
            associative_scan(lambda a, b: axf.sum(a + b), "time")(x)


class TestCond:
    @pytest.mark.parametrize("pred", [True, False])
    def test_cond_accepts_named_predicate_and_aligns_false_branch(self, pred):
        row, col = Axis(2, "row"), Axis(3, "col")
        x = _grid(row, col)

        result = cond(
            axf.array(jnp.array(pred), ()),
            lambda v: v + 1,
            lambda v: axf.transpose(v * 2, ("col", "row")),
            x,
        )

        assert result.axes == (row, col)
        _assert_close(result.array, x.array + 1 if pred else x.array * 2)

    def test_cond_under_jit_with_traced_predicate(self):
        row = Axis(3, "row")
        x = _line(row)

        @jax.jit
        def f(v):
            return cond(axf.sum(v) > 2, lambda u: {"out": u - 1}, lambda u: {"out": u + 1}, v)

        _assert_close(f(x)["out"].array, x.array - 1)
        _assert_close(f(x * 0)["out"].array, x.array * 0 + 1)

    def test_cond_rejects_non_scalar_predicate_and_mismatched_axes(self):
        row, col = Axis(2, "row"), Axis(3, "col")
        x = _grid(row, col)
        with pytest.raises(ValueError, match="must be a scalar"):
            cond(axf.ones(row) > 0, lambda v: v, lambda v: v, x)
        with pytest.raises(ValueError, match="output of `false_fn`"):
            cond(True, lambda v: v, lambda v: axf.rename(v, "col", "other"), x)
        with pytest.raises(TypeError, match="structure"):
            cond(True, lambda v: v, lambda v: (v, v), x)


class TestSwitch:
    @pytest.mark.parametrize("index", [0, 1, 2, 7])
    def test_switch_aligns_every_branch_to_the_first(self, index):
        row, col = Axis(2, "row"), Axis(3, "col")
        x = _grid(row, col)
        branches = [
            lambda v: v,
            lambda v: axf.transpose(v + 1, ("col", "row")),
            lambda v: axf.transpose(v * 3, ("col", "row")),
        ]

        result = jax.jit(lambda i, v: switch(i, branches, v))(axf.array(jnp.array(index), ()), x)

        expected = [x.array, x.array + 1, x.array * 3][min(index, 2)]
        assert result.axes == (row, col)
        _assert_close(result.array, expected)

    def test_switch_rejects_empty_branches_and_mismatched_axes(self):
        x = _line(Axis(2, "row"))
        with pytest.raises(ValueError, match="at least one"):
            switch(0, [], x)
        with pytest.raises(ValueError, match="branch 1"):
            switch(0, [lambda v: v, lambda v: axf.rename(v, "row", "col")], x)


class TestWhileLoop:
    def test_while_loop_accepts_named_condition_and_aligns_carry(self):
        row, col = Axis(2, "row"), Axis(3, "col")
        x = _grid(row, col) + 1

        result = while_loop(lambda v: axf.sum(v) < 500, lambda v: axf.transpose(v * 2, ("col", "row")), x)

        assert result.axes == (row, col)
        _assert_close(result.array, x.array * 32)

    def test_while_loop_with_pytree_carry_under_jit(self):
        row = Axis(3, "row")

        @jax.jit
        def count(v):
            return while_loop(lambda c: c[0] < 4, lambda c: (c[0] + 1, c[1] + 1), (0, v))

        steps, out = count(_line(row))
        assert int(steps) == 4
        assert out.axes == (row,)
        _assert_close(out.array, _line(row).array + 4)

    def test_while_loop_rejects_non_scalar_condition_and_changed_axes(self):
        row = Axis(2, "row")
        x = _line(row)
        with pytest.raises(ValueError, match="must be a scalar"):
            while_loop(lambda v: v < 3, lambda v: v + 1, x)
        with pytest.raises(ValueError, match="output of `body_fun`"):
            while_loop(lambda v: axf.sum(v) < 3, lambda v: axf.rename(v, "row", "col"), x)


class TestForiLoop:
    @pytest.mark.parametrize("unroll", [None, 2, True])
    def test_fori_loop_accepts_named_bounds_and_aligns_carry(self, unroll):
        row, col = Axis(2, "row"), Axis(3, "col")
        x = _grid(row, col)

        result = fori_loop(
            axf.array(jnp.array(0), ()),
            3,
            lambda i, v: axf.transpose(v + i, ("col", "row")),
            x,
            unroll=unroll,
        )

        assert result.axes == (row, col)
        _assert_close(result.array, x.array + 3)

    def test_fori_loop_gradient(self):
        row = Axis(3, "row")
        x = _line(row) + 1

        grad = jax.grad(lambda v: axf.sum(fori_loop(0, 3, lambda i, u: u * 2, v)).array)(x)

        assert grad.axes == (row,)
        _assert_close(grad.array, jnp.full(3, 8.0))

    def test_fori_loop_rejects_non_scalar_bounds(self):
        x = _line(Axis(2, "row"))
        with pytest.raises(ValueError, match="`upper` must be a scalar"):
            fori_loop(0, axf.ones(Axis(2, "n")), lambda i, v: v, x)
