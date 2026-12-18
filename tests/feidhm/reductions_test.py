from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ainmax import Axis, axis_names, axis_sizes, feidhm as reductions, make_axes
from ainmax.feidhm import arange, array, iota, ones


# Fixed axis shape shared by every table-driven test below, so a failure
# always reports against the same, easy-to-reason-about geometry: a
# 3x4x5 array over axes "batch", "x", "y".
AXIS_SHAPE = (("batch", 3), ("x", 4), ("y", 5))


def _axes():
    return make_axes(tuple(size for _, size in AXIS_SHAPE), tuple(name for name, _ in AXIS_SHAPE))


def _make_named(*, bool_input: bool = False):
    axes = _axes()
    data = (
        iota(axes, axis="batch", dtype=jnp.float32) * 20
        + iota(axes, axis="x", dtype=jnp.float32) * 5
        + iota(axes, axis="y", dtype=jnp.float32)
        + 1
    )
    return data % 3 == 0 if bool_input else data


def _make_named_with_nan():
    return _make_named().at[0, 0, 0].set(jnp.nan)


@dataclass(frozen=True)
class ReductionRecord:
    """One row of the reduction op table: everything needed to test a single
    `reductions` function generically against its `jnp` reference."""

    name: str  # attribute shared by `reductions` and `jnp`
    supports_initial: bool = False
    bool_input: bool = False
    supports_multi_axis: bool = True


REDUCTION_RECORDS = [
    ReductionRecord("any", bool_input=True),
    ReductionRecord("all", bool_input=True),
    ReductionRecord("average"),
    ReductionRecord("sum", supports_initial=True),
    ReductionRecord("prod", supports_initial=True),
    ReductionRecord("mean"),
    ReductionRecord("std"),
    ReductionRecord("var"),
    ReductionRecord("median"),
    ReductionRecord("min", supports_initial=True),
    ReductionRecord("max", supports_initial=True),
    ReductionRecord("amin", supports_initial=True),
    ReductionRecord("amax", supports_initial=True),
    ReductionRecord("ptp"),
    ReductionRecord("nanmax", supports_initial=True),
    ReductionRecord("nanmin", supports_initial=True),
    ReductionRecord("nanmean"),
    ReductionRecord("nanmedian"),
    ReductionRecord("nanprod"),
    ReductionRecord("nanstd"),
    ReductionRecord("nansum"),
    ReductionRecord("nanvar"),
    ReductionRecord("count_nonzero"),
    ReductionRecord("minmax", supports_initial=True),
]

# `argmin`/`argmax`/`nanargmin`/`nanargmax` only accept a single axis (or
# `None`) at the `jnp` level, so they're tabulated separately from the
# multi-axis-capable reductions above.
ARG_RECORDS = [
    ReductionRecord("argmin", supports_multi_axis=False),
    ReductionRecord("argmax", supports_multi_axis=False),
    ReductionRecord("nanargmax", supports_multi_axis=False),
    ReductionRecord("nanargmin", supports_multi_axis=False),
]

ALL_RECORDS = REDUCTION_RECORDS + ARG_RECORDS

NAN_FUNCS = ["nansum", "nanprod", "nanstd", "nanvar", "nanmax", "nanmin", "nanargmax", "nanargmin"]

AXISWISE_RECORDS = ["cumsum", "cumprod", "nancumsum", "nancumprod", "cumulative_prod", "cumulative_sum"]


class TestReductionsMatchReference:
    @pytest.mark.parametrize("record", ALL_RECORDS, ids=lambda r: r.name)
    def test_full_reduction_over_all_axes(self, record):
        lynqx_fn = getattr(reductions, record.name)
        ref_fn = getattr(jnp, record.name)
        x = _make_named(bool_input=record.bool_input)

        got = lynqx_fn(x, axis=None)
        want = ref_fn(x.array, axis=None)

        if isinstance(got, tuple):
            for g, w in zip(got, want):
                assert g.axes == ()
                np.testing.assert_allclose(g.array, w)
        else:
            assert got.axes == ()
            np.testing.assert_allclose(got.array, want)

    @pytest.mark.parametrize("record", [r for r in ALL_RECORDS], ids=lambda r: r.name)
    def test_single_named_axis_reduction(self, record):
        lynqx_fn = getattr(reductions, record.name)
        ref_fn = getattr(jnp, record.name)
        x = _make_named(bool_input=record.bool_input)

        got = lynqx_fn(x, axis="x")
        want = ref_fn(x.array, axis=1)

        if isinstance(got, tuple):
            for g in got:
                assert axis_names(g.axes) == ("batch", "y")
            for g, w in zip(got, want):
                np.testing.assert_allclose(g.array, w)
        else:
            assert axis_names(got.axes) == ("batch", "y")
            np.testing.assert_allclose(got.array, want)

    @pytest.mark.parametrize("record", [r for r in REDUCTION_RECORDS if r.supports_multi_axis], ids=lambda r: r.name)
    def test_multi_axis_reduction_by_name(self, record):
        lynqx_fn = getattr(reductions, record.name)
        ref_fn = getattr(jnp, record.name)
        x = _make_named(bool_input=record.bool_input)

        got = lynqx_fn(x, axis=["batch", "y"])
        want = ref_fn(x.array, axis=(0, 2))

        if isinstance(got, tuple):
            for g in got:
                assert axis_names(g.axes) == ("x",)
            for g, w in zip(got, want):
                np.testing.assert_allclose(g.array, w)
        else:
            assert axis_names(got.axes) == ("x",)
            np.testing.assert_allclose(got.array, want)

    @pytest.mark.parametrize("record", [r for r in ALL_RECORDS], ids=lambda r: r.name)
    def test_keepdims_resizes_reduced_axis_to_one(self, record):
        lynqx_fn = getattr(reductions, record.name)
        x = _make_named(bool_input=record.bool_input)

        got = lynqx_fn(x, axis="x", keepdims=True)

        if isinstance(got, tuple):
            for g in got:
                assert axis_names(g.axes) == ("batch", "x", "y")
                assert axis_sizes(g.axes) == (3, 1, 5)
        else:
            assert axis_names(got.axes) == ("batch", "x", "y")
            assert axis_sizes(got.axes) == (3, 1, 5)

    @pytest.mark.parametrize("record", ALL_RECORDS, ids=lambda r: r.name)
    def test_keepdims_with_full_reduction(self, record):
        lynqx_fn = getattr(reductions, record.name)
        x = _make_named(bool_input=record.bool_input)

        got = lynqx_fn(x, axis=None, keepdims=True)

        if isinstance(got, tuple):
            for g in got:
                assert axis_sizes(g.axes) == (1, 1, 1)
                assert axis_names(got[0].axes) == ("batch", "x", "y")
        else:
            assert axis_sizes(got.axes) == (1, 1, 1)
            assert axis_names(got.axes) == ("batch", "x", "y")


class TestNanVariantsIgnoreNaNs:
    """`nan*` functions should skip NaNs rather than propagating them, and
    otherwise agree with their `jnp` counterpart bit-for-bit."""

    @pytest.mark.parametrize("name", NAN_FUNCS)
    def test_matches_reference_with_nans_present(self, name):
        lynqx_fn = getattr(reductions, name)
        ref_fn = getattr(jnp, name)
        x = _make_named_with_nan()

        got = lynqx_fn(x, axis="x")
        want = ref_fn(x.array, axis=1)

        np.testing.assert_allclose(got.array, want)


class TestWhereBroadcasting:
    def test_where_mask_on_subset_axis_is_broadcast_before_reducing(self, x4):
        x = _make_named()
        mask = array([True, False, True, False], (x4,))

        got = reductions.sum(x, axis="x", where=mask)
        want = jnp.sum(x.array, axis=1, where=mask.array[None, :, None])

        np.testing.assert_allclose(got.array, want)

    def test_where_mask_supported_by_any_and_all(self, x4):
        x = _make_named(bool_input=True)
        mask = array([True, True, False, False], (x4,))

        got = reductions.any(x, axis="x", where=mask)
        want = jnp.any(x.array, axis=1, where=mask.array[None, :, None])

        assert jnp.array_equal(got.array, want)


class TestInitialValue:
    def test_sum_initial_is_added_to_the_reduction(self):
        x = _make_named()

        got = reductions.sum(x, axis="x", initial=100.0)
        want = jnp.sum(x.array, axis=1, initial=100.0)

        np.testing.assert_allclose(got.array, want)

    def test_max_initial_lower_bounds_the_result(self):
        x = _make_named()

        got = reductions.max(x, axis="x", initial=1000.0)
        want = jnp.max(x.array, axis=1, initial=1000.0)

        np.testing.assert_allclose(got.array, want)


class TestReductionErrorHandling:
    def test_unresolved_axis_name_raises(self):
        # `axis_indices` is called with its default `strict=True`, so it raises
        # its own "could not be resolved" error before `_reduce_one_leaf`'s own
        # (otherwise unreachable) "is not in" check would ever fire.
        x = _make_named()
        with pytest.raises(ValueError, match="could not be resolved"):
            reductions.sum(x, axis="nope")

    def test_nanargmax_multiple_axes_raises_single_axis_only(self):
        x = _make_named()
        with pytest.raises(ValueError, match="single axis"):
            reductions.nanargmax(x, axis=["batch", "y"])  # ty: ignore[invalid-argument-type]

    def test_nanargmin_multiple_axes_raises_single_axis_only(self):
        x = _make_named()
        with pytest.raises(ValueError, match="single axis"):
            reductions.nanargmin(x, axis=["batch", "y"])  # ty: ignore[invalid-argument-type]


class TestWrapReductionCallRejectsNonNamedArrayPytrees:
    """`wrap_reduction_call` calls `util.ensure_named` on the raw top-level
    input *before* the `jax.tree.map` call, so -- despite the `map` call --
    a plain pytree of `NamedArray`s (e.g. a dict) is not actually supported;
    it's rejected the same way a bare non-array/scalar input would be."""

    def test_dict_of_named_arrays_raises_type_error(self):
        x = _make_named()
        tree = {"a": x, "b": x}

        with pytest.raises(TypeError, match="NamedArray"):
            reductions.sum(tree, axis="x")  # ty: ignore[invalid-argument-type]


class TestCumulativeOps:
    @pytest.mark.parametrize("name", AXISWISE_RECORDS)
    def test_matches_reference_and_preserves_axes(self, name):
        lynqx_fn = getattr(reductions, name)
        ref_fn = getattr(jnp, name)
        x = _make_named()

        got = lynqx_fn(x, axis="x")
        want = ref_fn(x.array, axis=1)

        assert got.axes == x.axes
        np.testing.assert_allclose(got.array, want)

    @pytest.mark.parametrize("name", AXISWISE_RECORDS)
    def test_multiple_axes_raises_single_axis_only(self, name):
        lynqx_fn = getattr(reductions, name)
        x = _make_named()

        with pytest.raises(ValueError, match="single axis"):
            lynqx_fn(x, axis=["batch", "y"])

    @pytest.mark.parametrize("name", AXISWISE_RECORDS)
    def test_unresolved_axis_raises(self, name):
        lynqx_fn = getattr(reductions, name)
        x = _make_named()

        with pytest.raises(ValueError, match="could not be resolved"):
            lynqx_fn(x, axis="nope")

    @pytest.mark.parametrize("name", ["cumulative_prod", "cumulative_sum"])
    def test_cumulative_include_initial(self, name):
        lynqx_fn = getattr(reductions, name)
        ref_fn = getattr(jnp, name)
        x = _make_named()

        got = lynqx_fn(x, axis="x", include_initial=True)
        want = ref_fn(x.array, axis=1, include_initial=True)

        idx = 1
        expected_axes = tuple(ax.resize(size=want.shape[i]) if i == idx else ax for i, ax in enumerate(x.axes))
        assert got.axes == expected_axes

        np.testing.assert_allclose(got.array, want)


class TestSortingOps:
    def test_sort_matches_reference_and_preserves_axes(self):
        x = _make_named()

        got = reductions.sort(x, axis="x")
        want = jnp.sort(x.array, axis=1)

        assert got.axes == x.axes
        np.testing.assert_allclose(got.array, want)

    def test_argsort_matches_reference_and_preserves_axes(self):
        x = _make_named()

        got = reductions.argsort(x, axis="x")
        want = jnp.argsort(x.array, axis=1)

        assert got.axes == x.axes
        assert jnp.array_equal(got.array, want)

    def test_sort_multiple_axes_raises_single_axis_only(self):
        x = _make_named()
        with pytest.raises(ValueError, match="single axis"):
            reductions.sort(x, axis=["batch", "y"])

    def test_partition_matches_reference_and_preserves_axes(self):
        x = _make_named()

        got = reductions.partition(x, kth=2, axis="x")
        want = jnp.partition(x.array, kth=2, axis=1)

        assert got.axes == x.axes
        np.testing.assert_allclose(got.array, want)

    def test_argpartition_matches_reference_and_preserves_axes(self):
        x = _make_named()

        got = reductions.argpartition(x, kth=2, axis="x")
        want = jnp.argpartition(x.array, kth=2, axis=1)

        assert got.axes == x.axes
        assert jnp.array_equal(got.array, want)


class TestAverage:
    def test_unweighted_average_matches_mean(self):
        x = _make_named()

        got = reductions.average(x, axis="x")
        want = jnp.average(x.array, axis=1)

        assert axis_names(got.axes) == ("batch", "y")
        np.testing.assert_allclose(got.array, want)

    def test_weighted_average_broadcasts_named_weights(self, x4):
        x = _make_named()
        weights = array([1.0, 2.0, 3.0, 4.0], (x4,))

        got = reductions.average(x, axis="x", weights=weights)
        want = jnp.average(x.array, axis=1, weights=jnp.broadcast_to(weights.array[None, :, None], x.shape))

        assert axis_names(got.axes) == ("batch", "y")
        np.testing.assert_allclose(got.array, want)

    def test_returned_includes_sum_of_weights(self, x4):
        x = _make_named()
        weights = array([1.0, 2.0, 3.0, 4.0], (x4,))

        got_average, got_weights = reductions.average(x, axis="x", weights=weights, returned=True)
        broadcast_weights = jnp.broadcast_to(weights.array[None, :, None], x.shape)
        want_average, want_weights = jnp.average(x.array, axis=1, weights=broadcast_weights, returned=True)

        np.testing.assert_allclose(got_average.array, want_average)
        np.testing.assert_allclose(got_weights.array, want_weights)
        assert got_average.axes == got_weights.axes

    def test_returned_without_explicit_weights(self):
        x = _make_named()

        got_average, got_weights = reductions.average(x, axis="x", returned=True)
        want_average, want_weights = jnp.average(x.array, axis=1, returned=True)

        np.testing.assert_allclose(got_average.array, want_average)
        np.testing.assert_allclose(got_weights.array, want_weights)


class TestMedianVariants:
    @pytest.mark.parametrize(
        ("name", "reference", "make_input"),
        [
            ("median", jnp.median, _make_named),
            ("nanmedian", jnp.nanmedian, _make_named_with_nan),
        ],
    )
    def test_matches_reference_and_preserves_axes(self, name, reference, make_input):
        x = make_input()

        got = getattr(reductions, name)(x, axis="x")
        want = reference(x.array, axis=1)

        assert axis_names(got.axes) == ("batch", "y")
        np.testing.assert_allclose(got.array, want)

    def test_nanmean_matches_reference_with_nans(self):
        x = _make_named_with_nan()

        got = reductions.nanmean(x, axis="x")
        want = jnp.nanmean(x.array, axis=1)

        assert axis_names(got.axes) == ("batch", "y")
        np.testing.assert_allclose(got.array, want)

    @pytest.mark.parametrize(
        ("name", "reference"),
        [
            ("median", jnp.median),
            ("nanmedian", jnp.nanmedian),
        ],
    )
    def test_keepdims_preserves_reduced_axis(self, name, reference):
        x = _make_named_with_nan() if name == "nanmedian" else _make_named()

        got = getattr(reductions, name)(x, axis="x", keepdims=True)
        want = reference(x.array, axis=1, keepdims=True)

        assert axis_names(got.axes) == ("batch", "x", "y")
        assert axis_sizes(got.axes) == (3, 1, 5)
        np.testing.assert_allclose(got.array, want)


class TestQuantileVariants:
    @pytest.mark.parametrize(
        ("name", "reference", "q"),
        [
            ("quantile", jnp.quantile, 0.5),
            ("percentile", jnp.percentile, 50.0),
            ("nanquantile", jnp.nanquantile, 0.5),
            ("nanpercentile", jnp.nanpercentile, 50.0),
        ],
    )
    def test_scalar_quantile_matches_reference(self, name, reference, q):
        x = _make_named_with_nan() if name.startswith("nan") else _make_named()
        q_named = array(q, ())

        got = getattr(reductions, name)(x, q_named, axis="x")
        want = reference(x.array, q, axis=1)

        assert axis_names(got.axes) == ("batch", "y")
        np.testing.assert_allclose(got.array, want)

    @pytest.mark.parametrize(
        ("name", "reference", "q_values"),
        [
            ("quantile", jnp.quantile, [0.25, 0.5, 0.75]),
            ("percentile", jnp.percentile, [25.0, 50.0, 75.0]),
        ],
    )
    def test_vector_quantiles_insert_named_axis(self, name, reference, q_values):
        x = _make_named()
        q_axis = Axis(3, "quantile")
        q = array(q_values, (q_axis,))

        got = getattr(reductions, name)(x, q, axis="x", index=1)
        want = jnp.moveaxis(reference(x.array, jnp.asarray(q_values), axis=1), 0, 1)

        assert axis_names(got.axes) == ("batch", "quantile", "y")
        assert axis_sizes(got.axes) == (3, 3, 5)
        np.testing.assert_allclose(got.array, want)

    @pytest.mark.parametrize(
        ("name", "reference", "q_values"),
        [
            ("quantile", jnp.quantile, [0.25, 0.5, 0.75]),
            ("percentile", jnp.percentile, [25.0, 50.0, 75.0]),
        ],
    )
    def test_vector_quantiles_support_negative_insertion_index(self, name, reference, q_values):
        x = _make_named()
        q = array(q_values, (Axis(3, "quantile"),))

        got = getattr(reductions, name)(x, q, axis="x", index=-1)
        want = jnp.moveaxis(reference(x.array, jnp.asarray(q_values), axis=1), 0, -1)

        assert axis_names(got.axes) == ("batch", "y", "quantile")
        np.testing.assert_allclose(got.array, want)

    @pytest.mark.parametrize(
        ("name", "reference", "q"),
        [
            ("quantile", jnp.quantile, 0.5),
            ("percentile", jnp.percentile, 50.0),
            ("nanquantile", jnp.nanquantile, 0.5),
            ("nanpercentile", jnp.nanpercentile, 50.0),
        ],
    )
    def test_full_reduction_and_keepdims(self, name, reference, q):
        x = _make_named_with_nan() if name.startswith("nan") else _make_named()
        q_named = array(q, ())

        got = getattr(reductions, name)(x, q_named, axis=None, keepdims=True)
        want = reference(x.array, q, axis=None, keepdims=True)

        assert axis_names(got.axes) == ("batch", "x", "y")
        assert axis_sizes(got.axes) == (1, 1, 1)
        np.testing.assert_allclose(got.array, want)

    def test_weighted_quantile_uses_inverted_cdf(self, x4):
        x = _make_named()
        weights = array([1.0, 2.0, 3.0, 4.0], (x4,))
        q = array(0.5, ())

        got = reductions.quantile(x, q, axis="x", method="inverted_cdf", weights=weights)
        broadcast_weights = jnp.broadcast_to(weights.array[None, :, None], x.shape)
        want = jnp.quantile(
            x.array,
            0.5,
            axis=1,
            method="inverted_cdf",
            weights=broadcast_weights,
        )

        np.testing.assert_allclose(got.array, want)


class TestQuantileValidation:
    @pytest.mark.parametrize(
        "name",
        ["quantile", "percentile", "nanquantile", "nanpercentile"],
    )
    def test_multidimensional_q_raises(self, name):
        x = _make_named()
        q = ones((Axis(2, "q0"), Axis(2, "q1")))

        with pytest.raises(ValueError, match="scalar or a 1D array"):
            getattr(reductions, name)(x, q, axis="x")

    @pytest.mark.parametrize(
        "name",
        ["quantile", "percentile", "nanquantile", "nanpercentile"],
    )
    def test_empty_axis_selection_raises(self, name):
        x = _make_named()
        q = array(0.5, ())

        with pytest.raises(ValueError, match="selects no axes"):
            getattr(reductions, name)(x, q, axis=[])

    @pytest.mark.parametrize(
        "name",
        ["quantile", "percentile", "nanquantile", "nanpercentile"],
    )
    def test_quantile_axis_name_clash_raises(self, name):
        x = _make_named()
        q = array([0.25, 0.5], (Axis(2, "batch"),))

        with pytest.raises(ValueError, match="clashes with an axis"):
            getattr(reductions, name)(x, q, axis="x")

    @pytest.mark.parametrize(
        "name",
        ["quantile", "percentile", "nanquantile", "nanpercentile"],
    )
    def test_invalid_insertion_index_raises(self, name):
        x = _make_named()
        q = array([0.25, 0.5], (Axis(2, "quantile"),))

        with pytest.raises((ValueError, IndexError)):
            getattr(reductions, name)(x, q, axis="x", index=10)


class TestWrapReductionCallDirectly:
    """Exercises validation branches of `wrap_reduction_call` that aren't
    reachable through any of the public `reductions` functions (none of them
    expose `out`, and every function that exposes `where`/`initial` already
    supports it)."""

    def test_out_kwarg_raises(self):
        x = _make_named()
        wrapped = reductions.wrap_reduction_call(jnp.sum)

        with pytest.raises(ValueError, match="out is not supported"):
            wrapped(x, axis="x", out=jnp.zeros((3, 5)))

    def test_where_raises_when_unsupported(self, x4):
        x = _make_named()
        mask = ones(x4, dtype=bool)
        wrapped = reductions.wrap_reduction_call(jnp.sum, supports_where=False)

        with pytest.raises(ValueError, match="where is not supported"):
            wrapped(x, axis="x", where=mask)

    def test_initial_raises_when_unsupported(self):
        x = _make_named()
        wrapped = reductions.wrap_reduction_call(jnp.sum, supports_initial=False)

        with pytest.raises(ValueError, match="initial is not supported"):
            wrapped(x, axis="x", initial=1.0)

    def test_single_axis_only_restriction(self):
        x = _make_named()
        wrapped = reductions.wrap_reduction_call(jnp.sum, single_axis_only=True)

        with pytest.raises(ValueError, match="single axis"):
            wrapped(x, axis=["batch", "y"])


class TestWrapAxiswiseCallDirectly:
    def test_axis_none_passes_through_to_the_wrapped_function(self, x4):
        a = arange(x4, dtype=jnp.float32)
        wrapped = reductions.wrap_axiswise_call(jnp.sort)

        got = wrapped(a, axis=None)

        assert got.axes == a.axes
        assert jnp.array_equal(got.array, jnp.sort(a.array, axis=None))

    def test_single_axis_only_restriction(self):
        x = _make_named()
        wrapped = reductions.wrap_axiswise_call(jnp.cumsum, single_axis_only=True)

        with pytest.raises(ValueError, match="single axis"):
            wrapped(x, axis=["batch", "y"])

    def test_unresolved_axis_raises(self):
        x = _make_named()
        wrapped = reductions.wrap_axiswise_call(jnp.cumsum)

        with pytest.raises(ValueError, match="could not be resolved"):
            wrapped(x, axis="nope")


class TestLaxCumulative:
    @pytest.mark.parametrize("reverse", [False, True])
    def test_cummax_cummin_cumlogsumexp(self, reverse):
        b, v = Axis(2, "b"), Axis(4, "v")
        x = array(jnp.array([[1.0, 3.0, 2.0, 0.5], [0.0, -1.0, 5.0, 4.0]]), (b, v))
        ref = np.asarray(x.array)[:, ::-1] if reverse else np.asarray(x.array)

        def unflip(r):
            return r[:, ::-1] if reverse else r

        assert reductions.cummax(x, "v", reverse=reverse).axes == (b, v)
        np.testing.assert_allclose(
            reductions.cummax(x, "v", reverse=reverse).array, unflip(np.maximum.accumulate(ref, 1))
        )
        np.testing.assert_allclose(
            reductions.cummin(x, "v", reverse=reverse).array, unflip(np.minimum.accumulate(ref, 1))
        )
        np.testing.assert_allclose(
            reductions.cumlogsumexp(x, "v", reverse=reverse).array,
            unflip(np.log(np.cumsum(np.exp(ref), 1))),
            rtol=1e-6,
        )

    def test_missing_axis_raises(self):
        with pytest.raises(ValueError, match="not found"):
            reductions.cummax(ones(Axis(2, "v")), "missing")


def _observations():
    b, v, o = Axis(2, "b"), Axis(3, "v"), Axis(10, "o")
    data = np.random.default_rng(0).normal(size=(10, 2, 3)).astype(np.float32)
    return array(jnp.asarray(data), (o, b, v)), data


class TestCovariance:
    def test_cov_batches_over_other_axes(self):
        m, data = _observations()

        got = reductions.cov(m, "o", "v", out_axis="w")

        assert got.axes == (Axis(2, "b"), Axis(3, "v"), Axis(3, "w"))
        for k in range(2):
            np.testing.assert_allclose(got.array[k], np.cov(data[:, k, :].T), rtol=1e-5, atol=1e-6)

    def test_cov_weights_and_ddof(self):
        m, data = _observations()
        fw = array(jnp.arange(1, 11), Axis(10, "o"))
        aw = array(jnp.linspace(0.1, 1.0, 10), Axis(10, "o"))

        got = reductions.cov(m, "o", "v", fweights=fw, aweights=aw, ddof=0)

        want = np.cov(data[:, 0, :].T, fweights=np.arange(1, 11), aweights=np.linspace(0.1, 1.0, 10), ddof=0)
        np.testing.assert_allclose(got.array[0], want, rtol=1e-4, atol=1e-6)

    def test_single_variable_and_size_one_variable_axis(self):
        m, data = _observations()

        variance = reductions.cov(m, "o")
        single = reductions.cov(m[{"v": slice(0, 1)}], "o", "v")

        assert variance.axes == (Axis(2, "b"), Axis(3, "v"))
        np.testing.assert_allclose(variance.array, data.var(axis=0, ddof=1), rtol=1e-5)
        assert single.axes == (Axis(2, "b"), Axis(1, "v"), Axis(1))

    def test_corrcoef(self):
        m, data = _observations()

        got = reductions.corrcoef(m, "o", "v", out_axis="w")

        assert got.axes == (Axis(2, "b"), Axis(3, "v"), Axis(3, "w"))
        np.testing.assert_allclose(got.array[1], np.corrcoef(data[:, 1, :].T), rtol=1e-5, atol=1e-6)

    def test_cov_validation(self):
        m, _ = _observations()
        with pytest.raises(ValueError, match="same axis"):
            reductions.cov(m, "o", "o")
        with pytest.raises(ValueError, match="Duplicate axis names"):
            reductions.cov(m, "o", "v", out_axis="v")
        with pytest.raises(ValueError, match="one entry per observation"):
            reductions.cov(m, "o", "v", fweights=ones(Axis(3, "o"), dtype=jnp.int32))
        with pytest.raises(ValueError, match="not the observation axis"):
            reductions.cov(m, "o", "v", aweights=ones(Axis(10, "other")))


class TestSegmentReductions:
    @pytest.mark.parametrize("name", ["segment_sum", "segment_prod", "segment_max", "segment_min"])
    def test_matches_jax_ops_and_keeps_axis_position(self, name):
        m, data = _observations()
        ids = array(jnp.array([0, 0, 1, 2, 2, 2, 1, 0, 1, 2]), Axis(10, "o"))
        # Put the segmented axis in the middle: (b, o, v).
        mid = reductions.transpose(m, ("b", "o", "v"))

        got = getattr(reductions, name)(mid, ids, Axis(3, "seg"))

        want = getattr(jax.ops, name)(jnp.asarray(data), ids.array, 3)
        assert got.axes == (Axis(2, "b"), Axis(3, "seg"), Axis(3, "v"))
        np.testing.assert_allclose(got.array, np.moveaxis(np.asarray(want), 0, 1), rtol=1e-5)

    def test_multi_axis_segment_ids_in_any_order(self):
        b, v, o = Axis(2, "b"), Axis(3, "v"), Axis(4, "o")
        data = array(jnp.arange(24.0).reshape(2, 3, 4), (b, v, o))
        ids = array(jnp.array([[1, 0], [2, 0], [1, 1]]), (v, b))

        got = reductions.segment_sum(data, ids, 3)

        flat = jnp.transpose(data.array, (1, 0, 2)).reshape(6, 4)
        assert got.axes == (Axis(3), o)
        np.testing.assert_allclose(got.array, jax.ops.segment_sum(flat, ids.array.reshape(-1), 3))

    def test_segment_validation(self):
        data = ones((Axis(4, "o"), Axis(2, "f")))
        with pytest.raises(TypeError, match="must be integers"):
            reductions.segment_sum(data, ones(Axis(4, "o")), 2)
        with pytest.raises(ValueError, match="not found"):
            reductions.segment_sum(data, ones(Axis(4, "x"), dtype=jnp.int32), 2)
        with pytest.raises(ValueError, match="does not match"):
            reductions.segment_sum(data, ones(Axis(3, "o"), dtype=jnp.int32), 2)
        with pytest.raises(ValueError, match="at least one axis"):
            reductions.segment_sum(data, array(jnp.array(0), ()), 2)
        with pytest.raises(TypeError, match="int or an Axis"):
            reductions.segment_sum(data, ones(Axis(4, "o"), dtype=jnp.int32), "seg")  # ty: ignore[invalid-argument-type]
