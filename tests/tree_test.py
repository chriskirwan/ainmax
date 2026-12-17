import math

import ainmax as ax
import ainmax.feidhm as axf
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from ainmax.tree import (
    align_like,
    axes,
    combine_trainable,
    Deferred,
    flatten,
    is_trainable,
    leaves,
    non_trainable,
    NonTrainable,
    parameterize,
    partition_trainable,
    realizable,
    realize,
    stack,
    structure,
    unstack,
)


def test_non_trainable_wraps_named_array_and_stops_gradient():
    axes = (ax.Axis(2, "x"), ax.Axis(3, "y"))
    value = axf.ones(axes)
    frozen, indices, metadata = non_trainable((value, jnp.arange(2), "metadata"))

    assert isinstance(frozen, NonTrainable)
    assert frozen.value is value
    assert "NonTrainable" in repr(frozen)
    assert non_trainable(frozen) is frozen
    assert jnp.array_equal(indices, jnp.arange(2))
    assert metadata == "metadata"

    @realizable
    def loss(trainable, *, fixed):
        return axf.sum(trainable + fixed).array

    grads = eqx.filter_jit(eqx.filter_grad(lambda pair: loss(pair[0], fixed=pair[1])))((value, frozen))
    assert grads[0].axes == grads[1].value.axes == axes
    assert jnp.array_equal(grads[0].array, jnp.ones((2, 3)))
    assert jnp.array_equal(grads[1].value.array, jnp.zeros((2, 3)))


def test_realize_resolves_nested_parameterizations_inside_out():
    def multiply(value, *, factor):
        return value * factor

    value = parameterize(multiply, parameterize(jnp.exp, jnp.array(0.0)), factor=3)

    assert realize({"value": value})["value"] == 3


def test_realize_repeats_until_value_is_not_deferred():
    class Twice(Deferred):
        inner: object

        def realize(self):
            return self.inner

    assert realize(Twice(Twice(parameterize(jnp.add, 1, 2)))) == 3
    assert realize(parameterize(lambda: parameterize(jnp.multiply, 2, 5))) == 10


def test_non_trainable_inside_parameterized_args_is_realized_first():
    x = jnp.array(2.0)

    def loss(x):
        return realize(parameterize(jnp.multiply, x, NonTrainable(x)))

    assert jax.grad(loss)(x) == 2.0


def test_gradients_flow_through_parameterized_args_and_callable_pytree():
    class Scale(eqx.Module):
        factor: jax.Array

        def __call__(self, x):
            return self.factor * x

    tree = parameterize(Scale(jnp.array(3.0)), jnp.array(2.0))
    grads = eqx.filter_grad(lambda t: realize(t))(tree)

    assert grads.fn.factor == 2.0
    assert grads.args[0] == 3.0


def test_parameterized_fn_arrays_are_traced_not_static():
    traces = 0

    @eqx.filter_jit
    def run(tree):
        nonlocal traces
        traces += 1
        return realize(tree)

    for factor in (1.0, 2.0, 3.0):
        partial = jax.tree_util.Partial(jnp.multiply, jnp.array(factor))
        assert run(parameterize(partial, jnp.array(2.0))) == 2 * factor
    assert traces == 1


def test_realizable_realizes_method_receiver():
    class Model(eqx.Module):
        weight: object

        @realizable
        def __call__(self, x):
            return self.weight * x

    model = Model(parameterize(jnp.exp, jnp.array(0.0)))
    assert model(jnp.array(4.0)) == 4.0


def test_is_trainable():
    named = axf.ones((ax.Axis(2, "x"),))
    assert is_trainable(named)
    assert is_trainable(jnp.ones(2))
    assert not is_trainable(jnp.arange(2))
    assert not is_trainable("metadata")
    assert not is_trainable(NonTrainable(named))


def test_partition_trainable_keeps_non_trainable_out_of_optimizer():
    axes = (ax.Axis(2, "x"), ax.Axis(3, "y"))
    model = {
        "weight": axf.ones(axes),
        "frozen": non_trainable(axf.ones(axes)),
        "bias": jnp.ones(3),
        "indices": jnp.arange(2),
    }
    trainable, frozen = partition_trainable(model)

    assert trainable["frozen"] is None and frozen["frozen"] is model["frozen"]
    assert trainable["weight"] is model["weight"] and frozen["weight"] is None
    assert trainable["bias"] is model["bias"]
    assert trainable["indices"] is None

    # Weight decay applied only to the trainable part leaves the frozen weights untouched.
    decayed = jax.tree.map(lambda p: 0.5 * p, trainable)
    updated = combine_trainable(decayed, frozen)
    assert jnp.array_equal(updated["weight"].array, jnp.full((2, 3), 0.5))
    assert jnp.array_equal(updated["frozen"].value.array, jnp.ones((2, 3)))
    assert updated["weight"].axes == axes


# NamedArray-aware pytree utilities

X, Y, B = ax.Axis(2, "x"), ax.Axis(3, "y"), ax.Axis(4, "batch")


def _arange(*shape):
    return axf.array(jnp.arange(float(math.prod(a.size for a in shape))).reshape([a.size for a in shape]), shape)


def _tree():
    return {"w": _arange(X, Y), "b": jnp.ones(3), "name": "layer"}


def test_map_leaves_flatten_structure_treat_named_arrays_as_leaves():
    tree = _tree()

    mapped = ax.tree.map(lambda leaf: leaf.axes if ax.is_named_array(leaf) else leaf, tree)
    assert mapped["w"] == (X, Y)

    assert sum(ax.is_named_array(leaf) for leaf in leaves(tree)) == 1
    flat, treedef = flatten(tree)
    assert treedef == structure(tree) and treedef.num_leaves == len(flat) == 3

    # `is_leaf` extends, rather than replaces, the NamedArray rule.
    assert leaves({"t": (1, 2), "w": tree["w"]}, is_leaf=lambda n: isinstance(n, tuple)) == [(1, 2), tree["w"]]

    # Several trees are mapped together, leaf by leaf.
    summed = ax.tree.map(lambda a, b: a + b, tree["w"], tree["w"])
    assert jnp.array_equal(summed.array, 2 * tree["w"].array)


def test_axes():
    assert axes(_tree()) == {"w": (X, Y), "b": None, "name": None}


def test_align_like_transposes_to_reference_order():
    ref = {"h": axf.zeros((X, Y)), "n": 1}
    out = align_like(ref, {"h": axf.zeros((Y, X)), "n": 2})
    assert out["h"].axes == (X, Y) and out["n"] == 2

    with pytest.raises(ValueError, match="expected"):
        align_like(ref, {"h": axf.zeros((X, B)), "n": 2})
    with pytest.raises(TypeError, match="structure"):
        align_like(ref, {"h": axf.zeros((X, Y))})


def test_stack_and_unstack_round_trip():
    trees = [{"w": axf.full((X, Y), float(k)), "name": "layer"} for k in range(4)]
    stacked = stack(trees, "batch")

    assert stacked["w"].axes == (B, X, Y)
    assert stacked["name"] == "layer"
    assert jnp.array_equal(stacked["w"].array[:, 0, 0], jnp.arange(4.0))
    assert stack(trees, B, index=-1)["w"].axes == (X, Y, B)

    parts = unstack(stacked, "batch")
    assert len(parts) == 4
    for k, part in enumerate(parts):
        assert part["w"].axes == (X, Y)
        assert jnp.array_equal(part["w"].array, trees[k]["w"].array)  # ty: ignore[missing-union-attribute]
        assert part["name"] == "layer"


def test_stack_aligns_named_axes_and_checks_structure():
    stacked = stack([axf.zeros((X, Y)), axf.ones((Y, X))], "batch")
    assert stacked.axes == (ax.Axis(2, "batch"), X, Y)

    with pytest.raises(ValueError, match="at least one"):
        stack([], "batch")
    with pytest.raises(TypeError, match="structure"):
        stack([{"w": axf.zeros(X)}, {"v": axf.zeros(X)}], "batch")
    with pytest.raises(TypeError, match="plain array"):
        stack([jnp.zeros(2), jnp.zeros(2)], "batch")


def test_unstack_shares_leaves_without_the_axis():
    tree = {"w": _arange(B, X), "v": _arange(X, B), "shared": axf.ones(Y), "b": jnp.ones(3)}
    parts = unstack(tree, B)

    assert len(parts) == 4
    for k, part in enumerate(parts):
        assert part["w"].axes == part["v"].axes == (X,)
        assert jnp.array_equal(part["w"].array, tree["w"].array[k])
        assert jnp.array_equal(part["v"].array, tree["v"].array[:, k])
        assert part["shared"] is tree["shared"] and part["b"] is tree["b"]


def test_unstack_errors():
    with pytest.raises(ValueError, match="no NamedArray"):
        unstack({"w": axf.zeros(X)}, "batch")
    with pytest.raises(ValueError, match="size"):
        unstack({"a": axf.zeros(ax.Axis(2, "batch")), "b": axf.zeros(B)}, "batch")
    with pytest.raises(ValueError, match="size"):
        unstack(axf.zeros(B), ax.Axis(5, "batch"))
    with pytest.raises(TypeError, match="name"):
        unstack(axf.zeros(B), 0)  # ty: ignore[invalid-argument-type]
