"""einops-style pattern operations on named arrays.

A pattern is ``inputs -> output``: input terms separated by ``,`` (only `einsum` takes more than one), each a
whitespace-separated list of items:

- ``x``: a label. If an axis is named ``x`` it binds that axis; otherwise it binds the next anonymous axis, in order.
  In the output, the axis keeps the name of the axis it came from.
- ``name:x``: in the input, binds the axis called ``name`` under the label ``x``; in the output, names the axis
  labelled ``x`` ``name``.
- ``...``: every axis the term does not mention (at most one per term).
- ``(a b)`` or ``name:(a b)`` (`rearrange`, `reduce` and `repeat` only): in the input, splits one axis into pieces,
  whose sizes are given as keyword arguments (all but one); in the output, merges axes into one, anonymous unless
  named. The pieces are anonymous too, except one labelled with the axis's own name (``h:(h a)``), which keeps it.
  ``()`` is a size-1 axis.

Functions:

- `einsum`: Einstein summation; labels shared between operands and missing from the output are contracted.
- `rearrange`: transpose, split, merge, rename, and add or remove size-1 axes, without changing the data.
- `reduce`: `rearrange`, then reduce the input labels missing from the output.
- `repeat`: `rearrange`, then add the output labels missing from the input as new, repeated axes.
"""

from ainmax._src.einops import einsum as einsum, rearrange as rearrange, reduce as reduce, repeat as repeat


__all__ = ["einsum", "rearrange", "reduce", "repeat"]
