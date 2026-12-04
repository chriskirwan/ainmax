 <div align="center">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/assets/icons/logo-horizontal-dark.png">
        <source media="(prefers-color-scheme: light)" srcset="docs/assets/icons/logo-horizontal-light.png">
        <img alt="ainmax logo" width="50%" src="docs/assets/icons/logo-horizontal-dark.png">
    </picture>
</div>

</div>

<br>

<div align="center">

anm /anm/ n.

Primitive Irish · From Proto-Celtic anman, meaning "name"; ancestor of Old Irish ainmm and Modern Irish ainm.

</div>

<div align="center">

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/powered%20by-JAX-8A2BE2)](https://github.com/jax-ml/jax)
[![License](https://img.shields.io/badge/license-apache-v2)](LICENSE)
[![Documentation](https://img.shields.io/badge/docs-online-blue)](https://chriskirwan.github.io/ainmax)
</div>
---

**ainmax** is a JAX-powered Python library for numerical computing, built around named arrays and composable mathematical abstractions.

By combining explicit array semantics with JAX's compilation, automatic differentiation, and accelerator execution, ainmax provides a foundation for building expressive, efficient, and scalable scientific computations.

## Features

- **Named arrays** — Multidimensional arrays with explicit semantic axes, making complex tensor operations easier to express and reason about.
- **Numerical computing** — A collection of composable array operations, linear algebra, and scientific computing utilities.
- **JAX integration** — Automatic differentiation, compilation, vectorisation, and accelerator execution.
- **Scalable computation** — Foundations for distributed and multi-device numerical workloads.

## Installation

Requires Python 3.12 or later.

## Acknowledgements

Significantly inspired by `haliax`, development of which is now moved to [marin](https://github.com/marin-community/marin)
