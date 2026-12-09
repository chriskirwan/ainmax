# Changelog

All notable changes to **ainmax** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.2] - 2026-12-08

### Added

- Named neural-network primitives, including activations, linear and convolutional layers,
  embeddings, dropout, pooling, normalization, recurrent cells and layers, and
  dot-product attention.
- Round-trip coverage for Equinox-compatible named neural-network modules.

### Changed

- Refactored signal operations to use named FFT operations where applicable.
- Expanded type annotations and type-checking coverage across named-array APIs and tests.

## [0.1.1] - 2026-11-30

### Added

- Named FFT and inverse FFT operations, including FFT shifts and real-valued transforms.
- Public sharding helpers for partition maps, mesh configuration, device placement, resharding,
  sharded maps, and sharding constraints.
- Additional named-array operations and functions, including creation, clipping, padding, reshaping,
  splitting, renaming, reductions, dot and matrix multiplication, and common unary and binary ufuncs.
- `nonzero` support and improved `where` behavior for named arrays.

### Changed

- Renamed the CUDA optional dependency from `gpu` to `cuda13`.
- Moved plotting dependencies into the `plot` optional dependency group.
- Improved automatic API documentation discovery and documentation deployment.
- Cleaned up NamedArray methods and public imports.

### Fixed

- Corrected named-axis reporting in shape-related errors.
- Fixed documentation URLs and build/deployment configuration.

## [0.1.0] - 2026-11-17

Initial public release of ainmax.

### Added

- Named-array representation with explicit axis metadata.
- JAX and Equinox integration.
- Named array construction and manipulation utilities.
- Named linear algebra operations.
- Tensor contraction and einops-inspired operations.
- Support for JAX transformations and PyTree-compatible data structures.

### Notes

- This is an initial release; the public API is subject to change.
- Compatibility and functionality are documented in the project README and documentation.
