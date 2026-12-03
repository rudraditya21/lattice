# Type System

This document describes the current type behavior. Project goals and future design ideas belong in
`docs/GOALS.md`.

## Numeric Tower
- Integers: `i8/i16/i32/i64`, `u8/u16/u32/u64`.
- Floating point: `f16`, `bfloat16`, `f32`, `f64`.
- Complex: `complex64` (f32 real/imag), `complex128` (f64 real/imag).
- Exact numbers: `decimal` (software, configurable precision), `rational` (normalized numerator/denominator, signed).
- Strings: `string` (immutable).
- Promotions (enforced):
  - complex > float > int; signed/unsigned width-aware.
  - `decimal`↔`decimal` and `rational`↔`rational` only; cross with other numerics requires explicit cast.
  - bfloat16/f16 promote to f32+ when mixing with ≥ f32 to avoid loss.
- Numeric operations reject non-finite results with source locations. The `inf` constant is
  available as an input value.

## Aggregates
- Scalars above plus tensors with shape/dtype metadata, tuples, and records.
- Row-major default; elementwise ops support NumPy-style broadcasting (trailing dimensions align; a
  dimension may be `1` or equal to the other operand; scalar `()` broadcasts to any shape). Shape
  mismatch raises an error. Sum/mean builtins reduce all elements; dtype promotion applied to
  elementwise operations.
- Tuples: fixed-length, immutable positional collections; element dtypes tracked when known; structural equality and assignment require matching length and element dtypes.
- Records: ordered immutable field sets `{name: value}`; keys are strings/identifiers; field dtypes tracked when known; structural equality and assignment require matching names/order and dtypes.
- Tensor runtime values currently include dense, sparse CSR/COO, and ragged forms. Their type
  checking and operation support remains more limited than the dense tensor path.

## Type Hints and Inference
- Optional annotations on function parameters/returns: `func add(a: f64, b: f64) -> f64 { ... }`.
- Let-binding/assignment can carry annotations: `x: i32 = 3`.
- Local inference: propagate from literals, operations, and annotations; shape/dtype carried with tensors.
- Gradual typing: unannotated values are dynamically typed; annotated values enforce checks at boundaries.
- Type errors surface with source ranges; implicit narrowing disallowed without explicit cast.

## Tensor Types
- Dense tensors store row-major values, shape, strides, and an element dtype. Small dense tensors
  use an inline buffer for up to eight values.
- Sparse tensors use CSR or COO storage. `tensor_sparse_csr`, `tensor_sparse_coo`, `to_sparse_csr`,
  `to_sparse_coo`, and `to_dense` are available.
- Ragged tensors store row splits and flattened values. `tensor_ragged` constructs them.
- Dense elementwise operations support trailing-dimension broadcasting. Dense and sparse operations
  densify sparse inputs; sparse pairs must use the same format and shape; ragged pairs must have
  matching row splits.
- `sum`, `mean`, `var`, and `std` reduce all elements. Sparse missing entries count as zero; ragged
  reductions operate on flattened values.

## Type Annotations and Conversions
- Function parameters and returns, and variable assignments, may have annotations. Annotated
  function boundaries are checked at runtime; unannotated values remain dynamically typed.
- Implicit narrowing is rejected. Use `int`, `float`, `complex`, `decimal`, `rational`, or
  `cast(type, value)` for explicit conversions.
