# A11 Encoder Guidelines

## Casts

Always use the checked cast helpers from `a11/Casts.h` (`as<>`, `is<>`, `try_as<>`) instead of raw `dynamic_cast` or `static_cast` when downcasting a11 tensor types (e.g. `TensorPtr` → `DenseMaskedTensor`, `JaggedTensor`, `DictTensor`, etc.).

When downcasting Velox vectors from `DecodedVector::base()` or other `BaseVector*` sources, use `asChecked<T>()` (e.g. `decoded.base()->asChecked<velox::RowVector>()`) instead of `static_cast`. `asChecked` performs a `dynamic_cast` with a null check, producing a clear error on type mismatch.

## Assertions

Prefer `A11_CHECK_EQ`, `A11_CHECK_NE`, `A11_CHECK_LT`, etc. (from `a11/Exceptions.h`) over `A11_CHECK(a == b, ...)` when asserting equality or comparisons — the `_EQ`/`_NE`/`_LT` variants auto-print both values on failure.

## Encoding Metadata

Inspect encoding metadata through `encoder::MetadataView` from `encoder/MetadataView.h`, built from a `ColumnMetadata` or a `FeatureValueEncoding`. Pass the `FeatureValueEncoding` union around rather than the `JaggedFeatureMetadata` (or other struct) it holds, so callees can view it. A helper that only reads the metadata can take a `MetadataView` by value instead, like a `std::string_view`, so its caller builds the view once and reuses it. Do not chain `has_value()`, union-arm, and `featureType()` checks on the thrift structs by hand, and do not add new private helpers that do (`isFlatWeighted...`, `...EmbeddingLeaf`). Navigating into a node of another kind gives an empty view, on which every predicate is false, so a chain needs no guards:

- `view.jaggedValues().isWeighted()`: jagged over WEIGHTED values.
- `view.jaggedValues(2).isEmbedding()`: EVENT, jagged over jagged over EMBEDDING items.
- `view.jaggedLeaf()` / `view.jaggedDepth()`: the node under any number of jagged levels, and how many there are.
- `view.anyLeaf(&MetadataView::isEmbedding)`, `view.leaves()`, `view.children()`: walks that mean the same on every container. Prefer `anyLeaf()` to searching `leaves()`: it stops at the first match and collects nothing.

Use the accessor that names the container kind (`jaggedValues`, `jaggedLeaf`) whenever the check depends on it. `children()` steps through any kind, so `children()[0].isJagged()` also matches a feature group whose first element is jagged. Use `asDense()`/`asJagged()`/`asGroup()` only once the kind is known; they throw. Print shapes in error messages with `view.toString()` (e.g. `JAGGED<JAGGED<SCALAR(SKIP)>>`).

## Naming

Use descriptive variable names. Avoid cryptic abbreviations like `opk`, `lpk`, `fv`, or `nk` — prefer readable names like `offsetsPerKey`, `lengthPerKey`, `featureValues`, `numKeys`. Short loop variables (`i`, `f`) are fine.

## Documentation

When adding or modifying encode paths in `TensorEncoder.cpp`, update the doc comment in `TensorEncoder.h` to reflect the new input types, formats, and output tensor types.

## PyTorch API Usage

Use `at::` (ATen) APIs instead of `torch::` (C++ frontend) APIs. The `torch::` functions (`torch::randn`, `torch::tensor`, `torch::empty`, `torch::zeros`, `torch::ones`) are thin wrappers around identical `at::` equivalents, but pull in the much larger libtorch C++ frontend, which a11 does not otherwise need.

- Use `at::randn`, `at::tensor`, `at::ones`, `at::empty`, `at::zeros` instead of `torch::` equivalents.
- Use `at::kBool`, `at::kLong`, `at::kInt` instead of `torch::kBool`, `torch::kLong`, `torch::kInt`.
- Use `#include <ATen/ATen.h>` instead of `#include <torch/script.h>` unless JIT features are needed.
- For TorchBind registration, `#include <torch/custom_class.h>` provides `torch::CustomClassHolder`, `torch::init`, and `TORCH_LIBRARY`.

## Dependencies

Be conservative about adding external dependencies to a11. The library should only depend on Velox and core PyTorch (ATen/c10) libraries. Avoid pulling in other frameworks, internal libraries, or third-party packages unless absolutely necessary. If a dependency seems needed, flag it for discussion rather than adding it silently.

## Wire Format

`toIValue()` / `tensorFromIValue()` cross a process boundary between writers and readers that may run different versions, so a layout change must stay readable by older readers and keep reading older writers' output.

The `torch.classes.a11.*` TorchBind schema is a second such surface. There a new argument on an existing method or constructor is forward breaking even with a default, because TorchScript materializes defaults at script time, and you cannot overload to keep the old arity alive. Add a new name instead.

## Testing

Tests live in `a11/tests/`, `a11/py/tests/`, and `a11/encoder/tests/`.

Use the fluent builder API from `encoder/MetadataBuilder.h` (`DenseFeature`, `JaggedFeature`, `FeatureGroup`, `EncodingMetadata`) to construct encoder metadata in tests and production code. Do not create thrift metadata structs (`ColumnMetadata`, `JaggedFeatureMetadata`, etc.) directly.

## Meta-internal guidance

See `facebook/AGENTS.md` for the internal build, downstream tests and legacy compatibility.
