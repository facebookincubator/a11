/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

include "thrift/annotation/cpp.thrift"
include "thrift/annotation/thrift.thrift"

cpp_include "<folly/container/F14Map.h>"

package "facebook.com/a11/encoder"

namespace cpp2 facebook.a11.encoder
namespace py a11.encoder.tensor_encoder_metadata
namespace py3 a11.encoder

// Specifies how multiple features in a single input column are combined in
// the output.
enum FeatureOutputFormat {
  // Only one input feature; the value is returned as-is.
  SINGLE = 0,

  // Different input features are combined/composed in a single tensor.
  COMBINED = 1,

  // Different input features are combined in an output list container.
  LIST = 2,

  // Different input features are combined in a dict container, from feature_id
  // to feature values in the output.
  DICT = 3,
}

// The type of dense feature, controlling how each child element is encoded.
enum DenseFeatureType {
  // Inputs are primitive scalars, producing [N] (for primitive scalars) or
  // [N, F] tensors - where F is the size of featureIds -, if there are
  // multiple features in the input row or map vector.
  SCALAR = 0,

  // Inputs are arrays of primitive scalars, each producing a [N, D]
  // zero-padded tensor. By default, the embedding dimension size is set to
  // the larger array in the batch.
  EMBEDDING = 1,

  // Inputs are MAP<key, weight> entries, producing a DenseWeightedTensor
  // with separate keys and weights tensors.
  WEIGHTED = 2,
}

// Controls how null values are handled in the output tensor.
enum NullHandling {
  // Zero null values and produce a boolean mask (true=valid, false=null).
  ADD_MASK = 0,

  // Zero null values but do not produce a mask.
  NO_MASK = 1,

  // Skip null values entirely, dropping them from the output. This is mostly
  // used when encoding inner elements of jagged/jagged features.
  // Not valid for top-level dense columns.
  SKIP = 2,
}

// The element type a dense leaf writes its values in, when it declares one
// rather than keeping its input's (DenseFeatureMetadata.valueType). No value
// is 0: the field is optional, and unset is what means "the input's type".
enum TensorDtype {
  FLOAT32 = 1,
  FLOAT64 = 2,
}

// Metadata for a dense-encoded feature.
struct DenseFeatureMetadata {
  // The type of dense feature, controlling how each child element is encoded.
  1: DenseFeatureType featureType = DenseFeatureType.SCALAR;

  // How null values are handled in the output tensor.
  2: NullHandling nullHandling = NullHandling.ADD_MASK;

  // Controls the memory layout of multimensional dense features.
  //   false (default): row-major layout [batchSize, numChildren] with
  //                    batchDimension=0.
  //   true:            column-major layout [numChildren, batchSize] with
  //                    batchDimension=1. This enables efficient bulk copies
  //                    from Velox's columnar storage.
  // Has no effect on primitive (scalar) flat vectors.
  3: bool isColumnMajor = false;

  // The type of the values this leaf writes. Unset, they keep the input's
  // type, which is what every consumer saw before this field existed. Set,
  // the encoder converts the input according to kAllowedScalarConversions
  // (ScalarConversion.h / ValueTypePolicy.h) and rejects disallowed pairs.
  //
  // Honored on EMBEDDING leaves; non-converting leaves (SCALAR, WEIGHTED,
  // OPAQUE) reject it at leaf resolution rather than ignoring it. Set fluently
  // via DenseFeature::embedding(TensorDtype) or DenseFeature::valueType().
  4: optional TensorDtype valueType;
}

// What a column's jagged boundary buffers hold, at every level.
//
// A JaggedTensor stores one boundary buffer, so the encoder has to write the
// representation this column's unwrap hands out; then unwrapping is a move
// rather than a conversion.
//
// This is not conditional on the tensor's shape. Whoever builds the metadata
// knows the sink, so it decides outright. The one shape whose parts disagree
// is a feature group column -- an EVENT element wants lengths while a dense
// element wants offsets -- and there each FeatureGroupElementMetadata carries
// its own ColumnMetadata, so the choice is made per element.
enum BoundaryRepr {
  // Cumulative row boundaries: the torchbind id-list and weighted views, and
  // the legacy flat sparse layouts.
  OFFSETS = 0,

  // Per-row counts, at every jagged level of the column, as the legacy event
  // and candidate layouts want them.
  // This is the fused hot path: the encoder writes lengths straight into the
  // boundary buffer, so the legacy unwrap costs no conversion and no
  // allocation.
  LENGTHS = 1,
}

// The integer type a KeyedJaggedTensor column writes its lengths in and, when
// its values are WEIGHTED, its ids in.
//
// Read only on a flat COMBINED jagged column whose valueEncoding is dense
// SCALAR or WEIGHTED with SKIP null handling, and only at the column's top
// level. Every other shape ignores it, as with maskShortFeatures.
enum KjtIndexType {
  // int64 lengths, and WEIGHTED ids widened to int64. Unweighted values keep
  // their input type. What every consumer saw before this field existed.
  INT64 = 0,

  // The id type of the column's input schema: INTEGER -> int32, BIGINT ->
  // int64. Lengths take it, and WEIGHTED ids keep it. This is the legacy
  // converter's rule (lengths, ids and length_per_key all take the ids' type),
  // so the legacy unwrap hands out its dtypes without a cast. Any other id type
  // keeps int64, and children with differing id types are rejected.
  SCHEMA = 1,
}

// Metadata for a jagged-encoded feature.
//
// The nesting level is determined by the valueEncoding type:
//   dense valueEncoding  → flat (single level of offsets over inner values).
//   jagged valueEncoding → nested (two levels of offsets; inner arrays are
//                          encoded recursively according to their own
//                          valueEncoding).
//   bitmask valueEncoding → flat, with the features collapsed into one mask
//                           per position.
//   group valueEncoding  → one level of offsets over a feature group: every
//                          feature holds one row per inner element, so all of
//                          them share the boundaries.
struct JaggedFeatureMetadata {
  // Only applies when ColumnMetadata.outputFormat is COMBINED with ADD_MASK
  // null handling on the inner dense valueEncoding.
  //
  // When true, a feature whose array is shorter than the row's element count
  // (the max across all features) is entirely masked out — all positions for
  // that feature in that row get value=0 and mask=false. When false (default),
  // available values are copied with mask=true and the remainder is zero-padded
  // with mask=false.
  1: bool maskShortFeatures = false;

  // How to encode the inner values. Required.
  //
  // The type of the union determines the jagged nesting level:
  //   dense:  flat encoding — single level of variable-length arrays over
  //           dense values (SCALAR, EMBEDDING, or WEIGHTED).
  //   jagged: nested encoding — two levels of variable-length arrays; inner
  //           arrays are encoded according to their own valueEncoding.
  //   bitmask: flat encoding whose aligned features collapse into one mask
  //            per position (COMBINED only).
  //   weighted_string: flat encoding over string-keyed weighted maps
  //                    (MAP<VARCHAR, scalar>).
  @thrift.Box
  2: optional FeatureValueEncoding valueEncoding;

  // Feature IDs whose per-row jagged payloads should be deduplicated during
  // encoding. Only applies to multi-feature outputs where each feature is
  // represented as its own jagged value.
  3: optional list<i64> deduplicateFeatureIds;

  // What this column's boundary buffers hold, at every level of the chain.
  // Set from the sink the column is destined for, by the layout its consumer
  // expects. A feature group column reads it from each element's own metadata
  // instead. OFFSETS is the
  // safe default: it is what every consumer accepted before this field
  // existed.
  4: BoundaryRepr boundaryRepr = BoundaryRepr.OFFSETS;

  // The integer type of this column's KeyedJaggedTensor lengths and weighted
  // ids. Set from the sink, like boundaryRepr: SCHEMA gives a flat sparse
  // column the legacy converter's dtypes.
  5: KjtIndexType indexType = KjtIndexType.INT64;
}

// Metadata for a single feature within a feature group.
struct FeatureGroupElementMetadata {
  // The feature ID used to look up this element in the input MAP vector.
  1: i64 featureId;

  // The element's whole value, outer level included: Jagged(Dense) for one
  // dense row per event, Jagged(Jagged(...)) for an EVENT element, Dense for
  // one dense value per row. Non-jagged elements are only supported over ROW
  // input children that are present and not OPAQUE.
  2: ColumnMetadata metadata;
}

// Metadata for a feature group column: a set of features, each with its own
// encoding.
//
// The input is MAP<BIGINT, ARRAY<T>> where the map key identifies the feature
// and the array holds per-position payloads.
struct FeatureGroupMetadata {
  1: list<FeatureGroupElementMetadata> features;
}

// Metadata for a generic non-tensor feature (e.g. string columns).
// The encoder wraps opaque c10::IValue payloads inside a GenericNonTensor,
// preserving the original data without converting it to a dense at::Tensor.
// DICT/LIST output is deliberately narrower than generic pass-through: with
// explicit featureIds, MAP<INTEGER|BIGINT, V> and flat ROW<V...>, V a VARCHAR
// or an ARRAY<VARCHAR>, become DictTensor<int64_t> or ListTensor children
// whose GenericNonTensor values preserve nulls; SINGLE with exactly one
// featureId emits that one child. Consumer-specific normalization (for
// example None -> "") belongs above the encoder boundary.
struct GenericNonTensorMetadata {}

// Metadata for a schema-derived pass-through whose output is a
// GenericNonTensor. Unlike GenericNonTensorMetadata, this is never translated
// from user-configured feature-converter metadata.
struct PassthroughMetadata {}

// Collapses aligned features into int32 masks per position. Only valid as the
// valueEncoding of a COMBINED jagged
// column over flat ROW<ARRAY<INTEGER|BIGINT>...> or grouped
// ROW<ROW<ARRAY<INTEGER|BIGINT>...>...> input.
//
// Flat input emits one mask. Grouped input emits one independently aligned
// mask per selected outer child, keyed by the outer child name. Bit f is set
// when inner feature f's value at that position exceeds zero; null elements
// leave it clear. All features within a group must share feature 0's per-row
// lengths, and at most 31 features are supported per group. The output is a
// KeyedJaggedTensor with one key for flat input or one key per outer group.
struct BitmaskFeatureMetadata {}

// Metadata for string-keyed weighted sparse values (MAP<VARCHAR, scalar>).
// Only valid as the valueEncoding of a JaggedFeature, where each feature
// encodes to JaggedTensor(ListTensor({GenericNonTensor(StringType),
// DenseTensor(weights)}), boundaries), skipping entries with a null key or
// null weight.
struct WeightedStringFeatureMetadata {}

// How a feature's values are encoded.
union FeatureValueEncoding {
  1: DenseFeatureMetadata dense;
  2: JaggedFeatureMetadata jagged;
  3: FeatureGroupMetadata group;
  4: GenericNonTensorMetadata generic_non_tensor;
  5: PassthroughMetadata passthrough;
  6: BitmaskFeatureMetadata bitmask;
  7: WeightedStringFeatureMetadata weighted_string;
}

// Per-column metadata: output grouping + tensor encoding.
//
// outputFormat and featureIds control how multiple features within a single
// input column are combined in the output. The encoding union describes
// how each feature's values are encoded.
struct ColumnMetadata {
  // How multiple features in a single input column are combined.
  //   SINGLE: the input is a single feature, returned as-is.
  //   COMBINED: all features packed into a single tensor.
  //   DICT: each feature becomes its own entry in a DictTensor.
  //   LIST: each feature becomes its own entry in a list.
  1: FeatureOutputFormat outputFormat = FeatureOutputFormat.SINGLE;

  // How the feature's values are encoded.
  2: FeatureValueEncoding encoding;

  // Feature selection/ordering for multi-feature inputs, listing the output
  // features in output order: the feature at list index i is emitted at
  // position i. Ids absent from the input produce empty output; input features
  // absent from this list are dropped.
  //
  // Where the input's own feature ids come from depends on the input type:
  //   ROW: each child's name is its feature id -- parsed as an integer, or
  //        looked up in featureNameToId below when set.
  //   MAP: each entry's integer key is its feature id.
  //   OPAQUE: the payload is self-describing, so this list is the only source
  //        of ids and is required.
  3: optional list<i64> featureIds;

  // Maps a ROW child name to its integer feature id, for inputs whose child
  // names are not integer feature-id strings but descriptors of the form
  // "ENTITY_FEATURE ENTITY_TYPE(...) KEY(...) TRAIT(...)".
  //
  // This only resolves a child's *identity*, and composes with featureIds: a
  // child name is first resolved to a feature id through this map, and that id
  // is then matched against featureIds to find the child's output position.
  //
  // Names absent from the map fall back to parsing the child name as an
  // integer, so a column whose children are already integer-named is
  // unaffected. Applies only at the top-level column; nested valueEncodings
  // never carry it.
  @cpp.Type{template = "folly::F14FastMap"}
  4: optional map<string, i64> featureNameToId;
}

// Top-level structure mapping column names to their encoding metadata.
//
// Column names are matched against the field names of the RowVector
// provided as input for the encoder.
struct TensorEncodingMetadata {
  1: map<string, ColumnMetadata> columns;
}
