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

#include "a11/encoder/DenseEncoder.h"

#include <fmt/format.h>

#include <string_view>

#include <folly/Conv.h>

#include "a11/Casts.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/encoder/DensePopulate.h"
#include "a11/encoder/Dispatch.h"
#include "a11/encoder/EmbeddingEncoder.h"
#include "a11/encoder/FeatureBinding.h"
#include "a11/encoder/SourceViewAdapter.h"
#include "a11/encoder/TensorEncoder.h"

namespace facebook::a11::detail {
namespace {

// Validates that a caller-provided output buffer is contiguous. The dense
// "Into" encoders write through raw data pointers and narrowed views that
// assume the original buffer has contiguous, standard strides; a
// non-contiguous output buffer would corrupt memory or scatter writes to the
// wrong locations.
void checkContiguousOutput(
    const at::Tensor& data,
    const at::Tensor* mask,
    std::string_view caller) {
  A11_CHECK(
      data.is_contiguous(),
      "{}: output data tensor must be contiguous",
      caller);
  if (mask != nullptr) {
    A11_CHECK(
        mask->is_contiguous(),
        "{}: output mask tensor must be contiguous",
        caller);
  }
}

// Core map-encoding worker shared by both encodeDenseMapInto overloads. The
// single-range overload narrows the output buffer (producing a legitimately
// non-contiguous view for column-major layouts) before delegating here, so the
// contiguity check runs on the original buffer in the public overloads, never
// on this worker's already-narrowed input.
void encodeDenseMapIntoImpl(
    const MapInputStream& mapInputStream,
    const FeatureKeyIndex& featureIdToIdx,
    const encoder::DenseFeatureMetadata& metadata,
    at::Tensor& data,
    at::Tensor* mask,
    std::span<const VectorRange> inputRanges,
    uint32_t batchDimension);

// Forward-declare: encodeDenseSingleRow delegates to encodeDenseCombined.
TensorPtr encodeDenseCombined(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& metadata,
    const FeatureSelection& featureIds,
    VectorRange range);

TensorPtr encodeDenseSingleRow(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& metadata,
    const FeatureSelection& featureIds,
    VectorRange range) {
  const auto& rowType = vector->type()->asRow();

  const auto numFeatures =
      featureIds.hasIds() ? featureIds.ids().size() : rowType.size();
  A11_CHECK(
      numFeatures == 1,
      "Dense SINGLE encoding requires exactly 1 feature, got {} ({})",
      numFeatures,
      featureIds.hasIds() ? "from featureIds" : "from ROW children");

  auto result = encodeDenseCombined(vector, metadata, featureIds, range);

  // The single feature's dimension: 1 in an [N, 1] row-major layout, 0 in a
  // [1, N] column-major one.
  const int64_t featureDim = *metadata.isColumnMajor() ? 0 : 1;
  if (auto* dense = try_as<DenseMaskedTensor>(result.get())) {
    return std::make_shared<DenseMaskedTensor>(
        dense->tensor().squeeze(featureDim),
        dense->mask().squeeze(featureDim),
        0);
  }
  auto* noMask = as<const DenseTensor>(result.get());
  return std::make_shared<DenseTensor>(noMask->tensor().squeeze(featureDim), 0);
}

TensorPtr encodeDenseDictRow(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& metadata,
    const FeatureSelection& featureIds,
    VectorRange range) {
  // Reached for ROW and MAP alike (see encodeDenseDict).
  auto resolved = featureIds.resolveFeatureIds(*vector->type());

  auto columnMajorMeta = metadata;
  columnMajorMeta.isColumnMajor() = true;
  auto combinedResult =
      encodeDenseCombined(vector, columnMajorMeta, featureIds, range);

  auto numFeatures = static_cast<int64_t>(resolved.childIndices.size());
  std::vector<std::pair<int64_t, TensorPtr>> entries;
  entries.reserve(resolved.childIndices.size());

  if (auto* dense = try_as<DenseMaskedTensor>(combinedResult.get())) {
    for (int64_t i = 0; i < numFeatures; ++i) {
      entries.emplace_back(
          resolved.featureIds[i],
          std::make_shared<DenseMaskedTensor>(
              dense->tensor().select(0, i), dense->mask().select(0, i), 0));
    }
  } else {
    auto* noMask = as<const DenseTensor>(combinedResult.get());
    for (int64_t i = 0; i < numFeatures; ++i) {
      entries.emplace_back(
          resolved.featureIds[i],
          std::make_shared<DenseTensor>(noMask->tensor().select(0, i), 0));
    }
  }

  return std::make_shared<DictTensor<int64_t>>(
      std::move(entries), static_cast<int64_t>(range.size));
}

TensorPtr encodeDenseDict(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& metadata,
    const FeatureSelection& featureIds,
    VectorRange range) {
  switch (vector->typeKind()) {
    case velox::TypeKind::ROW:
    case velox::TypeKind::MAP:
      return encodeDenseDictRow(vector, metadata, featureIds, range);
    default:
      A11_FAIL(
          "Dense DICT encoding requires ROW or MAP input, got: {}",
          vector->type()->toString());
  }
}

TensorPtr encodeDenseCombined(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& metadata,
    const FeatureSelection& featureIds,
    VectorRange range) {
  switch (vector->typeKind()) {
    case velox::TypeKind::ROW: {
      const auto& rowType = vector->type()->asRow();
      for (velox::column_index_t i = 0; i < rowType.size(); ++i) {
        if (!rowType.childAt(i)->isPrimitiveType()) {
          A11_NYI(
              "Dense encoding for ROW with non-primitive child type. "
              "Child '{}' at index {} has type {}",
              rowType.nameOf(i),
              i,
              rowType.childAt(i)->toString());
        }
      }
      break;
    }
    case velox::TypeKind::MAP:
      break;
    default:
      A11_CHECK(
          vector->type()->isPrimitiveType(),
          "Unsupported Velox type for dense encoding: {}",
          vector->type()->toString());
      break;
  }

  auto layout = getDenseTensorLayout(vector->type(), metadata, featureIds);
  auto dims = layout.shape(static_cast<int64_t>(range.size));

  // The primitive and ROW paths write every position of the range they are
  // handed (see the initialization contract in DensePopulate.h), so the
  // zero-fill would be redundant. The MAP path still skips missing keys and
  // null positions, so it keeps at::zeros. This is safe here because the
  // allocation covers exactly `range.size` rows and encodeDenseInto() is
  // called once for all of them -- a caller that fills a larger buffer
  // incrementally (RebatchEncoder) cannot make the same substitution.
  const bool writesEveryPosition =
      layout.isPrimitive || vector->typeKind() == velox::TypeKind::ROW;

  auto dataTensor = writesEveryPosition
      ? at::empty(dims, at::TensorOptions().dtype(layout.scalarType))
      : at::zeros(dims, layout.scalarType);
  at::Tensor maskTensor;
  at::Tensor* maskPtr = nullptr;

  if (layout.hasMask) {
    maskTensor = writesEveryPosition ? at::empty(dims, at::kBool)
                                     : at::zeros(dims, at::kBool);
    maskPtr = &maskTensor;
  }

  // NOLINTNEXTLINE(facebook-hte-NullableDereference)
  encodeDenseInto(
      vector,
      metadata,
      featureIds,
      dataTensor,
      maskPtr,
      range.offset,
      range.size,
      0,
      layout.batchDimension);

  if (maskPtr) {
    return std::make_shared<DenseMaskedTensor>(
        std::move(dataTensor), std::move(maskTensor), layout.batchDimension);
  }
  return std::make_shared<DenseTensor>(
      std::move(dataTensor), layout.batchDimension);
}

TensorPtr encodeDenseScalar(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& metadata,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range) {
  switch (outputFormat) {
    case encoder::FeatureOutputFormat::SINGLE:
      if (vector->typeKind() == velox::TypeKind::ROW) {
        return encodeDenseSingleRow(vector, metadata, featureIds, range);
      }
      if (vector->typeKind() == velox::TypeKind::MAP) {
        auto dict = encodeDenseDict(vector, metadata, featureIds, range);
        return unwrapSingleFeature(dict, "Dense SINGLE MAP");
      }
      [[fallthrough]];
    case encoder::FeatureOutputFormat::COMBINED:
      return encodeDenseCombined(vector, metadata, featureIds, range);
    case encoder::FeatureOutputFormat::DICT:
      return encodeDenseDict(vector, metadata, featureIds, range);
    case encoder::FeatureOutputFormat::LIST:
      A11_NYI("Dense encoding with LIST format is not supported");
  }
}

// Writes the value each output row of `rows` holds to that row of `dst`: the
// one placement encodeDensePrimitive and encodeDensePrimitiveInto share.
template <typename T>
void copyRows(
    SourceView<T> source,
    T* dst,
    bool* maskDst,
    const RowRangesView& rows) {
  if (!rows.outputRowIds.has_value()) {
    // Implicit rows: the ranges laid end to end.
    copyRunsContiguous<T>(source, dst, maskDst, rows.ranges);
  } else {
    // Explicit rows: each entry fills the slot of its output row, which the
    // kernel requires but does not check; rows no entry names are padded.
    rows.checkOneEntryPerRow();
    const auto outputRowIds = *rows.outputRowIds;
    copyRunsPadded<T>(
        source,
        dst,
        maskDst,
        /*width=*/1,
        rows.numRows,
        rows.ranges,
        [outputRowIds](int64_t entry) { return outputRowIds[entry]; });
  }
}

} // namespace

TensorPtr encodeDensePrimitive(
    encoder::NullHandling nullHandling,
    velox::DecodedVector& decoded,
    const RowRangesView& rows,
    InputStream* inputStream) {
  // Every value keeps its slot. Compacting nulls away is the jagged path's job
  // (encodeJaggedArray), since it changes the boundaries along with the values.
  A11_CHECK_NE(
      fmt::underlying(nullHandling),
      fmt::underlying(encoder::NullHandling::SKIP),
      "Dense primitive encoding keeps a slot per value; SKIP is not supported");

  const std::vector<int64_t> shape{rows.numRows};

  // The element type is read off the values, which must be primitive; anything
  // else would fail there as a bare type-kind number.
  A11_CHECK(
      decoded.base()->type()->isPrimitiveType(),
      "Dense primitive encoding needs primitive values, got {}",
      decoded.base()->type()->toString());

  // copyRows writes every output row, so the tensors need no initialization.
  const auto scalarType = toScalarType(decoded.base()->typeKind());
  auto dataTensor = at::empty(shape, at::TensorOptions().dtype(scalarType));
  const bool addMask = nullHandling == encoder::NullHandling::ADD_MASK;
  at::Tensor mask;
  if (addMask) {
    mask = at::empty(shape, at::kBool);
  }

  // Build the view only as far as the rows reach, unless a stream reuses one.
  const auto end = extentOf(rows.ranges).end;
  A11_CHECK_LE(
      end, decoded.size(), "Dense primitive ranges reach past the input");
  if (rows.numRows != 0) {
    SourceArena arena;
    A11_DISPATCH_ALL_TYPES(scalarType, "encodeDensePrimitive", [&]() {
      const auto build = [&](vector_size_t end, SourceArena& viewArena) {
        return sourceViewFromDecoded<scalar_t>(decoded, end, viewArena);
      };
      copyRows<scalar_t>(
          inputStream == nullptr
              ? build(end, arena)
              : inputStream->getView<scalar_t>([&](SourceArena& streamArena) {
                  return build(decoded.size(), streamArena);
                }),
          dataTensor.data_ptr<scalar_t>(),
          addMask ? mask.data_ptr<bool>() : nullptr,
          rows);
    });
  }

  if (addMask) {
    return std::make_shared<DenseMaskedTensor>(
        std::move(dataTensor), std::move(mask), 0);
  }
  return std::make_shared<DenseTensor>(std::move(dataTensor), 0);
}

TensorPtr encodeDense(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& metadata,
    encoder::FeatureOutputFormat outputFormat,
    const FeatureSelection& featureIds,
    VectorRange range) {
  switch (*metadata.featureType()) {
    case encoder::DenseFeatureType::SCALAR:
      return encodeDenseScalar(
          vector, metadata, outputFormat, featureIds, range);
    case encoder::DenseFeatureType::EMBEDDING:
      return encodeDenseEmbedding(
          vector, metadata, outputFormat, featureIds, range);
    case encoder::DenseFeatureType::WEIGHTED:
      A11_FAIL(
          "WEIGHTED DenseFeatureType is only valid as a jagged valueEncoding, "
          "not as a top-level dense column encoding");
  }
}

void encodeDensePrimitiveInto(
    InputStream& inputStream,
    at::Tensor& data,
    at::Tensor* mask,
    const RowRangesView& rows,
    int64_t outOffset) {
  checkContiguousOutput(data, mask, "encodeDensePrimitiveInto");
  if (rows.numRows == 0) {
    return;
  }

  bool* maskDst = mask ? mask->data_ptr<bool>() + outOffset : nullptr;
  A11_DISPATCH_ALL_TYPES(data.scalar_type(), "encodeDensePrimitiveInto", [&]() {
    copyRows<scalar_t>(
        inputStream.getView<scalar_t>(),
        data.data_ptr<scalar_t>() + outOffset,
        maskDst,
        rows);
  });
}

void encodeDenseRowChildInto(
    RowInputStream& row,
    velox::column_index_t childIdx,
    VectorRange range,
    at::Tensor& data,
    at::Tensor* mask,
    int64_t outOffset) {
  checkContiguousOutput(data, mask, "encodeDenseRowChildInto");
  if (range.size == 0) {
    return;
  }

  bool* maskDst = mask ? mask->data_ptr<bool>() + outOffset : nullptr;
  A11_DISPATCH_ALL_TYPES(data.scalar_type(), "encodeDenseRowChildInto", [&]() {
    copyRows<scalar_t>(
        row.getChildView<scalar_t>(childIdx, range),
        data.data_ptr<scalar_t>() + outOffset,
        maskDst,
        RowRangesView::implicitOutputRows({&range, 1}));
  });
}

void encodeDenseRowInto(
    RowFeatureBinding& binding,
    const encoder::DenseFeatureMetadata& metadata,
    at::Tensor& data,
    at::Tensor* mask,
    VectorRange inputRange,
    int64_t outputOffset,
    uint32_t batchDimension) {
  checkContiguousOutput(data, mask, "encodeDenseRowInto");

  // A zero-row slice writes nothing, and its tensor may have no data to offset.
  if (inputRange.size == 0) {
    return;
  }

  bool columnMajor = *metadata.isColumnMajor();

  auto dataSlice = data.narrow(
      batchDimension, outputOffset, static_cast<int64_t>(inputRange.size));
  at::Tensor maskSlice;
  at::Tensor* maskSlicePtr = nullptr;
  if (mask) {
    maskSlice = mask->narrow(
        batchDimension, outputOffset, static_cast<int64_t>(inputRange.size));
    maskSlicePtr = &maskSlice;
  }

  // Read as the output's element type: a feature of another type fails when
  // its view is built, so it is never reinterpreted.
  binding.beginSlice(inputRange);
  const auto scalarType = data.scalar_type();

  // Column-major: each feature into its contiguous column.
  if (columnMajor) {
    A11_DISPATCH_ALL_TYPES(
        scalarType, "populateDenseFromRowColumnMajor", [&]() {
          populateDenseFromRowColumnMajor<scalar_t>(
              binding, dataSlice, maskSlicePtr, inputRange);
        });
    return;
  }

  // Row-major: each feature into its column, strided across the rows.
  A11_DISPATCH_ALL_TYPES(scalarType, "populateDenseFromRow", [&]() {
    populateDenseFromRow<scalar_t>(
        binding, dataSlice, maskSlicePtr, inputRange);
  });
}

void encodeDenseMapInto(
    MapFeatureBinding& binding,
    const encoder::DenseFeatureMetadata& metadata,
    at::Tensor& data,
    at::Tensor* mask,
    VectorRange inputRange,
    int64_t outputOffset,
    uint32_t batchDimension) {
  checkContiguousOutput(data, mask, "encodeDenseMapInto");
  binding.beginSlice(inputRange);
  auto dataSlice = data.narrow(
      batchDimension, outputOffset, static_cast<int64_t>(inputRange.size));
  at::Tensor maskSlice;
  at::Tensor* maskSlicePtr = nullptr;
  if (mask) {
    maskSlice = mask->narrow(
        batchDimension, outputOffset, static_cast<int64_t>(inputRange.size));
    maskSlicePtr = &maskSlice;
  }
  // NOLINTNEXTLINE(facebook-hte-NullableDereference)
  encodeDenseMapIntoImpl(
      binding.getInputStream(),
      binding.featureIndexByKey(),
      metadata,
      dataSlice,
      maskSlicePtr,
      std::span<const VectorRange>{&inputRange, 1},
      batchDimension);
}

namespace {
void encodeDenseMapIntoImpl(
    const MapInputStream& mapInputStream,
    const FeatureKeyIndex& featureIdToIdx,
    const encoder::DenseFeatureMetadata& metadata,
    at::Tensor& data,
    at::Tensor* mask,
    std::span<const VectorRange> inputRanges,
    uint32_t batchDimension) {
  if (featureIdToIdx.empty()) {
    return;
  }

  const auto& decoded = mapInputStream.decoded();
  const auto* mapVector = decoded.base()->asChecked<velox::MapVector>();
  bool columnMajor = *metadata.isColumnMajor();
  auto scalarType = toScalarType(mapVector->mapValues()->typeKind());
  auto keyKind = mapVector->mapKeys()->typeKind();
  bool identity = decoded.isIdentityMapping();

  auto dispatchRange = [&](auto keyTag) {
    using TKey = typename decltype(keyTag)::type;
    A11_DISPATCH_ALL_TYPES(scalarType, "populateDenseFromMap", [&]() {
      int64_t outputOffset = 0;
      for (const auto& range : inputRanges) {
        auto dataSlice = data.narrow(
            batchDimension, outputOffset, static_cast<int64_t>(range.size));
        at::Tensor maskSlice;
        at::Tensor* maskSlicePtr = nullptr;
        if (mask) {
          maskSlice = mask->narrow(
              batchDimension, outputOffset, static_cast<int64_t>(range.size));
          maskSlicePtr = &maskSlice;
        }
        if (identity) {
          populateDenseFromMap<TKey, scalar_t, true>(
              mapInputStream,
              featureIdToIdx,
              dataSlice,
              maskSlicePtr,
              columnMajor,
              range);
        } else {
          populateDenseFromMap<TKey, scalar_t, false>(
              mapInputStream,
              featureIdToIdx,
              dataSlice,
              maskSlicePtr,
              columnMajor,
              range);
        }
        outputOffset += range.size;
      }
    });
  };

  switch (keyKind) {
    case velox::TypeKind::INTEGER:
      dispatchRange(std::type_identity<int32_t>{});
      break;
    case velox::TypeKind::BIGINT:
      dispatchRange(std::type_identity<int64_t>{});
      break;
    default:
      A11_FAIL(
          "encodeDenseMapInto: unsupported map key type: {}",
          static_cast<int>(keyKind));
  }
}
} // namespace

void encodeDenseMapInto(
    const MapInputStream& mapInputStream,
    const encoder::DenseFeatureMetadata& metadata,
    const FeatureSelection& featureIds,
    at::Tensor& data,
    at::Tensor* mask,
    std::span<const VectorRange> inputRanges,
    uint32_t batchDimension) {
  checkContiguousOutput(data, mask, "encodeDenseMapInto");
  A11_CHECK(featureIds.hasIds(), "encodeDenseMapInto requires featureIds");
  encodeDenseMapIntoImpl(
      mapInputStream,
      FeatureKeyIndex(featureIds.ids()),
      metadata,
      data,
      mask,
      inputRanges,
      batchDimension);
}

DenseTensorLayout getDenseTensorLayout(
    const velox::TypePtr& type,
    const encoder::DenseFeatureMetadata& dense,
    const FeatureSelection& featureIds) {
  checkNoValueType(dense, "dense SCALAR encoding");
  return {
      denseScalarType(type),
      *dense.isColumnMajor() ? 1u : 0u,
      denseNumFeatures(type, featureIds),
      *dense.nullHandling() == encoder::NullHandling::ADD_MASK,
      type->isPrimitiveType(),
  };
}

void encodeDenseInto(
    const velox::VectorPtr& vector,
    const encoder::DenseFeatureMetadata& dense,
    const FeatureSelection& featureIds,
    at::Tensor& data,
    at::Tensor* mask,
    velox::vector_size_t inputOffset,
    velox::vector_size_t inputLength,
    int64_t outputOffset,
    uint32_t batchDimension) {
  checkNoValueType(dense, "dense SCALAR encoding");
  VectorRange inputRange{inputOffset, inputLength};
  switch (vector->typeKind()) {
    case velox::TypeKind::ROW: {
      auto binding =
          bindDenseFeatures(velox::asRowType(vector->type()), featureIds);
      binding.beginInput(*vector);
      encodeDenseRowInto(
          binding, dense, data, mask, inputRange, outputOffset, batchDimension);
      break;
    }
    case velox::TypeKind::MAP: {
      auto binding = bindDenseFeatures(vector->type()->asMap(), featureIds);
      binding.beginInput(*vector);
      encodeDenseMapInto(
          binding, dense, data, mask, inputRange, outputOffset, batchDimension);
      break;
    }
    default: {
      InputStream inputStream;
      inputStream.reset(vector.get());
      encodeDensePrimitiveInto(
          inputStream,
          data,
          mask,
          RowRangesView::implicitOutputRows({&inputRange, 1}),
          outputOffset);
      break;
    }
  }
}

} // namespace facebook::a11::detail
