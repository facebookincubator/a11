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

#include "a11/TensorSerialization.h"

#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "a11/DedupTensor.h"
#include "a11/DenseTensor.h"
#include "a11/DictTensor.h"
#include "a11/GenericNonTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/ListTensor.h"
#include "a11/StartEndOffsetTensor.h"

namespace facebook::a11 {
namespace {

// Wire tuples are append-only, so a reader takes the fields it knows and
// ignores any trailing ones a newer writer added. An appended field must be one
// an old reader can skip and stay correct.
template <typename TElements>
void requireMinArity(
    const TElements& elements,
    size_t expected,
    std::string_view tag) {
  A11_CHECK_GE(
      elements.size(),
      expected,
      "{} wire tuple must have at least {} elements",
      tag,
      expected);
}

JaggedRepr parseJaggedRepr(const c10::IValue& value) {
  A11_CHECK(value.isInt(), "JAGGED repr must be an integer");
  return jaggedReprFromCode(value.toInt());
}

uint32_t parseBatchDimension(const c10::IValue& value, std::string_view tag) {
  A11_CHECK(value.isInt(), "{} batch dimension must be an integer", tag);
  const auto dimension = value.toInt();
  A11_CHECK_GE(dimension, 0, "{} batch dimension must be nonnegative", tag);
  A11_CHECK_LE(
      dimension,
      std::numeric_limits<uint32_t>::max(),
      "{} batch dimension is too large",
      tag);
  return static_cast<uint32_t>(dimension);
}

TensorPtr tensorFromIValueImpl(const c10::IValue& ivalue) {
  A11_CHECK(ivalue.isTuple(), "Tensor wire value must be a tuple");
  const auto& elements = ivalue.toTupleRef().elements();
  A11_CHECK(!elements.empty(), "Tensor wire tuple must not be empty");
  A11_CHECK(elements[0].isString(), "Tensor wire tag must be a string");
  const auto& tag = elements[0].toStringRef();

  if (tag == kDenseMaskedTag) {
    requireMinArity(elements, 4, tag);
    A11_CHECK(elements[1].isTensor(), "DENSE_MASKED values must be a tensor");
    A11_CHECK(elements[2].isTensor(), "DENSE_MASKED mask must be a tensor");
    return std::make_shared<DenseMaskedTensor>(
        elements[1].toTensor(),
        elements[2].toTensor(),
        parseBatchDimension(elements[3], tag));
  }

  if (tag == kDenseTag) {
    requireMinArity(elements, 3, tag);
    A11_CHECK(elements[1].isTensor(), "DENSE values must be a tensor");
    return std::make_shared<DenseTensor>(
        elements[1].toTensor(), parseBatchDimension(elements[2], tag));
  }

  if (tag == kStartEndOffsetTag) {
    requireMinArity(elements, 2, tag);
    A11_CHECK(
        elements[1].isTensor(), "START_END_OFFSET values must be a tensor");
    return std::make_shared<StartEndOffsetTensor>(elements[1].toTensor());
  }

  if (tag == kDenseWeightedTag) {
    requireMinArity(elements, 4, tag);
    A11_CHECK(elements[1].isTensor(), "DENSE_WEIGHTED values must be a tensor");
    A11_CHECK(
        elements[2].isTensor(), "DENSE_WEIGHTED weights must be a tensor");
    return std::make_shared<DenseWeightedTensor>(
        elements[1].toTensor(),
        elements[2].toTensor(),
        parseBatchDimension(elements[3], tag));
  }

  if (tag == kDedupTag) {
    requireMinArity(elements, 3, tag);
    A11_CHECK(elements[2].isTensor(), "DEDUP indices must be a tensor");
    auto values = tensorFromIValueImpl(elements[1]);
    return std::make_shared<DedupTensor>(
        std::move(values), elements[2].toTensor());
  }

  if (tag == kJaggedTag) {
    // The trailing repr element postdates the 3-element form, and writers and
    // readers may run different versions, so a 3-element
    // tuple from an older writer must still parse.  Absent the field the
    // writer predates JaggedRepr and can only have emitted cumulative offsets.
    requireMinArity(elements, 3, tag);
    A11_CHECK(elements[2].isTensor(), "JAGGED boundaries must be a tensor");
    auto values = tensorFromIValueImpl(elements[1]);
    return std::make_shared<JaggedTensor>(
        std::move(values),
        elements[2].toTensor(),
        elements.size() >= 4 ? parseJaggedRepr(elements[3])
                             : JaggedRepr::Offsets);
  }

  if (tag == kDictTag) {
    // Revision 1 omitted the batch size; revision 2 inserted it at [2], which
    // shifts everything after it. Predates the append-only rule, so it needs
    // the offset; new fields must go on the end instead.
    requireMinArity(elements, 4, tag);
    const size_t batchSizeOffset = elements.size() >= 5 ? 1 : 0;

    A11_CHECK(elements[1].isString(), "DICT key type must be a string");
    std::optional<int64_t> batchSize;
    if (batchSizeOffset != 0) {
      A11_CHECK(elements[2].isInt(), "DICT batch size must be an integer");
      batchSize = elements[2].toInt();
      A11_CHECK_GE(*batchSize, 0, "DICT batch size must be nonnegative");
    }
    const auto& keysValue = elements[2 + batchSizeOffset];
    const auto& childrenValue = elements[3 + batchSizeOffset];

    A11_CHECK(childrenValue.isList(), "DICT children must be a list");
    auto childIValues = childrenValue.toList();
    const auto& keyType = elements[1].toStringRef();

    if (keyType == KeyTypeTag<int64_t>::value) {
      A11_CHECK(keysValue.isIntList(), "INT64 DICT keys must be integers");
      auto keys = keysValue.toIntList();
      A11_CHECK_EQ(
          keys.size(),
          childIValues.size(),
          "DICT key and child counts must match");
      std::vector<std::pair<int64_t, TensorPtr>> entries;
      entries.reserve(keys.size());
      for (size_t i = 0; i < static_cast<size_t>(keys.size()); ++i) {
        entries.emplace_back(
            keys[i], tensorFromIValueImpl(childIValues.get(i)));
      }
      return std::make_shared<DictTensor<int64_t>>(
          std::move(entries), batchSize);
    }

    if (keyType == KeyTypeTag<std::string>::value) {
      A11_CHECK(keysValue.isList(), "STRING DICT keys must be a list");
      auto keys = keysValue.toListRef();
      A11_CHECK_EQ(
          keys.size(),
          childIValues.size(),
          "DICT key and child counts must match");
      std::vector<std::pair<std::string, TensorPtr>> entries;
      entries.reserve(keys.size());
      for (size_t i = 0; i < keys.size(); ++i) {
        A11_CHECK(keys[i].isString(), "STRING DICT key must be a string");
        entries.emplace_back(
            keys[i].toStringRef(), tensorFromIValueImpl(childIValues.get(i)));
      }
      return std::make_shared<DictTensor<std::string>>(
          std::move(entries), batchSize);
    }

    A11_FAIL("Unknown dict key type: {}", keyType);
  }

  if (tag == kKeyedJaggedTag) {
    requireMinArity(elements, 4, tag);
    A11_CHECK(elements[1].isList(), "KEYED_JAGGED keys must be a list");
    A11_CHECK(elements[2].isTensor(), "KEYED_JAGGED lengths must be a tensor");
    auto keys = elements[1].toListRef();
    std::vector<std::string> keyVec;
    keyVec.reserve(keys.size());
    for (const auto& key : keys) {
      A11_CHECK(key.isString(), "KEYED_JAGGED key must be a string");
      keyVec.push_back(key.toStringRef());
    }
    auto values = tensorFromIValueImpl(elements[3]);
    return std::make_shared<KeyedJaggedTensor>(
        std::move(keyVec), elements[2].toTensor(), std::move(values));
  }

  if (tag == kListTag) {
    requireMinArity(elements, 3, tag);
    A11_CHECK(elements[1].isInt(), "LIST batch size must be an integer");
    const auto batchSize = elements[1].toInt();
    A11_CHECK_GE(batchSize, 0, "LIST batch size must be nonnegative");
    A11_CHECK(elements[2].isList(), "LIST children must be a list");
    auto childIValues = elements[2].toList();
    std::vector<TensorPtr> listElements;
    listElements.reserve(childIValues.size());
    for (size_t i = 0; i < static_cast<size_t>(childIValues.size()); ++i) {
      listElements.push_back(tensorFromIValueImpl(childIValues.get(i)));
    }
    return std::make_shared<ListTensor>(std::move(listElements), batchSize);
  }

  if (tag == kGenericNonTensorTag) {
    requireMinArity(elements, 2, tag);
    A11_CHECK(elements[1].isList(), "GENERIC_NON_TENSOR values must be a list");
    auto childIValues = elements[1].toList();
    std::vector<c10::IValue> values;
    values.reserve(childIValues.size());
    for (size_t i = 0; i < static_cast<size_t>(childIValues.size()); ++i) {
      values.push_back(childIValues.get(i));
    }
    auto elementType = childIValues.elementType();
    return std::make_shared<GenericNonTensor>(
        std::move(values), std::move(elementType));
  }

  A11_FAIL("Unknown tensor tag: {}", tag);
}

} // namespace

TensorPtr tensorFromIValue(const c10::IValue& ivalue) {
  try {
    return tensorFromIValueImpl(ivalue);
  } catch (const Error&) {
    throw;
  } catch (const c10::Error& error) {
    A11_FAIL("Malformed tensor wire: {}", error.what());
  }
}

} // namespace facebook::a11
