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

#include "a11/encoder/MetadataToString.h"

#include <fmt/format.h>

namespace facebook::a11 {
namespace {

std::string toString(encoder::DenseFeatureType type) {
  switch (type) {
    case encoder::DenseFeatureType::SCALAR:
      return "SCALAR";
    case encoder::DenseFeatureType::EMBEDDING:
      return "EMBEDDING";
    case encoder::DenseFeatureType::WEIGHTED:
      return "WEIGHTED";
  }
  return fmt::format("UNKNOWN({})", static_cast<int>(type));
}

std::string toString(encoder::FeatureOutputFormat fmt) {
  switch (fmt) {
    case encoder::FeatureOutputFormat::DICT:
      return "DICT";
    case encoder::FeatureOutputFormat::LIST:
      return "LIST";
    case encoder::FeatureOutputFormat::SINGLE:
      return "SINGLE";
    case encoder::FeatureOutputFormat::COMBINED:
      return "COMBINED";
  }
  return fmt::format("UNKNOWN({})", static_cast<int>(fmt));
}

std::string toString(encoder::NullHandling nh) {
  switch (nh) {
    case encoder::NullHandling::ADD_MASK:
      return "ADD_MASK";
    case encoder::NullHandling::NO_MASK:
      return "NO_MASK";
    case encoder::NullHandling::SKIP:
      return "SKIP";
  }
  return fmt::format("UNKNOWN({})", static_cast<int>(nh));
}

std::string toStringImpl(const encoder::DenseFeatureMetadata& m) {
  std::string result = "DenseFeatureMetadata{";
  if (*m.featureType() != encoder::DenseFeatureType::SCALAR) {
    result += fmt::format("featureType={}, ", toString(*m.featureType()));
  }
  result += fmt::format(
      "isColumnMajor={}, nullHandling={}",
      *m.isColumnMajor() ? "true" : "false",
      toString(*m.nullHandling()));
  if (m.valueType().has_value()) {
    result += fmt::format(
        ", valueType={}", ::facebook::a11::toString(*m.valueType()));
  }
  result += "}";
  return result;
}

std::string toStringImpl(const encoder::FeatureValueEncoding& enc);
std::string toStringImpl(const encoder::FeatureGroupMetadata& m);

std::string toStringImpl(const encoder::JaggedFeatureMetadata& m) {
  std::string result = "JaggedFeatureMetadata{";
  if (m.valueEncoding().has_value()) {
    result += "valueEncoding=" + toStringImpl(*m.valueEncoding());
  }
  if (*m.indexType() == encoder::KjtIndexType::SCHEMA) {
    result += m.valueEncoding().has_value() ? ", " : "";
    result += "indexType=SCHEMA";
  }
  result += "}";
  return result;
}

std::string toStringImpl(const encoder::GenericNonTensorMetadata& /*m*/) {
  return "GenericNonTensorMetadata{}";
}

std::string toStringImpl(const encoder::PassthroughMetadata& /*m*/) {
  return "PassthroughMetadata{}";
}

std::string toStringImpl(const encoder::BitmaskFeatureMetadata& /*m*/) {
  return "BitmaskFeatureMetadata{}";
}

std::string toStringImpl(const encoder::WeightedStringFeatureMetadata& /*m*/) {
  return "WeightedStringFeatureMetadata{}";
}

std::string toStringImpl(const encoder::FeatureValueEncoding& enc) {
  if (enc.dense()) {
    return toStringImpl(*enc.dense());
  } else if (enc.jagged()) {
    return toStringImpl(*enc.jagged());
  } else if (enc.group()) {
    return toStringImpl(*enc.group());
  } else if (enc.generic_non_tensor()) {
    return toStringImpl(*enc.generic_non_tensor());
  } else if (enc.passthrough()) {
    return toStringImpl(*enc.passthrough());
  } else if (enc.bitmask()) {
    return toStringImpl(*enc.bitmask());
  } else if (enc.weighted_string()) {
    return toStringImpl(*enc.weighted_string());
  }
  return "<empty>";
}

// Forward-declare because FeatureGroupElementMetadata recurses into
// ColumnMetadata.
std::string toStringImpl(const encoder::ColumnMetadata& metadata);

std::string toStringImpl(const encoder::FeatureGroupMetadata& m) {
  std::string result = "FeatureGroupMetadata{features=[";
  for (size_t i = 0; i < m.features()->size(); ++i) {
    if (i > 0) {
      result += ", ";
    }
    const auto& elem = (*m.features())[i];
    result += fmt::format(
        "{{featureId={}, metadata={}}}",
        *elem.featureId(),
        toStringImpl(*elem.metadata()));
  }
  result += "]}";
  return result;
}

std::string toStringImpl(const encoder::ColumnMetadata& metadata) {
  std::string result = "ColumnMetadata{";

  if (*metadata.outputFormat() != encoder::FeatureOutputFormat::SINGLE) {
    result +=
        fmt::format("outputFormat={}, ", toString(*metadata.outputFormat()));
  }
  if (metadata.featureIds().has_value()) {
    result += "featureIds=[";
    for (size_t i = 0; i < metadata.featureIds()->size(); ++i) {
      if (i > 0) {
        result += ", ";
      }
      result += std::to_string((*metadata.featureIds())[i]);
    }
    result += "], ";
  }

  result += "encoding=" + toStringImpl(*metadata.encoding());

  result += "}";
  return result;
}

} // namespace

std::string toString(const encoder::ColumnMetadata& metadata) {
  return toStringImpl(metadata);
}

std::string toString(const encoder::ColumnMetadata* metadata) {
  if (!metadata) {
    return "null";
  }
  return toStringImpl(*metadata);
}

std::string toString(const encoder::DenseFeatureMetadata& metadata) {
  return toStringImpl(metadata);
}

std::string toString(const encoder::JaggedFeatureMetadata& metadata) {
  return toStringImpl(metadata);
}

std::string toString(const encoder::FeatureValueEncoding& encoding) {
  return toStringImpl(encoding);
}

std::string toString(const encoder::FeatureGroupMetadata& metadata) {
  return toStringImpl(metadata);
}

std::string toString(const encoder::GenericNonTensorMetadata& metadata) {
  return toStringImpl(metadata);
}

std::string toString(const encoder::PassthroughMetadata& metadata) {
  return toStringImpl(metadata);
}

std::string toString(encoder::TensorDtype dtype) {
  switch (dtype) {
    case encoder::TensorDtype::FLOAT32:
      return "FLOAT32";
    case encoder::TensorDtype::FLOAT64:
      return "FLOAT64";
  }
  return fmt::format("UNKNOWN({})", static_cast<int>(dtype));
}

} // namespace facebook::a11
