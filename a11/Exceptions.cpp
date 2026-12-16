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

#include "a11/Exceptions.h"

#include <folly/debugging/symbolizer/StackTrace.h>
#include <folly/debugging/symbolizer/SymbolizePrinter.h>
#include <folly/debugging/symbolizer/Symbolizer.h>

namespace facebook::a11::detail {

std::string getBacktraceForError() {
  constexpr size_t kMaxFrames = 64;
  folly::symbolizer::FrameArray<kMaxFrames> frames;
  if (!folly::symbolizer::getStackTrace(frames)) {
    return "(stack trace unavailable)";
  }

  folly::symbolizer::Symbolizer symbolizer(
      folly::symbolizer::LocationInfoMode::FULL);
  symbolizer.symbolize(frames);

  folly::symbolizer::StringSymbolizePrinter printer;
  // Print the full trace (no skip).  Internal a11 frames at the top
  // (getBacktraceForError, a11CheckFail) clearly mark the throw site;
  // user frames follow.  Avoids relying on a brittle hard-coded skip
  // count that depends on whether the inline `a11CheckFail` is folded.
  printer.println(frames);
  return printer.str();
}

} // namespace facebook::a11::detail
