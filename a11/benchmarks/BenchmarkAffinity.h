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

// NUMA-aware CPU pinning for multi-threaded benchmarks.
//
// A concurrency sweep only measures what it claims to if every worker owns a
// distinct physical core inside one NUMA domain. Two threads sharing an SMT
// pair split a single core's line-fill buffers, so they scale like one core;
// a thread on a remote node measures the interconnect instead of local DRAM.
// Both failures look like "memory bandwidth stopped scaling".
//
// Layering: run the binary under `numactl --cpunodebind=N --membind=N` for
// memory locality, then let this header place threads within the mask numactl
// handed us. The CPU set is read back from sched_getaffinity rather than
// hard-coded, so the two always agree.

#pragma once

#include <pthread.h>
#include <sched.h>
#include <algorithm>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <fmt/core.h>

#include "a11/Exceptions.h"

namespace facebook::a11::bench {

// Linux exposes at most this many nodes through sysfs; scanned once at startup.
constexpr int kMaxNumaNodes = 64;

inline std::string readSysfsLine(const std::string& path) {
  std::ifstream in(path);
  std::string line;
  std::getline(in, line);
  return line;
}

// Reads a sysfs file expected to hold a single integer. Missing or empty files
// would otherwise surface as an opaque std::invalid_argument from std::stoi.
inline int readSysfsInt(const std::string& path) {
  auto line = readSysfsLine(path);
  A11_CHECK(!line.empty(), fmt::format("cannot read topology from {}", path));
  return std::stoi(line);
}

// Parses a Linux cpulist ("0-19,40-59") into individual CPU ids.
inline std::vector<int> parseCpuList(const std::string& text) {
  std::vector<int> cpus;
  size_t pos = 0;
  while (pos < text.size()) {
    auto comma = text.find(',', pos);
    auto token = text.substr(pos, comma - pos);
    auto dash = token.find('-');
    if (dash == std::string::npos) {
      cpus.push_back(std::stoi(token));
    } else {
      auto lo = std::stoi(token.substr(0, dash));
      auto hi = std::stoi(token.substr(dash + 1));
      for (auto cpu = lo; cpu <= hi; ++cpu) {
        cpus.push_back(cpu);
      }
    }
    if (comma == std::string::npos) {
      break;
    }
    pos = comma + 1;
  }
  return cpus;
}

// CPU -> NUMA node, built once by walking /sys/devices/system/node/*/cpulist.
inline const std::map<int, int>& cpuToNumaNode() {
  static const auto& map = *new std::map<int, int>([] {
    std::map<int, int> built;
    for (int node = 0; node < kMaxNumaNodes; ++node) {
      auto list = readSysfsLine(
          fmt::format("/sys/devices/system/node/node{}/cpulist", node));
      if (list.empty()) {
        continue;
      }
      for (auto cpu : parseCpuList(list)) {
        built[cpu] = node;
      }
    }
    return built;
  }());
  return map;
}

// Identifies the physical core backing a CPU. core_id is only unique within a
// package, so pair it with the package id.
inline std::pair<int, int> physicalCoreOf(int cpu) {
  auto base = fmt::format("/sys/devices/system/cpu/cpu{}/topology", cpu);
  return {
      readSysfsInt(base + "/physical_package_id"),
      readSysfsInt(base + "/core_id")};
}

// CPUs this process may run on -- i.e. whatever `numactl --cpunodebind` left.
inline std::vector<int> allowedCpus() {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  A11_CHECK_EQ(sched_getaffinity(0, sizeof(mask), &mask), 0);
  std::vector<int> cpus;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &mask)) {
      cpus.push_back(cpu);
    }
  }
  return cpus;
}

struct PinningPlan {
  std::vector<int> cpus; // cpus[i] is the CPU for worker i
  int numaNode{-1};
  bool usesSmtSiblings{false};
};

// Picks 'count' CPUs from the affinity mask, one per physical core before any
// SMT sibling is reused, and fails if that selection would span NUMA nodes.
inline PinningPlan planPinning(size_t count) {
  A11_CHECK_GT(count, 0u);
  const auto allowed = allowedCpus();

  // Bucket CPUs by physical core, ascending, so bucket[0] holds every core's
  // first sibling, bucket[1] the second, and so on.
  std::map<std::pair<int, int>, std::vector<int>> byCore;
  for (auto cpu : allowed) {
    byCore[physicalCoreOf(cpu)].push_back(cpu);
  }

  PinningPlan plan;
  for (size_t depth = 0; plan.cpus.size() < count; ++depth) {
    auto before = plan.cpus.size();
    for (const auto& [core, siblings] : byCore) {
      if (depth < siblings.size() && plan.cpus.size() < count) {
        plan.cpus.push_back(siblings[depth]);
        plan.usesSmtSiblings |= depth > 0;
      }
    }
    A11_CHECK_GT(plan.cpus.size(), before); // ran out of CPUs entirely
  }

  const auto& nodes = cpuToNumaNode();
  for (auto cpu : plan.cpus) {
    auto it = nodes.find(cpu);
    A11_CHECK(it != nodes.end(), fmt::format("cpu {} has no NUMA node", cpu));
    if (plan.numaNode < 0) {
      plan.numaNode = it->second;
    }
    A11_CHECK_EQ(
        it->second,
        plan.numaNode,
        "pinning would span NUMA nodes; launch under "
        "`numactl --cpunodebind=<n> --membind=<n>`");
  }
  return plan;
}

inline void pinCurrentThreadTo(int cpu) {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  CPU_SET(cpu, &mask);
  A11_CHECK_EQ(pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask), 0);
}

// Confirms the scheduler actually honored the request. Pinning silently
// failing is indistinguishable from poor scaling, so callers check rather than
// assume.
inline void verifyRunningOn(int cpu) {
  A11_CHECK_EQ(sched_getcpu(), cpu);
}

inline std::string describe(const PinningPlan& plan) {
  std::string cpus;
  for (auto cpu : plan.cpus) {
    cpus += (cpus.empty() ? "" : ",") + std::to_string(cpu);
  }
  return fmt::format(
      "{} thread(s) on NUMA node {}, cpus [{}]{}",
      plan.cpus.size(),
      plan.numaNode,
      cpus,
      plan.usesSmtSiblings ? " (SMT siblings in use -- cores are shared)" : "");
}

} // namespace facebook::a11::bench
