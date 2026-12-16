#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Builds and runs the paper benchmarks under one measurement setup, so every
# number in the paper comes from the same recipe:
#   - @//mode/opt binaries, built once and copied aside, so a run never
#     rebuilds or reorders the binary layout mid-measurement;
#   - folly adaptive mode with a 25 s per-benchmark budget, so all benchmarks of
#     a run see the same system states and report p33.3 instead of a best-of;
#   - one core pinned, with memory bound to that core's NUMA node (a run with
#     --threads=N>1 gets that whole node and pins its own workers);
#   - glibc's non-temporal memcpy/memset threshold raised out of reach, so every
#     copy uses ordinary stores at any size.
# Each run writes its folly JSON results, its stdout and a provenance record
# (host, CPU, commit, flags, load) to its own directory.
#
# Usage:
#   run_paper_benchmarks.sh build
#   run_paper_benchmarks.sh run <benchmark> <label> [benchmark flags...]
#
# Example:
#   run_paper_benchmarks.sh build
#   run_paper_benchmarks.sh run ceilings_benchmark 1core
#   run_paper_benchmarks.sh run ceilings_benchmark 20cores --threads=20
#   run_paper_benchmarks.sh run tiled_transpose_benchmark ladder \
#       --bm_regex='\((colmaj|naive|tile1d|tile2d|prodScalar|prodSimdOrd|prod)_' \
#       --rows_per_call=128
#
# Environment:
#   PAPER_RUNS_DIR  root for binaries and results (default ~/a11_paper_runs)
#   PAPER_CPU       core to pin to (default 30)
#   BM_MAX_SECS     adaptive per-benchmark budget (default 25)

set -euo pipefail

readonly RUNS_DIR="${PAPER_RUNS_DIR:-$HOME/a11_paper_runs}"
readonly BIN_DIR="$RUNS_DIR/bin"
readonly CPU="${PAPER_CPU:-30}"
readonly MAX_SECS="${BM_MAX_SECS:-25}"
readonly TARGETS=(
  ceilings_benchmark
  map_scatter_strategies_benchmark
  null_strategies_benchmark
  tiled_transpose_benchmark
)

usage() {
  sed -n '/^# Usage:/,/^# Environment:/p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 1
}

build() {
  local fbcode
  fbcode="$(cd "$(dirname "$0")/../../.." && pwd)"
  mkdir -p "$BIN_DIR"

  # Build every target in one invocation, then copy each output aside.
  local labels=()
  for target in "${TARGETS[@]}"; do
    labels+=("//a11/benchmarks/paper:$target")
  done
  (cd "$fbcode" &&
    buck2 build @//mode/opt "${labels[@]}" --show-full-output \
      --client-metadata id=a11_paper_benchmarks \
      --agent-context direct_call=true \
      --agent-context reason="build a11 paper benchmarks for measurement") |
    while read -r label path; do
      cp -f "$path" "$BIN_DIR/${label##*:}"
    done

  # Record the commit the binaries were built from.
  (cd "$fbcode" && sl log -r . -T '{node} {desc|firstline}\n') \
    >"$BIN_DIR/COMMIT"
  echo "binaries in $BIN_DIR built from $(cat "$BIN_DIR/COMMIT")"
}

run() {
  local bench="$1"
  local label="$2"
  shift 2
  local binary="$BIN_DIR/$bench"
  [[ -x "$binary" ]] || {
    echo "missing $binary; run '$0 build' first" >&2
    exit 1
  }

  # Resolve the NUMA node of the pinned core.
  local node
  node="$(lscpu -p=CPU,NODE | grep -v '^#' | awk -F, -v c="$CPU" '$1 == c {print $2}')"
  [[ -n "$node" ]] || {
    echo "core $CPU not found" >&2
    exit 1
  }

  # One directory per run.
  local out
  out="$RUNS_DIR/results/$(date +%Y%m%d-%H%M%S)-$bench-$label"
  mkdir -p "$out"

  # Provenance, written before the run so a crashed run still records it.
  {
    echo "host: $(hostname)"
    echo "cpu: $(lscpu | sed -n 's/^Model name: *//p')"
    echo "kernel: $(uname -r)"
    echo "binaries: $(cat "$BIN_DIR/COMMIT" 2>/dev/null || echo unknown)"
    echo "pinned core: $CPU (node $node; multi-threaded runs use the node)"
    echo "bm_max_secs: $MAX_SECS"
    echo "flags: $*"
    echo "load before: $(cut -d' ' -f1-3 /proc/loadavg)"
  } >"$out/provenance.txt"

  # A multi-threaded run gets the whole node and places its own workers; its
  # longer slices amortize the per-invocation thread creation.
  local placement=(--physcpubind="$CPU")
  local slice=()
  if [[ " $* " =~ \ --threads=([0-9]+)\  ]] && ((BASH_REMATCH[1] > 1)); then
    placement=(--cpunodebind="$node")
    slice=(--bm_slice_usec=100000)
  fi

  GLIBC_TUNABLES=glibc.cpu.x86_non_temporal_threshold=0xffffffffffff \
    numactl "${placement[@]}" --membind="$node" \
    "$binary" \
    --bm_mode=adaptive \
    --bm_max_secs="$MAX_SECS" \
    --bm_json_verbose="$out/results.json" \
    "${slice[@]}" \
    "$@" 2>&1 | tee "$out/stdout.txt"

  echo "load after: $(cut -d' ' -f1-3 /proc/loadavg)" >>"$out/provenance.txt"
  echo "results in $out"
}

case "${1:-}" in
  build)
    build
    ;;
  run)
    [[ $# -ge 3 ]] || usage
    shift
    run "$@"
    ;;
  *)
    usage
    ;;
esac
