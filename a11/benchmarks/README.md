# A11 encoder benchmarks

Throughput microbenchmarks for the A11 tensor encoder. They are split into two
tiers:

- **Production** — curated benchmarks that measure the real encoder
  (`encode()` and `RebatchEncoder`). Suitable for regression tracking and
  external publication.
- **Paper** (`paper/`) — bespoke, hand-coded *strategy* studies used to
  characterize encoding tradeoffs for the VLDB paper. These are not the
  production encoder; they implement specific kernels to isolate one effect.

All benchmarks run **cold** by default: inputs cycle a pool larger than the LLC
(`--working_set_mb`, default 64), so reads hit cold memory, and the encode mode
also holds outputs live in a >L3 window, so writes do too — matching
production, where the encoder streams over each freshly-arrived batch once. The
rebatch mode's pool holds whole input streams. See "Why cold" below.

## Production binaries

| Target | Measures |
|---|---|
| `tensor_encoder_benchmark` | The real `encode()` over every case in the benchmark catalog (`BenchmarkCases.h`): dense primitive, multi-feature dense (row, column-major, map; null, dictionary, mask and dictionary-output variants), embedding and fixed-length float features, passthrough, jagged, id lists and weighted id lists (every output format, dedup, ROW inputs), combined (KeyedJaggedTensor), events and sequences, variable-length float arrays and text. Together they cover every config the production adapters produce, plus windowed encodes of part of an input. Shape set via `--batch_size` / `--num_features` (sweep across runs to characterize scaling). |
| `rebatch_encoder_benchmark` | The fused `RebatchEncoder` over every case in the catalog: a stream of variable-sized inputs (`--num_inputs`, `--input_batch_min`, `--input_batch_max`) rebatched to `--target_batch_size`, except for the cases that reproduce a captured stream. Also slice microbenchmarks (one large input cut into small batches) and padded streaming of variable-width embeddings against its fallback. |

Only real `encode()` calls live in `tensor_encoder_benchmark`; every bespoke
hand-coded kernel belongs under `paper/`.

The catalog (`BenchmarkCases.h`) holds each case's input generator and a11
config, independent of how it runs. Modes (`Modes.h`) run the cases: the encode
mode registers each case as `<case>` and the rebatch mode as
`rebatchEncoder_<case>`. A case is named by shape plus data variant, e.g.
`denseRowColMajor_someNulls`: the shape names the logical input and the config,
the suffix the data. New encoder paths should be added to the catalog so every
mode covers them.

## Paper binaries (`paper/`)

| Target | Study |
|---|---|
| `ceilings_benchmark` | The copy ceilings every kernel is reported against: cache-resident and cold copies across buffer sizes with `rep movsb` (no read-for-ownership) and an AVX loop (ordinary stores), glibc `memcpy` as a diagnostic, and cold read-only / write-only sweeps. `--threads` runs one copy per physical core of a NUMA node. |
| `tiled_transpose_benchmark` | The full-transpose ladder (column-major → row-major): naive strided, 1D tiling, 2D register tiling, 2D + software prefetch, rectangular tiles, swept across feature counts against the column-major `memcpy` ceiling. |
| `null_strategies_benchmark` | Dense null handling — baseline / naive / sparse-patch (ctz bitmap) / streaming (NT), with and without a presence mask — cache-resident, cold-temporal and cold-streaming. Batch size set with `--null_batch`. |
| `map_scatter_strategies_benchmark` | Dense-feature-from-MAP pivot (scatter) strategies: direct scatter with F14 lookup, pre-normalized index, radix-partition, per-feature write-combine with non-temporal stores, and a purpose-built open-addressing table — isolating the pivot kernel (and its `feature_id`→column lookup cost) from Velox decode. |
| `copy_strategies_benchmark` | Dense copy/write strategies across batch sizes and thread counts: hot/cold `memcpy`, non-temporal (streaming) stores, zero-copy wrap, vs the a11 dense encoder (hot/cold/streaming output). |

All but `copy_strategies_benchmark` are free of Velox and a11 dependencies and
share their cold pools, pool cursor and throughput counter through
`paper/PaperBenchUtils.h`.

Run them through `paper/run_paper_benchmarks.sh`, which applies the paper's
measurement setup (`@//mode/opt` binaries copied aside, adaptive mode, one
pinned core with NUMA-local memory, ordinary stores for every `memcpy`) and
records each run's results and provenance:

```sh
a11/benchmarks/paper/run_paper_benchmarks.sh build
a11/benchmarks/paper/run_paper_benchmarks.sh run ceilings_benchmark baseline
```

## Conventions

- **Cold regime:** size the working set beyond the LLC (`--working_set_mb`),
  cycle fresh input buffers so reads come from DRAM, and hold outputs live so
  writes hit cold memory and pay the write-allocate cost.
- **Throughput** counters report **value-tensor bytes** (`B/iter`); a presence
  mask therefore shows up as *reduced* throughput rather than inflating it.
- **Shared helpers** live in `BenchmarkUtils.h`: cold input pools
  (`getVectorPool`, `getMultiFeaturePool`, `getColdPool`), the cold output
  arena (`getColdArena`), the cold-encode driver (`runColdEncode`), data
  generators, and null modes.

## Why cold

A naive microbenchmark loops over the same small buffers, which stay
cache-resident — so cache-resident microoptimizations look disproportionately
valuable, because the program is never stalled on memory. Production encoding is
memory-bound (each batch is touched once), so those wins often vanish or
reverse. The `paper/null_strategies_benchmark` study is the canonical example:
sparse null-patching wins decisively cache-resident but *hurts* cold. Measure in
a regime close to production.

## Running

```sh
# Production throughput (defaults):
buck run @mode/opt //a11/benchmarks:tensor_encoder_benchmark

# Sweep feature count to characterize scaling:
for f in 1 10 50 100 500; do
  buck run @mode/opt //a11/benchmarks:tensor_encoder_benchmark -- \
      --num_features=$f
done

# Paper study (see "Paper binaries" for the measurement setup):
a11/benchmarks/paper/run_paper_benchmarks.sh run null_strategies_benchmark nulls
```
