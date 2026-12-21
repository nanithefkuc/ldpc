# Benchmarks

## How to Read These Results

- Host order: `Golden Cove / Willow Cove`. Each cell reports independent per-host medians, not paired ratios.
- Direction: lower latency (`µs/op`, `ms/batch`) is better; higher throughput (`Melem/s`) and speedup (`x`) are better.
- Native best tier: each host runs its runtime-dispatched `softmetric` / `bp-engine` / `fgf` kernel tier (`V3` on Golden Cove; `V4` on Willow Cove), compared against permissive competitors (`syndrome`, `ldpc-toolbox`, `aff3ct`) and `ldpc` downgraded at runtime via `SIMD_BACKEND=scalar`.
- Element accounting: Wi-Fi encoding and binary erasure recovery report codeword bits (`648` / call); Wi-Fi belief-propagation decoding reports graph edges per converged decode (`2,376` / call); self-baseline rows report coded bits or symbols (`288` SC-LDPC, `56` GLDPC, `64` `GF(16)`, `128` `Mersenne31`), TX LLRs (`960` HARQ combine across two `480`-symbol rounds), or edge-iteration updates (`32 * 5 = 160` for `GF(256)` Lab-STICC); batch scaling rows report edge-iteration updates across the 64-frame slab (`2,376 * 10 * 64 = 1,520,640` / batch).
- Precision: three significant figures, aggregated as the median of three interleaved Criterion baseline medians per host in a single exclusive session.

## Hosts & Provenance

| Host | CPU | Native Tier | OS | Rust | C++ Compiler | Pinned Core (Single-Thread) |
| --- | --- | --- | --- | --- | --- | --- |
| Golden Cove | Intel Core i7-12700K | `V3` (AVX2) | CachyOS, Linux 7.2.6-1-cachyos | 1.100.1 (20ddd0171 2026-11-25) | GCC 16.2.1 20260810 | CPU 8 (isolated) |
| Willow Cove | Intel Core i5-1135G7 | `V4` (AVX-512) | Arch Linux, Linux 7.2.7-arch1-1 | 1.100.1 (20ddd0171 2026-11-25) | GCC 16.2.1 20260810 | CPU 3 (isolated) |

| Setting | Value |
| --- | --- |
| Crate | `ldpc-codec` `0.1.0` (`ldpc` lib; `fgf = "=4.5.0"`, `gfm = "=2.3.0"`, `fgraph = "=0.1.1"`, `softmetric = "=0.1.1"`, `ratematch = "=0.1.1"`, `linear-code = "=0.2.1"`, `bp-engine = "=0.1.1"`), features `std,simd,simd512,parallel` |
| Harness | Standalone unpublished workspace `benches/compare/`, Criterion `0.8.2`, `wchannel` `v0.2.0` (`BiAwgn`, `PatternSampler`, `Seed`) |
| Build profile | `bench` (`lto = "thin"`, `codegen-units = 1`, no custom `RUSTFLAGS`; AFF3CT C++ bridge built with `-O3 -std=c++17`) |
| Single-thread execution | `RAYON_NUM_THREADS=1`, exclusive host benchmark lock, isolated core pin, ASLR disabled (`setarch -R`) |
| Batch execution | Exclusive host benchmark lock without core pinning (`--no-pin`) so Rayon worker pools span available cores |
| Sampling | `20` samples/case/run, `500 ms` warm-up, `1500 ms` measurement window, `3` interleaved runs per host |
| Correctness gate | `verify_all()` verifies identical encoding across all `324` systematic basis vectors + `8` random payloads, identical nonzero-codeword recovery and per-frame iteration counts across all Wi-Fi BP competitors (`[3, 4, 2, 3]` OMS `i8`/`f32`, `[6, 5, 5, 5]` SPA flooding, `[3, 4, 3, 3]` SPA layered), `GF(256)` Lab-STICC convergence (`1` iteration, `8/8` checks), SC-LDPC window decode (`sigma = 0.40`), GLDPC component-MAP decode, `GF(16)` PEG encode/decode, binary & `Mersenne31` erasure recovery, and `BinaryHarq` combine |

### Permissive Competitors

| Library | Version / Pin | License | Entry Points Measured |
| --- | --- | --- | --- |
| `syndrome` | `0.6.1` | MIT | `QcLdpcEncoder::encode`, `QcLdpcDecoder::decode_layered_offset_min_sum_i8`, `QcLdpcDecoder::decode_layered_offset_min_sum` (`f32`) |
| `ldpc-toolbox` | `0.12.0` | MIT OR Apache-2.0 | `Encoder::encode`, `flooding::Decoder<Tanhf32>`, `horizontal_layered::Decoder<Tanhf32>` |
| `aff3ct` | `v4.8.0` (`0b10f5cc8931c4b8deacdeade303a6bc522260bf`) | MIT | Header-only `tools::Update_rule_OMS<int8_t/float>` & `tools::Update_rule_SPA<float>` driven in a standalone C++ CSR flooding/layered loop |

Copyleft (`GPL` / `AGPL`) LDPC libraries and GPL C decoders are excluded under crate licensing policy.

## Binary Wi-Fi 802.11n `(648, 324)` Encoding (`648` Bits)

Normative IEEE 802.11n `Z = 27, R = 1/2` code (`324` message bits, `648` codeword bits).

| Encoder | `ldpc` / Native (`µs/op`) | `ldpc` Scalar (`µs/op`) | Throughput (`Melem/s`) |
| --- | ---: | ---: | ---: |
| `ldpc` Systematic (`BinaryEncoder` on `H_P` info set) | 0.286 / 0.575 | 0.287 / 0.576 | 2260 / 1130 |
| `ldpc` Default (`BinaryEncoder` on default info set) | 0.286 / 0.576 | 0.284 / 0.575 | 2260 / 1120 |
| `syndrome` (`QcLdpcEncoder::encode`) | 2.36 / 5.23 | — | 275 / 124 |
| `ldpc-toolbox` (`Encoder::encode`) | 3.02 / 6.88 | — | 215 / 94.2 |

Notes:
- `certify_binary` orders residual columns right-to-left during `BitPle` pivoting so the default information set preserves the leading systematic `(0..324)` coordinates and trailing dual-diagonal parity block.
- `BinaryEncoder` detects dual-diagonal quasi-cyclic structure (`2 <= Z <= 64`) and dispatches to a safe bit-sliced `u64` circulant encoder (`QcDualDiagEncoder`) with single-shift reduced `p_0`, retaining the general Richardson–Urbanke encoder fallback for unstructured codes.

## Binary Wi-Fi 802.11n `(648, 324)` Decoding (`2,376` Edges)

Four deterministic high-SNR AWGN frames (`max_iterations = 15`, early termination enabled with syndrome cadence `1`). `OMS` uses real-domain offset `beta = 0.25` (`offset = 1`, `I8_SCALE = 4.0` for `i8`).

| Workload | `ldpc` Native (`µs/op`) | `ldpc` Scalar (`µs/op`) | Competitor (`µs/op`) | `ldpc` (`Melem/s`) | Competitor (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `OMS` (`i8` Layered) vs `syndrome` | 8.46 / 16.8 | 36.0 / 51.1 | 39.0 / 68.9 | 281 / 142 | 60.9 / 34.5 |
| `OMS` (`i8` Layered) vs `aff3ct` | 8.46 / 16.8 | 36.0 / 51.1 | 26.5 / 53.5 | 281 / 142 | 89.7 / 44.4 |
| `OMS` (`f32` Layered) vs `syndrome` | 12.3 / 15.3 | 66.1 / 110 | 12.5 / 24.6 | 194 / 155 | 190 / 96.7 |
| `OMS` (`f32` Layered) vs `aff3ct` | 12.3 / 15.3 | 66.1 / 110 | 18.7 / 35.2 | 194 / 155 | 127 / 67.5 |
| `SPA` (`f32` Flooding) vs `ldpc-toolbox` | 133 / 258 | 133 / 260 | 164 / 373 | 17.9 / 9.22 | 14.5 / 6.37 |
| `SPA` (`f32` Flooding) vs `aff3ct` | 133 / 258 | 133 / 260 | 150 / 357 | 17.9 / 9.22 | 15.9 / 6.66 |
| `SPA` (`f32` Layered) vs `ldpc-toolbox` | 86.8 / 156 | 87.2 / 156 | 82.8 / 206 | 27.4 / 15.3 | 28.7 / 11.6 |
| `SPA` (`f32` Layered) vs `aff3ct` | 86.8 / 156 | 87.2 / 156 | 90.0 / 219 | 27.4 / 15.3 | 26.4 / 10.9 |

Notes:
- Layered `MinSum` / `NormalizedMinSum` / `OffsetMinSum` on lane-disjoint quasi-cyclic graphs (`2 <= Z <= 64`) dispatches to a safe `Z`-lane striped kernel (`QcLayeredPlan`) composing `softmetric::ops::min_sum_extrinsic_striped` over typed `i8` / `i16` / `f32` slices with packed `u64` syndrome checks, falling back to `bp-engine` on infinite LLRs or unsupported rules/schedules.
- `SPA` continues through `bp-engine` with `#![no_std]` pure-Rust `f64` check accumulation and transcendental series inside `#![forbid(unsafe_code)]`, whereas `aff3ct` and `ldpc-toolbox` accumulate in unchecked `f32` and use platform `libm` / `<cmath>`.
- AFF3CT methodology: AFF3CT's SIMD `_inter` ONMS module rejects 8-bit fixed-point inputs, so the C++ bridge drives header-only `Update_rule_OMS<int8_t/float>` and `Update_rule_SPA<float>` directly in CSR flooding/layered loops matching AFF3CT's decoder loop structure (with `int16_t` posterior clamping to `[-127, 127]` for `int8_t`).

## Crate-Specific Self-Baselines (`SIMD` vs `SIMD_BACKEND=scalar`)

No direct permissive competitor found for spatially-coupled sliding-window LDPC decoding, GLDPC super-check component-MAP decoding, non-binary `GF(16)` / `GF(256)` LDPC codecs, structured Gaussian/peeling erasure recovery over binary and `Mersenne31` fields, or LDPC IR-HARQ rate-recovery combining; each row compares `ldpc` native SIMD dispatch against `SIMD_BACKEND=scalar`.

| Workload | Native (`µs/op`) | Scalar (`µs/op`) | Speedup vs Scalar | Native Throughput (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: |
| `sc_window_binary` (`L = 12, Z = 8, n = 288, W = 5`, `5` iters) | 367 / 697 | 373 / 711 | 1.02x / 1.02x | 0.786 / 0.413 |
| `gldpc_component_map` (`Hamming [7,4]`, `n = 56`, `5` iters) | 9.21 / 20.4 | 9.23 / 20.1 | 1.00x / 0.989x | 6.08 / 2.75 |
| `qary_gf16_encode` (`GF(16)` PEG, `n = 64, k = 32`) | 2.94 / 6.25 | 2.94 / 6.24 | 0.999x / 1.00x | 21.8 / 10.2 |
| `qary_gf16_decode_sp` (`GF(16)` `SumProduct`, `n = 64`, `5` iters) | 232 / 425 | 267 / 512 | 1.15x / 1.21x | 0.276 / 0.151 |
| `qary_gf256_labsticc_sp` (`GF(256)` `16×8`, `32` edges, `5` iters) | 508 / 798 | 685 / 1180 | 1.35x / 1.48x | 0.315 / 0.201 |
| `erasure_recover_binary` (Wi-Fi `n = 648`, `162` erasures) | 3.35 / 7.05 | 3.33 / 6.94 | 0.994x / 0.984x | 194 / 91.9 |
| `erasure_recover_m31` (`Mersenne31` `n = 128`, `48` erasures) | 0.960 / 2.41 | 0.960 / 2.41 | 1.00x / 1.00x | 133 / 53.0 |
| `harq_combine_binary` (`BinaryHarq`, `960` TX LLRs, `2` IR rounds) | 6.64 / 11.6 | 6.62 / 11.8 | 0.996x / 1.01x | 144 / 82.7 |

Notes:
- `sc_window_binary` runs with `early_termination = false` to measure fixed `5`-iteration step cost; layered warm-start message carry-over across overlapping checks additionally reduces iteration counts when early termination is enabled.
- `gldpc_component_map` executes exact probability-domain BCJR sweeps when `d <= 64 && total_abs_ell <= 200.0`, retaining the log-domain sweep as fallback.
- `erasure_recover_binary` executes precompiled `gfm::hybrid::HybridPlan::solve_into` (and dynamic `BinaryErasureDecoder` uses a reusable flat degree-1 peeler plus bit-packed `gfm::bits` `BitPle::redecompose`).
- `erasure_recover_m31` executes a compiled sparse-pivot scalar elimination plan (`ScalarElimPlan<F>`) for small weighted recovery systems (`<= 256` touching rows, `<= 128` unknowns, `<= 4,096` ops), eliminating 4-byte SIMD dispatch overhead and matching `SIMD_BACKEND=scalar` (`1.00x / 1.00x`). Larger systems fall back to `gfm::hybrid::HybridPlan<F>`.

## Frame-Axis Rayon Batch Scaling (`64` Wi-Fi Frames, `10` Fixed Iterations)

Batched `BinaryDecoder<i8>` (`OMS`, `Layered`, `early_termination = false`) decoding `64` contiguous Wi-Fi `(648, 324)` frames per call (`1,520,640` edge-iteration updates/batch), executed unpinned under exclusive host lock so Rayon worker pools span available cores (`decode_batch_into` vs `decode_batch_par_into`). No direct permissive multi-frame batch competitor found.

| Mode | Threads | Latency (`ms/batch`) | Speedup vs `serial` | Throughput (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: |
| `serial` | 1 | 3.61 / 6.05 | 1.00x / 1.00x | 421 / 251 |
| `parallel` | 1 | 3.68 / 6.11 | 0.981x / 0.989x | 413 / 249 |
| `parallel` | 2 | 1.98 / 3.17 | 1.82x / 1.91x | 767 / 479 |
| `parallel` | 4 | 0.935 / 2.25 | 3.86x / 2.69x | 1630 / 675 |
| `parallel` | 8 | 0.609 / 2.25 | 5.93x / 2.68x | 2500 / 675 |

Golden Cove scales across `8` performance threads (`2500 Melem/s`), while Willow Cove (`4` physical cores / `8` hardware threads) saturates at `4` physical threads (`675 Melem/s`).
