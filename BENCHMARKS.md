# Benchmarks

## How to Read These Results

- Host order: `Golden Cove / Willow Cove`. Each cell reports independent per-host medians, not paired ratios.
- Direction: lower latency (`µs/op`, `ms/batch`) is better; higher throughput (`Melem/s`) and speedup (`x`) are better.
- Native best tier: each host runs its runtime-dispatched `softmetric` / `bp-engine` kernel tier (`V3` on Golden Cove; `V4` on Willow Cove), compared against permissive competitors (`syndrome`, `ldpc-toolbox`, `aff3ct`) and `ldpc` downgraded at runtime via `SIMD_BACKEND=scalar`.
- Element accounting: Wi-Fi encoding and binary erasure recovery report codeword bits (`648` / call); Wi-Fi belief-propagation decoding reports graph edges per converged decode (`2,376` / call); self-baseline rows report coded bits or symbols (`288` SC-LDPC, `56` GLDPC, `64` `GF(16)`, `128` `Mersenne31`), TX LLRs (`960` HARQ combine across two `480`-symbol rounds), or edge-iteration updates (`32 * 5 = 160` for `GF(256)` Lab-STICC); batch scaling rows report edge-iteration updates across the 64-frame slab (`2,376 * 10 * 64 = 1,520,640` / batch).
- Precision: three significant figures, aggregated as the median of three independent Criterion baseline medians (`pub-1`..`pub-3`, `scalar-pub-1`..`scalar-pub-3`, and `batch-pub-1`..`batch-pub-3`).

## Hosts & Provenance

| Host | CPU | Native Tier | OS | Rust | C++ Compiler | Pinned Core (Single-Thread) |
| --- | --- | --- | --- | --- | --- | --- |
| Golden Cove | Intel Core i7-12700K | `V3` (AVX2) | CachyOS, Linux 7.2.6-1-cachyos | 1.100.1 (20ddd0171 2026-11-25) | GCC 16.2.1 20260810 | CPU 8 (isolated) |
| Willow Cove | Intel Core i5-1135G7 | `V4` (AVX-512) | Arch Linux, Linux 7.2.7-arch1-1 | 1.100.1 (20ddd0171 2026-11-25) | GCC 16.2.1 20260810 | CPU 3 (isolated) |

| Setting | Value |
| --- | --- |
| Crate | `ldpc-codec` `0.1.0` (`ldpc` lib; `fgf = "=4.5.0"`, `gfm = "=2.2.3"`, `fgraph = "=0.1.0"`, `softmetric = "=0.1.0"`, `ratematch = "=0.1.0"`, `linear-code = "=0.2.0"`, `bp-engine = "=0.1.0"`), features `std,simd,simd512,parallel` |
| Harness | Standalone unpublished workspace `benches/compare/`, Criterion `0.8.2`, `wchannel` `v0.2.0` (`BiAwgn`, `PatternSampler`, `Seed`) |
| Build profile | `bench` (`lto = "thin"`, `codegen-units = 1`, no custom `RUSTFLAGS`; AFF3CT C++ bridge built with `-O3 -std=c++17`) |
| Single-thread execution | `RAYON_NUM_THREADS=1`, exclusive host benchmark lock, isolated core pin, ASLR disabled (`setarch -R`) |
| Batch execution | Exclusive host benchmark lock without core pinning (`--no-pin`) so Rayon worker pools span available cores |
| Sampling | `20` samples/case/run, `500 ms` warm-up, `1500 ms` measurement window, `3` runs (`pub-1`..`pub-3` / `batch-pub-1`..`batch-pub-3`) |
| Correctness gate | `verify_all()` verifies identical encoding across all `324` systematic basis vectors + `8` random payloads, identical nonzero-codeword recovery and per-frame iteration counts across all Wi-Fi BP competitors (`[3, 4, 2, 3]` OMS `i8`/`f32`, `[6, 5, 5, 5]` SPA flooding, `[3, 4, 3, 3]` SPA layered), `GF(256)` Lab-STICC convergence (`1` iteration, `8/8` checks), SC-LDPC window decode, GLDPC component-MAP decode, `GF(16)` PEG encode/decode, binary & `Mersenne31` erasure recovery, and `BinaryHarq` combine |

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
| `ldpc` Systematic (`BinaryEncoder` on `H_P` info set) | 2.26 / 4.00 | 2.24 / 4.00 | 287 / 162 |
| `ldpc` Default (Richardson–Urbanke on default info set) | 17.2 / 33.6 | 17.3 / 33.3 | 37.6 / 19.3 |
| `syndrome` (`QcLdpcEncoder::encode`) | 2.30 / 5.24 | — | 282 / 124 |
| `ldpc-toolbox` (`Encoder::encode`) | 3.00 / 6.77 | — | 216 / 95.7 |

Notes:
- `ldpc` Default constructs the Richardson–Urbanke plan against the default `(0..324)` information set, which leaves a non-zero RU gap matrix on the trailing columns; `ldpc` Systematic first swaps into a full-rank dual-diagonal systematic layout (`systematic_code()`), reducing encoding to sparse parity accumulation and unit-bidiagonal back-substitution.
- `syndrome` exploits fixed quasi-cyclic `Z = 27` structure directly, whereas `ldpc` Systematic operates over a general `BinaryCode` without special-casing `Z`.

## Binary Wi-Fi 802.11n `(648, 324)` Decoding (`2,376` Edges)

Four deterministic high-SNR AWGN frames (`max_iterations = 15`, early termination enabled with syndrome cadence `1`). `OMS` uses real-domain offset `beta = 0.25` (`offset = 1`, `I8_SCALE = 4.0` for `i8`).

| Workload | `ldpc` Native (`µs/op`) | `ldpc` Scalar (`µs/op`) | Competitor (`µs/op`) | `ldpc` (`Melem/s`) | Competitor (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `OMS` (`i8` Layered) vs `syndrome` | 23.1 / 41.6 | 22.9 / 41.7 | 39.4 / 72.0 | 103 / 57.1 | 60.3 / 33.0 |
| `OMS` (`i8` Layered) vs `aff3ct` | 23.1 / 41.6 | 22.9 / 41.7 | 26.4 / 54.1 | 103 / 57.1 | 90.0 / 43.9 |
| `OMS` (`f32` Layered) vs `syndrome` | 23.8 / 42.9 | 23.8 / 42.9 | 12.6 / 24.2 | 99.9 / 55.4 | 189 / 98.0 |
| `OMS` (`f32` Layered) vs `aff3ct` | 23.8 / 42.9 | 23.8 / 42.9 | 18.9 / 34.8 | 99.9 / 55.4 | 126 / 68.2 |
| `SPA` (`f32` Flooding) vs `ldpc-toolbox` | 133 / 258 | 132 / 257 | 165 / 375 | 17.8 / 9.20 | 14.4 / 6.33 |
| `SPA` (`f32` Flooding) vs `aff3ct` | 133 / 258 | 132 / 257 | 150 / 357 | 17.8 / 9.20 | 15.8 / 6.66 |
| `SPA` (`f32` Layered) vs `ldpc-toolbox` | 87.0 / 156 | 86.8 / 155 | 82.9 / 207 | 27.3 / 15.3 | 28.7 / 11.5 |
| `SPA` (`f32` Layered) vs `aff3ct` | 87.0 / 156 | 86.8 / 155 | 90.3 / 220 | 27.3 / 15.3 | 26.3 / 10.8 |

Notes:
- Topology generality: `syndrome` is a quasi-cyclic decoder specialized to `Z = 27` contiguous lifting lanes, whereas `ldpc`, `ldpc-toolbox`, and the AFF3CT CSR loop decode arbitrary `TannerGraph` topologies.
- AFF3CT methodology: AFF3CT's SIMD `_inter` ONMS module rejects 8-bit fixed-point inputs, so the C++ bridge drives header-only `Update_rule_OMS<int8_t/float>` and `Update_rule_SPA<float>` directly in CSR flooding/layered loops matching AFF3CT's decoder loop structure (with `int16_t` posterior clamping to `[-127, 127]` for `int8_t`).
- Arithmetic precision: `ldpc` (via `bp-engine` and `softmetric`) accumulates `f32` check nodes in widened `f64`, canonicalizes `-0.0` / `±Llr::MAX`, and computes `#![no_std]` pure-Rust `f64` transcendental series inside `#![forbid(unsafe_code)]`, whereas `aff3ct` and `ldpc-toolbox` accumulate in unchecked `f32` and use platform `libm` / `<cmath>`.
- On check degrees `< 32` (`7`–`8` here), `bp-engine` keeps binary `OMS` on the branchless scalar loop, matching `SIMD_BACKEND=scalar`; `softmetric` SIMD check kernels activate at higher check degrees.

## Crate-Specific Self-Baselines (`SIMD` vs `SIMD_BACKEND=scalar`)

No direct permissive competitor found for spatially-coupled sliding-window LDPC decoding, GLDPC super-check component-MAP decoding, non-binary `GF(16)` / `GF(256)` LDPC codecs, structured Gaussian/peeling erasure recovery over binary and `Mersenne31` fields, or LDPC IR-HARQ rate-recovery combining; each row compares `ldpc` native SIMD dispatch against `SIMD_BACKEND=scalar`.

| Workload | Native (`µs/op`) | Scalar (`µs/op`) | Speedup vs Scalar | Native Throughput (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: |
| `sc_window_binary` (`L = 12, Z = 8, n = 288, W = 5`, `5` iters) | 381 / 732 | 381 / 731 | 1.00x / 0.999x | 0.756 / 0.394 |
| `gldpc_component_map` (`Hamming [7,4]`, `n = 56`, `5` iters) | 34.6 / 72.3 | 34.5 / 72.8 | 0.998x / 1.01x | 1.62 / 0.775 |
| `qary_gf16_encode` (`GF(16)` PEG, `n = 64, k = 32`) | 2.97 / 6.25 | 2.94 / 6.25 | 0.993x / 1.00x | 21.6 / 10.2 |
| `qary_gf16_decode_sp` (`GF(16)` `SumProduct`, `n = 64`, `5` iters) | 247 / 474 | 251 / 482 | 1.02x / 1.02x | 0.260 / 0.135 |
| `qary_gf256_labsticc_sp` (`GF(256)` `16×8`, `32` edges, `5` iters) | 598 / 1040 | 625 / 1120 | 1.05x / 1.07x | 0.268 / 0.154 |
| `erasure_recover_binary` (Wi-Fi `n = 648`, `162` erasures) | 7.58 / 13.9 | 7.50 / 13.7 | 0.990x / 0.986x | 85.5 / 46.6 |
| `erasure_recover_m31` (`Mersenne31` `n = 128`, `48` erasures) | 3.02 / 7.50 | 2.73 / 6.42 | 0.903x / 0.857x | 42.4 / 17.1 |
| `harq_combine_binary` (`BinaryHarq`, `960` TX LLRs, `2` IR rounds) | 7.38 / 12.8 | 7.59 / 12.7 | 1.03x / 0.997x | 130 / 75.2 |

In these compact block sizes, `GF(256)` `SumProduct` sees modest Walsh–Hadamard Transform SIMD gains, whereas short `128`-element `Mersenne31` dense row elimination executes faster on scalar loops (`0.903x / 0.857x`) due to small-vector setup overhead relative to `SIMD_BACKEND=scalar`.

## Frame-Axis Rayon Batch Scaling (`64` Wi-Fi Frames, `10` Fixed Iterations)

Batched `BinaryDecoder<i8>` (`OMS`, `Layered`, `early_termination = false`) decoding `64` contiguous Wi-Fi `(648, 324)` frames per call (`1,520,640` edge-iteration updates/batch), executed unpinned under exclusive host lock so Rayon worker pools span available cores (`decode_batch_into` vs `decode_batch_par_into`). No direct permissive multi-frame batch competitor found.

| Mode | Threads | Latency (`ms/batch`) | Speedup vs `serial` | Throughput (`Melem/s`) |
| --- | ---: | ---: | ---: | ---: |
| `serial` | 1 | 3.62 / 5.52 | 1.00x / 1.00x | 420 / 276 |
| `parallel` | 1 | 3.63 / 5.53 | 0.999x / 0.999x | 419 / 275 |
| `parallel` | 2 | 1.98 / 2.85 | 1.83x / 1.94x | 768 / 533 |
| `parallel` | 4 | 0.943 / 2.01 | 3.84x / 2.75x | 1610 / 757 |
| `parallel` | 8 | 0.603 / 2.02 | 6.00x / 2.74x | 2520 / 755 |

Golden Cove scales across `8` performance threads (`2520 Melem/s`), while Willow Cove (`4` physical cores / `8` hardware threads) saturates at `4` physical threads (`757 Melem/s`).
