> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# ldpc — Binary, Non-Binary, QC, Spatially-Coupled & Generalized LDPC Codecs

Sparse linear parity-check codes (`ldpc`) covering classical binary codes,
non-binary `GF(2^m)` / weighted codes, quasi-cyclic (QC) protograph lifting,
spatially-coupled LDPC (SC-LDPC) ensembles with causal terminated
sliding-window decoding, and generalized LDPC (GLDPC) super-check codes with
exact component-MAP decoding.

`ldpc` composes sparse factor graphs from [`fgraph`](https://crates.io/crates/fgraph),
exact finite-field and matrix algebra from [`fgf`](https://crates.io/crates/fgf)
and [`gfm`](https://crates.io/crates/gfm), linear-code capability contracts from
[`linear-code`](https://crates.io/crates/linear-code), likelihood
representations from [`softmetric`](https://crates.io/crates/softmetric),
coordinate rate-matching schedules from [`ratematch`](https://crates.io/crates/ratematch),
and iterative message-passing engines from [`bp-engine`](https://crates.io/crates/bp-engine).

The crate root builds under `#![no_std]` with `alloc`, enforces
`#![forbid(unsafe_code)]`, and enables `#![warn(missing_docs)]`.

## Installation

The package name is `ldpc-codec` and the Rust library crate name is `ldpc`.
The minimum supported Rust version is `1.93` (edition `2024`).

```toml
[dependencies]
ldpc-codec = "=0.1.0"
```

Setting `default-features = false` selects the `#![no_std]` + `alloc` build.

### Features

`default = ["std", "simd"]`

| Feature | Default | Effect |
| --- | --- | --- |
| `std` | Yes | Enables `std` across dependencies and gates `ldpc::component::{ComponentDecoder, ComponentWorkspace}` and `GeneralizedCode::component_decoder` |
| `simd` | Yes | Implies `std`; forwards runtime-dispatched SIMD kernels to dependencies |
| `simd512` | No | Implies `simd`; forwards opt-in AVX-512 support to dependencies |
| `parallel` | No | Implies `std`; enables Rayon-backed `ldpc::decode::decode_batch_par_into` via `bp-engine/parallel` |

## Modules

Every stable item has one canonical export path across a closed 9-module surface:

| Module | Contents |
| --- | --- |
| `ldpc::error` | `Error` (`#[non_exhaustive]`) |
| `ldpc::code` | `BinaryCode`, `WeightedCode<F>`, `Certified<C>`, `BinaryPresentation`, `WeightedPresentation<F>`, `bits_to_word_into`, `word_to_bits_into` |
| `ldpc::construction` | `Protograph<W>`, `CouplingBoundary`, `SpatialCode<C>`, `peg_binary`, `peg_weighted`, `wifi_802_11n_rate_half`, `wifi_802_11n_rate_half_protograph` |
| `ldpc::component` | `LocalCode`, `GeneralizedCode`, `MAX_COMPONENT_RANK`, *(std)* `ComponentDecoder<'g, L>`, *(std)* `ComponentWorkspace<L>` |
| `ldpc::encode` | `BinaryEncoder<'c, C>`, `BinaryEncodeWorkspace`, `WeightedEncoder<'c, F, C>`, `WeightedEncodeWorkspace<F>` |
| `ldpc::decode` | `Outcome<R>`, `BpReport`, `BinaryDecoder<'g, L>`, `BinaryWorkspace<L>`, `BatchWorkspace<L>`, `decode_batch_into`, *(parallel)* `decode_batch_par_into`, `QaryDecoder<'g, F>`, `QaryWorkspace<F>` |
| `ldpc::window` | `WindowReport`, `BinaryWindowPlan`, `BinaryWindowDecoder<'c, 'p, L>`, `BinaryWindowWorkspace<L>`, `QaryWindowPlan<F>`, `QaryWindowDecoder<'c, 'p, F>`, `QaryWindowWorkspace<F>` |
| `ldpc::recover` | `RecoveryReport`, `BinaryErasureDecoder<'c>`, `BinaryErasureWorkspace`, `WeightedErasureDecoder<'c, F>`, `WeightedErasureWorkspace<F>`, `BinaryRecoveryPlan<'c>`, `BinaryRecoveryWorkspace`, `WeightedRecoveryPlan<'c, F>`, `WeightedRecoveryWorkspace<F>` |
| `ldpc::rate` | `RatePlan`, `MAX_EVIDENCE_OBS`, `transmit_binary_into`, `transmit_bits_into`, `transmit_weighted_into`, `dematch_binary_into`, `dematch_qary_into`, `BinaryHarq<L>`, `QaryHarq<F>` |

## Quick Start

```rust,no_run
use bp_engine::Schedule;
use bp_engine::binary::SingleParity;
use ldpc::construction::wifi_802_11n_rate_half;
use ldpc::decode::BinaryDecoder;
use ldpc::encode::BinaryEncoder;
use linear_code::code::{Code, Dimension};

let certified = wifi_802_11n_rate_half();
let encoder = BinaryEncoder::new(&certified).unwrap();
let mut enc_ws = encoder.workspace().unwrap();

let msg = vec![0u8; certified.dimension()];
let mut codeword = vec![0u8; certified.length()];
encoder.encode_bits_into(&msg, &mut codeword, &mut enc_ws).unwrap();

let llrs: Vec<f32> = codeword
    .iter()
    .map(|&bit| if bit == 0 { 4.0 } else { -4.0 })
    .collect();

let decoder = BinaryDecoder::<f32>::new(
    certified.inner(),
    SingleParity::sum_product(),
    Schedule::Layered,
    20,
)
.unwrap();
let mut dec_ws = decoder.workspace().unwrap();
let mut decoded = vec![0u8; certified.length()];
let outcome = decoder.decode_bits_into(&llrs, &mut decoded, &mut dec_ws).unwrap();
assert!(outcome.is_verified());
assert_eq!(decoded, codeword);
```

## Benchmarks

See [`BENCHMARKS.md`](BENCHMARKS.md) for benchmark surfaces and measurement
methodology.

## License

MIT; see [`LICENSE`](LICENSE).
