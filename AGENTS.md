# AGENTS.md — `ldpc` (`ldpc-codec`)

Crate-local authority for `ldpc` (Layer 4: sparse linear parity-check codec
covering classical binary, non-binary `GF(2^m)`, quasi-cyclic / protograph,
spatially-coupled, and generalized LDPC codes).

## Toolchain, Package & Commands

- Registry package: `ldpc-codec` (`[lib] name = "ldpc"`).
- MSRV: Rust `1.93`, edition `2024`, `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`.
- Dependencies (`U4`): SemVer caret floors `fgf = "4.5.0"`, `gfm = "2.2.3"`, `fgraph = "0.1.0"` (`residual`), `softmetric = "0.1.0"`, `ratematch = "0.1.0"`, `linear-code = "0.2.0"` (`matrix`), `bp-engine = "0.1.0"`. No `rand`, `libm`, `archmage`, `simdispatch`, or upstream `internals`.
- Features:
  - `default = ["std", "simd"]`
  - `std` — enables `std` across dependencies and `component::{ComponentDecoder, ComponentWorkspace}`.
  - `simd` — implies `std`, forwards `simd` across dependencies.
  - `simd512` — implies `simd`, forwards `simd512` across dependencies.
  - `parallel` — implies `std`, forwards `bp-engine/parallel`.
- Validation: `just validate` (`lint`, `doc`, `features`, `examples`, `coverage` at `>= 95%` lines across all dispatchable tiers). Individual gates: `cross`, `api`, `package`, `publish-dry`.

## Closed Public Module Set (`A1`, `A2`)

Every stable item has one canonical export path; no duplicate root re-exports:

| Module | Canonical Owned Surface |
| --- | --- |
| `ldpc::error` | `Error` (`#[non_exhaustive]`) |
| `ldpc::code` | `BinaryCode`, `WeightedCode<F>`, `Certified<C>`, sealed `BinaryPresentation`, sealed `WeightedPresentation<F>`, `bits_to_word_into`, `word_to_bits_into` |
| `ldpc::construction` | `Protograph<W>`, `CouplingBoundary`, `SpatialCode<C>`, `peg_binary`, `peg_weighted`, `wifi_802_11n_rate_half`, `wifi_802_11n_rate_half_protograph` |
| `ldpc::component` | `LocalCode`, `GeneralizedCode`, `MAX_COMPONENT_RANK`, *(std)* `ComponentDecoder<'g, L>`, *(std)* `ComponentWorkspace<L>` |
| `ldpc::encode` | `BinaryEncoder<'c, C = BinaryCode>`, `BinaryEncodeWorkspace`, `WeightedEncoder<'c, F, C = WeightedCode<F>>`, `WeightedEncodeWorkspace<F>` |
| `ldpc::decode` | `Outcome<R>`, `BpReport`, `BinaryDecoder<'g, L>`, `BinaryWorkspace<L>`, `BatchWorkspace<L>`, `decode_batch_into`, *(parallel)* `decode_batch_par_into`, `QaryDecoder<'g, F>`, `QaryWorkspace<F>` |
| `ldpc::window` | `WindowReport`, `BinaryWindowPlan`, `BinaryWindowDecoder<'c, 'p, L>`, `BinaryWindowWorkspace<L>`, `QaryWindowPlan<F>`, `QaryWindowDecoder<'c, 'p, F>`, `QaryWindowWorkspace<F>` |
| `ldpc::recover` | `RecoveryReport`, `BinaryErasureDecoder<'c>`, `BinaryErasureWorkspace`, `WeightedErasureDecoder<'c, F>`, `WeightedErasureWorkspace<F>`, `BinaryRecoveryPlan<'c>`, `BinaryRecoveryWorkspace`, `WeightedRecoveryPlan<'c, F>`, `WeightedRecoveryWorkspace<F>` |
| `ldpc::rate` | `RatePlan`, `MAX_EVIDENCE_OBS`, `transmit_binary_into`, `transmit_bits_into`, `transmit_weighted_into`, `dematch_binary_into`, `dematch_qary_into`, `BinaryHarq<L>`, `QaryHarq<F>` |

## Error Classification (`A3`)

| Class | Conditions | Mechanism |
| --- | --- | --- |
| `E1` | Field capabilities, sealed presentations, `Llr` types, `ResidualBridge` | Trait bounds / compile-time checks |
| `E3` | Wrong word/message/syndrome/observation/output/batch lengths; `shifts.len() != base_rows * base_cols`; duplicate or OOB `information_set` / `erased`; incompatible workspace shape or plan identity; non-positive/non-finite check parameters | Contextual `#[track_caller]` panic before mutating caller outputs |
| `E4` | Malformed CSR/matrix/protograph/lifting/coupling/PEG/component/window parameters; geometry overflow / allocation failure; singular valid-shaped `information_set` (`Matrix(NotInformationSet)`); unpacked byte `> 1` (`InvalidBit`); shortened filler mismatch; HARQ round/capacity/contradiction; `InfeasibleComponent`; BP faults; `InconsistentObservations`; `Underdetermined` | `Result<_, error::Error>` |
| Normal | Redundant or logical-zero checks; rank deficiency; `n = 0`/`k = 0`/`k = n`; punctures; non-converged BP | Valid object or `Ok(Outcome::Tentative(..))` |

Every `Error` variant must be constructed by library code.

## Crate-Local Invariants

- **Authoritative sparse graph & logical zero rows:** Expanded `TannerGraph` / `WeightedTannerGraph<F>` is authoritative for membership and decoding; algebraic zero rows remain tracked in `logical_checks` + `active_to_logical` so `Syndrome` preserves supplied check count and row order.
- **Deterministic sparse certification (`X7`):** `Certified::default_information_set()` uses deterministic degree-1 peeling + rectangular Schur `gfm::Ple` independent of SIMD tier, word size, or host.
- **Binary representation seam:** Unpacked `&[u8]` strictly validates `<= 1` (`InvalidBit`); packed buffers use LSB-first `fgf::ops::bits` layout.
- **GLDPC separation:** `expanded_decoder` runs SPC BP on `H_exp`; `ComponentDecoder` runs exact log-domain syndrome-trellis MAP (`std`), requires identical canonical RREF subspaces per degree (`AmbiguousComponentRule`), and detects global infeasibility (`alpha_d(0) == -inf`).
- **Genuine causal sliding window:** Terminated SC-LDPC only; freezes committed boundary with exact `±INFINITY` / point-mass and feeds unaccumulated original channel observations to undecided sections; verifies global mother-code syndrome for `Verified`.
- **Erasure classification:** Always check consistency (`Hybrid`) before `Underdetermined` whenever residual rows exist; `RecoveryPlan` warms each workspace so steady-state replay allocates 0 bytes.
- **Code layout & `A4`:** `lib.rs` and every `mod.rs` hold declarations/docs/re-exports only; steady-state zero-alloc guarantees are proven in `tests/zero_alloc.rs`.
