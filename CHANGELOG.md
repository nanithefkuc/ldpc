# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1] - 2026-12-25

### Changed

- Added injective rate-matching schedule fast paths that skip redundant
  contradiction-preflight passes during binary and q-ary dematching and HARQ
  combining. [#6](https://github.com/nanithefkuc/ldpc/issues/6).
- Migrated integration tests to `wchannel v0.2.1` source-domain and erasure
  helpers.

## [0.1.0] - 2026-12-21

### Added

- Initial `ldpc` (`ldpc-codec`) Layer-4 crate for binary, non-binary
  `GF(2^m)`, quasi-cyclic / protograph, spatially-coupled, and generalized LDPC
  codes (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`,
  `#![warn(missing_docs)]`, MSRV `1.93`, edition `2024`).
- `ldpc::error`: crate-wide `#[non_exhaustive]` `Error` taxonomy forwarding
  `fgraph`, `linear-code`, `softmetric`, `ratematch`, and `bp-engine` errors
  alongside LDPC construction, certification, encoding, GLDPC component,
  windowing, HARQ, and erasure-recovery conditions.
- `ldpc::code`: sparse `BinaryCode` and `WeightedCode<F>` presentations
  preserving logical check counts and active-to-logical zero-row mappings,
  algebraic `Certified<C>` rank/information-set certification via deterministic
  degree-1 peeling and rectangular Schur PLE decomposition, sealed
  `BinaryPresentation` / `WeightedPresentation<F>` traits, and validated
  `bits_to_word_into` / `word_to_bits_into` bit-representation bridges.
- `ldpc::construction`: `Protograph<W>` shift-matrix / multi-edge constructors
  and binary/weighted circulant lifting, `SpatialCode<C>` with
  `CouplingBoundary::{Terminated, TailBiting}`, deterministic girth-maximizing
  `peg_binary` / `peg_weighted`, and IEEE 802.11n `(648, 324)` rate-1/2 QC-LDPC
  constructors (`wifi_802_11n_rate_half_protograph`, `wifi_802_11n_rate_half`).
- `ldpc::component`: `LocalCode` (`from_parity_check`, `single_parity`,
  `hamming`, `extended_hamming`) with canonical RREF equivalence and
  `MAX_COMPONENT_RANK`, `GeneralizedCode` super-check expansion and
  `expanded_decoder`, plus (`std`-gated) `ComponentDecoder` /
  `ComponentWorkspace` executing log-domain syndrome-trellis MAP updates.
- `ldpc::encode`: systematic `BinaryEncoder` and `WeightedEncoder` with
  pre-warmed `BinaryEncodeWorkspace` / `WeightedEncodeWorkspace<F>`, pure
  triangular accumulator, Richardson–Urbanke approximate triangulation, and
  dense PLE systematic fallback across arbitrary caller `information_set`
  permutations, plus unpacked bit and LSB-first packed encoding entry points.
- `ldpc::decode`: whole-graph `BinaryDecoder` / `BinaryWorkspace<L>`
  (`decode_soft_into`, `decode_bits_into`), transactional `BatchWorkspace<L>`
  and `decode_batch_into` (plus `parallel`-gated `decode_batch_par_into`),
  non-binary `QaryDecoder` / `QaryWorkspace<F>`, and `Outcome<R>` / `BpReport`.
- `ldpc::window`: causal terminated SC-LDPC `BinaryWindowPlan` and
  `QaryWindowPlan<F>` with template deduplication, plus reusable-workspace
  `BinaryWindowDecoder` and `QaryWindowDecoder` freezing committed boundaries
  with exact certainties and reporting global mother-code verification in
  `WindowReport`.
- `ldpc::recover`: adaptive `BinaryErasureDecoder` / `WeightedErasureDecoder`
  combining degree-1 peeling with `gfm::hybrid::Hybrid` inactivation solving
  and consistency-before-underdetermination checking, plus pre-warmed
  fixed-pattern `BinaryRecoveryPlan` / `WeightedRecoveryPlan` and
  `RecoveryReport`.
- `ldpc::rate`: validated `RatePlan` coordinate schedule/shortening bindings,
  filler-checked `transmit_binary_into` / `transmit_bits_into` /
  `transmit_weighted_into`, transactional widened single-shot
  `dematch_binary_into` / `dematch_qary_into`, and multi-round `BinaryHarq` /
  `QaryHarq` combiners bounded by `MAX_EVIDENCE_OBS`.

### Changed

- Raised runtime SemVer caret floors to `fgf = "4.5.0"`, `gfm = "2.3.0"`,
  `fgraph = "0.1.1"`, `softmetric = "0.1.1"`, `ratematch = "0.1.1"`,
  `linear-code = "0.2.1"`, and `bp-engine = "0.1.1"`, and refreshed
  `Cargo.lock` and `AGENTS.md`.
- Updated `certify_binary` to preserve right-to-left dual-diagonal parity
  columns in default information sets, added the safe bit-sliced
  `QcDualDiagEncoder` fast path for quasi-cyclic codes, and added the safe
  `Z`-lane striped layered `QcLayeredPlan` fast path composing
  `softmetric::ops::min_sum_extrinsic_striped` (`#2`).
- Added mother-edge-indexed warm-start `c2v` message carry-over across
  overlapping SC-LDPC sliding windows, added an exact probability-domain BCJR
  fast path in `src/component/siso.rs`, replaced byte-per-bit binary erasure
  recovery with reusable flat peeling plus bit-packed `gfm::bits`
  (`BitPle::redecompose`), and added reusable `Hybrid` / `ScalarElimPlan`
  weighted erasure recovery (`#3`).

### Fixed

- Fixed strict CSR bounds diagnostics in `BinaryCode::{from_csr, from_logical_csr}`
  and `WeightedCode::{from_csr, from_logical_csr}`: nonzero starting offsets now
  report `Error::NonzeroCsrStart`, trailing column entries past the final offset
  now report `Error::TrailingCsrEntries`, and row range overruns report the
  first offending row with ordered `CsrRowRangePastEnd { row, end, len }` fields.
