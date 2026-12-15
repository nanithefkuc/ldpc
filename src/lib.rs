//! Sparse linear parity-check codes (`ldpc`): binary, non-binary `GF(2^m)`,
//! quasi-cyclic / protograph, spatially-coupled, and generalized LDPC codecs.
//!
//! `ldpc` composes sparse factor graphs from `fgraph`, exact finite-field and
//! matrix algebra from `fgf` and `gfm`, linear-code capability contracts from
//! `linear-code`, likelihood representations from `softmetric`, coordinate
//! rate-matching schedules from `ratematch`, and iterative message-passing
//! engines from `bp-engine` inside `#![forbid(unsafe_code)]` and `#![no_std]` +
//! `alloc`.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod alloc_util;
mod certify;
pub mod code;
pub mod component;
pub mod construction;
pub mod decode;
pub mod encode;
pub mod error;
pub mod rate;
pub mod recover;
pub mod window;
