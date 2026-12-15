//! Quasi-cyclic protograph lifting, spatially-coupled ensembles, deterministic
//! progressive-edge-growth (PEG) graphs, and verified standard parity-check
//! constructions.

mod peg;
mod protograph;
mod spatial;
mod wifi;

pub use peg::{peg_binary, peg_weighted};
pub use protograph::Protograph;
pub use spatial::{CouplingBoundary, SpatialCode};
pub use wifi::{wifi_802_11n_rate_half, wifi_802_11n_rate_half_protograph};
