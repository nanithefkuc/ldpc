//! Coordinate rate matching, shortening/puncturing plans, and HARQ combining.

mod binary;
mod plan;
mod qary;

pub use binary::{BinaryHarq, dematch_binary_into, transmit_binary_into, transmit_bits_into};
pub use plan::{MAX_EVIDENCE_OBS, RatePlan};
pub use qary::{QaryHarq, dematch_qary_into, transmit_weighted_into};
