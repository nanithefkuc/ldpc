//! Causal terminated sliding-window belief-propagation decoding for
//! spatially-coupled LDPC codes.

mod binary;
mod plan;
mod qary;

pub use binary::{BinaryWindowDecoder, BinaryWindowWorkspace};
pub use plan::{BinaryWindowPlan, QaryWindowPlan, WindowReport};
pub use qary::{QaryWindowDecoder, QaryWindowWorkspace};
