//! Exact erasure recovery decoders and fixed-pattern recovery plans.

mod binary;
mod plan;
mod report;
mod weighted;

pub use binary::{BinaryErasureDecoder, BinaryErasureWorkspace};
pub use plan::{
    BinaryRecoveryPlan, BinaryRecoveryWorkspace, WeightedRecoveryPlan, WeightedRecoveryWorkspace,
};
pub use report::RecoveryReport;
pub use weighted::{WeightedErasureDecoder, WeightedErasureWorkspace};
