//! Whole-graph soft belief-propagation decoders and outcome types.

mod batch;
mod binary;
mod outcome;
mod qary;
mod qc;

#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub use batch::decode_batch_par_into;
pub use batch::{BatchWorkspace, decode_batch_into};
pub use binary::{BinaryDecoder, BinaryWorkspace};
pub use outcome::{BpReport, Outcome};
pub use qary::{QaryDecoder, QaryWorkspace};
