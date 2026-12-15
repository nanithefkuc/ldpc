//! Generalized LDPC (GLDPC) local component codes and super-check factor graphs.

mod generalized;
mod local;
#[cfg(feature = "std")]
mod siso;

pub use generalized::GeneralizedCode;
pub use local::{LocalCode, MAX_COMPONENT_RANK};
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub use siso::{ComponentDecoder, ComponentWorkspace};
