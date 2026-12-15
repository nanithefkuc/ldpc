//! Sparse parity-check code presentations, binary representation bridges, and
//! algebraic rank certification.

mod binary;
mod bits;
mod certified;
mod weighted;

pub use binary::BinaryCode;
pub use bits::{bits_to_word_into, word_to_bits_into};
pub(crate) use bits::{pack_word_checked, unpack_word_checked, validate_bits_slice};
pub(crate) use certified::private;
pub use certified::{BinaryPresentation, Certified, WeightedPresentation};
pub use weighted::WeightedCode;
