use crate::error::Error;
use fgf::Elem;
use fgf::ops::bits as bit_ops;
use linear_code::code::Gf1;
use linear_code::matrix::{packed_to_word_into, word_to_packed_into};

#[inline]
pub(crate) fn validate_bits_slice(bits: &[u8]) -> Result<(), Error> {
    for (index, &value) in bits.iter().enumerate() {
        if value > 1 {
            return Err(Error::InvalidBit { index, value });
        }
    }
    Ok(())
}

/// Converts canonical unpacked binary bytes (`0 | 1`) into typed `Elem<Gf1>` symbols.
///
/// Validates every element of `bits` before mutating `out`, so an
/// [`Error::InvalidBit`] failure leaves `out` unchanged.
///
/// # Errors
///
/// Returns [`Error::InvalidBit`] if any byte in `bits` is greater than `1`.
///
/// # Panics
///
/// Panics if `bits.len() != out.len()`.
#[track_caller]
pub fn bits_to_word_into(bits: &[u8], out: &mut [Elem<Gf1>]) -> Result<(), Error> {
    assert_eq!(
        bits.len(),
        out.len(),
        "bits_to_word_into: bits length {} does not match out length {}",
        bits.len(),
        out.len()
    );
    validate_bits_slice(bits)?;
    for (dst, &b) in out.iter_mut().zip(bits) {
        *dst = if b == 0 {
            Elem::<Gf1>::ZERO
        } else {
            Elem::<Gf1>::ONE
        };
    }
    Ok(())
}

/// Converts typed `Elem<Gf1>` symbols into canonical unpacked binary bytes (`0 | 1`).
///
/// # Panics
///
/// Panics if `word.len() != out.len()`.
#[track_caller]
pub fn word_to_bits_into(word: &[Elem<Gf1>], out: &mut [u8]) {
    assert_eq!(
        word.len(),
        out.len(),
        "word_to_bits_into: word length {} does not match out length {}",
        word.len(),
        out.len()
    );
    for (dst, &sym) in out.iter_mut().zip(word) {
        *dst = u8::from(!sym.is_zero());
    }
}

#[inline]
pub(crate) fn pack_word_checked(word: &[Elem<Gf1>], packed_out: &mut [u8], bit_len: usize) {
    assert_eq!(
        word.len(),
        bit_len,
        "pack_word_checked: word length {} does not match bit_len {bit_len}",
        word.len()
    );
    assert!(
        packed_out.len() >= bit_ops::bytes_for(bit_len),
        "pack_word_checked: packed buffer length {} smaller than required {} bytes",
        packed_out.len(),
        bit_ops::bytes_for(bit_len)
    );
    word_to_packed_into(word, packed_out);
}

#[inline]
pub(crate) fn unpack_word_checked(packed: &[u8], word_out: &mut [Elem<Gf1>], bit_len: usize) {
    assert_eq!(
        word_out.len(),
        bit_len,
        "unpack_word_checked: word length {} does not match bit_len {bit_len}",
        word_out.len()
    );
    assert!(
        packed.len() >= bit_ops::bytes_for(bit_len),
        "unpack_word_checked: packed buffer length {} smaller than required {} bytes",
        packed.len(),
        bit_ops::bytes_for(bit_len)
    );
    packed_to_word_into(packed, word_out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_bit_and_packed_round_trips() {
        let bits = [0u8, 1, 1, 0, 1, 0, 0, 1, 1];
        let mut word = [Elem::<Gf1>::ZERO; 9];
        bits_to_word_into(&bits, &mut word).unwrap();
        let mut back = [0u8; 9];
        word_to_bits_into(&word, &mut back);
        assert_eq!(back, bits);

        let mut sentinel = [Elem::<Gf1>::ONE; 3];
        assert_eq!(
            bits_to_word_into(&[0, 2, 1], &mut sentinel),
            Err(Error::InvalidBit { index: 1, value: 2 })
        );
        assert_eq!(sentinel, [Elem::<Gf1>::ONE; 3]);

        let mut packed = [0xAAu8; 3];
        pack_word_checked(&word, &mut packed, 9);
        assert_eq!(packed[0], 0b1001_0110);
        assert_eq!(packed[1], 0b0000_0001);
        assert_eq!(packed[2], 0xAA);

        let mut unpacked = [Elem::<Gf1>::ZERO; 9];
        unpack_word_checked(&[0b1001_0110, 0xFF], &mut unpacked, 9);
        assert_eq!(unpacked, word);
    }

    #[test]
    #[should_panic(expected = "bits_to_word_into: bits length 2 does not match out length 3")]
    fn bits_to_word_panics_on_length_mismatch() {
        let mut out = [Elem::<Gf1>::ZERO; 3];
        let _ = bits_to_word_into(&[0, 1], &mut out);
    }

    #[test]
    #[should_panic(expected = "word_to_bits_into: word length 3 does not match out length 2")]
    fn word_to_bits_panics_on_length_mismatch() {
        let mut out = [0u8; 2];
        word_to_bits_into(&[Elem::<Gf1>::ZERO; 3], &mut out);
    }
}
