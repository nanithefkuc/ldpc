use crate::alloc_util::{alloc_boxed_filled, try_reserve_vec};
use crate::error::Error;
use alloc::boxed::Box;
use gfm::bits::{BitMatrix, Ple, PleScratch};

/// Maximum independent check rank supported by compact 32-bit column syndrome
/// masks and exact syndrome-trellis component decoding (`2^12 = 4096` states).
pub const MAX_COMPONENT_RANK: usize = 12;

/// Local binary linear component code attached to a super-check of a
/// generalized LDPC graph.
///
/// Retains both the caller-supplied raw parity-check matrix and its canonical
/// reduced row echelon form (RREF) of shape `rank × width`. Subspace
/// equivalence is checked by comparing [`LocalCode::canonical_rref`], while
/// [`PartialEq`] compares both raw and canonical matrices.
#[derive(Debug, Clone)]
pub struct LocalCode {
    raw_h: BitMatrix,
    indep_h: BitMatrix,
    width: usize,
    rank: usize,
    col_masks: Option<Box<[u32]>>,
}

impl PartialEq for LocalCode {
    fn eq(&self, other: &Self) -> bool {
        self.raw_h == other.raw_h && self.indep_h == other.indep_h
    }
}

impl Eq for LocalCode {}

impl LocalCode {
    /// Builds a [`LocalCode`] from an explicit bit-packed parity-check matrix `H`.
    ///
    /// Preserves all supplied rows (including dependent or zero rows) in
    /// [`Self::raw_matrix`], while reducing `H` via GF(2) PLE decomposition to
    /// extract the canonical `rank × width` RREF matrix. Rank-zero matrices are
    /// valid and yield a `0 × width` canonical RREF.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] when `h.cols() == 0` or matrix dimensions
    /// cannot be represented, and [`Error::Allocation`] if heap reservation fails.
    pub fn from_parity_check(h: BitMatrix) -> Result<Self, Error> {
        let width = h.cols();
        if width == 0 {
            return Err(Error::Capacity {
                rows: h.rows(),
                cols: 0,
            });
        }

        let mut scratch = PleScratch::new();
        let ple = Ple::decompose(h.clone(), &mut scratch);
        let rank = ple.rank();
        let mut full_rref = BitMatrix::zeros(h.rows(), width).map_err(Error::from_gfm_capacity)?;
        ple.rref_into(&mut full_rref);

        let row_bytes = full_rref.row_bytes();
        let packed_len = rank.checked_mul(row_bytes).ok_or(Error::Capacity {
            rows: rank,
            cols: width,
        })?;
        let mut packed = try_reserve_vec::<u8>(packed_len)?;
        for r in 0..rank {
            packed.extend_from_slice(full_rref.row(r));
        }
        let indep_h =
            BitMatrix::from_rows(rank, width, &packed).map_err(Error::from_gfm_capacity)?;

        let col_masks = if rank <= MAX_COMPONENT_RANK {
            let mut masks = alloc_boxed_filled(width, 0u32)?;
            for (col, slot) in masks.iter_mut().enumerate() {
                let mut mask = 0u32;
                for r in 0..rank {
                    if indep_h.get(r, col) {
                        mask |= 1u32 << r;
                    }
                }
                *slot = mask;
            }
            Some(masks)
        } else {
            None
        };

        Ok(Self {
            raw_h: h,
            indep_h,
            width,
            rank,
            col_masks,
        })
    }

    /// Constructs a single-parity-check (`1 × width` all-ones) component code.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if `width == 0` or exceeds [`BitMatrix`]
    /// limits, or [`Error::Allocation`] if reservation fails.
    pub fn single_parity(width: usize) -> Result<Self, Error> {
        if width == 0 {
            return Err(Error::Capacity { rows: 1, cols: 0 });
        }
        let mut h = BitMatrix::zeros(1, width).map_err(Error::from_gfm_capacity)?;
        for col in 0..width {
            h.set(0, col, true);
        }
        Self::from_parity_check(h)
    }

    /// Constructs the binary Hamming component code of redundancy `order`
    /// (`order × ((1 << order) - 1)` parity-check matrix).
    ///
    /// Column `j` stores the binary expansion of `j + 1` LSB-first across rows
    /// `0..order`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidHammingOrder`] when `order` is outside `2..=16`,
    /// or [`Error::Capacity`] / [`Error::Allocation`] on resource limits.
    pub fn hamming(order: usize) -> Result<Self, Error> {
        if !(2..=16).contains(&order) {
            return Err(Error::InvalidHammingOrder { order });
        }
        let width = (1usize << order) - 1;
        let mut h = BitMatrix::zeros(order, width).map_err(Error::from_gfm_capacity)?;
        for col in 0..width {
            let value = col + 1;
            for row in 0..order {
                if ((value >> row) & 1) != 0 {
                    h.set(row, col, true);
                }
            }
        }
        Self::from_parity_check(h)
    }

    /// Constructs the extended binary Hamming component code of redundancy
    /// `order` (`(order + 1) × (1 << order)` parity-check matrix).
    ///
    /// Appends an overall-parity zero column and an all-ones overall-parity
    /// row to the base Hamming matrix.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidHammingOrder`] when `order` is outside `2..=16`,
    /// or [`Error::Capacity`] / [`Error::Allocation`] on resource limits.
    pub fn extended_hamming(order: usize) -> Result<Self, Error> {
        if !(2..=16).contains(&order) {
            return Err(Error::InvalidHammingOrder { order });
        }
        let base_width = (1usize << order) - 1;
        let width = 1usize << order;
        let rows = order + 1;
        let mut h = BitMatrix::zeros(rows, width).map_err(Error::from_gfm_capacity)?;
        for col in 0..base_width {
            let value = col + 1;
            for row in 0..order {
                if ((value >> row) & 1) != 0 {
                    h.set(row, col, true);
                }
            }
        }
        for col in 0..width {
            h.set(order, col, true);
        }
        Self::from_parity_check(h)
    }

    /// Block width (number of local variable sockets) of this component code.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Exact independent parity-check rank `r = rank(H)` of this component code.
    #[inline]
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Borrows the raw parity-check matrix as supplied or constructed.
    #[inline]
    #[must_use]
    pub const fn raw_matrix(&self) -> &BitMatrix {
        &self.raw_h
    }

    /// Borrows the canonical `rank() × width()` RREF parity-check matrix.
    #[inline]
    #[must_use]
    pub const fn canonical_rref(&self) -> &BitMatrix {
        &self.indep_h
    }

    /// Reports whether the local unpacked binary slice `bits` (evaluated mod 2)
    /// satisfies all component parity constraints.
    ///
    /// # Panics
    ///
    /// Panics if `bits.len() != self.width()`.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn contains_bits(&self, bits: &[u8]) -> bool {
        assert_eq!(
            bits.len(),
            self.width,
            "LocalCode::contains_bits: bits length {} does not match width {}",
            bits.len(),
            self.width
        );
        if let Some(masks) = &self.col_masks {
            let mut syndrome = 0u32;
            for (&bit, &mask) in bits.iter().zip(masks.iter()) {
                if (bit & 1) != 0 {
                    syndrome ^= mask;
                }
            }
            syndrome == 0
        } else {
            for r in 0..self.rank {
                let mut parity = 0u8;
                for (c, &bit) in bits.iter().enumerate() {
                    if self.indep_h.get(r, c) {
                        parity ^= bit & 1;
                    }
                }
                if parity != 0 {
                    return false;
                }
            }
            true
        }
    }

    pub(crate) fn permute_columns(&self, old_for_sorted: &[usize]) -> Result<Self, Error> {
        assert_eq!(
            old_for_sorted.len(),
            self.width,
            "LocalCode::permute_columns: permutation length {} does not match width {}",
            old_for_sorted.len(),
            self.width
        );
        for &old_c in old_for_sorted {
            assert!(
                old_c < self.width,
                "LocalCode::permute_columns: source column {old_c} out of bounds for width {}",
                self.width
            );
        }
        if old_for_sorted
            .iter()
            .enumerate()
            .all(|(new_c, &old_c)| new_c == old_c)
        {
            return Ok(self.clone());
        }

        let rows = self.raw_h.rows();
        let mut permuted = BitMatrix::zeros(rows, self.width).map_err(Error::from_gfm_capacity)?;
        for r in 0..rows {
            for (new_c, &old_c) in old_for_sorted.iter().enumerate() {
                if self.raw_h.get(r, old_c) {
                    permuted.set(r, new_c, true);
                }
            }
        }
        Self::from_parity_check(permuted)
    }

    #[inline]
    #[must_use]
    pub(crate) fn col_syndrome_mask(&self, col: usize) -> Option<u32> {
        self.col_masks
            .as_deref()
            .and_then(|masks| masks.get(col).copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn hamming_7_4_and_extended_8_4_properties() {
        let h74 = LocalCode::hamming(3).unwrap();
        assert_eq!(h74.width(), 7);
        assert_eq!(h74.rank(), 3);
        assert_eq!(h74.raw_matrix().rows(), 3);
        assert_eq!(h74.canonical_rref().rows(), 3);
        assert_eq!(h74.canonical_rref().cols(), 7);
        for col in 0..7 {
            assert_eq!(h74.col_syndrome_mask(col), Some((col + 1) as u32));
        }
        assert_eq!(h74.col_syndrome_mask(7), None);

        // Count all 2^7 words; exactly 2^4 = 16 codewords with min nonzero weight 3.
        let mut count = 0usize;
        let mut min_weight = usize::MAX;
        for pattern in 0u8..128 {
            let mut bits = [0u8; 7];
            for (i, slot) in bits.iter_mut().enumerate() {
                *slot = (pattern >> i) & 1;
            }
            if h74.contains_bits(&bits) {
                count += 1;
                let w = pattern.count_ones() as usize;
                if w > 0 {
                    min_weight = min_weight.min(w);
                }
            }
        }
        assert_eq!(count, 16);
        assert_eq!(min_weight, 3);

        let h84 = LocalCode::extended_hamming(3).unwrap();
        assert_eq!(h84.width(), 8);
        assert_eq!(h84.rank(), 4);
        assert_eq!(h84.raw_matrix().rows(), 4);
        assert_eq!(h84.canonical_rref().rows(), 4);
        assert_eq!(h84.canonical_rref().cols(), 8);

        let mut ext_count = 0usize;
        let mut ext_min_weight = usize::MAX;
        for pattern in 0u16..256 {
            let mut bits = [0u8; 8];
            for (i, slot) in bits.iter_mut().enumerate() {
                *slot = ((pattern >> i) & 1) as u8;
            }
            if h84.contains_bits(&bits) {
                ext_count += 1;
                assert_eq!(pattern.count_ones() % 2, 0);
                let w = pattern.count_ones() as usize;
                if w > 0 {
                    ext_min_weight = ext_min_weight.min(w);
                }
            }
        }
        assert_eq!(ext_count, 16);
        assert_eq!(ext_min_weight, 4);
    }

    #[test]
    fn constructors_validate_arguments_and_single_parity() {
        let zero_cols = BitMatrix::zeros(2, 0).unwrap();
        assert_eq!(
            LocalCode::from_parity_check(zero_cols),
            Err(Error::Capacity { rows: 2, cols: 0 })
        );
        assert_eq!(
            LocalCode::single_parity(0),
            Err(Error::Capacity { rows: 1, cols: 0 })
        );
        assert_eq!(
            LocalCode::hamming(1),
            Err(Error::InvalidHammingOrder { order: 1 })
        );
        assert_eq!(
            LocalCode::hamming(17),
            Err(Error::InvalidHammingOrder { order: 17 })
        );
        assert_eq!(
            LocalCode::extended_hamming(0),
            Err(Error::InvalidHammingOrder { order: 0 })
        );
        assert_eq!(
            LocalCode::extended_hamming(17),
            Err(Error::InvalidHammingOrder { order: 17 })
        );

        let spc = LocalCode::single_parity(4).unwrap();
        assert_eq!(spc.width(), 4);
        assert_eq!(spc.rank(), 1);
        assert!(spc.contains_bits(&[1, 0, 1, 0]));
        assert!(!spc.contains_bits(&[1, 0, 0, 0]));
    }

    #[test]
    fn rank_zero_redundant_rows_and_subspace_equivalence() {
        let empty_rows = BitMatrix::zeros(0, 4).unwrap();
        let c_empty = LocalCode::from_parity_check(empty_rows).unwrap();
        assert_eq!(c_empty.width(), 4);
        assert_eq!(c_empty.rank(), 0);
        assert_eq!(c_empty.canonical_rref().rows(), 0);
        assert_eq!(c_empty.col_syndrome_mask(0), Some(0));
        assert!(c_empty.contains_bits(&[1, 0, 1, 1]));

        let all_zero_rows = BitMatrix::zeros(3, 4).unwrap();
        let c_zero = LocalCode::from_parity_check(all_zero_rows).unwrap();
        assert_eq!(c_zero.rank(), 0);
        assert_eq!(c_zero.raw_matrix().rows(), 3);
        assert_eq!(c_zero.canonical_rref(), c_empty.canonical_rref());
        assert_ne!(c_zero, c_empty);
        assert!(c_zero.contains_bits(&[1, 1, 1, 1]));

        // Same subspace with a redundant linear-combination row and zero row.
        let base = LocalCode::hamming(3).unwrap();
        let mut redundant = BitMatrix::zeros(5, 7).unwrap();
        for r in 0..3 {
            for c in 0..7 {
                if base.raw_matrix().get(r, c) {
                    redundant.set(r, c, true);
                }
            }
        }
        // Row 3 = row 0 ^ row 2, Row 4 = all zero.
        for c in 0..7 {
            let v = base.raw_matrix().get(0, c) ^ base.raw_matrix().get(2, c);
            redundant.set(3, c, v);
        }
        let c_red = LocalCode::from_parity_check(redundant).unwrap();
        assert_eq!(c_red.rank(), 3);
        assert_eq!(c_red.raw_matrix().rows(), 5);
        assert_eq!(c_red.canonical_rref(), base.canonical_rref());
        assert_ne!(c_red, base);

        let id_perm = base.permute_columns(&[0, 1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(id_perm, base);
        let swapped = base.permute_columns(&[1, 0, 2, 3, 4, 5, 6]).unwrap();
        // In base Hamming(3), [1, 0, 0, 1, 1, 0, 0] has syndrome 1 ^ 4 ^ 5 = 0.
        // Swapping cols 0 and 1 moves it to [0, 1, 0, 1, 1, 0, 0].
        assert!(swapped.contains_bits(&[0, 1, 0, 1, 1, 0, 0]));
        assert!(!swapped.contains_bits(&[1, 0, 0, 1, 1, 0, 0]));
    }

    #[test]
    fn high_rank_component_disables_masks_and_evaluates_via_rref() {
        let rank = MAX_COMPONENT_RANK + 1;
        let width = rank + 1;
        let mut h = BitMatrix::zeros(rank, width).unwrap();
        for r in 0..rank {
            h.set(r, r, true);
            h.set(r, width - 1, true);
        }
        let code = LocalCode::from_parity_check(h).unwrap();
        assert_eq!(code.rank(), rank);
        assert_eq!(code.width(), width);
        assert_eq!(code.col_syndrome_mask(0), None);

        let ones = vec![1u8; width];
        assert!(code.contains_bits(&ones));
        let mut bad = ones;
        bad[0] = 0;
        assert!(!code.contains_bits(&bad));
    }

    #[test]
    #[should_panic(expected = "LocalCode::contains_bits: bits length 3 does not match width 4")]
    fn contains_bits_panics_on_length_mismatch() {
        let spc = LocalCode::single_parity(4).unwrap();
        let _ = spc.contains_bits(&[0, 1, 0]);
    }
}
