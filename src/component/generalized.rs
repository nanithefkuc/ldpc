use super::local::{LocalCode, MAX_COMPONENT_RANK};
use crate::alloc_util::try_reserve_vec;
use crate::certify;
use crate::code::{BinaryCode, BinaryPresentation, Certified, private};
use crate::decode::BinaryDecoder;
use crate::error::Error;
use alloc::boxed::Box;
use alloc::vec::Vec;
use bp_engine::Schedule;
use bp_engine::binary::SingleParity;
use core::convert::Infallible;
use fgf::ops::bits;
use fgraph::GraphError;
use fgraph::topology::TannerGraph;
use linear_code::code::{Code, Gf1, Membership, Symbol, Syndrome};
use softmetric::llr::Llr;

/// Generalized LDPC (GLDPC) binary linear code built from a super-check
/// [`TannerGraph`] whose check nodes enforce local [`LocalCode`] constraints.
///
/// The super-check graph records each super-check's sorted variable sockets and
/// aligned per-check [`LocalCode`] presentation, while [`Self::expanded`]
/// materializes every local parity-check row into a canonical scalar
/// [`BinaryCode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneralizedCode {
    super_graph: TannerGraph,
    expanded: BinaryCode,
    components: Box<[LocalCode]>,
}

impl GeneralizedCode {
    /// Constructs a heterogeneous [`GeneralizedCode`] over `variables`
    /// variable coordinates from `(sockets, component)` super-check pairs.
    ///
    /// Unsorted socket slices are canonicalized ascending and each attached
    /// [`LocalCode`] has its columns permuted identically so socket position
    /// aligns with [`TannerGraph::check_neighbors`] on [`Self::super_graph`].
    ///
    /// # Errors
    ///
    /// - [`Error::Capacity`] if `variables` or check counts overflow `u32` or
    ///   matrix limits.
    /// - [`Error::ComponentWidth`] if `sockets.len() != component.width()`.
    /// - [`Error::Graph`] if any socket index is `>= variables`, duplicated
    ///   within a super-check, or overflows graph edge limits.
    /// - [`Error::Allocation`] if heap reservation fails.
    pub fn new(variables: usize, super_checks: &[(&[u32], LocalCode)]) -> Result<Self, Error> {
        let vars_u32 = u32::try_from(variables).map_err(|_| Error::Capacity {
            rows: super_checks.len(),
            cols: variables,
        })?;
        let _ = u32::try_from(super_checks.len()).map_err(|_| Error::Capacity {
            rows: super_checks.len(),
            cols: variables,
        })?;

        let offsets_len = super_checks.len().checked_add(1).ok_or(Error::Capacity {
            rows: super_checks.len(),
            cols: variables,
        })?;
        let mut super_offsets = try_reserve_vec::<usize>(offsets_len)?;
        super_offsets.push(0);
        let mut super_vars = Vec::new();
        let mut components = try_reserve_vec::<LocalCode>(super_checks.len())?;

        let mut pairs: Vec<(u32, usize)> = Vec::new();
        let mut old_for_sorted: Vec<usize> = Vec::new();

        for (check_idx, (sockets, comp)) in super_checks.iter().enumerate() {
            if sockets.len() != comp.width() {
                return Err(Error::ComponentWidth {
                    check: check_idx,
                    degree: sockets.len(),
                    width: comp.width(),
                });
            }

            pairs.clear();
            pairs
                .try_reserve(sockets.len())
                .map_err(|_| Error::Allocation {
                    bytes: sockets
                        .len()
                        .saturating_mul(core::mem::size_of::<(u32, usize)>()),
                })?;
            for (old_pos, &var) in sockets.iter().enumerate() {
                if var >= vars_u32 {
                    return Err(Error::Graph(GraphError::CsrColumnOutOfRange {
                        row: check_idx,
                        column: u64::from(var),
                        columns: u64::from(vars_u32),
                    }));
                }
                pairs.push((var, old_pos));
            }

            pairs.sort_unstable_by_key(|&(var, _)| var);
            if let Some(pair) = pairs.windows(2).find(|p| p[0].0 == p[1].0) {
                return Err(Error::Graph(GraphError::DuplicateVariable {
                    var: u64::from(pair[0].0),
                }));
            }

            old_for_sorted.clear();
            old_for_sorted
                .try_reserve(pairs.len())
                .map_err(|_| Error::Allocation {
                    bytes: pairs.len().saturating_mul(core::mem::size_of::<usize>()),
                })?;
            super_vars
                .try_reserve(pairs.len())
                .map_err(|_| Error::Allocation {
                    bytes: pairs.len().saturating_mul(core::mem::size_of::<u32>()),
                })?;
            for &(var, old_pos) in &pairs {
                super_vars.push(var);
                old_for_sorted.push(old_pos);
            }
            super_offsets.push(super_vars.len());
            components.push(comp.permute_columns(&old_for_sorted)?);
        }

        let super_graph = TannerGraph::from_csr(vars_u32, &super_offsets, &super_vars)?;
        let components = components.into_boxed_slice();
        let expanded = build_expanded_code(&super_graph, &components)?;
        Ok(Self {
            super_graph,
            expanded,
            components,
        })
    }

    /// Constructs a homogeneous [`GeneralizedCode`] assigning a copy of
    /// `component` to every check node of `super_graph`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ComponentWidth`] if any super-check has degree
    /// different from `component.width()`, or [`Error::Capacity`] /
    /// [`Error::Allocation`] / [`Error::Graph`] if expansion fails.
    pub fn homogeneous(super_graph: TannerGraph, component: LocalCode) -> Result<Self, Error> {
        let super_checks = super_graph.check_count() as usize;
        let expected_width = component.width();
        for check in 0..super_graph.check_count() {
            let degree = super_graph.check_neighbors(check).map_or(0, <[u32]>::len);
            if degree != expected_width {
                return Err(Error::ComponentWidth {
                    check: check as usize,
                    degree,
                    width: expected_width,
                });
            }
        }

        let mut components = try_reserve_vec::<LocalCode>(super_checks)?;
        if super_checks > 0 {
            for _ in 1..super_checks {
                components.push(component.clone());
            }
            components.push(component);
        }
        let components = components.into_boxed_slice();
        let expanded = build_expanded_code(&super_graph, &components)?;
        Ok(Self {
            super_graph,
            expanded,
            components,
        })
    }

    /// Borrows the super-check factor graph (one check node per component).
    #[inline]
    #[must_use]
    pub const fn super_graph(&self) -> &TannerGraph {
        &self.super_graph
    }

    /// Borrows the expanded scalar parity-check [`BinaryCode`].
    #[inline]
    #[must_use]
    pub const fn expanded(&self) -> &BinaryCode {
        &self.expanded
    }

    /// Number of variable coordinates `n`.
    #[inline]
    #[must_use]
    pub const fn variable_count(&self) -> usize {
        self.super_graph.variable_count() as usize
    }

    /// Number of super-check nodes in [`Self::super_graph`].
    #[inline]
    #[must_use]
    pub const fn super_check_count(&self) -> usize {
        self.super_graph.check_count() as usize
    }

    /// Borrows the socket-aligned [`LocalCode`] attached to `super_check`, or
    /// `None` if `super_check >= self.super_check_count()`.
    #[inline]
    #[must_use]
    pub fn component(&self, super_check: usize) -> Option<&LocalCode> {
        self.components.get(super_check)
    }

    /// Borrows the full slice of socket-aligned [`LocalCode`] components,
    /// indexed by super-check ID.
    #[inline]
    #[must_use]
    pub fn components(&self) -> &[LocalCode] {
        &self.components
    }

    /// Counts how many super-checks are satisfied by the unpacked binary word
    /// `bits` (`0 | 1`, evaluated mod 2).
    ///
    /// # Panics
    ///
    /// Panics if `bits.len() != self.variable_count()`.
    #[must_use]
    #[track_caller]
    pub fn satisfied_super_checks(&self, bits: &[u8]) -> u32 {
        assert_eq!(
            bits.len(),
            self.variable_count(),
            "GeneralizedCode::satisfied_super_checks: bits length {} does not match variable count {}",
            bits.len(),
            self.variable_count()
        );

        let mut satisfied = 0u32;
        for (check_idx, comp) in self.components.iter().enumerate() {
            let sockets = self
                .super_graph
                .check_neighbors(check_idx as u32)
                .expect("super_check index in range");
            let ok = if comp.rank() <= MAX_COMPONENT_RANK {
                let mut syndrome = 0u32;
                for (local_col, &var) in sockets.iter().enumerate() {
                    if (bits[var as usize] & 1) != 0 {
                        syndrome ^= comp
                            .col_syndrome_mask(local_col)
                            .expect("col in bounds and rank <= MAX_COMPONENT_RANK");
                    }
                }
                syndrome == 0
            } else {
                let rref = comp.canonical_rref();
                let mut all_zero = true;
                for r in 0..comp.rank() {
                    let mut parity = 0u8;
                    for (local_col, &var) in sockets.iter().enumerate() {
                        if rref.get(r, local_col) {
                            parity ^= bits[var as usize] & 1;
                        }
                    }
                    if parity != 0 {
                        all_zero = false;
                        break;
                    }
                }
                all_zero
            };
            if ok {
                satisfied += 1;
            }
        }
        satisfied
    }

    /// Algebraically certifies exact rank and dimension of this generalized
    /// code using [`Self::expanded`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] or [`Error::Allocation`] if certification
    /// storage cannot be represented or reserved.
    pub fn certify(&self) -> Result<Certified<Self>, Error> {
        let cert = certify::certify_binary(&self.expanded)?;
        Ok(Certified::from_parts(
            self.clone(),
            cert.rank,
            cert.independent_active_rows,
            cert.default_info_set,
        ))
    }

    /// Constructs a whole-graph binary belief-propagation decoder over the
    /// expanded scalar parity-check presentation [`Self::expanded`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if `schedule` is invalid (for
    /// example, [`Schedule::LayeredWindow`] with `span == 0`).
    #[inline]
    pub fn expanded_decoder<L: Llr>(
        &self,
        check: SingleParity,
        schedule: Schedule,
        max_iterations: u32,
    ) -> Result<BinaryDecoder<'_, L>, Error> {
        BinaryDecoder::new(&self.expanded, check, schedule, max_iterations)
    }

    /// Constructs a generalized syndrome-trellis component MAP decoder over
    /// [`Self::super_graph`].
    ///
    /// # Errors
    ///
    /// - Returns [`Error::BeliefPropagation`] if `schedule` is invalid (for
    ///   example, [`Schedule::LayeredWindow`] with `span == 0`).
    /// - Returns [`Error::ComponentStateSpace`] if any super-check has rank
    ///   exceeding [`MAX_COMPONENT_RANK`] or trellis storage overflows.
    /// - Returns [`Error::AmbiguousComponentRule`] if two super-checks of the
    ///   same degree have distinct [`LocalCode::canonical_rref`] subspaces.
    /// - Returns [`Error::Capacity`] or [`Error::Allocation`] if lookup tables
    ///   cannot be represented or reserved.
    ///
    /// # Panics
    ///
    /// Panics unless `scale` is finite and strictly positive.
    #[cfg(feature = "std")]
    #[cfg_attr(docsrs, doc(cfg(feature = "std")))]
    #[track_caller]
    pub fn component_decoder<L: Llr>(
        &self,
        scale: f32,
        schedule: Schedule,
        max_iterations: u32,
    ) -> Result<super::siso::ComponentDecoder<'_, L>, Error> {
        super::siso::ComponentDecoder::new(self, scale, schedule, max_iterations)
    }
}

fn build_expanded_code(
    super_graph: &TannerGraph,
    components: &[LocalCode],
) -> Result<BinaryCode, Error> {
    let variables = super_graph.variable_count() as usize;
    let total_rows = components
        .iter()
        .try_fold(0usize, |acc, comp| {
            acc.checked_add(comp.raw_matrix().rows())
        })
        .ok_or(Error::Capacity {
            rows: usize::MAX,
            cols: variables,
        })?;
    let offsets_len = total_rows.checked_add(1).ok_or(Error::Capacity {
        rows: total_rows,
        cols: variables,
    })?;
    let mut exp_offsets = try_reserve_vec::<usize>(offsets_len)?;
    exp_offsets.push(0);
    let mut exp_vars = Vec::new();

    for (check_idx, comp) in components.iter().enumerate() {
        let check_u32 = u32::try_from(check_idx).map_err(|_| Error::Capacity {
            rows: components.len(),
            cols: variables,
        })?;
        let sockets = super_graph
            .check_neighbors(check_u32)
            .expect("super_check index in range");
        let raw = comp.raw_matrix();
        debug_assert_eq!(sockets.len(), raw.cols());
        for row in 0..raw.rows() {
            let row_weight = bits::weight(raw.row(row), raw.cols());
            exp_vars
                .try_reserve(row_weight)
                .map_err(|_| Error::Allocation {
                    bytes: row_weight.saturating_mul(core::mem::size_of::<u32>()),
                })?;
            for (local_col, &var) in sockets.iter().enumerate() {
                if raw.get(row, local_col) {
                    exp_vars.push(var);
                }
            }
            exp_offsets.push(exp_vars.len());
        }
    }

    BinaryCode::from_logical_csr(variables, &exp_offsets, &exp_vars)
}

impl Code for GeneralizedCode {
    type Field = Gf1;

    fn length(&self) -> usize {
        self.expanded.length()
    }
}

impl Membership for GeneralizedCode {
    type Workspace = ();
    type Error = Infallible;

    fn membership_workspace(&self) -> Result<(), Infallible> {
        self.expanded.membership_workspace()
    }

    fn contains(&self, word: &[Symbol<Self>], workspace: &mut ()) -> Result<bool, Infallible> {
        self.expanded.contains(word, workspace)
    }
}

impl Syndrome for GeneralizedCode {
    type Workspace = ();
    type Error = Infallible;

    fn check_count(&self) -> usize {
        self.expanded.check_count()
    }

    fn syndrome_workspace(&self) -> Result<(), Infallible> {
        self.expanded.syndrome_workspace()
    }

    fn syndrome_into(
        &self,
        word: &[Symbol<Self>],
        out: &mut [Symbol<Self>],
        workspace: &mut (),
    ) -> Result<(), Infallible> {
        self.expanded.syndrome_into(word, out, workspace)
    }
}

impl private::Sealed for GeneralizedCode {}

impl BinaryPresentation for GeneralizedCode {
    #[inline]
    fn binary_code(&self) -> &BinaryCode {
        &self.expanded
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::bits_to_word_into;
    use alloc::vec;
    use fgf::Elem;
    use gfm::bits::BitMatrix;
    use linear_code::code::Dimension;

    #[test]
    fn unsorted_sockets_are_equivalent_to_prepermuted_sorted_sockets() {
        let mut h = BitMatrix::zeros(2, 4).unwrap();
        // Local row 0 checks sockets 0 ^ 1; local row 1 checks sockets 1 ^ 2 ^ 3.
        h.set(0, 0, true);
        h.set(0, 1, true);
        h.set(1, 1, true);
        h.set(1, 2, true);
        h.set(1, 3, true);
        let comp = LocalCode::from_parity_check(h).unwrap();

        // Unsorted sockets [4, 1, 5, 0] -> sorted [0, 1, 4, 5], old_for_sorted = [3, 1, 0, 2].
        let g_unsorted = GeneralizedCode::new(6, &[(&[4, 1, 5, 0], comp.clone())]).unwrap();
        let perm_comp = comp.permute_columns(&[3, 1, 0, 2]).unwrap();
        let g_sorted = GeneralizedCode::new(6, &[(&[0, 1, 4, 5], perm_comp)]).unwrap();

        assert_eq!(g_unsorted, g_sorted);
        assert_eq!(
            g_unsorted.super_graph().check_neighbors(0),
            Some(&[0u32, 1, 4, 5][..])
        );

        // Local row 0 enforces x[4] ^ x[1] = 0; row 1 enforces x[1] ^ x[5] ^ x[0] = 0.
        let good = [1u8, 1, 0, 1, 1, 0];
        let bad = [1u8, 1, 0, 1, 0, 0];
        assert_eq!(g_unsorted.satisfied_super_checks(&good), 1);
        assert_eq!(g_unsorted.satisfied_super_checks(&bad), 0);

        let mut word = [Elem::<Gf1>::ZERO; 6];
        bits_to_word_into(&good, &mut word).unwrap();
        assert!(g_unsorted.contains(&word, &mut ()).unwrap());
        bits_to_word_into(&bad, &mut word).unwrap();
        assert!(!g_unsorted.contains(&word, &mut ()).unwrap());
    }

    #[test]
    fn validation_errors_in_generalized_new_and_homogeneous() {
        let h74 = LocalCode::hamming(3).unwrap();
        assert_eq!(
            GeneralizedCode::new(usize::MAX, &[]),
            Err(Error::Capacity {
                rows: 0,
                cols: usize::MAX
            })
        );
        assert_eq!(
            GeneralizedCode::new(10, &[(&[0, 1, 2], h74.clone())]),
            Err(Error::ComponentWidth {
                check: 0,
                degree: 3,
                width: 7
            })
        );
        assert_eq!(
            GeneralizedCode::new(7, &[(&[0, 1, 2, 3, 4, 5, 7], h74.clone())]),
            Err(Error::Graph(GraphError::CsrColumnOutOfRange {
                row: 0,
                column: 7,
                columns: 7,
            }))
        );
        assert_eq!(
            GeneralizedCode::new(7, &[(&[3, 1, 2, 3, 4, 5, 6], h74.clone())]),
            Err(Error::Graph(GraphError::DuplicateVariable { var: 3 }))
        );

        let graph = TannerGraph::from_csr(7, &[0, 3, 7], &[0, 1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(
            GeneralizedCode::homogeneous(graph, h74),
            Err(Error::ComponentWidth {
                check: 0,
                degree: 3,
                width: 7
            })
        );
    }

    #[test]
    fn homogeneous_hamming_membership_syndrome_and_certify() {
        let h74 = LocalCode::hamming(3).unwrap();
        // Two [7, 4] Hamming super-checks sharing variable 0 over 13 variables.
        let graph = TannerGraph::from_csr(
            13,
            &[0, 7, 14],
            &[0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12],
        )
        .unwrap();
        let gldpc = GeneralizedCode::homogeneous(graph, h74).unwrap();

        assert_eq!(gldpc.length(), 13);
        assert_eq!(gldpc.variable_count(), 13);
        assert_eq!(gldpc.super_check_count(), 2);
        assert_eq!(gldpc.components().len(), 2);
        assert!(gldpc.component(0).is_some());
        assert!(gldpc.component(2).is_none());
        assert_eq!(gldpc.check_count(), 6);
        assert_eq!(gldpc.binary_code(), gldpc.expanded());

        let cert = gldpc.certify().unwrap();
        assert_eq!(cert.rank(), 6);
        assert_eq!(cert.dimension(), 7);
        assert_eq!(cert.default_information_set().len(), 7);
        assert_eq!(cert.independent_active_rows().len(), 6);

        // [1, 1, 1, 0, 0, 0, 0] is a Hamming [7, 4] codeword on both halves.
        let both_good = [1u8, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0];
        assert_eq!(gldpc.satisfied_super_checks(&both_good), 2);
        let mut word = [Elem::<Gf1>::ZERO; 13];
        bits_to_word_into(&both_good, &mut word).unwrap();
        cert.membership_workspace().unwrap();
        assert!(cert.contains(&word, &mut ()).unwrap());
        let mut syn = [Elem::<Gf1>::ONE; 6];
        cert.syndrome_workspace().unwrap();
        cert.syndrome_into(&word, &mut syn, &mut ()).unwrap();
        assert_eq!(syn, [Elem::<Gf1>::ZERO; 6]);

        // Corrupt variable 7 so only super-check 0 stays satisfied.
        let one_bad = [1u8, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
        assert_eq!(gldpc.satisfied_super_checks(&one_bad), 1);
        bits_to_word_into(&one_bad, &mut word).unwrap();
        assert!(!cert.contains(&word, &mut ()).unwrap());
        cert.syndrome_into(&word, &mut syn, &mut ()).unwrap();
        // Second super-check starts at check index 3; variable 7 has col 1 in it (syndrome bit 1 -> row 4).
        assert_eq!(syn[0..3], [Elem::<Gf1>::ZERO; 3]);
        assert_ne!(syn[3..6], [Elem::<Gf1>::ZERO; 3]);
    }

    #[test]
    fn logical_zero_rows_and_high_rank_super_check() {
        // Empty super-checks endpoint.
        let empty = GeneralizedCode::new(3, &[]).unwrap();
        assert_eq!(empty.super_check_count(), 0);
        assert_eq!(empty.check_count(), 0);
        assert_eq!(empty.satisfied_super_checks(&[1, 0, 1]), 0);
        assert_eq!(empty.certify().unwrap().dimension(), 3);

        // Component with an explicit all-zero row between two active rows.
        let mut h_with_zero = BitMatrix::zeros(3, 3).unwrap();
        h_with_zero.set(0, 0, true);
        h_with_zero.set(0, 1, true);
        // row 1 is all zero
        h_with_zero.set(2, 1, true);
        h_with_zero.set(2, 2, true);
        let comp = LocalCode::from_parity_check(h_with_zero).unwrap();
        let code = GeneralizedCode::new(3, &[(&[0, 1, 2], comp)]).unwrap();
        assert_eq!(code.expanded().logical_check_count(), 3);
        assert_eq!(code.expanded().active_check_count(), 2);
        let mut word = [Elem::<Gf1>::ZERO; 3];
        bits_to_word_into(&[1, 0, 0], &mut word).unwrap();
        let mut syn = [Elem::<Gf1>::ONE; 3];
        code.syndrome_into(&word, &mut syn, &mut ()).unwrap();
        assert_eq!(
            syn,
            [Elem::<Gf1>::ONE, Elem::<Gf1>::ZERO, Elem::<Gf1>::ZERO]
        );

        // Super-check with rank > MAX_COMPONENT_RANK.
        let rank = MAX_COMPONENT_RANK + 1;
        let width = rank + 1;
        let mut h_hi = BitMatrix::zeros(rank, width).unwrap();
        for r in 0..rank {
            h_hi.set(r, r, true);
            h_hi.set(r, width - 1, true);
        }
        let hi_comp = LocalCode::from_parity_check(h_hi).unwrap();
        let sockets: Vec<u32> = (0..width as u32).collect();
        let hi_code = GeneralizedCode::new(width, &[(&sockets, hi_comp)]).unwrap();
        let ones = vec![1u8; width];
        assert_eq!(hi_code.satisfied_super_checks(&ones), 1);
        let mut bad = ones;
        bad[0] = 0;
        assert_eq!(hi_code.satisfied_super_checks(&bad), 0);
    }

    #[test]
    #[should_panic(
        expected = "GeneralizedCode::satisfied_super_checks: bits length 2 does not match variable count 3"
    )]
    fn satisfied_super_checks_panics_on_length_mismatch() {
        let code = GeneralizedCode::new(3, &[]).unwrap();
        let _ = code.satisfied_super_checks(&[0, 1]);
    }

    #[test]
    fn expanded_decoder_works_in_no_std() {
        let h74 = LocalCode::hamming(3).unwrap();
        let graph = TannerGraph::from_csr(
            13,
            &[0, 7, 14],
            &[0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12],
        )
        .unwrap();
        let gldpc = GeneralizedCode::homogeneous(graph, h74).unwrap();

        assert_eq!(
            gldpc
                .expanded_decoder::<f32>(
                    SingleParity::sum_product(),
                    Schedule::LayeredWindow { span: 0 },
                    8,
                )
                .unwrap_err(),
            Error::BeliefPropagation(bp_engine::DecodeError::InvalidScheduleSpan)
        );

        let dec = gldpc
            .expanded_decoder::<f32>(SingleParity::sum_product(), Schedule::Layered, 12)
            .unwrap();
        assert_eq!(dec.code(), gldpc.expanded());
        let mut ws = dec.workspace().unwrap();

        // Valid codeword [1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0] with soft flip on bit 1.
        let expected = [1u8, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0];
        let mut obs = [5.0f32; 13];
        for (idx, &bit) in expected.iter().enumerate() {
            if bit == 1 {
                obs[idx] = -5.0;
            }
        }
        obs[1] = 0.4;

        let mut out = [0u8; 13];
        let outcome = dec.decode_bits_into(&obs, &mut out, &mut ws).unwrap();
        assert!(outcome.is_verified());
        assert_eq!(out, expected);
        assert!(ws.aposteriori().is_some());
    }
}
