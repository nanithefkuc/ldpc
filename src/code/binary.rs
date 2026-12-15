use super::bits::validate_bits_slice;
use super::{Certified, private};
use crate::alloc_util::try_reserve_vec;
use crate::certify;
use crate::error::Error;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::convert::Infallible;
use fgraph::GraphError;
use fgraph::topology::TannerGraph;
use gfm::bits::BitMatrix;
use linear_code::code::{Code, Gf1, Membership, Symbol, Syndrome};

/// Binary sparse parity-check code over [`Gf1`], backed by [`TannerGraph`].
///
/// The active graph stores only non-empty check rows so it satisfies `fgraph`'s
/// non-empty support invariant, while `logical_check_count` and
/// `active_to_logical` preserve the complete supplied check presentation
/// (including any algebraic zero rows).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryCode {
    graph: TannerGraph,
    logical_checks: usize,
    active_to_logical: Option<Box<[u32]>>,
}

impl BinaryCode {
    /// Wraps a resident [`TannerGraph`] with identity logical-to-active check mapping.
    #[must_use]
    pub fn from_graph(graph: TannerGraph) -> Self {
        let logical_checks = graph.check_count() as usize;
        Self {
            graph,
            logical_checks,
            active_to_logical: None,
        }
    }

    /// Constructs a [`BinaryCode`] from strict canonical CSR check arrays.
    ///
    /// Rejects partial CSR buffer slices (`check_offsets[0] != 0` or
    /// `*check_offsets.last() != check_vars.len()`), empty rows, duplicate
    /// variables within a row, and out-of-range indices.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonzeroCsrStart`] if `check_offsets[0] != 0`,
    /// [`Error::TrailingCsrEntries`] if `check_vars.len()` exceeds the final
    /// offset, or [`Error::Graph`] / [`Error::Capacity`] when the CSR arrays are
    /// otherwise malformed or exceed `u32` graph limits.
    pub fn from_csr(
        variables: usize,
        check_offsets: &[usize],
        check_vars: &[u32],
    ) -> Result<Self, Error> {
        let vars_u32 = u32::try_from(variables).map_err(|_| Error::Capacity {
            rows: check_offsets.len().saturating_sub(1),
            cols: variables,
        })?;
        validate_strict_csr_bounds(check_offsets, check_vars.len())?;
        let graph = TannerGraph::from_csr(vars_u32, check_offsets, check_vars)?;
        Ok(Self::from_graph(graph))
    }

    /// Constructs a [`BinaryCode`] from logical CSR check rows that may include
    /// empty (all-zero) check rows.
    ///
    /// Active non-empty rows populate `graph`; empty rows are omitted from
    /// `graph` while retained in `logical_check_count` and `active_to_logical`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonzeroCsrStart`] if `check_offsets[0] != 0`,
    /// [`Error::TrailingCsrEntries`] if `check_vars.len()` exceeds the final
    /// offset, or [`Error::Graph`], [`Error::Capacity`], or
    /// [`Error::Allocation`] on malformed rows, overflow, or reservation failure.
    pub fn from_logical_csr(
        variables: usize,
        check_offsets: &[usize],
        check_vars: &[u32],
    ) -> Result<Self, Error> {
        let vars_u32 = u32::try_from(variables).map_err(|_| Error::Capacity {
            rows: check_offsets.len().saturating_sub(1),
            cols: variables,
        })?;
        validate_strict_csr_bounds(check_offsets, check_vars.len())?;
        let logical_checks = check_offsets.len() - 1;
        let _ = u32::try_from(logical_checks).map_err(|_| Error::Capacity {
            rows: logical_checks,
            cols: variables,
        })?;

        let mut active_offsets = Vec::new();
        active_offsets.push(0usize);
        let mut active_vars = Vec::new();
        let mut mapping = Vec::new();
        let mut has_zero_rows = false;

        for row in 0..logical_checks {
            let entries = &check_vars[check_offsets[row]..check_offsets[row + 1]];
            if entries.is_empty() {
                has_zero_rows = true;
                continue;
            }
            active_vars
                .try_reserve(entries.len())
                .map_err(|_| Error::Allocation {
                    bytes: entries.len().saturating_mul(core::mem::size_of::<u32>()),
                })?;
            active_vars.extend_from_slice(entries);
            active_offsets.push(active_vars.len());
            mapping.push(u32::try_from(row).expect("logical_checks fits u32"));
        }

        let graph = TannerGraph::from_csr(vars_u32, &active_offsets, &active_vars)?;
        let active_to_logical = if has_zero_rows {
            Some(mapping.into_boxed_slice())
        } else {
            None
        };
        Ok(Self {
            graph,
            logical_checks,
            active_to_logical,
        })
    }

    /// Builds a [`BinaryCode`] from a dense bit-packed parity-check matrix `H`.
    ///
    /// All-zero rows are omitted from the operational [`TannerGraph`] while
    /// preserving the full `H.rows()` logical check presentation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if dimensions exceed `u32`, [`Error::Allocation`]
    /// if exact storage reservation fails, or [`Error::Graph`] on graph errors.
    pub fn from_parity_check(matrix: &BitMatrix) -> Result<Self, Error> {
        let rows = matrix.rows();
        let cols = matrix.cols();
        let cols_u32 = u32::try_from(cols).map_err(|_| Error::Capacity { rows, cols })?;
        let _ = u32::try_from(rows).map_err(|_| Error::Capacity { rows, cols })?;

        let mut offsets = try_reserve_vec::<usize>(rows.saturating_add(1))?;
        offsets.push(0);
        let mut vars = Vec::new();
        let mut mapping = Vec::new();
        let mut has_zero_rows = false;

        for row in 0..rows {
            let row_start = vars.len();
            for col in 0..cols {
                if matrix.get(row, col) {
                    vars.push(u32::try_from(col).expect("cols fits u32"));
                }
            }
            if vars.len() == row_start {
                has_zero_rows = true;
            } else {
                offsets.push(vars.len());
                mapping.push(u32::try_from(row).expect("rows fits u32"));
            }
        }

        let graph = TannerGraph::from_csr(cols_u32, &offsets, &vars)?;
        let active_to_logical = if has_zero_rows {
            Some(mapping.into_boxed_slice())
        } else {
            None
        };
        Ok(Self {
            graph,
            logical_checks: rows,
            active_to_logical,
        })
    }

    pub(crate) fn from_graph_with_mapping(
        graph: TannerGraph,
        logical_checks: usize,
        active_to_logical: Option<Box<[u32]>>,
    ) -> Self {
        debug_assert_eq!(
            active_to_logical
                .as_ref()
                .map_or(logical_checks, |m| m.len()),
            graph.check_count() as usize
        );
        Self {
            graph,
            logical_checks,
            active_to_logical,
        }
    }

    /// Borrows the active non-empty [`TannerGraph`].
    #[inline]
    #[must_use]
    pub const fn graph(&self) -> &TannerGraph {
        &self.graph
    }

    /// Number of variable coordinates `n`.
    #[inline]
    #[must_use]
    pub const fn variable_count(&self) -> usize {
        self.graph.variable_count() as usize
    }

    /// Number of active non-empty check rows in [`Self::graph`].
    #[inline]
    #[must_use]
    pub const fn active_check_count(&self) -> usize {
        self.graph.check_count() as usize
    }

    /// Total advertised logical check rows (including any zero rows).
    #[inline]
    #[must_use]
    pub const fn logical_check_count(&self) -> usize {
        self.logical_checks
    }

    /// Number of non-zero incidences in [`Self::graph`].
    #[inline]
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.graph.edge_count() as usize
    }

    /// Maps an active check index `0..active_check_count()` to its logical row
    /// index `0..logical_check_count()`, or `None` if `active >= active_check_count()`.
    #[inline]
    #[must_use]
    pub fn logical_check_of(&self, active: usize) -> Option<usize> {
        if active >= self.active_check_count() {
            return None;
        }
        match &self.active_to_logical {
            None => Some(active),
            Some(map) => Some(map[active] as usize),
        }
    }

    /// Borrows the active-to-logical check index table when any logical zero rows exist.
    ///
    /// Returns `None` when every logical row is active (identity mapping).
    #[inline]
    #[must_use]
    pub fn active_to_logical(&self) -> Option<&[u32]> {
        self.active_to_logical.as_deref()
    }

    /// Materializes the complete `logical_check_count() × variable_count()` parity-check
    /// matrix as a bit-packed [`BitMatrix`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if the matrix geometry exceeds [`BitMatrix`] limits.
    pub fn to_bit_matrix(&self) -> Result<BitMatrix, Error> {
        let mut matrix = BitMatrix::zeros(self.logical_checks, self.variable_count())
            .map_err(Error::from_gfm_capacity)?;
        for active in 0..self.active_check_count() {
            let logical = self.logical_check_of(active).expect("active in range");
            if let Some(vars) = self.graph.check_neighbors(active as u32) {
                for &var in vars {
                    matrix.set(logical, var as usize, true);
                }
            }
        }
        Ok(matrix)
    }

    /// Evaluates the logical binary syndrome on canonical unpacked bytes (`0 | 1`).
    ///
    /// Validates `bits` before modifying `out`. Logical zero rows write `0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any element of `bits` is greater than `1`.
    ///
    /// # Panics
    ///
    /// Panics if `bits.len() != self.variable_count()` or
    /// `out.len() != self.logical_check_count()`.
    #[track_caller]
    pub fn syndrome_hard_into(&self, bits: &[u8], out: &mut [u8]) -> Result<(), Error> {
        assert_eq!(
            bits.len(),
            self.variable_count(),
            "BinaryCode::syndrome_hard_into: bits length {} does not match code length {}",
            bits.len(),
            self.variable_count()
        );
        assert_eq!(
            out.len(),
            self.logical_checks,
            "BinaryCode::syndrome_hard_into: out length {} does not match check count {}",
            out.len(),
            self.logical_checks
        );
        validate_bits_slice(bits)?;
        out.fill(0);
        for active in 0..self.active_check_count() {
            let logical = self.logical_check_of(active).expect("active in range");
            let mut parity = 0u8;
            if let Some(vars) = self.graph.check_neighbors(active as u32) {
                for &var in vars {
                    parity ^= bits[var as usize];
                }
            }
            out[logical] = parity;
        }
        Ok(())
    }

    /// Reports whether canonical unpacked bytes (`0 | 1`) satisfy all parity checks.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any byte in `bits` is greater than `1`.
    ///
    /// # Panics
    ///
    /// Panics if `bits.len() != self.variable_count()`.
    #[track_caller]
    pub fn is_codeword_hard(&self, bits: &[u8]) -> Result<bool, Error> {
        assert_eq!(
            bits.len(),
            self.variable_count(),
            "BinaryCode::is_codeword_hard: bits length {} does not match code length {}",
            bits.len(),
            self.variable_count()
        );
        validate_bits_slice(bits)?;
        Ok(self.graph.is_codeword_hard(bits))
    }

    /// Algebraically certifies exact rank and dimension for this binary code.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] or [`Error::Allocation`] if certification
    /// storage cannot be represented or reserved.
    pub fn certify(&self) -> Result<Certified<Self>, Error> {
        let cert = certify::certify_binary(self)?;
        Ok(Certified::from_parts(
            self.clone(),
            cert.rank,
            cert.independent_active_rows,
            cert.default_info_set,
        ))
    }
}

impl Code for BinaryCode {
    type Field = Gf1;

    fn length(&self) -> usize {
        self.variable_count()
    }
}

impl Membership for BinaryCode {
    type Workspace = ();
    type Error = Infallible;

    fn membership_workspace(&self) -> Result<(), Infallible> {
        Ok(())
    }

    fn contains(&self, word: &[Symbol<Self>], _workspace: &mut ()) -> Result<bool, Infallible> {
        assert_eq!(
            word.len(),
            self.variable_count(),
            "BinaryCode::contains: word length {} does not match code length {}",
            word.len(),
            self.variable_count()
        );
        Ok(self.graph.is_codeword_scalar::<Gf1>(word))
    }
}

impl Syndrome for BinaryCode {
    type Workspace = ();
    type Error = Infallible;

    fn check_count(&self) -> usize {
        self.logical_checks
    }

    fn syndrome_workspace(&self) -> Result<(), Infallible> {
        Ok(())
    }

    fn syndrome_into(
        &self,
        word: &[Symbol<Self>],
        out: &mut [Symbol<Self>],
        _workspace: &mut (),
    ) -> Result<(), Infallible> {
        assert_eq!(
            word.len(),
            self.variable_count(),
            "BinaryCode::syndrome_into: word length {} does not match code length {}",
            word.len(),
            self.variable_count()
        );
        assert_eq!(
            out.len(),
            self.logical_checks,
            "BinaryCode::syndrome_into: out length {} does not match check count {}",
            out.len(),
            self.logical_checks
        );
        out.fill(fgf::Elem::<Gf1>::ZERO);
        for active in 0..self.active_check_count() {
            let logical = self.logical_check_of(active).expect("active in range");
            out[logical] = self.graph.eval_check_scalar::<Gf1>(active as u32, word);
        }
        Ok(())
    }
}

impl private::Sealed for BinaryCode {}

impl super::BinaryPresentation for BinaryCode {
    #[inline]
    fn binary_code(&self) -> &BinaryCode {
        self
    }
}

pub(crate) fn validate_strict_csr_bounds(offsets: &[usize], vars_len: usize) -> Result<(), Error> {
    if offsets.is_empty() {
        return Err(Error::Graph(GraphError::CsrOffsetsEmpty));
    }
    if offsets[0] != 0 {
        return Err(Error::NonzeroCsrStart { actual: offsets[0] });
    }
    for (idx, pair) in offsets.windows(2).enumerate() {
        if pair[1] < pair[0] {
            return Err(Error::Graph(GraphError::CsrOffsetsNotMonotone {
                row: idx + 1,
                previous: pair[0],
                current: pair[1],
            }));
        }
    }
    for (row, pair) in offsets.windows(2).enumerate() {
        if pair[1] > vars_len {
            return Err(Error::Graph(GraphError::CsrRowRangePastEnd {
                row,
                end: pair[1],
                len: vars_len,
            }));
        }
    }
    let last = *offsets.last().expect("non-empty offsets");
    if last < vars_len {
        return Err(Error::TrailingCsrEntries {
            expected: last,
            actual: vars_len,
        });
    }
    Ok(())
}
