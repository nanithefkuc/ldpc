use super::binary::validate_strict_csr_bounds;
use super::{Certified, private};
use crate::alloc_util::try_reserve_vec;
use crate::certify;
use crate::error::Error;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::convert::Infallible;
use fgf::{Elem, Field, FieldBuffer};
use fgraph::topology::WeightedTannerGraph;
use fgraph::weight::Weighted;
use gfm::dense::Matrix;
use linear_code::code::{Code, Membership, Symbol, Syndrome};

/// Non-binary / weighted sparse parity-check code over `F: fgf::Field`,
/// backed by [`WeightedTannerGraph<F>`].
///
/// Mirrors [`super::BinaryCode`]: non-empty checks populate `graph`, while any
/// logical zero rows remain tracked in `logical_check_count` and
/// `active_to_logical`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightedCode<F: Field> {
    graph: WeightedTannerGraph<F>,
    logical_checks: usize,
    active_to_logical: Option<Box<[u32]>>,
}

impl<F: Field> WeightedCode<F> {
    /// Wraps a resident [`WeightedTannerGraph`] with identity logical-to-active mapping.
    #[must_use]
    pub fn from_graph(graph: WeightedTannerGraph<F>) -> Self {
        let logical_checks = graph.check_count() as usize;
        Self {
            graph,
            logical_checks,
            active_to_logical: None,
        }
    }

    /// Constructs a [`WeightedCode`] from strict canonical CSR arrays and non-zero weights.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonzeroCsrStart`] if `check_offsets[0] != 0`,
    /// [`Error::TrailingCsrEntries`] if `check_vars.len()` exceeds the final
    /// offset, or [`Error::Graph`] / [`Error::Capacity`] on malformed CSR inputs
    /// or overflow.
    pub fn from_csr(
        variables: usize,
        check_offsets: &[usize],
        check_vars: &[u32],
        check_weights: &[Weighted<F>],
    ) -> Result<Self, Error> {
        let vars_u32 = u32::try_from(variables).map_err(|_| Error::Capacity {
            rows: check_offsets.len().saturating_sub(1),
            cols: variables,
        })?;
        validate_strict_csr_bounds(check_offsets, check_vars.len())?;
        let graph =
            WeightedTannerGraph::from_csr(vars_u32, check_offsets, check_vars, check_weights)?;
        Ok(Self::from_graph(graph))
    }

    /// Constructs a [`WeightedCode`] from logical CSR check rows that may contain empty rows.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonzeroCsrStart`] if `check_offsets[0] != 0`,
    /// [`Error::TrailingCsrEntries`] if `check_vars.len()` exceeds the final
    /// offset, or [`Error::Graph`], [`Error::Capacity`], or [`Error::Allocation`]
    /// on invalid inputs or overflow.
    pub fn from_logical_csr(
        variables: usize,
        check_offsets: &[usize],
        check_vars: &[u32],
        check_weights: &[Weighted<F>],
    ) -> Result<Self, Error> {
        let vars_u32 = u32::try_from(variables).map_err(|_| Error::Capacity {
            rows: check_offsets.len().saturating_sub(1),
            cols: variables,
        })?;
        if check_vars.len() != check_weights.len() {
            return Err(Error::Graph(fgraph::GraphError::EdgeLengthMismatch {
                support: check_vars.len(),
                weights: check_weights.len(),
            }));
        }
        validate_strict_csr_bounds(check_offsets, check_vars.len())?;
        let logical_checks = check_offsets.len() - 1;
        let _ = u32::try_from(logical_checks).map_err(|_| Error::Capacity {
            rows: logical_checks,
            cols: variables,
        })?;

        let mut active_offsets = Vec::new();
        active_offsets.push(0);
        let mut active_vars = Vec::new();
        let mut active_weights = Vec::new();
        let mut mapping = Vec::new();
        let mut has_zero_rows = false;

        for row in 0..logical_checks {
            let start = check_offsets[row];
            let end = check_offsets[row + 1];
            if start == end {
                has_zero_rows = true;
                continue;
            }
            let len = end - start;
            active_vars
                .try_reserve(len)
                .map_err(|_| Error::Allocation {
                    bytes: len.saturating_mul(core::mem::size_of::<u32>()),
                })?;
            active_weights
                .try_reserve(len)
                .map_err(|_| Error::Allocation {
                    bytes: len.saturating_mul(core::mem::size_of::<Weighted<F>>()),
                })?;
            active_vars.extend_from_slice(&check_vars[start..end]);
            active_weights.extend_from_slice(&check_weights[start..end]);
            active_offsets.push(active_vars.len());
            mapping.push(u32::try_from(row).expect("logical_checks fits u32"));
        }

        let graph = WeightedTannerGraph::from_csr(
            vars_u32,
            &active_offsets,
            &active_vars,
            &active_weights,
        )?;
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

    pub(crate) fn from_graph_with_mapping(
        graph: WeightedTannerGraph<F>,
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

    /// Borrows the active non-empty [`WeightedTannerGraph`].
    #[inline]
    #[must_use]
    pub const fn graph(&self) -> &WeightedTannerGraph<F> {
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

    /// Number of non-zero edges in [`Self::graph`].
    #[inline]
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.graph.edge_count() as usize
    }

    /// Maps an active check index `0..active_check_count()` to its logical row index.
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
    #[inline]
    #[must_use]
    pub fn active_to_logical(&self) -> Option<&[u32]> {
        self.active_to_logical.as_deref()
    }
}

impl<F: FieldBuffer> WeightedCode<F> {
    /// Builds a [`WeightedCode`] from a dense parity-check [`Matrix<F>`].
    ///
    /// All-zero rows are omitted from the operational graph while preserved in
    /// `logical_check_count` and `active_to_logical`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`], [`Error::Allocation`], or [`Error::Graph`]
    /// if dimensions exceed `u32` or storage reservation fails.
    pub fn from_parity_check(matrix: &Matrix<F>) -> Result<Self, Error> {
        let rows = matrix.rows();
        let cols = matrix.cols();
        let cols_u32 = u32::try_from(cols).map_err(|_| Error::Capacity { rows, cols })?;
        let _ = u32::try_from(rows).map_err(|_| Error::Capacity { rows, cols })?;

        let mut offsets = try_reserve_vec::<usize>(rows.saturating_add(1))?;
        offsets.push(0);
        let mut vars = Vec::new();
        let mut weights = Vec::new();
        let mut mapping = Vec::new();
        let mut has_zero_rows = false;

        for row in 0..rows {
            let row_start = vars.len();
            for col in 0..cols {
                let elem = matrix.get(row, col);
                if let Some(weight) = Weighted::new(elem) {
                    vars.push(u32::try_from(col).expect("cols fits u32"));
                    weights.push(weight);
                }
            }
            if vars.len() == row_start {
                has_zero_rows = true;
            } else {
                offsets.push(vars.len());
                mapping.push(u32::try_from(row).expect("rows fits u32"));
            }
        }

        let graph = WeightedTannerGraph::from_csr(cols_u32, &offsets, &vars, &weights)?;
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

    /// Materializes the complete `logical_check_count() × variable_count()` parity-check
    /// matrix as a dense [`Matrix<F>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if the matrix geometry exceeds [`Matrix`] limits.
    pub fn to_dense(&self) -> Result<Matrix<F>, Error> {
        let mut matrix = Matrix::zeros(self.logical_checks, self.variable_count())
            .map_err(Error::from_gfm_capacity)?;
        let topo = self.graph.topology();
        for active in 0..self.active_check_count() {
            let logical = self.logical_check_of(active).expect("active in range");
            if let (Some(vars), Some(weights)) = (
                topo.check_neighbors(active as u32),
                self.graph.check_weights(active as u32),
            ) {
                for (&var, &w) in vars.iter().zip(weights) {
                    matrix.set(logical, var as usize, w.get());
                }
            }
        }
        Ok(matrix)
    }

    /// Algebraically certifies exact rank and dimension for this weighted code.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] or [`Error::Allocation`] if certification
    /// storage cannot be represented or reserved.
    pub fn certify(&self) -> Result<Certified<Self>, Error> {
        let cert = certify::certify_weighted(self)?;
        Ok(Certified::from_parts(
            self.clone(),
            cert.rank,
            cert.independent_active_rows,
            cert.default_info_set,
        ))
    }
}

impl<F: Field> Code for WeightedCode<F> {
    type Field = F;

    fn length(&self) -> usize {
        self.variable_count()
    }
}

impl<F: Field> Membership for WeightedCode<F> {
    type Workspace = ();
    type Error = Infallible;

    fn membership_workspace(&self) -> Result<(), Infallible> {
        Ok(())
    }

    fn contains(&self, word: &[Symbol<Self>], _workspace: &mut ()) -> Result<bool, Infallible> {
        assert_eq!(
            word.len(),
            self.variable_count(),
            "WeightedCode::contains: word length {} does not match code length {}",
            word.len(),
            self.variable_count()
        );
        Ok(self.graph.is_codeword_scalar(word))
    }
}

impl<F: Field> Syndrome for WeightedCode<F> {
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
            "WeightedCode::syndrome_into: word length {} does not match code length {}",
            word.len(),
            self.variable_count()
        );
        assert_eq!(
            out.len(),
            self.logical_checks,
            "WeightedCode::syndrome_into: out length {} does not match check count {}",
            out.len(),
            self.logical_checks
        );
        out.fill(Elem::<F>::ZERO);
        for active in 0..self.active_check_count() {
            let logical = self.logical_check_of(active).expect("active in range");
            out[logical] = self.graph.eval_check_scalar(active as u32, word);
        }
        Ok(())
    }
}

impl<F: Field> private::Sealed for WeightedCode<F> {}

impl<F: Field> super::WeightedPresentation<F> for WeightedCode<F> {
    #[inline]
    fn weighted_code(&self) -> &WeightedCode<F> {
        self
    }
}
