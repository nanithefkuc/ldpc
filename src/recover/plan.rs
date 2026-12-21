use super::report::RecoveryReport;
use crate::alloc_util::{alloc_vec_filled, try_reserve_vec};
use crate::code::{BinaryCode, WeightedCode};
use crate::error::Error;
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use fgf::{Elem, FieldBuffer, FieldElem};
use fgraph::topology::TannerGraph;
use gfm::dense::Matrix;
use gfm::hybrid::{Hybrid, HybridPlan, HybridPlanScratch};
use linear_code::code::Gf1;

pub(crate) type BinaryCarrier =
    fgf::FiniteField<2, 8, fgf::binary::Polynomial<{ fgf::binary::AES }>>;

#[track_caller]
pub(crate) fn validate_and_mark_erased(
    op: &str,
    n: usize,
    erased: &[usize],
    is_erased: &mut [bool],
) {
    debug_assert_eq!(is_erased.len(), n);
    is_erased.fill(false);
    for (idx, &coord) in erased.iter().enumerate() {
        assert!(
            coord < n,
            "{op}: erased coordinate {coord} at index {idx} out of bounds for code length {n}"
        );
        assert!(
            !is_erased[coord],
            "{op}: duplicate erased coordinate {coord} at index {idx}"
        );
        is_erased[coord] = true;
    }
}

#[track_caller]
fn validate_erased_alloc(op: &str, n: usize, erased: &[usize]) -> Result<Vec<bool>, Error> {
    for (idx, &coord) in erased.iter().enumerate() {
        assert!(
            coord < n,
            "{op}: erased coordinate {coord} at index {idx} out of bounds for code length {n}"
        );
    }
    let mut is_erased = alloc_vec_filled(n, false)?;
    validate_and_mark_erased(op, n, erased, &mut is_erased);
    Ok(is_erased)
}

struct BinaryPlanInner {
    values: Matrix<BinaryCarrier>,
    scratch: HybridPlanScratch<BinaryCarrier>,
    rhs_buf: Vec<u8>,
}

/// Pre-warmed reusable workspace for [`BinaryRecoveryPlan`].
///
/// Bound to the specific [`BinaryRecoveryPlan`] that created it via an internal
/// plan identity; steady-state calls to [`BinaryRecoveryPlan::recover_into`]
/// perform zero heap allocations, including on inconsistent observations and
/// replay after failure.
pub struct BinaryRecoveryWorkspace {
    identity: Arc<()>,
    staged: Vec<Elem<Gf1>>,
    inner: Option<BinaryPlanInner>,
}

impl fmt::Debug for BinaryRecoveryWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BinaryRecoveryWorkspace")
            .field("code_len", &self.staged.len())
            .field(
                "unknowns",
                &self.inner.as_ref().map_or(0, |i| i.values.rows()),
            )
            .finish_non_exhaustive()
    }
}

/// Fixed-pattern zero-allocation erasure recovery plan for a [`BinaryCode`].
///
/// Validates full recoverability of the fixed `erased` coordinate set at
/// construction time and pre-warms per-workspace solver analysis inside
/// [`BinaryRecoveryPlan::workspace`].
#[derive(Clone)]
pub struct BinaryRecoveryPlan<'c> {
    code: &'c BinaryCode,
    unknowns: Box<[usize]>,
    survivor_checks: Box<[u32]>,
    touching_survivor_offsets: Box<[usize]>,
    touching_survivor_vars: Box<[u32]>,
    compiled: Option<Arc<HybridPlan<BinaryCarrier>>>,
    identity: Arc<()>,
}

impl fmt::Debug for BinaryRecoveryPlan<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BinaryRecoveryPlan")
            .field("length", &self.code.variable_count())
            .field("erased_count", &self.unknowns.len())
            .field("touching_checks", &self.touching_count())
            .finish_non_exhaustive()
    }
}

impl<'c> BinaryRecoveryPlan<'c> {
    /// Prepares and algebraically verifies a recovery plan for `erased` over `code`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::Underdetermined`] if the erased coordinates cannot be
    ///   uniquely solved from the active parity-check equations.
    /// - Returns [`Error::Capacity`] or [`Error::Allocation`] if matrix or
    ///   heap limits are exceeded.
    ///
    /// # Panics
    ///
    /// Panics if any coordinate in `erased` is `>= code.variable_count()` or
    /// repeats.
    #[track_caller]
    pub fn new(code: &'c BinaryCode, erased: &[usize]) -> Result<Self, Error> {
        let n = code.variable_count();
        let is_erased = validate_erased_alloc("BinaryRecoveryPlan::new", n, erased)?;

        let mut unknowns = try_reserve_vec(erased.len())?;
        let mut var_to_unknown = alloc_vec_filled(n, u32::MAX)?;
        for (coord, &erased_flag) in is_erased.iter().enumerate() {
            if erased_flag {
                let ord = u32::try_from(unknowns.len()).expect("n fits u32");
                unknowns.push(coord);
                var_to_unknown[coord] = ord;
            }
        }

        let identity = Arc::new(());
        if unknowns.is_empty() {
            return Ok(Self {
                code,
                unknowns: Box::new([]),
                survivor_checks: Box::new([]),
                touching_survivor_offsets: Box::new([0]),
                touching_survivor_vars: Box::new([]),
                compiled: None,
                identity,
            });
        }

        let u_len = unknowns.len();
        let graph: &TannerGraph = code.graph();
        let active_checks = code.active_check_count();

        let mut survivor_checks = Vec::new();
        let mut unk_offsets = Vec::new();
        unk_offsets.push(0usize);
        let mut unk_ords = Vec::new();
        let mut surv_offsets = Vec::new();
        surv_offsets.push(0usize);
        let mut surv_vars = Vec::new();

        for check in 0..active_checks {
            let vars = graph.check_neighbors(check as u32).expect("valid check");
            let unk_start = unk_ords.len();
            let surv_start = surv_vars.len();
            for &var in vars {
                let ord = var_to_unknown[var as usize];
                if ord != u32::MAX {
                    unk_ords.push(ord);
                } else {
                    surv_vars.push(var);
                }
            }
            if unk_ords.len() == unk_start {
                surv_vars.truncate(surv_start);
                survivor_checks.push(u32::try_from(check).expect("checks fit u32"));
            } else {
                unk_offsets.push(unk_ords.len());
                surv_offsets.push(surv_vars.len());
            }
        }

        let touching_count = unk_offsets.len() - 1;
        if touching_count == 0 {
            return Err(Error::Underdetermined {
                unknowns: u_len,
                rank: 0,
            });
        }

        let mut probe = Hybrid::<BinaryCarrier>::new(u_len, 1);
        probe.reserve(touching_count);
        for row in 0..touching_count {
            let start = unk_offsets[row];
            let end = unk_offsets[row + 1];
            probe.push_binary_row(&unk_ords[start..end], &[0u8]);
        }
        let compiled = probe.compile_plan();
        if compiled.rank() < u_len {
            return Err(Error::Underdetermined {
                unknowns: u_len,
                rank: compiled.rank(),
            });
        }

        Ok(Self {
            code,
            unknowns: unknowns.into_boxed_slice(),
            survivor_checks: survivor_checks.into_boxed_slice(),
            touching_survivor_offsets: surv_offsets.into_boxed_slice(),
            touching_survivor_vars: surv_vars.into_boxed_slice(),
            compiled: Some(Arc::new(compiled)),
            identity,
        })
    }

    /// Borrows the [`BinaryCode`] this plan recovers against.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'c BinaryCode {
        self.code
    }

    /// Borrows the normalized ascending erased coordinates covered by this plan.
    #[inline]
    #[must_use]
    pub fn erased(&self) -> &[usize] {
        &self.unknowns
    }

    #[inline]
    fn touching_count(&self) -> usize {
        self.touching_survivor_offsets.len() - 1
    }

    #[inline]
    fn touching_survivor_row(&self, row: usize) -> &[u32] {
        let start = self.touching_survivor_offsets[row];
        let end = self.touching_survivor_offsets[row + 1];
        &self.touching_survivor_vars[start..end]
    }

    /// Allocates and pre-warms a reusable [`BinaryRecoveryWorkspace`] for this plan.
    ///
    /// Runs one zero-RHS solve during preparation so the very first call to
    /// [`Self::recover_into`] (including inconsistent inputs and replay after
    /// failure) allocates zero bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] or [`Error::Allocation`] if workspace
    /// storage cannot be represented or reserved.
    pub fn workspace(&self) -> Result<BinaryRecoveryWorkspace, Error> {
        let n = self.code.variable_count();
        let staged = alloc_vec_filled(n, Elem::<Gf1>::ZERO)?;
        let inner = if let Some(compiled) = &self.compiled {
            let u_len = self.unknowns.len();
            let mut values =
                Matrix::<BinaryCarrier>::zeros(u_len, 1).map_err(Error::from_gfm_capacity)?;
            let mut scratch = HybridPlanScratch::new();
            let rhs_buf = alloc_vec_filled(self.touching_count(), 0u8)?;
            let rank = compiled
                .solve_into(&rhs_buf, 1, &mut values, &mut scratch)
                .expect("zero-RHS full-rank erasure system is consistent");
            debug_assert_eq!(rank, u_len);
            Some(BinaryPlanInner {
                values,
                scratch,
                rhs_buf,
            })
        } else {
            None
        };

        Ok(BinaryRecoveryWorkspace {
            identity: Arc::clone(&self.identity),
            staged,
            inner,
        })
    }

    /// Recovers the full codeword from `received` into `out` using this fixed pattern.
    ///
    /// Leaves `out` unmodified on `Err`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InconsistentObservations`] if the surviving symbols
    /// contradict any parity constraint.
    ///
    /// # Panics
    ///
    /// Panics if `received.len() != self.code().variable_count()`,
    /// `out.len() != self.code().variable_count()`, or `workspace` was created
    /// for a different recovery plan.
    #[track_caller]
    pub fn recover_into(
        &self,
        received: &[Elem<Gf1>],
        out: &mut [Elem<Gf1>],
        workspace: &mut BinaryRecoveryWorkspace,
    ) -> Result<RecoveryReport, Error> {
        let n = self.code.variable_count();
        assert_eq!(
            received.len(),
            n,
            "BinaryRecoveryPlan::recover_into: received length {} does not match code length {n}",
            received.len()
        );
        assert_eq!(
            out.len(),
            n,
            "BinaryRecoveryPlan::recover_into: output length {} does not match code length {n}",
            out.len()
        );
        assert!(
            Arc::ptr_eq(&self.identity, &workspace.identity),
            "BinaryRecoveryPlan::recover_into: workspace was prepared for a different plan"
        );

        let graph = self.code.graph();
        let Some(inner) = &mut workspace.inner else {
            if !graph.is_codeword_scalar::<Gf1>(received) {
                return Err(Error::InconsistentObservations);
            }
            out.copy_from_slice(received);
            return Ok(RecoveryReport {
                erased_count: 0,
                peeled_count: 0,
                residual_unknowns: 0,
                residual_rows: 0,
            });
        };

        for &chk in &self.survivor_checks {
            if !graph.eval_check_scalar::<Gf1>(chk, received).is_zero() {
                return Err(Error::InconsistentObservations);
            }
        }

        let touching = self.touching_count();
        for (row, dst) in inner.rhs_buf.iter_mut().enumerate() {
            let mut acc = false;
            for &var in self.touching_survivor_row(row) {
                acc ^= !received[var as usize].is_zero();
            }
            *dst = u8::from(acc);
        }

        let compiled = self
            .compiled
            .as_ref()
            .expect("inner present implies compiled plan present");
        let rank = compiled
            .solve_into(&inner.rhs_buf, 1, &mut inner.values, &mut inner.scratch)
            .map_err(|_| Error::InconsistentObservations)?;
        debug_assert_eq!(rank, self.unknowns.len());

        workspace.staged.copy_from_slice(received);
        for (ord, &coord) in self.unknowns.iter().enumerate() {
            let byte = inner.values.row(ord)[0];
            assert!(
                byte <= 1,
                "BinaryRecoveryPlan::recover_into: non-binary carrier byte {byte} recovered at coordinate {coord}"
            );
            workspace.staged[coord] = if byte == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            };
        }

        if !graph.is_codeword_scalar::<Gf1>(&workspace.staged) {
            return Err(Error::InconsistentObservations);
        }

        out.copy_from_slice(&workspace.staged);
        Ok(RecoveryReport {
            erased_count: self.unknowns.len(),
            peeled_count: 0,
            residual_unknowns: self.unknowns.len(),
            residual_rows: touching,
        })
    }
}

const SCALAR_ELIM_MAX_ROWS: usize = 256;
const SCALAR_ELIM_MAX_COLS: usize = 128;
const SCALAR_ELIM_MAX_OPS: usize = 4096;

#[derive(Clone, Copy)]
enum ScalarElimOp<F: FieldBuffer + 'static> {
    Scale { dst: u16, inv: Elem<F> },
    Axpy { dst: u16, src: u16, factor: Elem<F> },
}

struct ScalarElimPlan<F: FieldBuffer + 'static> {
    ops: Box<[ScalarElimOp<F>]>,
    pivot_row_for_col: Box<[u16]>,
    zero_check_rows: Box<[u16]>,
}

impl<F: FieldBuffer + 'static> ScalarElimPlan<F> {
    fn compile(
        rows: usize,
        cols: usize,
        unk_offsets: &[usize],
        unk_ords: &[u32],
        unk_weights: &[Elem<F>],
    ) -> Result<Option<Self>, Error> {
        if rows == 0 || cols == 0 || rows > SCALAR_ELIM_MAX_ROWS || cols > SCALAR_ELIM_MAX_COLS {
            return Ok(None);
        }
        let mut a = alloc_vec_filled(rows * cols, Elem::<F>::ZERO)?;
        for r in 0..rows {
            let start = unk_offsets[r];
            let end = unk_offsets[r + 1];
            for (&ord, &w) in unk_ords[start..end].iter().zip(&unk_weights[start..end]) {
                let idx = r * cols + ord as usize;
                a[idx] = a[idx].add(w);
            }
        }
        let mut row_used = alloc_vec_filled(rows, false)?;
        let mut col_done = alloc_vec_filled(cols, false)?;
        let mut pivot_row_for_col = alloc_vec_filled(cols, u16::MAX)?;
        let mut ops = Vec::<ScalarElimOp<F>>::new();
        let mut active_cols = Vec::<usize>::new();

        for _ in 0..cols {
            // Prefer the sparsest unused row (degree-1 peeling first) to minimize op count.
            let mut best: Option<(usize, usize, usize)> = None;
            for (r, &used) in row_used.iter().enumerate() {
                if used {
                    continue;
                }
                let row_slice = &a[r * cols..(r + 1) * cols];
                let mut nnz = 0usize;
                let mut first_col = 0usize;
                for (c, &done) in col_done.iter().enumerate() {
                    if !done && !row_slice[c].is_zero() {
                        if nnz == 0 {
                            first_col = c;
                        }
                        nnz += 1;
                    }
                }
                if nnz > 0 && best.is_none_or(|(_, _, b_nnz)| nnz < b_nnz) {
                    best = Some((r, first_col, nnz));
                    if nnz == 1 {
                        break;
                    }
                }
            }
            let Some((p, pc, _)) = best else {
                return Ok(None);
            };
            row_used[p] = true;
            col_done[pc] = true;
            let p_u16 = u16::try_from(p).expect("rows <= SCALAR_ELIM_MAX_ROWS fits u16");
            pivot_row_for_col[pc] = p_u16;

            let piv = a[p * cols + pc];
            if !piv.is_one() {
                let inv = piv.inv();
                for c in 0..cols {
                    let v = a[p * cols + c];
                    if !v.is_zero() {
                        a[p * cols + c] = v.mul(inv);
                    }
                }
                ops.push(ScalarElimOp::Scale { dst: p_u16, inv });
                if ops.len() > SCALAR_ELIM_MAX_OPS {
                    return Ok(None);
                }
            }

            active_cols.clear();
            for c in 0..cols {
                if !a[p * cols + c].is_zero() {
                    active_cols.push(c);
                }
            }
            for r in 0..rows {
                if r == p {
                    continue;
                }
                let coeff = a[r * cols + pc];
                if coeff.is_zero() {
                    continue;
                }
                let factor = coeff.neg();
                for &c in &active_cols {
                    let pv = a[p * cols + c];
                    a[r * cols + c] = a[r * cols + c].add(factor.mul(pv));
                }
                ops.push(ScalarElimOp::Axpy {
                    dst: u16::try_from(r).expect("rows <= SCALAR_ELIM_MAX_ROWS fits u16"),
                    src: p_u16,
                    factor,
                });
                if ops.len() > SCALAR_ELIM_MAX_OPS {
                    return Ok(None);
                }
            }
        }

        let mut zero_check_rows = Vec::new();
        for (r, &used) in row_used.iter().enumerate() {
            if !used {
                zero_check_rows
                    .push(u16::try_from(r).expect("rows <= SCALAR_ELIM_MAX_ROWS fits u16"));
            }
        }
        Ok(Some(Self {
            ops: ops.into_boxed_slice(),
            pivot_row_for_col: pivot_row_for_col.into_boxed_slice(),
            zero_check_rows: zero_check_rows.into_boxed_slice(),
        }))
    }

    #[inline]
    fn execute(&self, rhs: &mut [Elem<F>]) -> Result<(), Error> {
        for &op in &self.ops {
            match op {
                ScalarElimOp::Scale { dst, inv } => {
                    let d = dst as usize;
                    rhs[d] = rhs[d].mul(inv);
                }
                ScalarElimOp::Axpy { dst, src, factor } => {
                    let s = rhs[src as usize];
                    let d = dst as usize;
                    rhs[d] = rhs[d].add(factor.mul(s));
                }
            }
        }
        for &r in &self.zero_check_rows {
            if !rhs[r as usize].is_zero() {
                return Err(Error::InconsistentObservations);
            }
        }
        Ok(())
    }
}

enum WeightedCompiledPlan<F: FieldBuffer + 'static> {
    Scalar(Arc<ScalarElimPlan<F>>),
    Hybrid(Arc<HybridPlan<F>>),
}

impl<F: FieldBuffer + 'static> Clone for WeightedCompiledPlan<F> {
    fn clone(&self) -> Self {
        match self {
            Self::Scalar(p) => Self::Scalar(Arc::clone(p)),
            Self::Hybrid(p) => Self::Hybrid(Arc::clone(p)),
        }
    }
}

struct WeightedHybridInner<F: FieldBuffer + 'static> {
    values: Matrix<F>,
    scratch: HybridPlanScratch<F>,
    rhs_buf: Vec<u8>,
}

enum WeightedPlanInner<F: FieldBuffer + 'static> {
    Scalar { rhs_elems: Box<[Elem<F>]> },
    Hybrid(Box<WeightedHybridInner<F>>),
}

/// Pre-warmed reusable workspace for [`WeightedRecoveryPlan`].
///
/// Bound to the specific [`WeightedRecoveryPlan`] that created it via an
/// internal plan identity; steady-state calls to
/// [`WeightedRecoveryPlan::recover_into`] perform zero heap allocations,
/// including on inconsistent observations and replay after failure.
pub struct WeightedRecoveryWorkspace<F: FieldBuffer + 'static> {
    identity: Arc<()>,
    staged: Vec<Elem<F>>,
    inner: Option<WeightedPlanInner<F>>,
}

impl<F: FieldBuffer + 'static> fmt::Debug for WeightedRecoveryWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightedRecoveryWorkspace")
            .field("field", &F::NAME)
            .field("code_len", &self.staged.len())
            .field(
                "unknowns",
                &self.inner.as_ref().map_or(0, |i| match i {
                    WeightedPlanInner::Scalar { rhs_elems } => rhs_elems.len(),
                    WeightedPlanInner::Hybrid(h) => h.values.rows(),
                }),
            )
            .finish_non_exhaustive()
    }
}

/// Fixed-pattern zero-allocation erasure recovery plan for a [`WeightedCode`].
///
/// Validates full recoverability of the fixed `erased` coordinate set at
/// construction time and pre-warms per-workspace solver analysis inside
/// [`WeightedRecoveryPlan::workspace`].
pub struct WeightedRecoveryPlan<'c, F: FieldBuffer + 'static> {
    code: &'c WeightedCode<F>,
    unknowns: Box<[usize]>,
    survivor_checks: Box<[u32]>,
    touching_survivor_offsets: Box<[usize]>,
    touching_survivor_vars: Box<[u32]>,
    touching_survivor_weights: Box<[Elem<F>]>,
    compiled: Option<WeightedCompiledPlan<F>>,
    identity: Arc<()>,
}

impl<F: FieldBuffer + 'static> Clone for WeightedRecoveryPlan<'_, F> {
    fn clone(&self) -> Self {
        Self {
            code: self.code,
            unknowns: self.unknowns.clone(),
            survivor_checks: self.survivor_checks.clone(),
            touching_survivor_offsets: self.touching_survivor_offsets.clone(),
            touching_survivor_vars: self.touching_survivor_vars.clone(),
            touching_survivor_weights: self.touching_survivor_weights.clone(),
            compiled: self.compiled.clone(),
            identity: Arc::clone(&self.identity),
        }
    }
}

impl<F: FieldBuffer + 'static> fmt::Debug for WeightedRecoveryPlan<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightedRecoveryPlan")
            .field("field", &F::NAME)
            .field("length", &self.code.variable_count())
            .field("erased_count", &self.unknowns.len())
            .field("touching_checks", &self.touching_count())
            .finish_non_exhaustive()
    }
}

impl<'c, F: FieldBuffer + 'static> WeightedRecoveryPlan<'c, F> {
    /// Prepares and algebraically verifies a recovery plan for `erased` over `code`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::Underdetermined`] if the erased coordinates cannot be
    ///   uniquely solved from the active parity-check equations.
    /// - Returns [`Error::Capacity`] or [`Error::Allocation`] if matrix or
    ///   heap limits are exceeded.
    ///
    /// # Panics
    ///
    /// Panics if any coordinate in `erased` is `>= code.variable_count()` or
    /// repeats.
    #[track_caller]
    pub fn new(code: &'c WeightedCode<F>, erased: &[usize]) -> Result<Self, Error> {
        let n = code.variable_count();
        let is_erased = validate_erased_alloc("WeightedRecoveryPlan::new", n, erased)?;

        let mut unknowns = try_reserve_vec(erased.len())?;
        let mut var_to_unknown = alloc_vec_filled(n, u32::MAX)?;
        for (coord, &erased_flag) in is_erased.iter().enumerate() {
            if erased_flag {
                let ord = u32::try_from(unknowns.len()).expect("n fits u32");
                unknowns.push(coord);
                var_to_unknown[coord] = ord;
            }
        }

        let identity = Arc::new(());
        if unknowns.is_empty() {
            return Ok(Self {
                code,
                unknowns: Box::new([]),
                survivor_checks: Box::new([]),
                touching_survivor_offsets: Box::new([0]),
                touching_survivor_vars: Box::new([]),
                touching_survivor_weights: Box::new([]),
                compiled: None,
                identity,
            });
        }

        let u_len = unknowns.len();
        let wgraph = code.graph();
        let topo = wgraph.topology();
        let active_checks = code.active_check_count();

        let mut survivor_checks = Vec::new();
        let mut unk_offsets = Vec::new();
        unk_offsets.push(0usize);
        let mut unk_ords = Vec::new();
        let mut unk_weights = Vec::new();
        let mut surv_offsets = Vec::new();
        surv_offsets.push(0usize);
        let mut surv_vars = Vec::new();
        let mut surv_weights = Vec::new();

        for check in 0..active_checks {
            let vars = topo.check_neighbors(check as u32).expect("valid check");
            let weights = wgraph.check_weights(check as u32).expect("valid check");
            let unk_start = unk_ords.len();
            let surv_start = surv_vars.len();
            for (&var, &w) in vars.iter().zip(weights) {
                let ord = var_to_unknown[var as usize];
                if ord != u32::MAX {
                    unk_ords.push(ord);
                    unk_weights.push(w.get());
                } else {
                    surv_vars.push(var);
                    surv_weights.push(w.get());
                }
            }
            if unk_ords.len() == unk_start {
                surv_vars.truncate(surv_start);
                surv_weights.truncate(surv_start);
                survivor_checks.push(u32::try_from(check).expect("checks fit u32"));
            } else {
                unk_offsets.push(unk_ords.len());
                surv_offsets.push(surv_vars.len());
            }
        }

        let touching_count = unk_offsets.len() - 1;
        if touching_count == 0 {
            return Err(Error::Underdetermined {
                unknowns: u_len,
                rank: 0,
            });
        }

        let mut zero_rhs = alloc_vec_filled(F::BYTES, 0u8)?;
        F::encode(&mut zero_rhs, Elem::<F>::ZERO);
        let mut probe = Hybrid::<F>::new(u_len, F::BYTES);
        probe.reserve(touching_count);
        for row in 0..touching_count {
            let start = unk_offsets[row];
            let end = unk_offsets[row + 1];
            probe.push_field_row(&unk_ords[start..end], &unk_weights[start..end], &zero_rhs);
        }
        let compiled = probe.compile_plan();
        if compiled.rank() < u_len {
            return Err(Error::Underdetermined {
                unknowns: u_len,
                rank: compiled.rank(),
            });
        }

        let compiled_plan = if let Some(scalar) =
            ScalarElimPlan::compile(touching_count, u_len, &unk_offsets, &unk_ords, &unk_weights)?
        {
            WeightedCompiledPlan::Scalar(Arc::new(scalar))
        } else {
            WeightedCompiledPlan::Hybrid(Arc::new(compiled))
        };

        Ok(Self {
            code,
            unknowns: unknowns.into_boxed_slice(),
            survivor_checks: survivor_checks.into_boxed_slice(),
            touching_survivor_offsets: surv_offsets.into_boxed_slice(),
            touching_survivor_vars: surv_vars.into_boxed_slice(),
            touching_survivor_weights: surv_weights.into_boxed_slice(),
            compiled: Some(compiled_plan),
            identity,
        })
    }

    /// Borrows the [`WeightedCode`] this plan recovers against.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'c WeightedCode<F> {
        self.code
    }

    /// Borrows the normalized ascending erased coordinates covered by this plan.
    #[inline]
    #[must_use]
    pub fn erased(&self) -> &[usize] {
        &self.unknowns
    }

    #[inline]
    fn touching_count(&self) -> usize {
        self.touching_survivor_offsets.len() - 1
    }

    #[inline]
    fn touching_survivor_row(&self, row: usize) -> (&[u32], &[Elem<F>]) {
        let start = self.touching_survivor_offsets[row];
        let end = self.touching_survivor_offsets[row + 1];
        (
            &self.touching_survivor_vars[start..end],
            &self.touching_survivor_weights[start..end],
        )
    }

    /// Allocates and pre-warms a reusable [`WeightedRecoveryWorkspace`] for this plan.
    ///
    /// Runs one zero-RHS solve during preparation so the very first call to
    /// [`Self::recover_into`] (including inconsistent inputs and replay after
    /// failure) allocates zero bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] or [`Error::Allocation`] if workspace
    /// storage cannot be represented or reserved.
    pub fn workspace(&self) -> Result<WeightedRecoveryWorkspace<F>, Error> {
        let n = self.code.variable_count();
        let staged = alloc_vec_filled(n, Elem::<F>::ZERO)?;
        let inner = match &self.compiled {
            Some(WeightedCompiledPlan::Scalar(_)) => Some(WeightedPlanInner::Scalar {
                rhs_elems: alloc_vec_filled(self.touching_count(), Elem::<F>::ZERO)?
                    .into_boxed_slice(),
            }),
            Some(WeightedCompiledPlan::Hybrid(compiled)) => {
                let u_len = self.unknowns.len();
                let mut values = Matrix::<F>::zeros(u_len, 1).map_err(Error::from_gfm_capacity)?;
                let mut scratch = HybridPlanScratch::new();
                let rhs_bytes =
                    self.touching_count()
                        .checked_mul(F::BYTES)
                        .ok_or(Error::Capacity {
                            rows: self.touching_count(),
                            cols: F::BYTES,
                        })?;
                let rhs_buf = alloc_vec_filled(rhs_bytes, 0u8)?;
                let rank = compiled
                    .solve_into(&rhs_buf, F::BYTES, &mut values, &mut scratch)
                    .expect("zero-RHS full-rank erasure system is consistent");
                debug_assert_eq!(rank, u_len);
                Some(WeightedPlanInner::Hybrid(Box::new(WeightedHybridInner {
                    values,
                    scratch,
                    rhs_buf,
                })))
            }
            None => None,
        };

        Ok(WeightedRecoveryWorkspace {
            identity: Arc::clone(&self.identity),
            staged,
            inner,
        })
    }

    /// Recovers the full codeword from `received` into `out` using this fixed pattern.
    ///
    /// Leaves `out` unmodified on `Err`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InconsistentObservations`] if the surviving symbols
    /// contradict any parity constraint.
    ///
    /// # Panics
    ///
    /// Panics if `received.len() != self.code().variable_count()`,
    /// `out.len() != self.code().variable_count()`, or `workspace` was created
    /// for a different recovery plan.
    #[track_caller]
    pub fn recover_into(
        &self,
        received: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut WeightedRecoveryWorkspace<F>,
    ) -> Result<RecoveryReport, Error> {
        let n = self.code.variable_count();
        assert_eq!(
            received.len(),
            n,
            "WeightedRecoveryPlan::recover_into: received length {} does not match code length {n}",
            received.len()
        );
        assert_eq!(
            out.len(),
            n,
            "WeightedRecoveryPlan::recover_into: output length {} does not match code length {n}",
            out.len()
        );
        assert!(
            Arc::ptr_eq(&self.identity, &workspace.identity),
            "WeightedRecoveryPlan::recover_into: workspace was prepared for a different plan"
        );

        let wgraph = self.code.graph();
        let Some(inner) = &mut workspace.inner else {
            if !wgraph.is_codeword_scalar(received) {
                return Err(Error::InconsistentObservations);
            }
            out.copy_from_slice(received);
            return Ok(RecoveryReport {
                erased_count: 0,
                peeled_count: 0,
                residual_unknowns: 0,
                residual_rows: 0,
            });
        };

        for &chk in &self.survivor_checks {
            if !wgraph.eval_check_scalar(chk, received).is_zero() {
                return Err(Error::InconsistentObservations);
            }
        }

        let touching = self.touching_count();
        match (self.compiled.as_ref(), inner) {
            (
                Some(WeightedCompiledPlan::Scalar(scalar)),
                WeightedPlanInner::Scalar { rhs_elems },
            ) => {
                for (row, dst) in rhs_elems.iter_mut().enumerate() {
                    let (vars, ws) = self.touching_survivor_row(row);
                    let mut acc = Elem::<F>::ZERO;
                    for (&var, &w) in vars.iter().zip(ws) {
                        let sym = received[var as usize];
                        if !sym.is_zero() {
                            acc = acc.add(w.mul(sym));
                        }
                    }
                    *dst = acc.neg();
                }
                scalar.execute(rhs_elems)?;
                workspace.staged.copy_from_slice(received);
                for (&coord, &piv_row) in self.unknowns.iter().zip(&scalar.pivot_row_for_col) {
                    workspace.staged[coord] = rhs_elems[piv_row as usize];
                }
                debug_assert!(wgraph.is_codeword_scalar(&workspace.staged));
            }
            (Some(WeightedCompiledPlan::Hybrid(compiled)), WeightedPlanInner::Hybrid(h)) => {
                for (row, dst) in h.rhs_buf.chunks_exact_mut(F::BYTES).enumerate() {
                    let (vars, ws) = self.touching_survivor_row(row);
                    let mut acc = Elem::<F>::ZERO;
                    for (&var, &w) in vars.iter().zip(ws) {
                        let sym = received[var as usize];
                        if !sym.is_zero() {
                            acc = acc.add(w.mul(sym));
                        }
                    }
                    F::encode(dst, acc.neg());
                }
                let rank = compiled
                    .solve_into(&h.rhs_buf, F::BYTES, &mut h.values, &mut h.scratch)
                    .map_err(|_| Error::InconsistentObservations)?;
                debug_assert_eq!(rank, self.unknowns.len());
                workspace.staged.copy_from_slice(received);
                for (ord, &coord) in self.unknowns.iter().enumerate() {
                    workspace.staged[coord] = F::decode(h.values.row(ord));
                }
                if !wgraph.is_codeword_scalar(&workspace.staged) {
                    return Err(Error::InconsistentObservations);
                }
            }
            _ => unreachable!("workspace plan variant matches compiled plan"),
        }

        out.copy_from_slice(&workspace.staged);
        Ok(RecoveryReport {
            erased_count: self.unknowns.len(),
            peeled_count: 0,
            residual_unknowns: self.unknowns.len(),
            residual_rows: touching,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use fgf::prime::Mersenne31;
    use gfm::bits::BitMatrix;

    fn m31(val: u32) -> Elem<Mersenne31> {
        Elem::<Mersenne31>::from_raw(val)
    }

    #[test]
    fn binary_plan_replay_after_inconsistency_and_edge_cases() {
        // 5-bit code:
        // check 0: x0 + x1 + x2 = 0 (touching when erased = [0, 1])
        // check 1: x0 + x1 + x3 = 0 (touching)
        // check 2: x2 + x3 + x4 = 0 (survivor check when erased = [0, 1]!)
        // Wait: check 0 + check 1 = x2 + x3 = 0, so x4 = 0!
        // Make check 0: x0 + x1 + x2 = 0
        // check 1: x0 + x3 = 0
        // check 2: x2 + x3 + x4 = 0 (survivor check!)
        // Valid codewords: x0 = x3, x1 = x0 + x2, x4 = x2 + x3.
        let mut h = BitMatrix::zeros(3, 5).unwrap();
        h.set(0, 0, true);
        h.set(0, 1, true);
        h.set(0, 2, true);
        h.set(1, 0, true);
        h.set(1, 3, true);
        h.set(2, 2, true);
        h.set(2, 3, true);
        h.set(2, 4, true);

        let code = BinaryCode::from_parity_check(&h).unwrap();

        // Isolated/underdetermined rejection at new()
        assert_eq!(
            BinaryRecoveryPlan::new(&code, &[1, 2, 4]).err(),
            Some(Error::Underdetermined {
                unknowns: 3,
                rank: 2,
            })
        );

        let empty_checks = BinaryCode::from_csr(3, &[0], &[]).unwrap();
        assert_eq!(
            BinaryRecoveryPlan::new(&empty_checks, &[1]).err(),
            Some(Error::Underdetermined {
                unknowns: 1,
                rank: 0,
            })
        );

        // Empty erasure plan
        let empty_plan = BinaryRecoveryPlan::new(&code, &[]).unwrap();
        let mut empty_ws = empty_plan.workspace().unwrap();
        // Valid codeword: x2=1, x3=1 => x0=1, x1=0, x4=0
        let cw1 = [
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
        ];
        let mut out = [Elem::<Gf1>::ZERO; 5];
        assert_eq!(
            empty_plan
                .recover_into(&cw1, &mut out, &mut empty_ws)
                .unwrap(),
            RecoveryReport {
                erased_count: 0,
                peeled_count: 0,
                residual_unknowns: 0,
                residual_rows: 0,
            }
        );
        assert_eq!(out, cw1);
        let mut bad_empty = cw1;
        bad_empty[4] = Elem::<Gf1>::ONE;
        assert_eq!(
            empty_plan.recover_into(&bad_empty, &mut out, &mut empty_ws),
            Err(Error::InconsistentObservations)
        );

        // Fixed-pattern plan for [1, 0] (normalized ascending -> [0, 1])
        let plan = BinaryRecoveryPlan::new(&code, &[1, 0]).unwrap();
        assert_eq!(plan.erased(), &[0, 1]);
        assert!(!format!("{plan:?}").is_empty());
        let plan_clone = plan.clone();
        let mut ws = plan_clone.workspace().unwrap();
        assert!(!format!("{ws:?}").is_empty());

        // 1. Fail on survivor check (check 2: x2 + x3 + x4 != 0)
        let mut bad_surv = cw1;
        bad_surv[4] = Elem::<Gf1>::ONE;
        let mut sentinel = [Elem::<Gf1>::ONE; 5];
        assert_eq!(
            plan.recover_into(&bad_surv, &mut sentinel, &mut ws),
            Err(Error::InconsistentObservations)
        );
        assert_eq!(sentinel, [Elem::<Gf1>::ONE; 5]);

        // 2. Add a redundant touching check so touching-check inconsistency triggers inside Hybrid:
        // check 3 = x0 + x1 + x2 + x4 (conflicts with check 0 when check 2 holds and x4 = 1).
        let mut h_over2 = BitMatrix::zeros(4, 5).unwrap();
        for r in 0..3 {
            for c in 0..5 {
                if h.get(r, c) {
                    h_over2.set(r, c, true);
                }
            }
        }
        h_over2.set(3, 0, true);
        h_over2.set(3, 1, true);
        h_over2.set(3, 2, true);
        h_over2.set(3, 4, true);
        let code_over2 = BinaryCode::from_parity_check(&h_over2).unwrap();
        let plan_over2 = BinaryRecoveryPlan::new(&code_over2, &[0, 1]).unwrap();
        let mut ws_over2 = plan_over2.workspace().unwrap();

        // Corrupt rx with x2=1, x3=0, x4=1: check 2 holds (1+0+1=0),
        // check 0 says x0+x1=1, check 3 says x0+x1=0 -> Hybrid detects InconsistentObservations!
        let rx_bad = [
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ONE,
        ];
        assert_eq!(
            plan_over2.recover_into(&rx_bad, &mut sentinel, &mut ws_over2),
            Err(Error::InconsistentObservations)
        );
        assert_eq!(sentinel, [Elem::<Gf1>::ONE; 5]);

        // 3. Replay on the SAME plan + SAME workspace after failure with valid cw1!
        let mut rx_good = cw1;
        rx_good[0] = Elem::<Gf1>::ZERO;
        rx_good[1] = Elem::<Gf1>::ONE;
        let rep = plan_over2
            .recover_into(&rx_good, &mut out, &mut ws_over2)
            .unwrap();
        assert_eq!(rep.erased_count, 2);
        assert_eq!(rep.residual_unknowns, 2);
        assert_eq!(out, cw1);
    }

    #[test]
    fn weighted_m31_plan_replay_after_inconsistency() {
        // Mersenne31 code (n = 5):
        // check 0: 2*x0 + 3*x1 + 5*x2 = 0
        // check 1: 7*x0 + 11*x3 = 0
        // check 2: x2 + 2*x3 + x4 = 0 (survivor check for erased = [0, 1])
        // check 3: 2*x0 + 3*x1 + 5*x2 + 13*x4 = 0 (redundant when x4 = 0, inconsistent when x4 != 0!)
        let mut h = Matrix::<Mersenne31>::zeros(4, 5).unwrap();
        h.set(0, 0, m31(2));
        h.set(0, 1, m31(3));
        h.set(0, 2, m31(5));
        h.set(1, 0, m31(7));
        h.set(1, 3, m31(11));
        h.set(2, 2, m31(1));
        h.set(2, 3, m31(2));
        h.set(2, 4, m31(1));
        h.set(3, 0, m31(2));
        h.set(3, 1, m31(3));
        h.set(3, 2, m31(5));
        h.set(3, 4, m31(13));

        let code = WeightedCode::from_parity_check(&h).unwrap();
        assert_eq!(
            WeightedRecoveryPlan::new(&code, &[0, 1, 2, 3]).err(),
            Some(Error::Underdetermined {
                unknowns: 4,
                rank: 3,
            })
        );

        let plan = WeightedRecoveryPlan::new(&code, &[1, 0]).unwrap();
        assert_eq!(plan.erased(), &[0, 1]);
        assert!(!format!("{plan:?}").is_empty());
        let mut ws = plan.workspace().unwrap();
        assert!(!format!("{ws:?}").is_empty());

        // Inconsistent touching check: x4 = 1, x3 = 1 => x2 = -3 so check 2 holds,
        // while check 0 and check 3 contradict by 13*1 != 0.
        let bad_rx = [m31(0), m31(0), m31(3).neg(), m31(1), m31(1)];
        let mut sentinel = [m31(77); 5];
        assert_eq!(
            plan.recover_into(&bad_rx, &mut sentinel, &mut ws),
            Err(Error::InconsistentObservations)
        );
        assert_eq!(sentinel, [m31(77); 5]);

        // Valid replay on the SAME workspace: x4 = 0, x3 = 7 => x2 = -14
        let x4 = m31(0);
        let x3 = m31(7);
        let x2 = m31(14).neg();
        let x0 = m31(11).mul(x3).neg().div(m31(7)); // -11
        let x1 = (m31(2).mul(x0).add(m31(5).mul(x2))).neg().div(m31(3));
        let cw = [x0, x1, x2, x3, x4];
        assert!(code.graph().is_codeword_scalar(&cw));

        let mut rx = cw;
        rx[0] = m31(999);
        rx[1] = m31(888);
        let mut out = [m31(0); 5];
        let rep = plan.recover_into(&rx, &mut out, &mut ws).unwrap();
        assert_eq!(rep.erased_count, 2);
        assert_eq!(rep.residual_unknowns, 2);
        assert_eq!(rep.residual_rows, 3);
        assert_eq!(out, cw);
    }

    #[test]
    #[should_panic(expected = "workspace was prepared for a different plan")]
    fn panics_on_mismatched_plan_workspace() {
        let mut h = BitMatrix::zeros(1, 2).unwrap();
        h.set(0, 0, true);
        h.set(0, 1, true);
        let code = BinaryCode::from_parity_check(&h).unwrap();
        let p1 = BinaryRecoveryPlan::new(&code, &[0]).unwrap();
        let p2 = BinaryRecoveryPlan::new(&code, &[0]).unwrap();
        let mut ws2 = p2.workspace().unwrap();
        let mut out = [Elem::<Gf1>::ZERO; 2];
        let _ = p1.recover_into(&[Elem::<Gf1>::ZERO; 2], &mut out, &mut ws2);
    }

    #[test]
    fn weighted_m31_plan_large_unknowns_uses_hybrid_fallback() {
        let u = SCALAR_ELIM_MAX_COLS + 1;
        let n = 2 * u;
        let mut h = Matrix::<Mersenne31>::zeros(u, n).unwrap();
        for i in 0..u {
            h.set(i, i, m31(1));
            h.set(i, u + i, m31(1));
        }
        let code = WeightedCode::from_parity_check(&h).unwrap();
        let erased: Vec<usize> = (0..u).collect();
        let plan = WeightedRecoveryPlan::new(&code, &erased).unwrap();
        assert!(matches!(
            plan.compiled,
            Some(WeightedCompiledPlan::Hybrid(_))
        ));
        let mut ws = plan.workspace().unwrap();
        let mut cw = alloc_vec_filled(n, m31(0)).unwrap();
        for i in 0..u {
            let v = m31((i as u32) + 3);
            cw[i] = v;
            cw[u + i] = v.neg();
        }
        let mut rx = cw.clone();
        for slot in &mut rx[..u] {
            *slot = m31(0);
        }
        let mut out = alloc_vec_filled(n, m31(0)).unwrap();
        let rep = plan.recover_into(&rx, &mut out, &mut ws).unwrap();
        assert_eq!(rep.erased_count, u);
        assert_eq!(out, cw);
        assert!(!format!("{ws:?}").is_empty());
    }
}
