use super::plan::validate_and_mark_erased;
use super::report::RecoveryReport;
use crate::alloc_util::{alloc_vec_filled, try_reserve_vec};
use crate::code::WeightedCode;
use crate::error::Error;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroUsize;
use fgf::{Elem, FieldBuffer};
use fgraph::peel::{Peeler, PoolConfig, VariableState};
use fgraph::residual::ResidualScratch;
use fgraph::topology::Edges;
use fgraph::weight::{Lanes, Weighted};
use fgraph::{CheckId, GraphError, VarId};
use gfm::dense::Matrix;
use gfm::hybrid::Hybrid;
use linear_code::decode::ErasureDecoder;

/// Reusable scratch workspace for [`WeightedErasureDecoder`].
///
/// Bound to compatible `(variable_count, active_check_count)` geometries so one
/// workspace can be reused across distinct [`WeightedCode`] instances of the
/// same field and shape.
pub struct WeightedErasureWorkspace<F: FieldBuffer + 'static> {
    geometry: (usize, usize),
    is_erased: Vec<bool>,
    staged: Vec<Elem<F>>,
    unknowns: Vec<VarId>,
    support_buf: Vec<VarId>,
    sym_buf: Vec<u8>,
    zero_rhs: Vec<u8>,
    residual_scratch: ResidualScratch<Weighted<F>>,
    hybrid_values: Option<Matrix<F>>,
    hybrid_determined: Vec<bool>,
}

impl<F: FieldBuffer + 'static> fmt::Debug for WeightedErasureWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightedErasureWorkspace")
            .field("field", &F::NAME)
            .field("geometry", &self.geometry)
            .finish_non_exhaustive()
    }
}

/// Exact adaptive erasure decoder for [`WeightedCode`] combining degree-one
/// peeling with `gfm::hybrid::Hybrid` inactivation solving over arbitrary
/// `fgf::FieldBuffer` fields.
pub struct WeightedErasureDecoder<'c, F: FieldBuffer + 'static> {
    code: &'c WeightedCode<F>,
}

impl<F: FieldBuffer + 'static> Clone for WeightedErasureDecoder<'_, F> {
    fn clone(&self) -> Self {
        Self { code: self.code }
    }
}

impl<F: FieldBuffer + 'static> fmt::Debug for WeightedErasureDecoder<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightedErasureDecoder")
            .field("field", &F::NAME)
            .field("variables", &self.code.variable_count())
            .field("active_checks", &self.code.active_check_count())
            .finish_non_exhaustive()
    }
}

impl<'c, F: FieldBuffer + 'static> WeightedErasureDecoder<'c, F> {
    /// Creates an adaptive erasure decoder borrowing `code`.
    #[inline]
    #[must_use]
    pub const fn new(code: &'c WeightedCode<F>) -> Self {
        Self { code }
    }

    /// Borrows the [`WeightedCode`] this decoder targets.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'c WeightedCode<F> {
        self.code
    }

    /// Allocates a reusable [`WeightedErasureWorkspace`] sized for this code's geometry.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Allocation`] if heap reservation fails.
    pub fn workspace(&self) -> Result<WeightedErasureWorkspace<F>, Error> {
        let n = self.code.variable_count();
        let active_checks = self.code.active_check_count();
        let max_deg = self.code.graph().max_check_degree() as usize;
        let sym_buf = alloc_vec_filled(F::BYTES, 0u8)?;
        let mut zero_rhs = alloc_vec_filled(F::BYTES, 0u8)?;
        F::encode(&mut zero_rhs, Elem::<F>::ZERO);

        Ok(WeightedErasureWorkspace {
            geometry: (n, active_checks),
            is_erased: alloc_vec_filled(n, false)?,
            staged: alloc_vec_filled(n, Elem::<F>::ZERO)?,
            unknowns: try_reserve_vec(n)?,
            support_buf: try_reserve_vec(max_deg)?,
            sym_buf,
            zero_rhs,
            residual_scratch: ResidualScratch::new(),
            hybrid_values: None,
            hybrid_determined: try_reserve_vec(n)?,
        })
    }

    /// Recovers the full codeword from `received` given unordered `erased`
    /// coordinates, writing the reconstructed codeword to `out`.
    ///
    /// Always runs `Hybrid` on non-empty residual systems before reporting
    /// underdetermination so inconsistent observations return
    /// [`Error::InconsistentObservations`]. Leaves `out` untouched on `Err`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InconsistentObservations`] if the surviving symbols
    ///   violate or contradict the parity-check constraints.
    /// - Returns [`Error::Underdetermined`] if the surviving observations are
    ///   consistent but do not uniquely determine all erased coordinates.
    /// - Returns [`Error::Graph`], [`Error::Capacity`], or [`Error::Allocation`]
    ///   on lower-layer limits.
    ///
    /// # Panics
    ///
    /// Panics if `received.len() != self.code().variable_count()`,
    /// `out.len() != self.code().variable_count()`, `workspace` has an
    /// incompatible `(variable_count, active_check_count)` geometry, or
    /// `erased` contains an out-of-range or duplicate coordinate.
    #[track_caller]
    pub fn recover_into(
        &self,
        received: &[Elem<F>],
        erased: &[usize],
        out: &mut [Elem<F>],
        workspace: &mut WeightedErasureWorkspace<F>,
    ) -> Result<RecoveryReport, Error> {
        let n = self.code.variable_count();
        let active_checks = self.code.active_check_count();
        assert_eq!(
            received.len(),
            n,
            "WeightedErasureDecoder::recover_into: received length {} does not match code length {n}",
            received.len()
        );
        assert_eq!(
            out.len(),
            n,
            "WeightedErasureDecoder::recover_into: output length {} does not match code length {n}",
            out.len()
        );
        assert_eq!(
            workspace.geometry,
            (n, active_checks),
            "WeightedErasureDecoder::recover_into: incompatible workspace geometry {:?}, expected ({n}, {active_checks})",
            workspace.geometry
        );

        validate_and_mark_erased(
            "WeightedErasureDecoder::recover_into",
            n,
            erased,
            &mut workspace.is_erased,
        );

        let wgraph = self.code.graph();
        if erased.is_empty() {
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
        }

        if active_checks == 0 {
            return Err(Error::Underdetermined {
                unknowns: erased.len(),
                rank: 0,
            });
        }

        let var_span = NonZeroUsize::new(n).expect("n > 0 when erased is non-empty");
        let check_span = NonZeroUsize::new(active_checks).expect("active_checks > 0 checked above");
        let mut peeler =
            Peeler::<Lanes<F>, Weighted<F>>::new(F::BYTES, PoolConfig::new(var_span, check_span))?;

        for (v, &erased_flag) in workspace.is_erased.iter().enumerate() {
            if !erased_flag {
                let sym = received[v];
                workspace.staged[v] = sym;
                F::encode(&mut workspace.sym_buf, sym);
                peeler.learn_copy(VarId::new(v as u64), &workspace.sym_buf)?;
            }
        }

        let topo = wgraph.topology();
        for check in 0..active_checks {
            let vars = topo
                .check_neighbors(check as u32)
                .expect("valid active check");
            let weights = wgraph
                .check_weights(check as u32)
                .expect("valid active check");
            workspace.support_buf.clear();
            workspace
                .support_buf
                .extend(vars.iter().map(|&v| VarId::new(u64::from(v))));
            let edges = Edges::new(&workspace.support_buf, weights)?;
            match peeler.push_check(CheckId::new(check as u64), edges, &workspace.zero_rhs) {
                Ok(()) => {}
                Err(GraphError::InconsistentCheck { .. }) => {
                    return Err(Error::InconsistentObservations);
                }
                Err(err) => return Err(Error::Graph(err)),
            }
        }

        workspace.unknowns.clear();
        for (v, &erased_flag) in workspace.is_erased.iter().enumerate() {
            if erased_flag {
                let var = VarId::new(v as u64);
                match peeler.variable_state(var) {
                    VariableState::Known(bytes) => {
                        workspace.staged[v] = F::decode(bytes);
                    }
                    VariableState::Unknown => workspace.unknowns.push(var),
                    VariableState::Retired => unreachable!("peeler never retires variables"),
                }
            }
        }

        let residual_unknowns = workspace.unknowns.len();
        let peeled_count = erased.len() - residual_unknowns;
        if residual_unknowns == 0 {
            if !wgraph.is_codeword_scalar(&workspace.staged) {
                return Err(Error::InconsistentObservations);
            }
            out.copy_from_slice(&workspace.staged);
            return Ok(RecoveryReport {
                erased_count: erased.len(),
                peeled_count,
                residual_unknowns: 0,
                residual_rows: 0,
            });
        }

        let view =
            peeler.residual_for_columns(&mut workspace.residual_scratch, &workspace.unknowns)?;
        let residual_rows = view.row_count();
        if residual_rows == 0 {
            return Err(Error::Underdetermined {
                unknowns: residual_unknowns,
                rank: 0,
            });
        }

        let reuse_values = workspace
            .hybrid_values
            .as_ref()
            .is_some_and(|m| m.rows() == residual_unknowns && m.cols() == 1);
        if !reuse_values {
            workspace.hybrid_values =
                Some(Matrix::<F>::zeros(residual_unknowns, 1).map_err(Error::from_gfm_capacity)?);
        }
        let values = workspace
            .hybrid_values
            .as_mut()
            .expect("hybrid_values initialized above");
        workspace.hybrid_determined.resize(residual_unknowns, false);
        workspace.hybrid_determined.fill(false);

        let mut hybrid = Hybrid::<F>::new(residual_unknowns, F::BYTES);
        hybrid.reserve(residual_rows);
        hybrid.extend_equations(&view);

        let rank = hybrid
            .solve_into(values, &mut workspace.hybrid_determined)
            .map_err(|_| Error::InconsistentObservations)?;

        if rank < residual_unknowns {
            return Err(Error::Underdetermined {
                unknowns: residual_unknowns,
                rank,
            });
        }

        for (col_idx, &var) in workspace.unknowns.iter().enumerate() {
            workspace.staged[var.get() as usize] = F::decode(values.row(col_idx));
        }

        if !wgraph.is_codeword_scalar(&workspace.staged) {
            return Err(Error::InconsistentObservations);
        }

        out.copy_from_slice(&workspace.staged);
        Ok(RecoveryReport {
            erased_count: erased.len(),
            peeled_count,
            residual_unknowns,
            residual_rows,
        })
    }
}

impl<F: FieldBuffer + 'static> ErasureDecoder for WeightedErasureDecoder<'_, F> {
    type Code = WeightedCode<F>;
    type Workspace = WeightedErasureWorkspace<F>;
    type Error = Error;
    type Report = RecoveryReport;

    fn code(&self) -> &Self::Code {
        self.code
    }

    fn erasure_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        self.workspace()
    }

    fn recover_into(
        &self,
        received: &[Elem<F>],
        erased: &[usize],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error> {
        WeightedErasureDecoder::recover_into(self, received, erased, out, workspace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use fgf::binary::{AES, Polynomial};
    use fgf::prime::Mersenne31;
    use fgf::{FieldElem, FiniteField};

    type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

    fn m31(val: u32) -> Elem<Mersenne31> {
        Elem::<Mersenne31>::from_raw(val)
    }

    #[test]
    fn odd_characteristic_peeling_stopping_set_and_m7() {
        // Weighted code over Mersenne31 (n = 5):
        // check 0: 2*x0 + 3*x1 + 5*x2 = 0
        // check 1: 7*x1 + 11*x2 + 13*x3 = 0
        // check 2: 17*x0 + 19*x1 + w3*x3 = 0
        // x4 is isolated.
        let mut h2 = Matrix::<Mersenne31>::zeros(3, 5).unwrap();
        h2.set(0, 0, m31(2));
        h2.set(0, 1, m31(3));
        h2.set(0, 2, m31(5));
        h2.set(1, 1, m31(7));
        h2.set(1, 2, m31(11));
        h2.set(1, 3, m31(13));
        let x0 = m31(1);
        let x1 = m31(2);
        let x2 = (m31(2).mul(x0).add(m31(3).mul(x1))).neg().div(m31(5));
        let x3 = (m31(7).mul(x1).add(m31(11).mul(x2))).neg().div(m31(13));
        let w3 = (m31(17).mul(x0).add(m31(19).mul(x1))).neg().div(x3);
        h2.set(2, 0, m31(17));
        h2.set(2, 1, m31(19));
        h2.set(2, 3, w3);
        let x4 = m31(99);

        let code = WeightedCode::from_parity_check(&h2).unwrap();
        let dec = WeightedErasureDecoder::new(&code);
        assert!(!format!("{dec:?}").is_empty());
        let dec_clone = dec.clone();
        let mut ws = ErasureDecoder::erasure_workspace(&dec_clone).unwrap();
        assert!(!format!("{ws:?}").is_empty());
        assert_eq!(ErasureDecoder::code(&dec).variable_count(), 5);
        let cw = [x0, x1, x2, x3, x4];
        assert!(code.graph().is_codeword_scalar(&cw));

        // Pure peeling: erase [0]
        let mut rx = cw;
        rx[0] = m31(0);
        let mut out = [m31(0); 5];
        let rep = dec.recover_into(&rx, &[0], &mut out, &mut ws).unwrap();
        assert_eq!(rep.peeled_count, 1);
        assert_eq!(rep.residual_unknowns, 0);
        assert_eq!(out, cw);

        // Stopping set: erase [2, 0, 1]
        rx = cw;
        rx[0] = m31(999);
        rx[1] = m31(888);
        rx[2] = m31(777);
        out = [m31(0); 5];
        let rep_s = ErasureDecoder::recover_into(&dec, &rx, &[2, 0, 1], &mut out, &mut ws).unwrap();
        assert_eq!(rep_s.peeled_count, 0);
        assert_eq!(rep_s.residual_unknowns, 3);
        assert_eq!(rep_s.residual_rows, 3);
        assert_eq!(out, cw);

        // Isolated variable x4
        let mut sentinel = [m31(42); 5];
        assert_eq!(
            dec.recover_into(&cw, &[4], &mut sentinel, &mut ws),
            Err(Error::Underdetermined {
                unknowns: 1,
                rank: 0,
            })
        );
        assert_eq!(sentinel, [m31(42); 5]);

        // M7: inconsistent residual rows with residual_rows < residual_unknowns
        // check 0: x0 + 2*x1 + x2 = 0
        // check 1: 3*x0 + 6*x1 = 0  (when x2 = 1 and erased = [0, 1, 3], residual is x0+2x1=-1 and 3x0+6x1=0 -> inconsistent!)
        let mut hm7 = Matrix::<Mersenne31>::zeros(2, 4).unwrap();
        hm7.set(0, 0, m31(1));
        hm7.set(0, 1, m31(2));
        hm7.set(0, 2, m31(1));
        hm7.set(1, 0, m31(3));
        hm7.set(1, 1, m31(6));
        let cm7 = WeightedCode::from_parity_check(&hm7).unwrap();
        let dm7 = WeightedErasureDecoder::new(&cm7);
        let mut wsm7 = dm7.workspace().unwrap();
        let rxm7 = [m31(0), m31(0), m31(1), m31(0)];
        let mut outm7 = [m31(7); 4];
        assert_eq!(
            dm7.recover_into(&rxm7, &[3, 1, 0], &mut outm7, &mut wsm7),
            Err(Error::InconsistentObservations)
        );
        assert_eq!(outm7, [m31(7); 4]);
    }

    #[test]
    fn gf256_and_zero_check_boundary() {
        let g = Elem::<Gf256>::from_index(5).unwrap();
        let mut h = Matrix::<Gf256>::zeros(1, 3).unwrap();
        h.set(0, 0, Elem::<Gf256>::ONE);
        h.set(0, 1, g);
        h.set(0, 2, g.mul(g));
        let code = WeightedCode::from_parity_check(&h).unwrap();
        let dec = WeightedErasureDecoder::new(&code);
        let mut ws = dec.workspace().unwrap();
        let x1 = Elem::<Gf256>::from_raw(0x13);
        let x2 = Elem::<Gf256>::from_raw(0x27);
        let x0 = g.mul(x1).add(g.mul(g).mul(x2));
        let cw = [x0, x1, x2];
        let mut out = [Elem::<Gf256>::ZERO; 3];
        dec.recover_into(&[Elem::<Gf256>::ZERO, x1, x2], &[0], &mut out, &mut ws)
            .unwrap();
        assert_eq!(out, cw);

        let full = WeightedCode::<Gf256>::from_csr(2, &[0], &[], &[]).unwrap();
        let dfull = WeightedErasureDecoder::new(&full);
        let mut ws_f = dfull.workspace().unwrap();
        assert_eq!(
            dfull
                .recover_into(&[x1, x2], &[], &mut out[..2], &mut ws_f)
                .unwrap(),
            RecoveryReport {
                erased_count: 0,
                peeled_count: 0,
                residual_unknowns: 0,
                residual_rows: 0,
            }
        );
        assert_eq!(
            dfull.recover_into(&[x1, x2], &[1], &mut out[..2], &mut ws_f),
            Err(Error::Underdetermined {
                unknowns: 1,
                rank: 0,
            })
        );
    }
}
