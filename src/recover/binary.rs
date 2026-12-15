use super::plan::{BinaryCarrier, validate_and_mark_erased};
use super::report::RecoveryReport;
use crate::alloc_util::{alloc_vec_filled, try_reserve_vec};
use crate::code::BinaryCode;
use crate::error::Error;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroUsize;
use fgf::Elem;
use fgraph::peel::{Peeler, PoolConfig, VariableState};
use fgraph::residual::ResidualScratch;
use fgraph::topology::Edges;
use fgraph::weight::{Bits, Unit};
use fgraph::{CheckId, GraphError, VarId};
use gfm::dense::Matrix;
use gfm::hybrid::Hybrid;
use linear_code::code::Gf1;
use linear_code::decode::ErasureDecoder;

/// Reusable scratch workspace for [`BinaryErasureDecoder`].
///
/// Bound to compatible `(variable_count, active_check_count)` geometries so one
/// workspace can be reused across distinct [`BinaryCode`] instances of the same
/// shape.
pub struct BinaryErasureWorkspace {
    geometry: (usize, usize),
    is_erased: Vec<bool>,
    staged: Vec<Elem<Gf1>>,
    unknowns: Vec<VarId>,
    support_buf: Vec<VarId>,
    unit_weights_buf: Vec<Unit>,
    zero_rhs: Vec<u8>,
    residual_scratch: ResidualScratch<Unit>,
    hybrid_determined: Vec<bool>,
}

impl fmt::Debug for BinaryErasureWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BinaryErasureWorkspace")
            .field("geometry", &self.geometry)
            .finish_non_exhaustive()
    }
}

/// Exact adaptive erasure decoder for [`BinaryCode`] combining degree-one peeling
/// with `gfm::hybrid::Hybrid` inactivation solving.
#[derive(Clone, Debug)]
pub struct BinaryErasureDecoder<'c> {
    code: &'c BinaryCode,
}

impl<'c> BinaryErasureDecoder<'c> {
    /// Creates an adaptive erasure decoder borrowing `code`.
    #[inline]
    #[must_use]
    pub const fn new(code: &'c BinaryCode) -> Self {
        Self { code }
    }

    /// Borrows the [`BinaryCode`] this decoder targets.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'c BinaryCode {
        self.code
    }

    /// Allocates a reusable [`BinaryErasureWorkspace`] sized for this code's geometry.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Allocation`] if heap reservation fails.
    pub fn workspace(&self) -> Result<BinaryErasureWorkspace, Error> {
        let n = self.code.variable_count();
        let active_checks = self.code.active_check_count();
        let max_deg = self.code.graph().max_check_degree() as usize;

        Ok(BinaryErasureWorkspace {
            geometry: (n, active_checks),
            is_erased: alloc_vec_filled(n, false)?,
            staged: alloc_vec_filled(n, Elem::<Gf1>::ZERO)?,
            unknowns: try_reserve_vec(n)?,
            support_buf: try_reserve_vec(max_deg)?,
            unit_weights_buf: alloc_vec_filled(max_deg, Unit)?,
            zero_rhs: alloc_vec_filled(1, 0u8)?,
            residual_scratch: ResidualScratch::new(),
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
        received: &[Elem<Gf1>],
        erased: &[usize],
        out: &mut [Elem<Gf1>],
        workspace: &mut BinaryErasureWorkspace,
    ) -> Result<RecoveryReport, Error> {
        let n = self.code.variable_count();
        let active_checks = self.code.active_check_count();
        assert_eq!(
            received.len(),
            n,
            "BinaryErasureDecoder::recover_into: received length {} does not match code length {n}",
            received.len()
        );
        assert_eq!(
            out.len(),
            n,
            "BinaryErasureDecoder::recover_into: output length {} does not match code length {n}",
            out.len()
        );
        assert_eq!(
            workspace.geometry,
            (n, active_checks),
            "BinaryErasureDecoder::recover_into: incompatible workspace geometry {:?}, expected ({n}, {active_checks})",
            workspace.geometry
        );

        validate_and_mark_erased(
            "BinaryErasureDecoder::recover_into",
            n,
            erased,
            &mut workspace.is_erased,
        );

        let graph = self.code.graph();
        if erased.is_empty() {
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
        }

        if active_checks == 0 {
            return Err(Error::Underdetermined {
                unknowns: erased.len(),
                rank: 0,
            });
        }

        let var_span = NonZeroUsize::new(n).expect("n > 0 when erased is non-empty");
        let check_span = NonZeroUsize::new(active_checks).expect("active_checks > 0 checked above");
        let mut peeler = Peeler::<Bits, Unit>::new(1, PoolConfig::new(var_span, check_span))?;

        for (v, &erased_flag) in workspace.is_erased.iter().enumerate() {
            if !erased_flag {
                let sym = received[v];
                workspace.staged[v] = sym;
                let byte = u8::from(!sym.is_zero());
                peeler.learn_copy(VarId::new(v as u64), &[byte])?;
            }
        }

        for check in 0..active_checks {
            let vars = graph
                .check_neighbors(check as u32)
                .expect("valid active check");
            workspace.support_buf.clear();
            workspace
                .support_buf
                .extend(vars.iter().map(|&v| VarId::new(u64::from(v))));
            workspace.unit_weights_buf.resize(vars.len(), Unit);
            let edges = Edges::new(&workspace.support_buf, &workspace.unit_weights_buf)?;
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
                        let byte = bytes[0];
                        assert!(
                            byte <= 1,
                            "BinaryErasureDecoder::recover_into: non-binary peeled byte {byte} at coordinate {v}"
                        );
                        workspace.staged[v] = if byte == 0 {
                            Elem::<Gf1>::ZERO
                        } else {
                            Elem::<Gf1>::ONE
                        };
                    }
                    VariableState::Unknown => workspace.unknowns.push(var),
                    VariableState::Retired => unreachable!("peeler never retires variables"),
                }
            }
        }

        let residual_unknowns = workspace.unknowns.len();
        let peeled_count = erased.len() - residual_unknowns;
        if residual_unknowns == 0 {
            if !graph.is_codeword_scalar::<Gf1>(&workspace.staged) {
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

        let mut values = Matrix::<BinaryCarrier>::zeros(residual_unknowns, 1)
            .map_err(Error::from_gfm_capacity)?;
        workspace.hybrid_determined.resize(residual_unknowns, false);
        workspace.hybrid_determined.fill(false);

        let mut hybrid = Hybrid::<BinaryCarrier>::new(residual_unknowns, 1);
        hybrid.extend_equations(&view);

        let rank = hybrid
            .solve_into(&mut values, &mut workspace.hybrid_determined)
            .map_err(|_| Error::InconsistentObservations)?;

        if rank < residual_unknowns {
            return Err(Error::Underdetermined {
                unknowns: residual_unknowns,
                rank,
            });
        }

        for (col_idx, &var) in workspace.unknowns.iter().enumerate() {
            let byte = values.row(col_idx)[0];
            assert!(
                byte <= 1,
                "BinaryErasureDecoder::recover_into: non-binary carrier byte {byte} recovered at coordinate {}",
                var.get()
            );
            workspace.staged[var.get() as usize] = if byte == 0 {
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
            erased_count: erased.len(),
            peeled_count,
            residual_unknowns,
            residual_rows,
        })
    }
}

impl ErasureDecoder for BinaryErasureDecoder<'_> {
    type Code = BinaryCode;
    type Workspace = BinaryErasureWorkspace;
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
        received: &[Elem<Gf1>],
        erased: &[usize],
        out: &mut [Elem<Gf1>],
        workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error> {
        BinaryErasureDecoder::recover_into(self, received, erased, out, workspace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use gfm::bits::BitMatrix;

    #[test]
    fn boundary_empty_zero_checks_and_no_erasures() {
        let empty = BinaryCode::from_csr(0, &[0], &[]).unwrap();
        let dec_e = BinaryErasureDecoder::new(&empty);
        let mut ws_e = dec_e.workspace().unwrap();
        assert_eq!(
            dec_e.recover_into(&[], &[], &mut [], &mut ws_e).unwrap(),
            RecoveryReport {
                erased_count: 0,
                peeled_count: 0,
                residual_unknowns: 0,
                residual_rows: 0,
            }
        );

        let full = BinaryCode::from_csr(3, &[0], &[]).unwrap();
        let dec_f = BinaryErasureDecoder::new(&full);
        let mut ws_f = dec_f.workspace().unwrap();
        let word = [Elem::<Gf1>::ONE, Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE];
        let mut out = [Elem::<Gf1>::ZERO; 3];
        assert_eq!(
            dec_f.recover_into(&word, &[], &mut out, &mut ws_f).unwrap(),
            RecoveryReport {
                erased_count: 0,
                peeled_count: 0,
                residual_unknowns: 0,
                residual_rows: 0,
            }
        );
        assert_eq!(out, word);
        let mut sentinel = [Elem::<Gf1>::ONE; 3];
        assert_eq!(
            dec_f.recover_into(&word, &[2], &mut sentinel, &mut ws_f),
            Err(Error::Underdetermined {
                unknowns: 1,
                rank: 0,
            })
        );
        assert_eq!(sentinel, [Elem::<Gf1>::ONE; 3]);
    }

    #[test]
    fn peeling_stopping_set_inconsistency_and_isolated_var() {
        // Code of length 5:
        // check 0: x0 + x1 + x2 = 0
        // check 1: x1 + x2 + x3 = 0
        // check 2: x0 + x1 + x3 = 0
        // Note: x4 is isolated! {x0, x1, x2} has a stopping set when x3 is known.
        let mut h = BitMatrix::zeros(3, 5).unwrap();
        h.set(0, 0, true);
        h.set(0, 1, true);
        h.set(0, 2, true);
        h.set(1, 1, true);
        h.set(1, 2, true);
        h.set(1, 3, true);
        h.set(2, 0, true);
        h.set(2, 1, true);
        h.set(2, 3, true);

        let code = BinaryCode::from_parity_check(&h).unwrap();
        let dec = BinaryErasureDecoder::new(&code);
        assert!(!format!("{dec:?}").is_empty());
        let mut ws = ErasureDecoder::erasure_workspace(&dec).unwrap();
        assert!(!format!("{ws:?}").is_empty());

        // Valid codeword: [1, 0, 1, 1, 0]
        let cw = [
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
        ];

        // 0 erasures: valid succeeds, corrupted fails
        let mut out = [Elem::<Gf1>::ZERO; 5];
        assert_eq!(
            dec.recover_into(&cw, &[], &mut out, &mut ws).unwrap(),
            RecoveryReport {
                erased_count: 0,
                peeled_count: 0,
                residual_unknowns: 0,
                residual_rows: 0,
            }
        );
        assert_eq!(out, cw);
        let mut bad = cw;
        bad[0] = Elem::<Gf1>::ZERO;
        let mut sentinel = [Elem::<Gf1>::ONE; 5];
        assert_eq!(
            dec.recover_into(&bad, &[], &mut sentinel, &mut ws),
            Err(Error::InconsistentObservations)
        );
        assert_eq!(sentinel, [Elem::<Gf1>::ONE; 5]);

        // Pure peeling: erase [0]
        let mut rx = cw;
        rx[0] = Elem::<Gf1>::ZERO;
        out.fill(Elem::<Gf1>::ZERO);
        let rep_peel = ErasureDecoder::recover_into(&dec, &rx, &[0], &mut out, &mut ws).unwrap();
        assert_eq!(rep_peel.peeled_count, 1);
        assert_eq!(rep_peel.residual_unknowns, 0);
        assert_eq!(out, cw);

        // Stopping set: erase [2, 0, 1] (unordered!)
        rx = cw;
        rx[0] = Elem::<Gf1>::ZERO;
        rx[1] = Elem::<Gf1>::ZERO;
        rx[2] = Elem::<Gf1>::ZERO;
        out.fill(Elem::<Gf1>::ZERO);
        let rep_stop = dec
            .recover_into(&rx, &[2, 0, 1], &mut out, &mut ws)
            .unwrap();
        assert_eq!(rep_stop.erased_count, 3);
        assert_eq!(rep_stop.peeled_count, 0);
        assert_eq!(rep_stop.residual_unknowns, 3);
        assert_eq!(rep_stop.residual_rows, 3);
        assert_eq!(out, cw);

        // Isolated variable x4 erased -> Underdetermined { unknowns: 1, rank: 0 }
        rx = cw;
        rx[4] = Elem::<Gf1>::ONE;
        assert_eq!(
            dec.recover_into(&rx, &[4], &mut sentinel, &mut ws),
            Err(Error::Underdetermined {
                unknowns: 1,
                rank: 0,
            })
        );
        assert_eq!(sentinel, [Elem::<Gf1>::ONE; 5]);

        // M7: Inconsistency BEFORE underdetermination!
        // Code with 2 contradicting residual rows on [0, 1] plus isolated variable [3]
        // check 0: x0 + x1 + x2 = 0
        // check 1: x0 + x1      = 0
        // When rx[2] = 1 and erased = [0, 1, 3]:
        // Residual rows = 2 < residual_unknowns = 3, and rows are x0+x1=1 and x0+x1=0 (inconsistent!).
        let mut hm7 = BitMatrix::zeros(2, 4).unwrap();
        hm7.set(0, 0, true);
        hm7.set(0, 1, true);
        hm7.set(0, 2, true);
        hm7.set(1, 0, true);
        hm7.set(1, 1, true);
        let code_m7 = BinaryCode::from_parity_check(&hm7).unwrap();
        let dec_m7 = BinaryErasureDecoder::new(&code_m7);
        let mut ws_m7 = dec_m7.workspace().unwrap();
        let rx_m7 = [
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
        ];
        let mut out_m7 = [Elem::<Gf1>::ONE; 4];
        assert_eq!(
            dec_m7.recover_into(&rx_m7, &[3, 0, 1], &mut out_m7, &mut ws_m7),
            Err(Error::InconsistentObservations)
        );
        assert_eq!(out_m7, [Elem::<Gf1>::ONE; 4]);
    }

    #[test]
    fn workspace_reuse_across_compatible_codes() {
        let mut h1 = BitMatrix::zeros(2, 4).unwrap();
        h1.set(0, 0, true);
        h1.set(0, 1, true);
        h1.set(1, 2, true);
        h1.set(1, 3, true);
        let mut h2 = BitMatrix::zeros(2, 4).unwrap();
        h2.set(0, 0, true);
        h2.set(0, 2, true);
        h2.set(1, 1, true);
        h2.set(1, 3, true);

        let c1 = BinaryCode::from_parity_check(&h1).unwrap();
        let c2 = BinaryCode::from_parity_check(&h2).unwrap();
        let d1 = BinaryErasureDecoder::new(&c1);
        let d2 = BinaryErasureDecoder::new(&c2);
        let mut ws = d1.workspace().unwrap();

        let mut out = [Elem::<Gf1>::ZERO; 4];
        d1.recover_into(
            &[
                Elem::<Gf1>::ONE,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ZERO,
            ],
            &[1],
            &mut out,
            &mut ws,
        )
        .unwrap();
        assert_eq!(out[1], Elem::<Gf1>::ONE);

        d2.recover_into(
            &[
                Elem::<Gf1>::ONE,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ZERO,
                Elem::<Gf1>::ZERO,
            ],
            &[2],
            &mut out,
            &mut ws,
        )
        .unwrap();
        assert_eq!(out[2], Elem::<Gf1>::ONE);
    }

    #[test]
    #[should_panic(expected = "duplicate erased coordinate")]
    fn panics_on_duplicate_erased() {
        let mut h = BitMatrix::zeros(1, 3).unwrap();
        h.set(0, 0, true);
        h.set(0, 1, true);
        let code = BinaryCode::from_parity_check(&h).unwrap();
        let dec = BinaryErasureDecoder::new(&code);
        let mut ws = dec.workspace().unwrap();
        let mut out = [Elem::<Gf1>::ZERO; 3];
        let _ = dec.recover_into(&[Elem::<Gf1>::ZERO; 3], &[1, 1], &mut out, &mut ws);
    }
}
