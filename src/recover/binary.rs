use super::plan::validate_and_mark_erased;
use super::report::RecoveryReport;
use crate::alloc_util::{alloc_vec_filled, try_reserve_vec};
use crate::code::BinaryCode;
use crate::error::Error;
use alloc::vec::Vec;
use core::fmt;
use fgf::Elem;
use gfm::bits::{
    BitMatrix, Ple as BitPle, PleScratch as BitPleScratch, SolveScratch as BitSolveScratch,
};
use linear_code::code::Gf1;
use linear_code::decode::ErasureDecoder;

struct BitResidualSolver {
    a: BitMatrix,
    dirty: Vec<(u32, u32)>,
    rhs: BitMatrix,
    sol: BitMatrix,
    ple: Option<BitPle>,
    ple_scratch: BitPleScratch,
    solve_scratch: BitSolveScratch,
}

/// Reusable scratch workspace for [`BinaryErasureDecoder`].
///
/// Bound to compatible `(variable_count, active_check_count)` geometries so one
/// workspace can be reused across distinct [`BinaryCode`] instances of the same
/// shape. Retains both flat degree-1 peeling buffers and bit-packed `GF(2)`
/// residual solver scratch (`gfm::bits`).
pub struct BinaryErasureWorkspace {
    geometry: (usize, usize),
    is_erased: Vec<bool>,
    staged: Vec<Elem<Gf1>>,
    row_deg: Vec<u32>,
    row_xor: Vec<u32>,
    row_rhs: Vec<u8>,
    row_alive: Vec<bool>,
    deg1_queue: Vec<u32>,
    unknowns: Vec<u32>,
    var_to_unknown: Vec<u32>,
    residual_rows: Vec<u32>,
    bit_solver: Option<BitResidualSolver>,
}

impl fmt::Debug for BinaryErasureWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BinaryErasureWorkspace")
            .field("geometry", &self.geometry)
            .finish_non_exhaustive()
    }
}

/// Exact adaptive erasure decoder for [`BinaryCode`] combining reusable
/// degree-one peeling with bit-packed `gfm::bits` `GF(2)` elimination.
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

        Ok(BinaryErasureWorkspace {
            geometry: (n, active_checks),
            is_erased: alloc_vec_filled(n, false)?,
            staged: alloc_vec_filled(n, Elem::<Gf1>::ZERO)?,
            row_deg: alloc_vec_filled(active_checks, 0u32)?,
            row_xor: alloc_vec_filled(active_checks, 0u32)?,
            row_rhs: alloc_vec_filled(active_checks, 0u8)?,
            row_alive: alloc_vec_filled(active_checks, false)?,
            deg1_queue: try_reserve_vec(active_checks)?,
            unknowns: try_reserve_vec(n)?,
            var_to_unknown: alloc_vec_filled(n, u32::MAX)?,
            residual_rows: try_reserve_vec(active_checks)?,
            bit_solver: None,
        })
    }

    /// Recovers the full codeword from `received` given unordered `erased`
    /// coordinates, writing the reconstructed codeword to `out`.
    ///
    /// Always solves non-empty residual systems over `GF(2)` before reporting
    /// underdetermination so inconsistent observations return
    /// [`Error::InconsistentObservations`]. Leaves `out` untouched on `Err`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InconsistentObservations`] if the surviving symbols
    ///   violate or contradict the parity-check constraints.
    /// - Returns [`Error::Underdetermined`] if the surviving observations are
    ///   consistent but do not uniquely determine all erased coordinates.
    /// - Returns [`Error::Capacity`] or [`Error::Allocation`] on lower-layer
    ///   limits.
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

        for (v, (&erased_flag, &sym)) in workspace.is_erased.iter().zip(received).enumerate() {
            if !erased_flag {
                workspace.staged[v] = sym;
            }
        }

        workspace.deg1_queue.clear();
        for check in 0..active_checks {
            let vars = graph
                .check_neighbors(check as u32)
                .expect("valid active check");
            let mut deg = 0u32;
            let mut xor = 0u32;
            let mut rhs = 0u8;
            for &v in vars {
                let v_idx = v as usize;
                if workspace.is_erased[v_idx] {
                    deg += 1;
                    xor ^= v;
                } else {
                    rhs ^= u8::from(!workspace.staged[v_idx].is_zero());
                }
            }
            if deg == 0 {
                if rhs != 0 {
                    return Err(Error::InconsistentObservations);
                }
                workspace.row_alive[check] = false;
                workspace.row_deg[check] = 0;
            } else {
                workspace.row_alive[check] = true;
                workspace.row_deg[check] = deg;
                workspace.row_xor[check] = xor;
                workspace.row_rhs[check] = rhs;
                if deg == 1 {
                    workspace.deg1_queue.push(check as u32);
                }
            }
        }

        while let Some(chk) = workspace.deg1_queue.pop() {
            let c_idx = chk as usize;
            if !workspace.row_alive[c_idx] || workspace.row_deg[c_idx] != 1 {
                continue;
            }
            let v = workspace.row_xor[c_idx];
            let v_idx = v as usize;
            workspace.row_alive[c_idx] = false;
            if !workspace.is_erased[v_idx] {
                continue;
            }
            let bit = workspace.row_rhs[c_idx];
            workspace.is_erased[v_idx] = false;
            workspace.staged[v_idx] = if bit == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            };

            if let Some(edges) = graph.variable_edges(v) {
                for &edge in edges {
                    let r2 = graph.edge_check(edge).expect("valid edge") as usize;
                    if !workspace.row_alive[r2] {
                        continue;
                    }
                    let prev_deg = workspace.row_deg[r2];
                    debug_assert!(prev_deg >= 1);
                    let next_deg = prev_deg - 1;
                    workspace.row_deg[r2] = next_deg;
                    workspace.row_xor[r2] ^= v;
                    workspace.row_rhs[r2] ^= bit;
                    if next_deg == 0 {
                        if workspace.row_rhs[r2] != 0 {
                            return Err(Error::InconsistentObservations);
                        }
                        workspace.row_alive[r2] = false;
                    } else if next_deg == 1 {
                        workspace.deg1_queue.push(r2 as u32);
                    }
                }
            }
        }

        workspace.unknowns.clear();
        for (v, &erased_flag) in workspace.is_erased.iter().enumerate() {
            if erased_flag {
                let ord = u32::try_from(workspace.unknowns.len()).expect("n fits u32");
                workspace.var_to_unknown[v] = ord;
                workspace
                    .unknowns
                    .push(u32::try_from(v).expect("n fits u32"));
            } else {
                workspace.var_to_unknown[v] = u32::MAX;
            }
        }

        let residual_unknowns = workspace.unknowns.len();
        let peeled_count = erased.len() - residual_unknowns;
        if residual_unknowns == 0 {
            out.copy_from_slice(&workspace.staged);
            return Ok(RecoveryReport {
                erased_count: erased.len(),
                peeled_count,
                residual_unknowns: 0,
                residual_rows: 0,
            });
        }

        workspace.residual_rows.clear();
        for (check, (&alive, &deg)) in workspace
            .row_alive
            .iter()
            .zip(&workspace.row_deg)
            .enumerate()
        {
            if alive && deg > 0 {
                workspace.residual_rows.push(check as u32);
            }
        }

        let residual_rows = workspace.residual_rows.len();
        if residual_rows == 0 {
            return Err(Error::Underdetermined {
                unknowns: residual_unknowns,
                rank: 0,
            });
        }

        let reuse_exact = workspace
            .bit_solver
            .as_ref()
            .is_some_and(|s| s.a.rows() == residual_rows && s.a.cols() == residual_unknowns);
        if !reuse_exact {
            let (ple_scratch, solve_scratch) = match workspace.bit_solver.take() {
                Some(prev) => (prev.ple_scratch, prev.solve_scratch),
                None => (BitPleScratch::new(), BitSolveScratch::new()),
            };
            let a = BitMatrix::zeros(residual_rows, residual_unknowns)
                .map_err(Error::from_gfm_capacity)?;
            let rhs = BitMatrix::zeros(residual_rows, 1).map_err(Error::from_gfm_capacity)?;
            let sol = BitMatrix::zeros(residual_unknowns, 1).map_err(Error::from_gfm_capacity)?;
            workspace.bit_solver = Some(BitResidualSolver {
                a,
                dirty: Vec::new(),
                rhs,
                sol,
                ple: None,
                ple_scratch,
                solve_scratch,
            });
        }

        let solver = workspace
            .bit_solver
            .as_mut()
            .expect("bit_solver initialized above");
        if reuse_exact {
            for &(r, c) in &solver.dirty {
                solver.a.set(r as usize, c as usize, false);
            }
        }
        solver.dirty.clear();
        for (i, &check) in workspace.residual_rows.iter().enumerate() {
            let vars = graph.check_neighbors(check).expect("valid active check");
            for &v in vars {
                let ord = workspace.var_to_unknown[v as usize];
                if ord != u32::MAX {
                    solver.a.set(i, ord as usize, true);
                    solver.dirty.push((i as u32, ord));
                }
            }
            solver.rhs.set(i, 0, workspace.row_rhs[check as usize] != 0);
        }

        let ple = match &mut solver.ple {
            Some(existing) => {
                existing.redecompose(&solver.a, &mut solver.ple_scratch);
                &*existing
            }
            slot @ None => {
                let decomposed = BitPle::decompose(solver.a.clone(), &mut solver.ple_scratch);
                slot.insert(decomposed)
            }
        };

        ple.solve_into(&solver.rhs, &mut solver.sol, &mut solver.solve_scratch)
            .map_err(|_| Error::InconsistentObservations)?;

        let rank = ple.rank();
        if rank < residual_unknowns {
            return Err(Error::Underdetermined {
                unknowns: residual_unknowns,
                rank,
            });
        }

        for (ord, &v) in workspace.unknowns.iter().enumerate() {
            workspace.staged[v as usize] = if solver.sol.get(ord, 0) {
                Elem::<Gf1>::ONE
            } else {
                Elem::<Gf1>::ZERO
            };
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

        // Second identical-shape stopping-set solve hits BitPle::redecompose reuse path.
        out.fill(Elem::<Gf1>::ZERO);
        let rep_stop2 = dec
            .recover_into(&rx, &[0, 1, 2], &mut out, &mut ws)
            .unwrap();
        assert_eq!(rep_stop2, rep_stop);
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
