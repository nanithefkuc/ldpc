use super::accumulator::WeightedAccumulator;
use super::ru::{
    WeightedCsr, WeightedCsrBuilder, WeightedRu, WeightedRuBlocks, WeightedRuWorkspace,
    triangulate_parity, validate_information_set,
};
use crate::alloc_util::alloc_vec_filled;
use crate::code::{Certified, WeightedPresentation};
use crate::error::Error;
use alloc::boxed::Box;
use alloc::sync::Arc;
use core::fmt;
use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::{Matrix, Ple as DensePle, SolveScratch as DenseSolveScratch};
use linear_code::code::{Code, Dimension, Encoder, Symbol};
use linear_code::error::CodeError;

/// Reusable scratch workspace for [`WeightedEncoder`].
///
/// Bound to the specific [`WeightedEncoder`] plan that created it via an
/// internal plan identity; steady-state calls to [`WeightedEncoder::encode_into`]
/// perform zero heap allocations.
pub struct WeightedEncodeWorkspace<F: FieldBuffer> {
    identity: Arc<()>,
    k: usize,
    n: usize,
    state: WeightedWorkspaceState<F>,
}

enum WeightedWorkspaceState<F: FieldBuffer> {
    Trivial,
    Ru(WeightedRuWorkspace<F>),
    General {
        rhs: Matrix<F>,
        sol: Matrix<F>,
        solve_scratch: DenseSolveScratch<F>,
    },
}

impl<F: FieldBuffer> fmt::Debug for WeightedEncodeWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightedEncodeWorkspace")
            .field("field", &F::NAME)
            .field("message_len", &self.k)
            .field("code_len", &self.n)
            .finish_non_exhaustive()
    }
}

enum WeightedPlan<F: FieldBuffer> {
    Trivial,
    Accumulator(WeightedAccumulator<F>),
    ApproximateTriangular(Box<[WeightedRu<F>]>),
    GeneralSystematic {
        h_i: WeightedCsr<F>,
        h_p_ple: Box<DensePle<F>>,
        parity_cols: Box<[u32]>,
    },
}

impl<F: FieldBuffer> Clone for WeightedPlan<F> {
    fn clone(&self) -> Self {
        match self {
            Self::Trivial => Self::Trivial,
            Self::Accumulator(acc) => Self::Accumulator(acc.clone()),
            Self::ApproximateTriangular(ru) => Self::ApproximateTriangular(ru.clone()),
            Self::GeneralSystematic {
                h_i,
                h_p_ple,
                parity_cols,
            } => Self::GeneralSystematic {
                h_i: h_i.clone(),
                h_p_ple: h_p_ple.clone(),
                parity_cols: parity_cols.clone(),
            },
        }
    }
}

/// Systematic encoder plan for a certified weighted sparse parity-check code
/// over `F: fgf::FieldBuffer`.
///
/// Preserves the caller's information coordinate order so
/// `out[information_set()[j]] == message[j]` in arbitrary characteristic
/// (binary extensions and odd-characteristic prime/extension fields).
pub struct WeightedEncoder<
    'c,
    F: FieldBuffer,
    C: WeightedPresentation<F> = crate::code::WeightedCode<F>,
> {
    code: &'c Certified<C>,
    info: Box<[usize]>,
    identity: Arc<()>,
    plan: WeightedPlan<F>,
}

impl<F: FieldBuffer, C: WeightedPresentation<F>> Clone for WeightedEncoder<'_, F, C> {
    fn clone(&self) -> Self {
        Self {
            code: self.code,
            info: self.info.clone(),
            identity: Arc::clone(&self.identity),
            plan: self.plan.clone(),
        }
    }
}

impl<F: FieldBuffer, C: WeightedPresentation<F>> fmt::Debug for WeightedEncoder<'_, F, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightedEncoder")
            .field("field", &F::NAME)
            .field("length", &self.code.length())
            .field("dimension", &self.code.dimension())
            .field("information_set", &self.info)
            .finish_non_exhaustive()
    }
}

impl<'c, F: FieldBuffer, C: WeightedPresentation<F>> WeightedEncoder<'c, F, C> {
    /// Prepares a systematic encoder using `code.default_information_set()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] or [`Error::Allocation`] if encoder
    /// preparation exceeds representable matrix or heap limits.
    pub fn new(code: &'c Certified<C>) -> Result<Self, Error> {
        Self::systematic(code, code.default_information_set())
    }

    /// Prepares a systematic encoder for a caller-supplied `information_set`.
    ///
    /// Preserves the caller's coordinate order in `information_set`: encoded
    /// codewords satisfy `out[information_set[j]] == message[j]`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::Matrix`] with [`CodeError::NotInformationSet`] if
    ///   the parity submatrix `H_R[:, P]` over the complementary parity columns
    ///   is singular.
    /// - Returns [`Error::Capacity`] or [`Error::Allocation`] on geometry or
    ///   heap limits.
    ///
    /// # Panics
    ///
    /// Panics if `information_set.len() != code.dimension()`, if any coordinate
    /// is `>= code.length()`, or if any coordinate repeats.
    #[track_caller]
    pub fn systematic(code: &'c Certified<C>, information_set: &[usize]) -> Result<Self, Error> {
        let n = code.length();
        let k = code.dimension();
        let r = code.rank();
        debug_assert_eq!(n - k, r);

        let (var_to_info_idx, parity_cols) =
            validate_information_set("WeightedEncoder::systematic", n, k, information_set)?;

        let info_box = information_set.to_vec().into_boxed_slice();
        let identity = Arc::new(());

        if k == 0 || r == 0 {
            return Ok(Self {
                code,
                info: info_box,
                identity,
                plan: WeightedPlan::Trivial,
            });
        }

        let wgraph = code.inner().weighted_code().graph();
        let topo = wgraph.topology();
        let indep_rows = code.independent_active_rows();
        debug_assert_eq!(indep_rows.len(), r);

        let max_gap = (r / 2).clamp(64, 512);
        if let Some(tri) = triangulate_parity(topo, indep_rows, &parity_cols, max_gap)? {
            if tri.gap_cols.is_empty() {
                let acc = WeightedAccumulator::from_pure_triangular(
                    wgraph,
                    tri,
                    information_set,
                    &var_to_info_idx,
                )?;
                return Ok(Self {
                    code,
                    info: info_box,
                    identity,
                    plan: WeightedPlan::Accumulator(acc),
                });
            }
            let (blocks, phi) =
                WeightedRuBlocks::build_with_phi(wgraph, tri, information_set, &var_to_info_idx)?;
            if let Some((col_of_row, row_inv)) = WeightedAccumulator::extract_monomial(&phi)? {
                let acc = WeightedAccumulator::from_monomial(blocks, col_of_row, row_inv)?;
                return Ok(Self {
                    code,
                    info: info_box,
                    identity,
                    plan: WeightedPlan::Accumulator(acc),
                });
            }
            let ru = WeightedRu::new(blocks, phi)?;
            let mut boxed = crate::alloc_util::try_reserve_vec(1)?;
            boxed.push(ru);
            return Ok(Self {
                code,
                info: info_box,
                identity,
                plan: WeightedPlan::ApproximateTriangular(boxed.into_boxed_slice()),
            });
        }

        let mut var_to_parity_idx = alloc_vec_filled(n, u32::MAX)?;
        for (pos, &col) in parity_cols.iter().enumerate() {
            var_to_parity_idx[col as usize] = u32::try_from(pos).expect("r fits u32");
        }

        let mut h_i_b = WeightedCsrBuilder::with_rows(r)?;
        let mut h_p = Matrix::<F>::zeros(r, r).map_err(Error::from_gfm_capacity)?;

        for (row_idx, &active_row) in indep_rows.iter().enumerate() {
            let vars = topo.check_neighbors(active_row).expect("valid active row");
            let weights = wgraph.check_weights(active_row).expect("valid active row");
            for (&var, &w) in vars.iter().zip(weights) {
                let v_idx = var as usize;
                let info_idx = var_to_info_idx[v_idx];
                if info_idx != u32::MAX {
                    h_i_b.push_entry(info_idx, w.get());
                } else {
                    let p_idx = var_to_parity_idx[v_idx];
                    debug_assert_ne!(p_idx, u32::MAX);
                    h_p.set(row_idx, p_idx as usize, w.get());
                }
            }
            h_i_b.finish_row()?;
        }

        let h_p_ple = DensePle::decompose(h_p);
        if h_p_ple.rank() < r {
            return Err(Error::Matrix(CodeError::NotInformationSet));
        }

        Ok(Self {
            code,
            info: info_box,
            identity,
            plan: WeightedPlan::GeneralSystematic {
                h_i: h_i_b.finish(),
                h_p_ple: Box::new(h_p_ple),
                parity_cols: parity_cols.into_boxed_slice(),
            },
        })
    }

    /// Borrows the certified code presentation behind this encoder.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'c Certified<C> {
        self.code
    }

    /// Borrows the information coordinates in their preserved message order.
    #[inline]
    #[must_use]
    pub fn information_set(&self) -> &[usize] {
        &self.info
    }

    /// Allocates and pre-warms a reusable [`WeightedEncodeWorkspace`] for this plan.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] or [`Error::Allocation`] if workspace
    /// buffers cannot be represented or reserved.
    pub fn workspace(&self) -> Result<WeightedEncodeWorkspace<F>, Error> {
        let n = self.code.length();
        let k = self.info.len();
        let r = self.code.rank();

        let state = match &self.plan {
            WeightedPlan::Trivial => WeightedWorkspaceState::Trivial,
            WeightedPlan::Accumulator(acc) => WeightedWorkspaceState::Ru(
                WeightedRuWorkspace::new_accumulator(acc.t_len(), acc.g_len())?,
            ),
            WeightedPlan::ApproximateTriangular(ru) => WeightedWorkspaceState::Ru(
                WeightedRuWorkspace::new(ru[0].t_len(), ru[0].g_len(), ru[0].ple())?,
            ),
            WeightedPlan::GeneralSystematic { h_p_ple, .. } => {
                let rhs = Matrix::<F>::zeros(r, 1).map_err(Error::from_gfm_capacity)?;
                let mut sol = Matrix::<F>::zeros(r, 1).map_err(Error::from_gfm_capacity)?;
                let mut solve_scratch = DenseSolveScratch::<F>::new();
                h_p_ple
                    .solve_into(&rhs, &mut sol, &mut solve_scratch)
                    .expect("zero RHS on square full-rank H_P is consistent");
                WeightedWorkspaceState::General {
                    rhs,
                    sol,
                    solve_scratch,
                }
            }
        };

        Ok(WeightedEncodeWorkspace {
            identity: Arc::clone(&self.identity),
            k,
            n,
            state,
        })
    }

    /// Encodes `message` (`len == dimension`) into `out` (`len == length`).
    ///
    /// # Errors
    ///
    /// Currently infallible once constructed; returns `Result` for uniform trait
    /// compatibility.
    ///
    /// # Panics
    ///
    /// Panics if `message.len() != self.code().dimension()`, `out.len() !=
    /// self.code().length()`, or `workspace` was created for a different encoder.
    #[track_caller]
    pub fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut WeightedEncodeWorkspace<F>,
    ) -> Result<(), Error> {
        let n = self.code.length();
        let k = self.info.len();
        assert_eq!(
            message.len(),
            k,
            "WeightedEncoder::encode_into: message length {} does not match dimension {k}",
            message.len()
        );
        assert_eq!(
            out.len(),
            n,
            "WeightedEncoder::encode_into: output length {} does not match code length {n}",
            out.len()
        );
        assert!(
            Arc::ptr_eq(&self.identity, &workspace.identity),
            "WeightedEncoder::encode_into: workspace was prepared for a different encoder"
        );

        match (&self.plan, &mut workspace.state) {
            (WeightedPlan::Trivial, WeightedWorkspaceState::Trivial) => {
                if self.info.is_empty() {
                    out.fill(Elem::<F>::ZERO);
                } else {
                    for (&coord, &sym) in self.info.iter().zip(message) {
                        out[coord] = sym;
                    }
                }
            }
            (WeightedPlan::Accumulator(acc), WeightedWorkspaceState::Ru(ws)) => {
                acc.encode(message, out, ws);
            }
            (WeightedPlan::ApproximateTriangular(ru), WeightedWorkspaceState::Ru(ws)) => {
                ru[0].encode(message, out, ws);
            }
            (
                WeightedPlan::GeneralSystematic {
                    h_i,
                    h_p_ple,
                    parity_cols,
                },
                WeightedWorkspaceState::General {
                    rhs,
                    sol,
                    solve_scratch,
                },
            ) => {
                for row in 0..h_i.rows {
                    let (cols, ws) = h_i.row(row);
                    let mut acc = Elem::<F>::ZERO;
                    for (&col, &w) in cols.iter().zip(ws) {
                        let m = message[col as usize];
                        if !m.is_zero() {
                            acc = acc.add(w.mul(m));
                        }
                    }
                    rhs.set(row, 0, acc.neg());
                }
                h_p_ple
                    .solve_into(rhs, sol, solve_scratch)
                    .expect("full-rank r x r H_P is consistent");

                for (&coord, &sym) in self.info.iter().zip(message) {
                    out[coord] = sym;
                }
                for (row, &coord) in parity_cols.iter().enumerate() {
                    out[coord as usize] = sol.get(row, 0);
                }
            }
            _ => unreachable!("plan identity check guarantees matching workspace state"),
        }

        Ok(())
    }

    /// Extracts message symbols from `codeword` in this encoder's preserved
    /// `information_set` order: `out[j] = codeword[information_set()[j]]`.
    ///
    /// # Panics
    ///
    /// Panics if `codeword.len() != self.code().length()` or
    /// `out.len() != self.code().dimension()`.
    #[track_caller]
    pub fn extract_into(&self, codeword: &[Elem<F>], out: &mut [Elem<F>]) {
        let n = self.code.length();
        let k = self.info.len();
        assert_eq!(
            codeword.len(),
            n,
            "WeightedEncoder::extract_into: codeword length {} does not match code length {n}",
            codeword.len()
        );
        assert_eq!(
            out.len(),
            k,
            "WeightedEncoder::extract_into: output length {} does not match dimension {k}",
            out.len()
        );
        for (dst, &coord) in out.iter_mut().zip(self.info.iter()) {
            *dst = codeword[coord];
        }
    }
}

impl<F: FieldBuffer, C: WeightedPresentation<F>> Encoder for WeightedEncoder<'_, F, C> {
    type Code = Certified<C>;
    type Workspace = WeightedEncodeWorkspace<F>;
    type Error = Error;

    fn code(&self) -> &Self::Code {
        self.code
    }

    fn encoder_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        self.workspace()
    }

    fn encode_into(
        &self,
        message: &[Symbol<Self::Code>],
        out: &mut [Symbol<Self::Code>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        WeightedEncoder::encode_into(self, message, out, workspace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::WeightedCode;
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;
    use fgf::binary::{AES, Polynomial};
    use fgf::prime::Mersenne31;
    use fgf::{FieldElem, FiniteField};
    use linear_code::code::{Encoder as EncoderTrait, Membership};

    type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

    fn m31(val: u32) -> Elem<Mersenne31> {
        Elem::<Mersenne31>::from_raw(val)
    }

    fn verify_m31_encoder(code: &WeightedCode<Mersenne31>, info_set: &[usize]) {
        let cert = code.certify().unwrap();
        let enc = WeightedEncoder::systematic(&cert, info_set).unwrap();
        assert_eq!(enc.information_set(), info_set);
        let mut ws = enc.workspace().unwrap();
        cert.membership_workspace().unwrap();

        let n = cert.length();
        let k = cert.dimension();
        let msg: Vec<Elem<Mersenne31>> = (0..k).map(|i| m31((i as u32 + 1) * 17 + 3)).collect();
        let mut cw = vec![Elem::<Mersenne31>::ZERO; n];
        enc.encode_into(&msg, &mut cw, &mut ws).unwrap();
        assert!(cert.contains(&cw, &mut ()).unwrap());
        let mut extracted = vec![Elem::<Mersenne31>::ZERO; k];
        enc.extract_into(&cw, &mut extracted);
        assert_eq!(extracted, msg);

        let msg2: Vec<Elem<Mersenne31>> =
            (0..k).map(|i| m31(1000 - (i as u32 % 500) * 2)).collect();
        let mut cw2 = vec![Elem::<Mersenne31>::ZERO; n];
        EncoderTrait::encode_into(&enc, &msg2, &mut cw2, &mut ws).unwrap();
        assert!(cert.contains(&cw2, &mut ()).unwrap());
        enc.extract_into(&cw2, &mut extracted);
        assert_eq!(extracted, msg2);
    }

    #[test]
    fn trivial_and_gf256_encoders() {
        let empty = WeightedCode::<Mersenne31>::from_csr(0, &[0], &[], &[]).unwrap();
        verify_m31_encoder(&empty, &[]);

        let full = WeightedCode::<Mersenne31>::from_csr(4, &[0], &[], &[]).unwrap();
        verify_m31_encoder(&full, &[3, 1, 2, 0]);

        let mut h0 = Matrix::<Mersenne31>::zeros(3, 3).unwrap();
        for i in 0..3 {
            h0.set(i, i, m31(5 + i as u32));
        }
        let zcode = WeightedCode::from_parity_check(&h0).unwrap();
        verify_m31_encoder(&zcode, &[]);

        // GF(256) pure triangular
        let g = Elem::<Gf256>::from_index(3).unwrap();
        let mut h256 = Matrix::<Gf256>::zeros(3, 6).unwrap();
        for i in 0..3 {
            h256.set(i, i, g.pow(i as u128 + 1));
            h256.set(i, 3 + i, g.pow(i as u128 + 2));
            if i > 0 {
                h256.set(i, 3 + i - 1, Elem::<Gf256>::ONE);
            }
        }
        let c256 = WeightedCode::from_parity_check(&h256)
            .unwrap()
            .certify()
            .unwrap();
        let e256 = WeightedEncoder::new(&c256).unwrap();
        let mut ws256 = e256.workspace().unwrap();
        let msg = [
            Elem::<Gf256>::from_raw(0x12),
            g,
            Elem::<Gf256>::from_raw(0xFE),
        ];
        let mut cw = [Elem::<Gf256>::ZERO; 6];
        e256.encode_into(&msg, &mut cw, &mut ws256).unwrap();
        assert!(c256.contains(&cw, &mut ()).unwrap());
    }

    #[test]
    fn m31_accumulator_g0_and_monomial_g_gt_0() {
        // Pure lower triangular g == 0 with non-unit weights
        let mut h0 = Matrix::<Mersenne31>::zeros(4, 7).unwrap();
        for r in 0..4 {
            h0.set(r, r % 3, m31(3 + r as u32));
            h0.set(r, 3 + r, m31(7 + r as u32));
            if r > 0 {
                h0.set(r, 3 + r - 1, m31(11 + r as u32));
            }
        }
        let code0 = WeightedCode::from_parity_check(&h0).unwrap();
        verify_m31_encoder(&code0, &[2, 0, 1]);

        // Monomial Schur block (g > 0) over Mersenne31:
        // Parity block is alternating-sign dual diagonal (+1, -1) + weight-3 col 0
        // with weights (+5, +2, +5) so E T^{-1} B cancels +5 - 5 = 0 leaving single entry 2 or -2.
        let z = 3;
        let r = 4 * z;
        let k = 4 * z;
        let n = k + r;
        let mut h = Matrix::<Mersenne31>::zeros(r, n).unwrap();
        for b in 0..4 {
            for j in 0..z {
                h.set(b * z + j, b * z + j, m31(3 + b as u32));
                h.set(b * z + j, ((b + 1) % 4) * z + (j + 1) % z, m31(9));
                if b < 3 {
                    h.set(b * z + j, k + (b + 1) * z + j, Elem::<Mersenne31>::ONE);
                }
                if b > 0 {
                    h.set(b * z + j, k + b * z + j, Elem::<Mersenne31>::ONE);
                }
            }
        }
        for j in 0..z {
            h.set(j, k + (j + 1) % z, m31(5));
            h.set(2 * z + j, k + (j + 1) % z, m31(7));
            h.set(3 * z + j, k + (j + 1) % z, m31(5));
        }
        let code = WeightedCode::from_parity_check(&h).unwrap();
        let info: Vec<usize> = (0..k).collect();
        let cert = code.certify().unwrap();
        let enc = WeightedEncoder::systematic(&cert, &info).unwrap();
        assert!(!format!("{enc:?}").is_empty());
        let enc_clone = enc.clone();
        assert!(matches!(
            enc_clone.plan,
            WeightedPlan::Accumulator(WeightedAccumulator::MonomialSchur { .. })
        ));
        let ws = enc_clone.workspace().unwrap();
        assert!(!format!("{ws:?}").is_empty());
        verify_m31_encoder(&code, &info);
    }

    #[test]
    fn m31_ru_small_large_and_general_systematic() {
        // Small g <= 64: 3 * (J_7 - I_7) with Mersenne31 weights
        let r = 7;
        let k = 7;
        let n = k + r;
        let mut h = Matrix::<Mersenne31>::zeros(r, n).unwrap();
        for row in 0..r {
            h.set(row, row, m31(2 + row as u32));
            for col in 0..r {
                if row != col {
                    h.set(row, k + col, m31(3));
                }
            }
        }
        let code = WeightedCode::from_parity_check(&h).unwrap();
        let info: Vec<usize> = (0..k).collect();
        let cert = code.certify().unwrap();
        let enc = WeightedEncoder::systematic(&cert, &info).unwrap();
        assert!(matches!(
            enc.plan,
            WeightedPlan::ApproximateTriangular(ref ru)
                if matches!(ru[0].phi, super::super::ru::WeightedPhiSolver::Inverse(_))
        ));
        verify_m31_encoder(&code, &info);

        // Large g > 64: 14 blocks of (J_7 - I_7) + 100 tail checks -> r = 198, g = 70 <= 99 -> RU Ple!
        let blocks = 14;
        let tail = 100;
        let r_big = blocks * 7 + tail;
        let k_big = 20;
        let n_big = k_big + r_big;
        let mut h_big = Matrix::<Mersenne31>::zeros(r_big, n_big).unwrap();
        for blk in 0..blocks {
            let base = blk * 7;
            for i in 0..7 {
                h_big.set(base + i, (base + i) % k_big, m31(3));
                for j in 0..7 {
                    if i != j {
                        h_big.set(base + i, k_big + base + j, Elem::<Mersenne31>::ONE);
                    }
                }
            }
        }
        let tail_base = blocks * 7;
        for t in 0..tail {
            let row = tail_base + t;
            h_big.set(row, t % k_big, m31(5));
            h_big.set(row, k_big + row, m31(2));
            if t > 0 {
                h_big.set(row, k_big + row - 1, m31(7));
            }
        }
        let code_big = WeightedCode::from_parity_check(&h_big).unwrap();
        let info_big: Vec<usize> = (0..k_big).collect();
        let cert_big = code_big.certify().unwrap();
        let enc_big = WeightedEncoder::systematic(&cert_big, &info_big).unwrap();
        assert!(matches!(
            enc_big.plan,
            WeightedPlan::ApproximateTriangular(ref ru)
                if matches!(ru[0].phi, super::super::ru::WeightedPhiSolver::Ple(_))
        ));
        verify_m31_encoder(&code_big, &info_big);

        // GeneralSystematic fallback: 20 blocks of (J_7 - I_7) -> r = 140, g = 100 > 70
        let g_blocks = 20;
        let r_gen = g_blocks * 7;
        let k_gen = 16;
        let n_gen = k_gen + r_gen;
        let mut h_gen = Matrix::<Mersenne31>::zeros(r_gen, n_gen).unwrap();
        for blk in 0..g_blocks {
            let base = blk * 7;
            for i in 0..7 {
                h_gen.set(base + i, (base + i) % k_gen, m31(4));
                for j in 0..7 {
                    if i != j {
                        h_gen.set(base + i, k_gen + base + j, Elem::<Mersenne31>::ONE);
                    }
                }
            }
        }
        let code_gen = WeightedCode::from_parity_check(&h_gen).unwrap();
        let info_gen: Vec<usize> = (0..k_gen).collect();
        let cert_gen = code_gen.certify().unwrap();
        let enc_gen = WeightedEncoder::systematic(&cert_gen, &info_gen).unwrap();
        assert!(matches!(
            enc_gen.plan,
            WeightedPlan::GeneralSystematic { .. }
        ));
        verify_m31_encoder(&code_gen, &info_gen);

        // NotInformationSet on singular parity columns
        let mut h_sing = Matrix::<Mersenne31>::zeros(2, 4).unwrap();
        h_sing.set(0, 0, m31(1));
        h_sing.set(0, 1, m31(2));
        h_sing.set(1, 2, m31(3));
        h_sing.set(1, 3, m31(4));
        let scert = WeightedCode::from_parity_check(&h_sing)
            .unwrap()
            .certify()
            .unwrap();
        assert_eq!(
            WeightedEncoder::systematic(&scert, &[0, 1]).err(),
            Some(Error::Matrix(CodeError::NotInformationSet))
        );

        // Singular 4x4 H_P (in 4x6 rank-4 code) whose Phi has weight-1 rows sharing col 0: [[3, 0], [3, 0]]
        let mut h_dup = Matrix::<Mersenne31>::zeros(4, 6).unwrap();
        h_dup.set(0, 0, m31(2));
        h_dup.set(0, 2, m31(3));
        h_dup.set(0, 4, m31(1));

        h_dup.set(1, 0, m31(2));
        h_dup.set(1, 4, m31(1));
        h_dup.set(1, 5, m31(1));

        h_dup.set(2, 1, m31(2));
        h_dup.set(2, 2, m31(3));
        h_dup.set(2, 4, m31(1));
        h_dup.set(2, 5, m31(1));

        h_dup.set(3, 0, m31(2));
        h_dup.set(3, 1, m31(2));
        h_dup.set(3, 2, m31(3));
        h_dup.set(3, 4, m31(1));
        h_dup.set(3, 5, m31(1));

        let dcert = WeightedCode::from_parity_check(&h_dup)
            .unwrap()
            .certify()
            .unwrap();
        assert_eq!(dcert.dimension(), 2);
        assert_eq!(
            WeightedEncoder::systematic(&dcert, &[0, 1]).err(),
            Some(Error::Matrix(CodeError::NotInformationSet))
        );
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn panics_on_oob_info_coord() {
        let mut h = Matrix::<Mersenne31>::zeros(1, 3).unwrap();
        h.set(0, 0, m31(1));
        h.set(0, 1, m31(1));
        h.set(0, 2, m31(1));
        let cert = WeightedCode::from_parity_check(&h)
            .unwrap()
            .certify()
            .unwrap();
        let _ = WeightedEncoder::systematic(&cert, &[0, 3]);
    }
}
