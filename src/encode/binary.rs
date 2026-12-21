use super::accumulator::BinaryAccumulator;
use super::qc::{QcDualDiagEncoder, QcDualDiagWorkspace};
use super::ru::{
    BinaryCsr, BinaryCsrBuilder, BinaryRu, BinaryRuBlocks, BinaryRuWorkspace, triangulate_parity,
    validate_information_set,
};
use crate::alloc_util::alloc_vec_filled;
use crate::code::{
    BinaryPresentation, Certified, bits_to_word_into, pack_word_checked, unpack_word_checked,
    word_to_bits_into,
};
use crate::error::Error;
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use fgf::Elem;
use fgf::ops::bits;
use gfm::bits::{
    BitMatrix, Ple as BitPle, PleScratch as BitPleScratch, SolveScratch as BitSolveScratch,
};
use linear_code::code::{Code, Dimension, Encoder, Gf1, Symbol};
use linear_code::error::CodeError;

/// Reusable scratch workspace for [`BinaryEncoder`].
///
/// Bound to the specific [`BinaryEncoder`] plan that created it via an internal
/// plan identity; steady-state calls to [`BinaryEncoder::encode_into`],
/// [`BinaryEncoder::encode_bits_into`], and [`BinaryEncoder::encode_packed_into`]
/// perform zero heap allocations.
pub struct BinaryEncodeWorkspace {
    identity: Arc<()>,
    msg_word: Vec<Elem<Gf1>>,
    code_word: Vec<Elem<Gf1>>,
    state: BinaryWorkspaceState,
}

enum BinaryWorkspaceState {
    Trivial,
    QcDualDiag(QcDualDiagWorkspace),
    Ru(BinaryRuWorkspace),
    General {
        rhs: BitMatrix,
        sol: BitMatrix,
        solve_scratch: BitSolveScratch,
    },
}

impl fmt::Debug for BinaryEncodeWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BinaryEncodeWorkspace")
            .field("message_len", &self.msg_word.len())
            .field("code_len", &self.code_word.len())
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
enum BinaryPlan {
    Trivial,
    QcDualDiag(QcDualDiagEncoder),
    Accumulator(BinaryAccumulator),
    ApproximateTriangular(BinaryRu),
    GeneralSystematic {
        h_i: BinaryCsr,
        h_p_ple: BitPle,
        parity_cols: Box<[u32]>,
    },
}

/// Systematic encoder plan for a certified binary sparse parity-check code.
///
/// Constructed from a [`Certified`] presentation (using either its default
/// information set via [`BinaryEncoder::new`] or a caller-chosen information set
/// via [`BinaryEncoder::systematic`]). Preserves the requested information
/// coordinate order so `out[information_set()[j]] == message[j]`.
pub struct BinaryEncoder<'c, C: BinaryPresentation = crate::code::BinaryCode> {
    code: &'c Certified<C>,
    info: Box<[usize]>,
    identity: Arc<()>,
    plan: BinaryPlan,
}

impl<C: BinaryPresentation> Clone for BinaryEncoder<'_, C> {
    fn clone(&self) -> Self {
        Self {
            code: self.code,
            info: self.info.clone(),
            identity: Arc::clone(&self.identity),
            plan: self.plan.clone(),
        }
    }
}

impl<C: BinaryPresentation> fmt::Debug for BinaryEncoder<'_, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BinaryEncoder")
            .field("length", &self.code.length())
            .field("dimension", &self.code.dimension())
            .field("information_set", &self.info)
            .finish_non_exhaustive()
    }
}

impl<'c, C: BinaryPresentation> BinaryEncoder<'c, C> {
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
            validate_information_set("BinaryEncoder::systematic", n, k, information_set)?;

        let info_box = information_set.to_vec().into_boxed_slice();
        let identity = Arc::new(());

        if k == 0 || r == 0 {
            return Ok(Self {
                code,
                info: info_box,
                identity,
                plan: BinaryPlan::Trivial,
            });
        }

        let graph = code.inner().binary_code().graph();
        let indep_rows = code.independent_active_rows();
        debug_assert_eq!(indep_rows.len(), r);

        if let Some(qc) = QcDualDiagEncoder::try_build(
            graph,
            indep_rows,
            information_set,
            &var_to_info_idx,
            &parity_cols,
        )? {
            return Ok(Self {
                code,
                info: info_box,
                identity,
                plan: BinaryPlan::QcDualDiag(qc),
            });
        }

        let max_gap = (r / 2).clamp(64, 512);
        if let Some(tri) = triangulate_parity(graph, indep_rows, &parity_cols, max_gap)? {
            if tri.gap_cols.is_empty() {
                let acc = BinaryAccumulator::from_pure_triangular(
                    graph,
                    tri,
                    information_set,
                    &var_to_info_idx,
                )?;
                return Ok(Self {
                    code,
                    info: info_box,
                    identity,
                    plan: BinaryPlan::Accumulator(acc),
                });
            }
            let (blocks, phi) =
                BinaryRuBlocks::build_with_phi(graph, tri, information_set, &var_to_info_idx)?;
            if let Some(col_of_row) = BinaryAccumulator::extract_monomial(&phi)? {
                let acc = BinaryAccumulator::from_monomial(blocks, col_of_row);
                return Ok(Self {
                    code,
                    info: info_box,
                    identity,
                    plan: BinaryPlan::Accumulator(acc),
                });
            }
            let ru = BinaryRu::new(blocks, phi)?;
            return Ok(Self {
                code,
                info: info_box,
                identity,
                plan: BinaryPlan::ApproximateTriangular(ru),
            });
        }

        let mut var_to_parity_idx = alloc_vec_filled(n, u32::MAX)?;
        for (pos, &col) in parity_cols.iter().enumerate() {
            var_to_parity_idx[col as usize] = u32::try_from(pos).expect("r fits u32");
        }

        let mut h_i_b = BinaryCsrBuilder::with_rows(r)?;
        let mut h_p = BitMatrix::zeros(r, r).map_err(Error::from_gfm_capacity)?;

        for (row_idx, &active_row) in indep_rows.iter().enumerate() {
            if let Some(neighbors) = graph.check_neighbors(active_row) {
                for &var in neighbors {
                    let v_idx = var as usize;
                    let info_idx = var_to_info_idx[v_idx];
                    if info_idx != u32::MAX {
                        h_i_b.push_entry(info_idx);
                    } else {
                        let p_idx = var_to_parity_idx[v_idx];
                        debug_assert_ne!(p_idx, u32::MAX);
                        h_p.set(row_idx, p_idx as usize, true);
                    }
                }
            }
            h_i_b.finish_row()?;
        }

        let mut ple_scratch = BitPleScratch::new();
        let h_p_ple = BitPle::decompose(h_p, &mut ple_scratch);
        if h_p_ple.rank() < r {
            return Err(Error::Matrix(CodeError::NotInformationSet));
        }

        Ok(Self {
            code,
            info: info_box,
            identity,
            plan: BinaryPlan::GeneralSystematic {
                h_i: h_i_b.finish(),
                h_p_ple,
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

    /// Allocates and pre-warms a reusable [`BinaryEncodeWorkspace`] for this plan.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] or [`Error::Allocation`] if workspace
    /// buffers cannot be represented or reserved.
    pub fn workspace(&self) -> Result<BinaryEncodeWorkspace, Error> {
        let n = self.code.length();
        let k = self.info.len();
        let r = self.code.rank();

        let msg_word = alloc_vec_filled(k, Elem::<Gf1>::ZERO)?;
        let code_word = alloc_vec_filled(n, Elem::<Gf1>::ZERO)?;

        let state = match &self.plan {
            BinaryPlan::Trivial => BinaryWorkspaceState::Trivial,
            BinaryPlan::QcDualDiag(qc) => {
                BinaryWorkspaceState::QcDualDiag(QcDualDiagWorkspace::new(qc.k_b(), qc.m_b())?)
            }
            BinaryPlan::Accumulator(acc) => BinaryWorkspaceState::Ru(
                BinaryRuWorkspace::new_accumulator(acc.t_len(), acc.g_len())?,
            ),
            BinaryPlan::ApproximateTriangular(ru) => {
                BinaryWorkspaceState::Ru(BinaryRuWorkspace::new(ru.t_len(), ru.g_len(), ru.ple())?)
            }
            BinaryPlan::GeneralSystematic { h_p_ple, .. } => {
                let rhs = BitMatrix::zeros(r, 1).map_err(Error::from_gfm_capacity)?;
                let mut sol = BitMatrix::zeros(r, 1).map_err(Error::from_gfm_capacity)?;
                let mut solve_scratch = BitSolveScratch::new();
                h_p_ple
                    .solve_into(&rhs, &mut sol, &mut solve_scratch)
                    .expect("zero RHS on square full-rank H_P is consistent");
                BinaryWorkspaceState::General {
                    rhs,
                    sol,
                    solve_scratch,
                }
            }
        };

        Ok(BinaryEncodeWorkspace {
            identity: Arc::clone(&self.identity),
            msg_word,
            code_word,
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
        message: &[Elem<Gf1>],
        out: &mut [Elem<Gf1>],
        workspace: &mut BinaryEncodeWorkspace,
    ) -> Result<(), Error> {
        let n = self.code.length();
        let k = self.info.len();
        assert_eq!(
            message.len(),
            k,
            "BinaryEncoder::encode_into: message length {} does not match dimension {k}",
            message.len()
        );
        assert_eq!(
            out.len(),
            n,
            "BinaryEncoder::encode_into: output length {} does not match code length {n}",
            out.len()
        );
        assert!(
            Arc::ptr_eq(&self.identity, &workspace.identity),
            "BinaryEncoder::encode_into: workspace was prepared for a different encoder"
        );
        self.encode_raw(message, out, &mut workspace.state);
        Ok(())
    }

    /// Encodes canonical unpacked bytes (`0 | 1`) into `out_bits`.
    ///
    /// Validates every byte in `message_bits` before mutating `out_bits`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBit`] if any element of `message_bits` exceeds `1`.
    ///
    /// # Panics
    ///
    /// Panics if `message_bits.len() != self.code().dimension()`,
    /// `out_bits.len() != self.code().length()`, or `workspace` was created for
    /// a different encoder.
    #[track_caller]
    pub fn encode_bits_into(
        &self,
        message_bits: &[u8],
        out_bits: &mut [u8],
        workspace: &mut BinaryEncodeWorkspace,
    ) -> Result<(), Error> {
        let n = self.code.length();
        let k = self.info.len();
        assert_eq!(
            message_bits.len(),
            k,
            "BinaryEncoder::encode_bits_into: message_bits length {} does not match dimension {k}",
            message_bits.len()
        );
        assert_eq!(
            out_bits.len(),
            n,
            "BinaryEncoder::encode_bits_into: out_bits length {} does not match code length {n}",
            out_bits.len()
        );
        assert!(
            Arc::ptr_eq(&self.identity, &workspace.identity),
            "BinaryEncoder::encode_bits_into: workspace was prepared for a different encoder"
        );
        if let (BinaryPlan::QcDualDiag(qc), BinaryWorkspaceState::QcDualDiag(qc_ws)) =
            (&self.plan, &mut workspace.state)
        {
            return qc.encode_bits(message_bits, out_bits, qc_ws);
        }
        bits_to_word_into(message_bits, &mut workspace.msg_word)?;
        self.encode_raw(
            &workspace.msg_word,
            &mut workspace.code_word,
            &mut workspace.state,
        );
        word_to_bits_into(&workspace.code_word, out_bits);
        Ok(())
    }

    /// Encodes an LSB-first bit-packed message into `out_packed`.
    ///
    /// Surplus bytes beyond `ceil(dimension / 8)` in `message_packed` and
    /// `ceil(length / 8)` in `out_packed`, as well as dirty input padding bits,
    /// are ignored/preserved; padding bits of the final live byte in
    /// `out_packed` are cleared to `0`.
    ///
    /// # Errors
    ///
    /// Currently infallible once constructed; returns `Result` for uniform
    /// fallible signature parity.
    ///
    /// # Panics
    ///
    /// Panics if `message_packed` holds fewer than `ceil(dimension / 8)` bytes,
    /// `out_packed` holds fewer than `ceil(length / 8)` bytes, or `workspace`
    /// was created for a different encoder.
    #[track_caller]
    pub fn encode_packed_into(
        &self,
        message_packed: &[u8],
        out_packed: &mut [u8],
        workspace: &mut BinaryEncodeWorkspace,
    ) -> Result<(), Error> {
        let n = self.code.length();
        let k = self.info.len();
        assert!(
            Arc::ptr_eq(&self.identity, &workspace.identity),
            "BinaryEncoder::encode_packed_into: workspace was prepared for a different encoder"
        );
        let req_msg = bits::bytes_for(k);
        assert!(
            message_packed.len() >= req_msg,
            "BinaryEncoder::encode_packed_into: message_packed has {} bytes, expected at least {req_msg}",
            message_packed.len()
        );
        let req_out = bits::bytes_for(n);
        assert!(
            out_packed.len() >= req_out,
            "BinaryEncoder::encode_packed_into: out_packed has {} bytes, expected at least {req_out}",
            out_packed.len()
        );

        unpack_word_checked(message_packed, &mut workspace.msg_word, k);
        self.encode_raw(
            &workspace.msg_word,
            &mut workspace.code_word,
            &mut workspace.state,
        );
        pack_word_checked(&workspace.code_word, out_packed, n);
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
    pub fn extract_into(&self, codeword: &[Elem<Gf1>], out: &mut [Elem<Gf1>]) {
        let n = self.code.length();
        let k = self.info.len();
        assert_eq!(
            codeword.len(),
            n,
            "BinaryEncoder::extract_into: codeword length {} does not match code length {n}",
            codeword.len()
        );
        assert_eq!(
            out.len(),
            k,
            "BinaryEncoder::extract_into: output length {} does not match dimension {k}",
            out.len()
        );
        for (dst, &coord) in out.iter_mut().zip(self.info.iter()) {
            *dst = codeword[coord];
        }
    }

    fn encode_raw(
        &self,
        message: &[Elem<Gf1>],
        out: &mut [Elem<Gf1>],
        state: &mut BinaryWorkspaceState,
    ) {
        match (&self.plan, state) {
            (BinaryPlan::Trivial, BinaryWorkspaceState::Trivial) => {
                if self.info.is_empty() {
                    out.fill(Elem::<Gf1>::ZERO);
                } else {
                    for (&coord, &sym) in self.info.iter().zip(message) {
                        out[coord] = sym;
                    }
                }
            }
            (BinaryPlan::QcDualDiag(qc), BinaryWorkspaceState::QcDualDiag(ws)) => {
                qc.encode_elems(message, out, ws);
            }
            (BinaryPlan::Accumulator(acc), BinaryWorkspaceState::Ru(ws)) => {
                acc.encode(message, out, ws);
            }
            (BinaryPlan::ApproximateTriangular(ru), BinaryWorkspaceState::Ru(ws)) => {
                ru.encode(message, out, ws);
            }
            (
                BinaryPlan::GeneralSystematic {
                    h_i,
                    h_p_ple,
                    parity_cols,
                },
                BinaryWorkspaceState::General {
                    rhs,
                    sol,
                    solve_scratch,
                },
            ) => {
                for row in 0..h_i.rows {
                    let mut acc = false;
                    for &col in h_i.row(row) {
                        acc ^= !message[col as usize].is_zero();
                    }
                    rhs.set(row, 0, acc);
                }
                h_p_ple
                    .solve_into(rhs, sol, solve_scratch)
                    .expect("full-rank r x r H_P is consistent");

                for (&coord, &sym) in self.info.iter().zip(message) {
                    out[coord] = sym;
                }
                for (row, &coord) in parity_cols.iter().enumerate() {
                    out[coord as usize] = if sol.get(row, 0) {
                        Elem::<Gf1>::ONE
                    } else {
                        Elem::<Gf1>::ZERO
                    };
                }
            }
            _ => unreachable!("plan identity check guarantees matching workspace state"),
        }
    }
}

impl<C: BinaryPresentation> Encoder for BinaryEncoder<'_, C> {
    type Code = Certified<C>;
    type Workspace = BinaryEncodeWorkspace;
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
        BinaryEncoder::encode_into(self, message, out, workspace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::BinaryCode;
    use alloc::format;
    use alloc::vec;
    use linear_code::code::{Encoder as EncoderTrait, Membership};

    fn verify_encoder_all_paths(code: &BinaryCode, info_set: &[usize]) {
        let cert = code.certify().unwrap();
        let enc = BinaryEncoder::systematic(&cert, info_set).unwrap();
        assert_eq!(enc.information_set(), info_set);
        let mut ws = enc.workspace().unwrap();
        cert.membership_workspace().unwrap();

        let n = cert.length();
        let k = cert.dimension();
        let mut msg = vec![Elem::<Gf1>::ZERO; k];
        for (i, slot) in msg.iter_mut().enumerate() {
            if (i * 5 + 1).is_multiple_of(3) {
                *slot = Elem::<Gf1>::ONE;
            }
        }
        if k > 0 && msg.iter().all(|e| e.is_zero()) {
            msg[0] = Elem::<Gf1>::ONE;
        }
        let mut cw = vec![Elem::<Gf1>::ZERO; n];
        enc.encode_into(&msg, &mut cw, &mut ws).unwrap();
        assert!(cert.contains(&cw, &mut ()).unwrap());
        let mut extracted = vec![Elem::<Gf1>::ZERO; k];
        enc.extract_into(&cw, &mut extracted);
        assert_eq!(extracted, msg);

        // Second message via Encoder trait
        let msg2: Vec<Elem<Gf1>> = (0..k)
            .map(|i| {
                if i.is_multiple_of(2) {
                    Elem::<Gf1>::ONE
                } else {
                    Elem::<Gf1>::ZERO
                }
            })
            .collect();
        let mut cw2 = vec![Elem::<Gf1>::ZERO; n];
        EncoderTrait::encode_into(&enc, &msg2, &mut cw2, &mut ws).unwrap();
        assert!(cert.contains(&cw2, &mut ()).unwrap());
        enc.extract_into(&cw2, &mut extracted);
        assert_eq!(extracted, msg2);

        // Unpacked bits
        let msg_bits: Vec<u8> = msg2.iter().map(|e| u8::from(!e.is_zero())).collect();
        let mut out_bits = vec![0u8; n];
        enc.encode_bits_into(&msg_bits, &mut out_bits, &mut ws)
            .unwrap();
        for (i, &b) in out_bits.iter().enumerate() {
            assert_eq!(b, u8::from(!cw2[i].is_zero()));
        }

        // Packed bits with surplus bytes and dirty padding
        let msg_bytes = bits::bytes_for(k);
        let out_bytes = bits::bytes_for(n);
        let mut packed_msg = vec![0xFFu8; msg_bytes + 2];
        if k > 0 {
            pack_word_checked(&msg2, &mut packed_msg, k);
            if !k.is_multiple_of(8) {
                // Dirty padding bits in last live byte should be ignored.
                packed_msg[msg_bytes - 1] |= !((1u8 << (k % 8)) - 1);
            }
        }
        let mut packed_out = vec![0xA5u8; out_bytes + 2];
        enc.encode_packed_into(&packed_msg, &mut packed_out, &mut ws)
            .unwrap();
        assert_eq!(packed_out[out_bytes], 0xA5);
        assert_eq!(packed_out[out_bytes + 1], 0xA5);
        if n > 0 && !n.is_multiple_of(8) {
            let mask = (1u8 << (n % 8)) - 1;
            assert_eq!(packed_out[out_bytes - 1] & !mask, 0);
        }
        let mut unpacked_cw = vec![Elem::<Gf1>::ZERO; n];
        unpack_word_checked(&packed_out, &mut unpacked_cw, n);
        assert_eq!(unpacked_cw, cw2);
    }

    #[test]
    fn trivial_endpoints_and_reordered_info() {
        let empty = BinaryCode::from_csr(0, &[0], &[]).unwrap();
        verify_encoder_all_paths(&empty, &[]);

        let zero_code = BinaryCode::from_csr(5, &[0, 1, 2, 3, 4, 5], &[0, 1, 2, 3, 4]).unwrap();
        verify_encoder_all_paths(&zero_code, &[]);

        let full = BinaryCode::from_csr(5, &[0], &[]).unwrap();
        verify_encoder_all_paths(&full, &[4, 2, 0, 3, 1]);
    }

    #[test]
    fn accumulator_pure_triangular_g0_and_bits_validation() {
        // Staircase / repeat-accumulate parity part:
        // H = [ I_4 | staircase_4 ] where parity cols [4,5,6,7] peel cleanly with g = 0.
        let mut h = BitMatrix::zeros(4, 8).unwrap();
        for r in 0..4 {
            h.set(r, r, true);
            h.set(r, 4 + r, true);
            if r > 0 {
                h.set(r, 4 + r - 1, true);
            }
        }
        let code = BinaryCode::from_parity_check(&h).unwrap();
        verify_encoder_all_paths(&code, &[3, 1, 0, 2]);

        let cert = code.certify().unwrap();
        let enc = BinaryEncoder::new(&cert).unwrap();
        assert!(!format!("{enc:?}").is_empty());
        let enc_clone = enc.clone();
        let mut ws = enc.workspace().unwrap();
        assert!(!format!("{ws:?}").is_empty());

        // InvalidBit leaves out_bits untouched.
        let mut sentinel = [7u8; 8];
        assert_eq!(
            enc_clone.encode_bits_into(&[0, 1, 2, 0], &mut sentinel, &mut ws),
            Err(Error::InvalidBit { index: 2, value: 2 })
        );
        assert_eq!(sentinel, [7u8; 8]);
    }

    #[test]
    fn accumulator_monomial_schur_g_gt_0_wifi_like() {
        // Dual-diagonal parity block with weight-3 first parity column (Z = 4, 4x4 block rows => r = 16).
        // Shifts on block col 0: row 0 -> 1, row 2 -> 0, row 3 -> 1 => Phi = I(1) + I(1) + I(0) = I(0)!
        let z = 4;
        let r = 4 * z;
        let k = 4 * z;
        let n = k + r;
        let mut h = BitMatrix::zeros(r, n).unwrap();
        for b in 0..4 {
            for j in 0..z {
                // Info connections
                h.set(b * z + j, b * z + j, true);
                h.set(b * z + j, ((b + 1) % 4) * z + (j + 1) % z, true);
                // Dual diagonal in parity
                let p0 = k;
                if b < 3 {
                    h.set(b * z + j, p0 + (b + 1) * z + j, true);
                }
                if b > 0 {
                    h.set(b * z + j, p0 + b * z + j, true);
                }
            }
        }
        // Weight-3 column in parity block 0 with uniform shift I(1):
        // yields g = z = 4 decoupled cycles and a cyclic permutation Schur block Phi = I(1).
        for j in 0..z {
            h.set(j, k + (j + 1) % z, true);
            h.set(2 * z + j, k + (j + 1) % z, true);
            h.set(3 * z + j, k + (j + 1) % z, true);
        }
        let code = BinaryCode::from_parity_check(&h).unwrap();
        // Flip one entry in info col 0 so parity keeps its monomial-Schur structure
        // without matching the quasi-cyclic circulant fast path.
        let mut h_non_qc = h;
        h_non_qc.set(0, 1, true);
        let code_non_qc = BinaryCode::from_parity_check(&h_non_qc).unwrap();
        let info: Vec<usize> = (0..k).collect();
        let cert_non_qc = code_non_qc.certify().unwrap();
        let enc_non_qc = BinaryEncoder::systematic(&cert_non_qc, &info).unwrap();
        assert!(matches!(
            enc_non_qc.plan,
            BinaryPlan::Accumulator(BinaryAccumulator::MonomialSchur { .. })
        ));
        verify_encoder_all_paths(&code_non_qc, &info);
        // Also verify the pure quasi-cyclic dual-diagonal fast path directly.
        let cert = code.certify().unwrap();
        let enc = BinaryEncoder::systematic(&cert, &info).unwrap();
        assert!(matches!(enc.plan, BinaryPlan::QcDualDiag(_)));
        verify_encoder_all_paths(&code, &info);
    }

    #[test]
    fn approximate_triangular_ru_small_and_large_g() {
        // Small g <= 64: J_6 - I_6 parity block (even size -> full rank over GF(2), t = 2, g = 4 -> RU Inverse).
        let r = 6;
        let k = 6;
        let n = k + r;
        let mut h = BitMatrix::zeros(r, n).unwrap();
        for row in 0..r {
            h.set(row, row, true);
            for col in 0..r {
                if row != col {
                    h.set(row, k + col, true);
                }
            }
        }
        let code = BinaryCode::from_parity_check(&h).unwrap();
        let info: Vec<usize> = (0..k).collect();
        let cert = code.certify().unwrap();
        let enc = BinaryEncoder::systematic(&cert, &info).unwrap();
        assert!(matches!(
            enc.plan,
            BinaryPlan::ApproximateTriangular(BinaryRu {
                phi: super::super::ru::BinaryPhiSolver::Inverse(_),
                ..
            })
        ));
        verify_encoder_all_paths(&code, &info);

        // Larger g > 64: 18 blocks of (J_6 - I_6) (g = 72) + 60 degree-1 tail checks => r = 168, max_gap = 84, g = 72 -> RU Ple!
        let blocks = 18;
        let tail = 60;
        let r_big = blocks * 6 + tail;
        let k_big = 20;
        let n_big = k_big + r_big;
        let mut h_big = BitMatrix::zeros(r_big, n_big).unwrap();
        for blk in 0..blocks {
            let base = blk * 6;
            for i in 0..6 {
                h_big.set(base + i, (base + i) % k_big, true);
                for j in 0..6 {
                    if i != j {
                        h_big.set(base + i, k_big + base + j, true);
                    }
                }
            }
        }
        let tail_base = blocks * 6;
        for t in 0..tail {
            let row = tail_base + t;
            h_big.set(row, t % k_big, true);
            h_big.set(row, k_big + row, true);
            if t > 0 {
                h_big.set(row, k_big + row - 1, true);
            }
        }
        let code_big = BinaryCode::from_parity_check(&h_big).unwrap();
        let info_big: Vec<usize> = (0..k_big).collect();
        let cert_big = code_big.certify().unwrap();
        let enc_big = BinaryEncoder::systematic(&cert_big, &info_big).unwrap();
        assert!(matches!(
            enc_big.plan,
            BinaryPlan::ApproximateTriangular(BinaryRu {
                phi: super::super::ru::BinaryPhiSolver::Ple(_),
                ..
            })
        ));
        verify_encoder_all_paths(&code_big, &info_big);
    }

    #[test]
    fn general_systematic_fallback_and_non_info_set() {
        // 20 disjoint blocks of (J_6 - I_6) => r = 120, g = 80 > max_gap = 64 -> GeneralSystematic!
        let blocks = 20;
        let r = blocks * 6;
        let k = 16;
        let n = k + r;
        let mut h = BitMatrix::zeros(r, n).unwrap();
        for blk in 0..blocks {
            let base = blk * 6;
            for i in 0..6 {
                h.set(base + i, (base + i) % k, true);
                for j in 0..6 {
                    if i != j {
                        h.set(base + i, k + base + j, true);
                    }
                }
            }
        }
        let code = BinaryCode::from_parity_check(&h).unwrap();
        let info: Vec<usize> = (0..k).collect();
        let cert = code.certify().unwrap();
        let enc = BinaryEncoder::systematic(&cert, &info).unwrap();
        assert!(matches!(enc.plan, BinaryPlan::GeneralSystematic { .. }));
        verify_encoder_all_paths(&code, &info);

        // Singular information set detection (including duplicate-column Phi rejection)
        let mut h_sing = BitMatrix::zeros(2, 4).unwrap();
        h_sing.set(0, 0, true);
        h_sing.set(0, 1, true);
        h_sing.set(1, 2, true);
        h_sing.set(1, 3, true);
        let scode = BinaryCode::from_parity_check(&h_sing).unwrap();
        let scert = scode.certify().unwrap();
        assert_eq!(
            BinaryEncoder::systematic(&scert, &[0, 1]).err(),
            Some(Error::Matrix(CodeError::NotInformationSet))
        );

        // 4x6 rank-4 code with singular H[:, [2,3,4,5]] whose Phi is [[1, 0], [1, 0]]
        let mut h_dup = BitMatrix::zeros(4, 6).unwrap();
        h_dup.set(0, 0, true);
        h_dup.set(0, 2, true);
        h_dup.set(0, 4, true);

        h_dup.set(1, 0, true);
        h_dup.set(1, 4, true);
        h_dup.set(1, 5, true);

        h_dup.set(2, 1, true);
        h_dup.set(2, 2, true);
        h_dup.set(2, 4, true);
        h_dup.set(2, 5, true);

        h_dup.set(3, 0, true);
        h_dup.set(3, 1, true);
        h_dup.set(3, 2, true);
        h_dup.set(3, 4, true);
        h_dup.set(3, 5, true);

        let dcode = BinaryCode::from_parity_check(&h_dup).unwrap();
        let dcert = dcode.certify().unwrap();
        assert_eq!(dcert.dimension(), 2);
        assert_eq!(
            BinaryEncoder::systematic(&dcert, &[0, 1]).err(),
            Some(Error::Matrix(CodeError::NotInformationSet))
        );
    }

    #[test]
    #[should_panic(expected = "information set has 1 coordinates, expected code dimension 2")]
    fn panics_on_wrong_info_len() {
        let mut h = BitMatrix::zeros(2, 4).unwrap();
        h.set(0, 0, true);
        h.set(0, 2, true);
        h.set(1, 1, true);
        h.set(1, 3, true);
        let cert = BinaryCode::from_parity_check(&h)
            .unwrap()
            .certify()
            .unwrap();
        let _ = BinaryEncoder::systematic(&cert, &[0]);
    }

    #[test]
    #[should_panic(expected = "duplicate information coordinate")]
    fn panics_on_duplicate_info_coord() {
        let mut h = BitMatrix::zeros(2, 4).unwrap();
        h.set(0, 0, true);
        h.set(0, 2, true);
        h.set(1, 1, true);
        h.set(1, 3, true);
        let cert = BinaryCode::from_parity_check(&h)
            .unwrap()
            .certify()
            .unwrap();
        let _ = BinaryEncoder::systematic(&cert, &[1, 1]);
    }

    #[test]
    #[should_panic(expected = "workspace was prepared for a different encoder")]
    fn panics_on_mismatched_workspace() {
        let mut h = BitMatrix::zeros(2, 4).unwrap();
        h.set(0, 0, true);
        h.set(0, 2, true);
        h.set(1, 1, true);
        h.set(1, 3, true);
        let cert = BinaryCode::from_parity_check(&h)
            .unwrap()
            .certify()
            .unwrap();
        let enc1 = BinaryEncoder::new(&cert).unwrap();
        let enc2 = BinaryEncoder::new(&cert).unwrap();
        let mut ws2 = enc2.workspace().unwrap();
        let mut out = [Elem::<Gf1>::ZERO; 4];
        let _ = enc1.encode_into(&[Elem::<Gf1>::ONE; 2], &mut out, &mut ws2);
    }
}
