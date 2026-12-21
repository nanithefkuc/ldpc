use super::outcome::{BpReport, Outcome};
use super::qc::{QcLayeredPlan, QcLayeredWorkspace};
use crate::alloc_util::alloc_boxed_filled;
use crate::code::BinaryCode;
use crate::error::Error;
use alloc::boxed::Box;
use bp_engine::Schedule;
use bp_engine::binary::{SingleParity, SingleParityAlgorithm};
use core::marker::PhantomData;
use core::num::NonZeroU32;
use fgf::Elem;
use linear_code::code::Gf1;
use softmetric::llr::Llr;

#[inline]
pub(crate) fn to_bp_report(active_checks: u32, report: bp_engine::DecodeReport) -> BpReport {
    BpReport {
        iterations: report.iterations,
        satisfied_checks: report.satisfied_checks,
        active_checks,
        converged: report.converged,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LastBackend {
    None,
    Engine,
    Qc,
}

/// Reusable scratch workspace for [`BinaryDecoder`].
///
/// Retains heap allocations across decodes and clears visibility
/// (`aposteriori() == None`) when a mid-decode contradiction occurs.
#[derive(Debug, Clone)]
pub struct BinaryWorkspace<L: Llr> {
    inner: bp_engine::binary::Workspace<L>,
    hard_scratch: Box<[u8]>,
    has_sp_scratch: bool,
    qc: Option<QcLayeredWorkspace<L>>,
    last_backend: LastBackend,
}

impl<L: Llr> BinaryWorkspace<L> {
    /// Clears all resident buffers while retaining heap allocations.
    pub fn reset(&mut self) {
        self.inner.reset();
        self.hard_scratch.fill(0);
        if let Some(qc) = &mut self.qc {
            qc.reset();
        }
        self.last_backend = LastBackend::None;
    }

    /// Most recent a-posteriori LLRs if the last decode completed cleanly.
    ///
    /// Returns `None` before the first decode, after [`Self::reset`], or after
    /// a mid-decode contradiction failure.
    #[inline]
    #[must_use]
    pub fn aposteriori(&self) -> Option<&[L]> {
        match self.last_backend {
            LastBackend::None => None,
            LastBackend::Engine => self.inner.aposteriori(),
            LastBackend::Qc => self.qc.as_ref().map(QcLayeredWorkspace::aposteriori),
        }
    }

    /// Most recent hard bit decisions (`0 | 1`) if the last decode completed cleanly.
    #[inline]
    #[must_use]
    pub fn hard_decisions(&self) -> Option<&[u8]> {
        match self.last_backend {
            LastBackend::None => None,
            LastBackend::Engine => self.inner.hard_decisions(),
            LastBackend::Qc => Some(&self.hard_scratch),
        }
    }

    /// Configured variable count capacity.
    #[inline]
    #[must_use]
    pub const fn variables(&self) -> usize {
        self.inner.variables()
    }

    /// Configured edge count capacity.
    #[inline]
    #[must_use]
    pub const fn edges(&self) -> usize {
        self.inner.edges()
    }

    /// Maximum check degree accommodated without reallocation.
    #[inline]
    #[must_use]
    pub const fn max_check_degree(&self) -> usize {
        self.inner.max_check_degree()
    }
}

/// Prepared whole-graph binary belief-propagation decoder over a [`BinaryCode`].
#[derive(Debug)]
pub struct BinaryDecoder<'g, L: Llr> {
    code: &'g BinaryCode,
    inner: bp_engine::binary::Decoder<'g, SingleParity>,
    qc: Option<QcLayeredPlan>,
    _llr: PhantomData<L>,
}

impl<'g, L: Llr> BinaryDecoder<'g, L> {
    /// Constructs a prepared binary belief-propagation decoder over `code`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if `schedule` is invalid (for
    /// example, [`Schedule::LayeredWindow`] with `span == 0`).
    pub fn new(
        code: &'g BinaryCode,
        check: SingleParity,
        schedule: Schedule,
        max_iterations: u32,
    ) -> Result<Self, Error> {
        let inner = bp_engine::binary::Decoder::new(code.graph(), check, schedule, max_iterations)?;
        let qc = QcLayeredPlan::try_build(code.graph(), check)?;
        Ok(Self {
            code,
            inner,
            qc,
            _llr: PhantomData,
        })
    }

    /// Borrows the underlying [`BinaryCode`].
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'g BinaryCode {
        self.code
    }

    #[inline]
    #[must_use]
    pub(crate) const fn inner(&self) -> &bp_engine::binary::Decoder<'g, SingleParity> {
        &self.inner
    }

    /// Configured single-parity check-node update rule.
    #[inline]
    #[must_use]
    pub const fn check(&self) -> SingleParity {
        *self.inner.check()
    }

    /// Current message-update schedule.
    #[inline]
    #[must_use]
    pub const fn schedule(&self) -> Schedule {
        self.inner.schedule()
    }

    /// Replaces the message-update schedule.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if `schedule` is
    /// [`Schedule::LayeredWindow`] with `span == 0`.
    pub fn set_schedule(&mut self, schedule: Schedule) -> Result<(), Error> {
        Ok(self.inner.set_schedule(schedule)?)
    }

    /// Configured maximum number of message-passing iterations.
    #[inline]
    #[must_use]
    pub const fn max_iterations(&self) -> u32 {
        self.inner.max_iterations()
    }

    /// Sets the maximum number of message-passing iterations.
    #[inline]
    pub fn set_max_iterations(&mut self, max_iterations: u32) {
        self.inner.set_max_iterations(max_iterations);
    }

    /// Whether early syndrome-based termination is enabled.
    #[inline]
    #[must_use]
    pub const fn early_termination(&self) -> bool {
        self.inner.early_termination()
    }

    /// Enables or disables syndrome-based early termination.
    #[inline]
    pub fn set_early_termination(&mut self, enabled: bool) {
        self.inner.set_early_termination(enabled);
    }

    /// Syndrome evaluation cadence when early termination is enabled.
    #[inline]
    #[must_use]
    pub const fn syndrome_cadence(&self) -> NonZeroU32 {
        self.inner.syndrome_cadence()
    }

    /// Configures how frequently early termination evaluates check satisfaction.
    #[inline]
    pub fn set_syndrome_cadence(&mut self, cadence: NonZeroU32) {
        self.inner.set_syndrome_cadence(cadence);
    }

    /// Allocates a compatible [`BinaryWorkspace<L>`] for this decoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] or [`Error::Allocation`] if any
    /// workspace buffer reservation fails.
    pub fn workspace(&self) -> Result<BinaryWorkspace<L>, Error> {
        let inner = self.inner.workspace::<L>()?;
        let hard_scratch = alloc_boxed_filled(self.code.variable_count(), 0u8)?;
        let has_sp_scratch = matches!(
            self.inner.check().algorithm(),
            SingleParityAlgorithm::SumProduct { .. }
        );
        let qc = match &self.qc {
            Some(plan) => Some(QcLayeredWorkspace::new(plan)?),
            None => None,
        };
        Ok(BinaryWorkspace {
            inner,
            hard_scratch,
            has_sp_scratch,
            qc,
            last_backend: LastBackend::None,
        })
    }

    /// Verifies that `workspace` is structurally compatible with this decoder.
    ///
    /// # Panics
    ///
    /// Panics with context if `workspace` does not match this code's variable
    /// count, edge count, maximum active check degree, or sum-product scratch
    /// requirement.
    #[track_caller]
    pub fn validate_workspace(&self, workspace: &BinaryWorkspace<L>) {
        let vars = self.code.variable_count();
        let edges = self.code.edge_count();
        let max_deg = self.code.graph().max_check_degree() as usize;
        let needs_sp = matches!(
            self.inner.check().algorithm(),
            SingleParityAlgorithm::SumProduct { .. }
        );
        assert!(
            workspace.inner.variables() == vars
                && workspace.inner.edges() == edges
                && workspace.inner.max_check_degree() >= max_deg
                && workspace.hard_scratch.len() == vars
                && (!needs_sp || workspace.has_sp_scratch),
            "BinaryDecoder::validate_workspace: workspace (vars={}, edges={}, max_check_degree={}, sum_product_scratch={}) is incompatible with code (vars={vars}, edges={edges}, max_check_degree={max_deg}, needs_sum_product_scratch={needs_sp})",
            workspace.inner.variables(),
            workspace.inner.edges(),
            workspace.inner.max_check_degree(),
            workspace.has_sp_scratch,
        );
    }

    /// Decodes channel LLRs `observation` into typed [`Elem<Gf1>`] hard decisions.
    ///
    /// Both [`Outcome::Verified`] and [`Outcome::Tentative`] write a complete
    /// hard candidate to `out`; any `Err` failure leaves `out` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if mid-decode propagation encounters
    /// contradictory `±INFINITY` evidence.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` is incompatible with this decoder, or if
    /// `observation.len()` or `out.len()` differs from `self.code().variable_count()`.
    #[track_caller]
    pub fn decode_soft_into(
        &self,
        observation: &[L],
        out: &mut [Elem<Gf1>],
        workspace: &mut BinaryWorkspace<L>,
    ) -> Result<Outcome<BpReport>, Error> {
        self.validate_workspace(workspace);
        let n = self.code.variable_count();
        assert_eq!(
            observation.len(),
            n,
            "BinaryDecoder::decode_soft_into: observation length {} does not match code length {n}",
            observation.len()
        );
        assert_eq!(
            out.len(),
            n,
            "BinaryDecoder::decode_soft_into: out length {} does not match code length {n}",
            out.len()
        );
        let report = if matches!(self.inner.schedule(), Schedule::Layered)
            && let (Some(plan), Some(qc_ws)) = (&self.qc, &mut workspace.qc)
            && qc_ws.matches(plan)
            && let Some(rep) = plan.decode_finite(
                observation,
                self.inner.max_iterations(),
                self.inner.early_termination(),
                self.inner.syndrome_cadence(),
                qc_ws,
                &mut workspace.hard_scratch,
            ) {
            workspace.last_backend = LastBackend::Qc;
            rep
        } else {
            workspace.last_backend = LastBackend::None;
            let rep = self.inner.decode_into(
                observation,
                &mut workspace.inner,
                &mut workspace.hard_scratch,
            )?;
            workspace.last_backend = LastBackend::Engine;
            rep
        };
        for (dst, &bit) in out.iter_mut().zip(&workspace.hard_scratch) {
            *dst = if bit == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            };
        }
        let bp_report = to_bp_report(self.code.graph().check_count(), report);
        if bp_report.converged {
            Ok(Outcome::Verified(bp_report))
        } else {
            Ok(Outcome::Tentative(bp_report))
        }
    }

    /// Decodes channel LLRs `observation` directly into canonical unpacked bytes (`0 | 1`).
    ///
    /// Both [`Outcome::Verified`] and [`Outcome::Tentative`] write a complete
    /// hard bit vector to `out`; any `Err` failure leaves `out` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if mid-decode propagation encounters
    /// contradictory `±INFINITY` evidence.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` is incompatible with this decoder, or if
    /// `observation.len()` or `out.len()` differs from `self.code().variable_count()`.
    #[track_caller]
    pub fn decode_bits_into(
        &self,
        observation: &[L],
        out: &mut [u8],
        workspace: &mut BinaryWorkspace<L>,
    ) -> Result<Outcome<BpReport>, Error> {
        self.validate_workspace(workspace);
        let n = self.code.variable_count();
        assert_eq!(
            observation.len(),
            n,
            "BinaryDecoder::decode_bits_into: observation length {} does not match code length {n}",
            observation.len()
        );
        assert_eq!(
            out.len(),
            n,
            "BinaryDecoder::decode_bits_into: out length {} does not match code length {n}",
            out.len()
        );
        let report = if matches!(self.inner.schedule(), Schedule::Layered)
            && let (Some(plan), Some(qc_ws)) = (&self.qc, &mut workspace.qc)
            && qc_ws.matches(plan)
            && let Some(rep) = plan.decode_finite(
                observation,
                self.inner.max_iterations(),
                self.inner.early_termination(),
                self.inner.syndrome_cadence(),
                qc_ws,
                out,
            ) {
            workspace.hard_scratch.copy_from_slice(out);
            workspace.last_backend = LastBackend::Qc;
            rep
        } else {
            workspace.last_backend = LastBackend::None;
            let rep = self
                .inner
                .decode_into(observation, &mut workspace.inner, out)?;
            workspace.last_backend = LastBackend::Engine;
            rep
        };
        let bp_report = to_bp_report(self.code.graph().check_count(), report);
        if bp_report.converged {
            Ok(Outcome::Verified(bp_report))
        } else {
            Ok(Outcome::Tentative(bp_report))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use bp_engine::DecodeError;
    use bp_engine::binary::{OMS_BETA_F32, OMS_BETA_I8, OMS_BETA_I16};

    fn hamming_7_4_code() -> BinaryCode {
        BinaryCode::from_csr(
            7,
            &[0, 4, 8, 12],
            &[
                0, 2, 4, 6, //
                1, 2, 5, 6, //
                3, 4, 5, 6, //
            ],
        )
        .unwrap()
    }

    fn code_with_logical_zero_row() -> BinaryCode {
        BinaryCode::from_logical_csr(
            5,
            &[0, 3, 3, 6],
            &[
                0, 1, 2, //
                2, 3, 4, //
            ],
        )
        .unwrap()
    }

    #[test]
    fn decoder_configuration_and_soft_bit_decodes() {
        let code = hamming_7_4_code();
        assert_eq!(
            BinaryDecoder::<f32>::new(
                &code,
                SingleParity::sum_product(),
                Schedule::LayeredWindow { span: 0 },
                4,
            )
            .unwrap_err(),
            Error::BeliefPropagation(DecodeError::InvalidScheduleSpan)
        );

        let mut dec =
            BinaryDecoder::<f32>::new(&code, SingleParity::sum_product(), Schedule::Layered, 12)
                .unwrap();
        assert_eq!(dec.code(), &code);
        assert_eq!(dec.check(), SingleParity::sum_product());
        assert_eq!(dec.schedule(), Schedule::Layered);
        assert_eq!(dec.max_iterations(), 12);
        assert!(dec.early_termination());
        assert_eq!(dec.syndrome_cadence(), NonZeroU32::new(2).unwrap());

        assert_eq!(
            dec.set_schedule(Schedule::LayeredWindow { span: 0 }),
            Err(Error::BeliefPropagation(DecodeError::InvalidScheduleSpan))
        );
        dec.set_schedule(Schedule::Flooding).unwrap();
        dec.set_max_iterations(16);
        dec.set_early_termination(false);
        dec.set_syndrome_cadence(NonZeroU32::new(1).unwrap());
        assert_eq!(dec.schedule(), Schedule::Flooding);
        assert_eq!(dec.max_iterations(), 16);
        assert!(!dec.early_termination());
        assert_eq!(dec.syndrome_cadence(), NonZeroU32::new(1).unwrap());
        dec.set_early_termination(true);

        let mut ws = dec.workspace().unwrap();
        assert_eq!(ws.variables(), 7);
        assert_eq!(ws.edges(), 12);
        assert_eq!(ws.max_check_degree(), 4);
        assert!(ws.aposteriori().is_none());
        assert!(ws.hard_decisions().is_none());

        // Valid Hamming(7,4) codeword: [1, 0, 1, 0, 1, 0, 1] with single soft error at bit 0.
        let obs = [0.4f32, 3.0, -3.5, 3.0, -3.5, 3.0, -3.5];
        let mut soft_out = [Elem::<Gf1>::ZERO; 7];
        let outcome = dec.decode_soft_into(&obs, &mut soft_out, &mut ws).unwrap();
        assert!(outcome.is_verified());
        assert_eq!(outcome.report().active_checks, 3);
        assert_eq!(outcome.report().satisfied_checks, 3);
        assert!(outcome.report().converged);
        let expected_word = [
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ONE,
        ];
        assert_eq!(soft_out, expected_word);
        assert!(ws.aposteriori().is_some());
        assert_eq!(ws.hard_decisions(), Some(&[1, 0, 1, 0, 1, 0, 1][..]));

        let mut bit_out = [9u8; 7];
        let bit_outcome = dec.decode_bits_into(&obs, &mut bit_out, &mut ws).unwrap();
        assert!(bit_outcome.is_verified());
        assert_eq!(bit_out, [1, 0, 1, 0, 1, 0, 1]);

        ws.reset();
        assert!(ws.aposteriori().is_none());
        assert!(ws.hard_decisions().is_none());

        // Zero iteration budget on unsatisfied initial bits yields Outcome::Tentative.
        dec.set_max_iterations(0);
        let mut tent_out = [Elem::<Gf1>::ZERO; 7];
        let tent = dec
            .decode_soft_into(
                &[-5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
                &mut tent_out,
                &mut ws,
            )
            .unwrap();
        assert!(!tent.is_verified());
        assert!(!tent.report().converged);
        assert_eq!(tent.report().iterations, 0);
        assert_eq!(tent.into_report().active_checks, 3);
    }

    #[test]
    fn fixed_point_llr_and_logical_zero_row_decodes() {
        let code = code_with_logical_zero_row();
        let dec_i8 = BinaryDecoder::<i8>::new(
            &code,
            SingleParity::offset_min_sum(OMS_BETA_I8),
            Schedule::Shuffled,
            10,
        )
        .unwrap();
        let mut ws_i8 = dec_i8.workspace().unwrap();
        let mut out_i8 = [0u8; 5];
        let res = dec_i8
            .decode_bits_into(&[-20, -20, 20, 2, -20], &mut out_i8, &mut ws_i8)
            .unwrap();
        assert!(res.is_verified());
        assert_eq!(res.report().active_checks, 2);
        assert_eq!(code.logical_check_count(), 3);
        assert_eq!(out_i8, [1, 1, 0, 1, 1]);

        let dec_i16 = BinaryDecoder::<i16>::new(
            &code,
            SingleParity::self_corrected_min_sum(OMS_BETA_I16),
            Schedule::LayeredWindow { span: 1 },
            10,
        )
        .unwrap();
        let mut ws_i16 = dec_i16.workspace().unwrap();
        let mut out_i16 = [Elem::<Gf1>::ZERO; 5];
        let res_i16 = dec_i16
            .decode_soft_into(&[200, 200, 200, 200, 200], &mut out_i16, &mut ws_i16)
            .unwrap();
        assert!(res_i16.is_verified());
        assert_eq!(out_i16, [Elem::<Gf1>::ZERO; 5]);

        let dec_nms_f32 = BinaryDecoder::<f32>::new(
            &code,
            SingleParity::normalized_min_sum(0.75),
            Schedule::Flooding,
            4,
        )
        .unwrap();
        let mut ws_nms = dec_nms_f32.workspace().unwrap();
        let mut out_nms = [0u8; 5];
        assert!(
            dec_nms_f32
                .decode_bits_into(&[3.0; 5], &mut out_nms, &mut ws_nms)
                .unwrap()
                .is_verified()
        );
        assert_eq!(out_nms, [0u8; 5]);

        let dec_oms_f32 = BinaryDecoder::<f32>::new(
            &code,
            SingleParity::offset_min_sum(OMS_BETA_F32),
            Schedule::Flooding,
            4,
        )
        .unwrap();
        assert_eq!(
            dec_oms_f32.check(),
            SingleParity::offset_min_sum(OMS_BETA_F32)
        );
    }

    #[test]
    fn empty_support_leaves_outputs_untouched_and_clears_workspace() {
        // Check 0 enforces v0 == v1; contradictory +/-INF pins force EmptySupport.
        let code = BinaryCode::from_csr(2, &[0, 2], &[0, 1]).unwrap();
        let dec = BinaryDecoder::<f32>::new(&code, SingleParity::min_sum(), Schedule::Flooding, 4)
            .unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut soft_out = [Elem::<Gf1>::ONE; 2];
        let err = dec
            .decode_soft_into(&[f32::INFINITY, f32::NEG_INFINITY], &mut soft_out, &mut ws)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::BeliefPropagation(DecodeError::EmptySupport { .. })
        ));
        assert_eq!(soft_out, [Elem::<Gf1>::ONE; 2]);
        assert!(ws.aposteriori().is_none());
        assert!(ws.hard_decisions().is_none());

        let mut bit_out = [7u8; 2];
        let err_bits = dec
            .decode_bits_into(&[f32::INFINITY, f32::NEG_INFINITY], &mut bit_out, &mut ws)
            .unwrap_err();
        assert!(matches!(
            err_bits,
            Error::BeliefPropagation(DecodeError::EmptySupport { .. })
        ));
        assert_eq!(bit_out, [7u8; 2]);
        assert!(ws.aposteriori().is_none());
    }

    #[test]
    fn empty_code_endpoint_decodes_cleanly() {
        let empty = BinaryCode::from_csr(0, &[0], &[]).unwrap();
        let dec =
            BinaryDecoder::<f32>::new(&empty, SingleParity::sum_product(), Schedule::Flooding, 4)
                .unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut soft_out = vec![];
        let out = dec.decode_soft_into(&[], &mut soft_out, &mut ws).unwrap();
        assert!(out.is_verified());
        assert_eq!(out.report().active_checks, 0);
    }

    #[test]
    #[should_panic(
        expected = "BinaryDecoder::decode_soft_into: observation length 3 does not match code length 7"
    )]
    fn decode_soft_panics_on_observation_length_mismatch() {
        let code = hamming_7_4_code();
        let dec = BinaryDecoder::<f32>::new(&code, SingleParity::min_sum(), Schedule::Layered, 4)
            .unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut out = [Elem::<Gf1>::ZERO; 7];
        let _ = dec.decode_soft_into(&[1.0; 3], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(
        expected = "BinaryDecoder::decode_bits_into: out length 5 does not match code length 7"
    )]
    fn decode_bits_panics_on_out_length_mismatch() {
        let code = hamming_7_4_code();
        let dec = BinaryDecoder::<f32>::new(&code, SingleParity::min_sum(), Schedule::Layered, 4)
            .unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut out = [0u8; 5];
        let _ = dec.decode_bits_into(&[1.0; 7], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "BinaryDecoder::validate_workspace: workspace")]
    fn validate_workspace_panics_when_missing_sum_product_scratch() {
        let code = hamming_7_4_code();
        let min_sum_dec =
            BinaryDecoder::<f32>::new(&code, SingleParity::min_sum(), Schedule::Layered, 4)
                .unwrap();
        let sp_dec =
            BinaryDecoder::<f32>::new(&code, SingleParity::sum_product(), Schedule::Layered, 4)
                .unwrap();
        let ws = min_sum_dec.workspace().unwrap();
        sp_dec.validate_workspace(&ws);
    }

    #[test]
    #[should_panic(expected = "BinaryDecoder::validate_workspace: workspace")]
    fn validate_workspace_panics_on_shape_mismatch() {
        let code_a = hamming_7_4_code();
        let code_b = code_with_logical_zero_row();
        let dec_a =
            BinaryDecoder::<f32>::new(&code_a, SingleParity::min_sum(), Schedule::Layered, 4)
                .unwrap();
        let dec_b =
            BinaryDecoder::<f32>::new(&code_b, SingleParity::min_sum(), Schedule::Layered, 4)
                .unwrap();
        let mut ws_b = dec_b.workspace().unwrap();
        let mut out = [Elem::<Gf1>::ZERO; 7];
        let _ = dec_a.decode_soft_into(&[1.0; 7], &mut out, &mut ws_b);
    }
}
