use super::binary::to_bp_report;
use super::outcome::{BpReport, Outcome};
use crate::code::WeightedCode;
use crate::error::Error;
use bp_engine::Schedule;
use bp_engine::nonbinary::Algorithm;
use fgf::Elem;
use fgf::binary::BinaryField;
use softmetric::MetricError;
use softmetric::qary::QaryView;

/// Reusable resident workspace for [`QaryDecoder`].
#[derive(Debug, Clone)]
pub struct QaryWorkspace<F: BinaryField> {
    inner: bp_engine::nonbinary::Workspace<F>,
}

impl<F: BinaryField> QaryWorkspace<F> {
    /// Clears resident buffers while retaining heap allocations.
    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// Borrows normalized variable-major a-posteriori log-likelihoods if the last
    /// decode succeeded cleanly.
    ///
    /// Returns `None` before the first decode, after [`Self::reset`], or after
    /// a mid-decode contradiction or numerical failure.
    #[inline]
    #[must_use]
    pub fn aposteriori(&self) -> Option<QaryView<'_, F>> {
        self.inner.aposteriori()
    }

    /// Most recent hard symbol decisions if the last decode succeeded cleanly.
    #[inline]
    #[must_use]
    pub fn hard_decisions(&self) -> Option<&[Elem<F>]> {
        self.inner.hard_decisions()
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

    /// Field order `q`.
    #[inline]
    #[must_use]
    pub const fn order(&self) -> usize {
        self.inner.order()
    }

    /// Check-node algorithm this workspace was sized for.
    #[inline]
    #[must_use]
    pub const fn algorithm(&self) -> Algorithm {
        self.inner.algorithm()
    }
}

/// Prepared whole-graph non-binary `GF(2^m)` belief-propagation decoder over a
/// [`WeightedCode<F>`].
#[derive(Debug)]
pub struct QaryDecoder<'g, F: BinaryField> {
    code: &'g WeightedCode<F>,
    inner: bp_engine::nonbinary::Decoder<'g, F>,
}

impl<'g, F: BinaryField> QaryDecoder<'g, F> {
    /// Constructs a prepared non-binary belief-propagation decoder over `code`.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::Metric`] (`MetricError::OrderTooLarge`) if `F::ORDER` exceeds
    ///   `u32` or `usize` bounds,
    /// - [`Error::Capacity`] if edge, variable, or max-degree geometry times
    ///   `F::ORDER` overflows `usize`,
    /// - [`Error::BeliefPropagation`] if `schedule` or `algorithm` is invalid or
    ///   permutation allocation fails.
    pub fn new(
        code: &'g WeightedCode<F>,
        algorithm: Algorithm,
        schedule: Schedule,
        max_iterations: u32,
    ) -> Result<Self, Error> {
        let order = usize::try_from(F::ORDER)
            .map_err(|_| Error::Metric(MetricError::OrderTooLarge { order: F::ORDER }))?;
        let _ = u32::try_from(F::ORDER)
            .map_err(|_| Error::Metric(MetricError::OrderTooLarge { order: F::ORDER }))?;
        let vars = code.variable_count();
        let edges = code.edge_count();
        let max_deg = code.graph().max_check_degree() as usize;
        let _ = edges.checked_mul(order).ok_or(Error::Capacity {
            rows: edges,
            cols: order,
        })?;
        let _ = vars.checked_mul(order).ok_or(Error::Capacity {
            rows: vars,
            cols: order,
        })?;
        let _ = max_deg.checked_mul(order).ok_or(Error::Capacity {
            rows: max_deg,
            cols: order,
        })?;
        let inner =
            bp_engine::nonbinary::Decoder::new(code.graph(), algorithm, schedule, max_iterations)?;
        Ok(Self { code, inner })
    }

    /// Borrows the underlying [`WeightedCode<F>`].
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'g WeightedCode<F> {
        self.code
    }

    /// Configured non-binary check-node algorithm.
    #[inline]
    #[must_use]
    pub const fn algorithm(&self) -> Algorithm {
        self.inner.algorithm()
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

    /// Enables or disables parity-check early termination.
    #[inline]
    pub fn set_early_termination(&mut self, enabled: bool) {
        self.inner.set_early_termination(enabled);
    }

    /// Allocates a compatible [`QaryWorkspace<F>`] for this decoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if workspace geometry overflows or
    /// heap allocation fails.
    pub fn workspace(&self) -> Result<QaryWorkspace<F>, Error> {
        Ok(QaryWorkspace {
            inner: self.inner.workspace()?,
        })
    }

    /// Verifies that `workspace` matches this decoder's field order, graph
    /// geometry, and algorithm family.
    ///
    /// # Panics
    ///
    /// Panics with context if `workspace` is incompatible with this decoder.
    #[track_caller]
    pub fn validate_workspace(&self, workspace: &QaryWorkspace<F>) {
        let order = usize::try_from(F::ORDER).expect("decoder validated F::ORDER fits usize");
        let vars = self.code.variable_count();
        let edges = self.code.edge_count();
        let max_deg = self.code.graph().max_check_degree() as usize;
        let alg_compat = matches!(
            (self.inner.algorithm(), workspace.inner.algorithm()),
            (Algorithm::SumProduct, Algorithm::SumProduct)
                | (
                    Algorithm::ExtendedMinSum { .. },
                    Algorithm::ExtendedMinSum { .. }
                )
        );
        assert!(
            workspace.inner.order() == order
                && workspace.inner.variables() == vars
                && workspace.inner.edges() == edges
                && workspace.inner.max_check_degree() >= max_deg
                && alg_compat,
            "QaryDecoder::validate_workspace: workspace (order={}, vars={}, edges={}, max_check_degree={}, algorithm={:?}) is incompatible with decoder (order={order}, vars={vars}, edges={edges}, max_check_degree={max_deg}, algorithm={:?})",
            workspace.inner.order(),
            workspace.inner.variables(),
            workspace.inner.edges(),
            workspace.inner.max_check_degree(),
            workspace.inner.algorithm(),
            self.inner.algorithm(),
        );
    }

    /// Decodes q-ary channel log-likelihoods `observation` into hard `Elem<F>`
    /// decisions in `out`.
    ///
    /// Both [`Outcome::Verified`] and [`Outcome::Tentative`] commit a complete
    /// hard candidate to `out`; any `Err` failure leaves `out` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if mid-decode propagation encounters
    /// empty symbol support or non-finite messages.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` is incompatible with this decoder, or if
    /// `observation.rows()` or `out.len()` differs from `self.code().variable_count()`.
    #[track_caller]
    pub fn decode_soft_into(
        &self,
        observation: QaryView<'_, F>,
        out: &mut [Elem<F>],
        workspace: &mut QaryWorkspace<F>,
    ) -> Result<Outcome<BpReport>, Error> {
        self.validate_workspace(workspace);
        let n = self.code.variable_count();
        assert_eq!(
            observation.rows(),
            n,
            "QaryDecoder::decode_soft_into: observation rows {} does not match code length {n}",
            observation.rows()
        );
        assert_eq!(
            out.len(),
            n,
            "QaryDecoder::decode_soft_into: out length {} does not match code length {n}",
            out.len()
        );
        let report = self
            .inner
            .decode_into(observation, &mut workspace.inner, out)?;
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
    use fgf::binary::{Normal, Polynomial, Rijndael32, Rijndael64};
    use fgf::extension::Extension;
    use fgf::{Field, FieldElem, FiniteField};
    use fgraph::weight::Weighted;
    use softmetric::qary::QarySlab;

    type Gf4 = FiniteField<2, 2, Polynomial<0x7>>;
    type Gf4Normal = FiniteField<2, 2, Normal<0x7, 2>>;
    type Gf32Tower = FiniteField<2, 32, Extension<Rijndael32, 2>>;
    type Gf64Tower = FiniteField<2, 64, Extension<Rijndael64, 2>>;

    fn weighted_check_code<F: BinaryField>() -> WeightedCode<F> {
        let w1 = Weighted::new(Elem::<F>::ONE).unwrap();
        let w2 = Weighted::new(Elem::<F>::from_index(2).unwrap()).unwrap();
        WeightedCode::from_csr(3, &[0, 3], &[0, 1, 2], &[w1, w2, w1]).unwrap()
    }

    #[test]
    fn order_too_large_and_config_checks() {
        let code32 = WeightedCode::<Gf32Tower>::from_csr(0, &[0], &[], &[]).unwrap();
        assert_eq!(
            QaryDecoder::new(&code32, Algorithm::SumProduct, Schedule::Flooding, 4,).unwrap_err(),
            Error::Metric(MetricError::OrderTooLarge {
                order: Gf32Tower::ORDER
            })
        );

        let code64 = WeightedCode::<Gf64Tower>::from_csr(0, &[0], &[], &[]).unwrap();
        assert_eq!(
            QaryDecoder::new(&code64, Algorithm::SumProduct, Schedule::Flooding, 4,).unwrap_err(),
            Error::Metric(MetricError::OrderTooLarge {
                order: Gf64Tower::ORDER
            })
        );

        let code = weighted_check_code::<Gf4>();
        assert_eq!(
            QaryDecoder::new(
                &code,
                Algorithm::SumProduct,
                Schedule::LayeredWindow { span: 0 },
                4,
            )
            .unwrap_err(),
            Error::BeliefPropagation(DecodeError::InvalidScheduleSpan)
        );
        assert_eq!(
            QaryDecoder::new(
                &code,
                Algorithm::ExtendedMinSum { retained: 0 },
                Schedule::Flooding,
                4,
            )
            .unwrap_err(),
            Error::BeliefPropagation(DecodeError::RetainedCountOutOfRange {
                retained: 0,
                order: 4
            })
        );
    }

    #[test]
    fn sum_product_and_ems_decoding_plus_empty_support_rollback() {
        let code = weighted_check_code::<Gf4>();
        let mut dec = QaryDecoder::new(&code, Algorithm::SumProduct, Schedule::Layered, 8).unwrap();
        assert_eq!(dec.code(), &code);
        assert_eq!(dec.algorithm(), Algorithm::SumProduct);
        assert_eq!(dec.schedule(), Schedule::Layered);
        assert_eq!(dec.max_iterations(), 8);
        assert!(dec.early_termination());

        assert_eq!(
            dec.set_schedule(Schedule::LayeredWindow { span: 0 }),
            Err(Error::BeliefPropagation(DecodeError::InvalidScheduleSpan))
        );
        dec.set_schedule(Schedule::Flooding).unwrap();
        dec.set_max_iterations(10);
        dec.set_early_termination(false);
        assert_eq!(dec.schedule(), Schedule::Flooding);
        assert_eq!(dec.max_iterations(), 10);
        assert!(!dec.early_termination());
        dec.set_early_termination(true);

        let mut ws = dec.workspace().unwrap();
        assert_eq!(ws.variables(), 3);
        assert_eq!(ws.edges(), 3);
        assert_eq!(ws.max_check_degree(), 3);
        assert_eq!(ws.order(), 4);
        assert_eq!(ws.algorithm(), Algorithm::SumProduct);
        assert!(ws.aposteriori().is_none());
        assert!(ws.hard_decisions().is_none());

        // True codeword: [0, 1, 2] since 1*0 + 2*1 + 1*2 = 2 + 2 = 0 in GF(4).
        // Corrupt coord 0 slightly toward 1 while coords 1 and 2 have strong confidence.
        let s1 = Elem::<Gf4>::from_index(1).unwrap();
        let s2 = Elem::<Gf4>::from_index(2).unwrap();
        let raw = [
            -0.3f32, 0.0, -4.0, -4.0, // coord 0 mildly favors 1
            -8.0, 0.0, -8.0, -8.0, // coord 1 strongly 1
            -8.0, -8.0, 0.0, -8.0, // coord 2 strongly 2
        ];
        let slab = QarySlab::<Gf4>::from_log_likelihoods(&raw).unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 3];
        let outcome = dec
            .decode_soft_into(slab.as_view(), &mut out, &mut ws)
            .unwrap();
        assert!(outcome.is_verified());
        assert_eq!(out, [Elem::<Gf4>::ZERO, s1, s2]);
        assert!(ws.aposteriori().is_some());
        assert_eq!(ws.hard_decisions(), Some(&[Elem::<Gf4>::ZERO, s1, s2][..]));

        ws.reset();
        assert!(ws.aposteriori().is_none());
        assert!(ws.hard_decisions().is_none());

        // Tentative when max_iterations == 0 on unverified input.
        dec.set_max_iterations(0);
        let mut tent_out = [Elem::<Gf4>::ZERO; 3];
        let tent = dec
            .decode_soft_into(slab.as_view(), &mut tent_out, &mut ws)
            .unwrap();
        assert!(!tent.is_verified());
        assert_eq!(tent_out, [s1, s1, s2]);

        // EmptySupport on conflicting certain inputs leaves out untouched.
        dec.set_max_iterations(4);
        let bad_slab = QarySlab::<Gf4>::from_log_likelihoods(&[
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ])
        .unwrap();
        let sentinel = [s2; 3];
        let mut fail_out = sentinel;
        let err = dec
            .decode_soft_into(bad_slab.as_view(), &mut fail_out, &mut ws)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::BeliefPropagation(DecodeError::EmptySupport { .. })
        ));
        assert_eq!(fail_out, sentinel);
        assert!(ws.aposteriori().is_none());

        // ExtendedMinSum over Normal basis GF(4)
        let code_norm = weighted_check_code::<Gf4Normal>();
        let dec_ems = QaryDecoder::new(
            &code_norm,
            Algorithm::ExtendedMinSum { retained: 4 },
            Schedule::Shuffled,
            6,
        )
        .unwrap();
        let mut ws_ems = dec_ems.workspace().unwrap();
        let n1 = Elem::<Gf4Normal>::from_index(1).unwrap();
        let w2 = Elem::<Gf4Normal>::from_index(2).unwrap();
        let n2 = w2.mul(n1);
        let slab_norm = QarySlab::<Gf4Normal>::certain(&[Elem::<Gf4Normal>::ZERO, n1, n2]).unwrap();
        let mut out_norm = [Elem::<Gf4Normal>::ZERO; 3];
        let res_norm = dec_ems
            .decode_soft_into(slab_norm.as_view(), &mut out_norm, &mut ws_ems)
            .unwrap();
        assert!(res_norm.is_verified());
        assert_eq!(out_norm, [Elem::<Gf4Normal>::ZERO, n1, n2]);

        // Empty variable-count endpoint
        let empty = WeightedCode::<Gf4>::from_csr(0, &[0], &[], &[]).unwrap();
        let dec_empty =
            QaryDecoder::new(&empty, Algorithm::SumProduct, Schedule::Flooding, 2).unwrap();
        let mut ws_empty = dec_empty.workspace().unwrap();
        let slab_empty = QarySlab::<Gf4>::uniform(0).unwrap();
        let mut out_empty = vec![];
        assert!(
            dec_empty
                .decode_soft_into(slab_empty.as_view(), &mut out_empty, &mut ws_empty)
                .unwrap()
                .is_verified()
        );
    }

    #[test]
    #[should_panic(
        expected = "QaryDecoder::decode_soft_into: observation rows 2 does not match code length 3"
    )]
    fn qary_panics_on_observation_rows_mismatch() {
        let code = weighted_check_code::<Gf4>();
        let dec = QaryDecoder::new(&code, Algorithm::SumProduct, Schedule::Flooding, 4).unwrap();
        let mut ws = dec.workspace().unwrap();
        let slab = QarySlab::<Gf4>::uniform(2).unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 3];
        let _ = dec.decode_soft_into(slab.as_view(), &mut out, &mut ws);
    }

    #[test]
    #[should_panic(
        expected = "QaryDecoder::decode_soft_into: out length 2 does not match code length 3"
    )]
    fn qary_panics_on_out_length_mismatch() {
        let code = weighted_check_code::<Gf4>();
        let dec = QaryDecoder::new(&code, Algorithm::SumProduct, Schedule::Flooding, 4).unwrap();
        let mut ws = dec.workspace().unwrap();
        let slab = QarySlab::<Gf4>::uniform(3).unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 2];
        let _ = dec.decode_soft_into(slab.as_view(), &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "QaryDecoder::validate_workspace: workspace")]
    fn qary_panics_on_algorithm_mismatch_workspace() {
        let code = weighted_check_code::<Gf4>();
        let sp = QaryDecoder::new(&code, Algorithm::SumProduct, Schedule::Flooding, 4).unwrap();
        let ems = QaryDecoder::new(
            &code,
            Algorithm::ExtendedMinSum { retained: 2 },
            Schedule::Flooding,
            4,
        )
        .unwrap();
        let ws = sp.workspace().unwrap();
        ems.validate_workspace(&ws);
    }
}
