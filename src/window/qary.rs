use super::plan::{QaryWindowPlan, WindowReport, hash_weighted_spatial};
use crate::alloc_util::{alloc_boxed_filled, try_reserve_vec};
use crate::code::WeightedCode;
use crate::construction::SpatialCode;
use crate::decode::Outcome;
use crate::error::Error;
use alloc::boxed::Box;
use alloc::sync::Arc;
use bp_engine::nonbinary::Algorithm;
use bp_engine::{DecodeError, Schedule};
use fgf::binary::BinaryField;
use fgf::{Elem, FieldElem};
use linear_code::code::Code;
use softmetric::MetricError;
use softmetric::qary::{QarySlab, QaryView};

/// Reusable resident workspace for [`QaryWindowDecoder`].
///
/// Owns per-template `bp-engine` workspaces and normalized [`QarySlab<F>`]
/// staging buffers sized by [`QaryWindowPlan<F>`], enabling zero-allocation
/// steady-state execution in [`QaryWindowDecoder::decode_soft_into`].
#[derive(Debug, Clone)]
pub struct QaryWindowWorkspace<F: BinaryField> {
    template_workspaces: Box<[bp_engine::nonbinary::Workspace<F>]>,
    template_slabs: Box<[QarySlab<F>]>,
    template_hard: Box<[Elem<F>]>,
    committed_hard: Box<[Elem<F>]>,
    plan_id: Arc<()>,
    algorithm: Algorithm,
}

impl<F: BinaryField> QaryWindowWorkspace<F> {
    /// Clears all resident buffers while retaining heap allocations.
    pub fn reset(&mut self) {
        for ws in &mut self.template_workspaces {
            ws.reset();
        }
        for slab in &mut self.template_slabs {
            slab.as_view_mut().fill_uniform();
        }
        self.template_hard.fill(Elem::<F>::ZERO);
        self.committed_hard.fill(Elem::<F>::ZERO);
    }

    /// Configured mother-codeword variable count.
    #[inline]
    #[must_use]
    pub const fn mother_variables(&self) -> usize {
        self.committed_hard.len()
    }

    /// Maximum local variable count across all window templates.
    #[inline]
    #[must_use]
    pub const fn max_window_variables(&self) -> usize {
        self.template_hard.len()
    }

    /// Number of deduplicated template workspaces retained.
    #[inline]
    #[must_use]
    pub const fn template_count(&self) -> usize {
        self.template_workspaces.len()
    }

    /// Check-node algorithm this workspace was sized for.
    #[inline]
    #[must_use]
    pub const fn algorithm(&self) -> Algorithm {
        self.algorithm
    }
}

/// Causal terminated sliding-window non-binary `GF(2^m)` belief-propagation
/// decoder over a [`SpatialCode<WeightedCode<F>>`].
#[derive(Debug)]
pub struct QaryWindowDecoder<'c, 'p, F: BinaryField> {
    code: &'c SpatialCode<WeightedCode<F>>,
    plan: &'p QaryWindowPlan<F>,
    decoders: Box<[bp_engine::nonbinary::Decoder<'p, F>]>,
    algorithm: Algorithm,
    schedule: Schedule,
    max_iterations: u32,
    early_termination: bool,
    order: usize,
}

impl<'c, 'p, F: BinaryField> QaryWindowDecoder<'c, 'p, F> {
    /// Constructs a prepared non-binary sliding-window decoder over `code` and `plan`.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::Metric`] (`MetricError::OrderTooLarge`) if `F::ORDER` exceeds
    ///   `u32` or `usize` bounds,
    /// - [`Error::Capacity`] if mother or template geometry times `F::ORDER`
    ///   overflows `usize`,
    /// - [`Error::BeliefPropagation`] if `schedule` or `algorithm` is invalid,
    /// - [`Error::Allocation`] if decoder storage reservation fails.
    ///
    /// # Panics
    ///
    /// Panics if `code` does not structurally match the
    /// [`SpatialCode<WeightedCode<F>>`] used to build `plan`.
    #[track_caller]
    pub fn new(
        code: &'c SpatialCode<WeightedCode<F>>,
        plan: &'p QaryWindowPlan<F>,
        algorithm: Algorithm,
        schedule: Schedule,
        max_iterations_per_window: u32,
    ) -> Result<Self, Error> {
        let meta = plan.meta();
        meta.assert_matches_code(
            code,
            code.inner().active_check_count(),
            "QaryWindowDecoder::new",
        );
        meta.assert_code_hash(hash_weighted_spatial(code), "QaryWindowDecoder::new");

        let order = usize::try_from(F::ORDER)
            .map_err(|_| Error::Metric(MetricError::OrderTooLarge { order: F::ORDER }))?;
        let _ = u32::try_from(F::ORDER)
            .map_err(|_| Error::Metric(MetricError::OrderTooLarge { order: F::ORDER }))?;
        let mother_vars = code.length();
        let max_vars = plan.max_window_variables();
        let max_edges = plan.max_window_edges();
        let max_deg = plan.max_window_check_degree();
        let _ = mother_vars.checked_mul(order).ok_or(Error::Capacity {
            rows: mother_vars,
            cols: order,
        })?;
        let _ = max_vars.checked_mul(order).ok_or(Error::Capacity {
            rows: max_vars,
            cols: order,
        })?;
        let _ = max_edges.checked_mul(order).ok_or(Error::Capacity {
            rows: max_edges,
            cols: order,
        })?;
        let _ = max_deg.checked_mul(order).ok_or(Error::Capacity {
            rows: max_deg,
            cols: order,
        })?;

        let templates = plan.templates();
        let mut decoders = try_reserve_vec(templates.len())?;
        for tpl in templates {
            decoders.push(bp_engine::nonbinary::Decoder::new(
                tpl,
                algorithm,
                schedule,
                max_iterations_per_window,
            )?);
        }

        Ok(Self {
            code,
            plan,
            decoders: decoders.into_boxed_slice(),
            algorithm,
            schedule,
            max_iterations: max_iterations_per_window,
            early_termination: true,
            order,
        })
    }

    /// Borrows the underlying [`SpatialCode<WeightedCode<F>>`].
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'c SpatialCode<WeightedCode<F>> {
        self.code
    }

    /// Borrows the bound [`QaryWindowPlan<F>`].
    #[inline]
    #[must_use]
    pub const fn plan(&self) -> &'p QaryWindowPlan<F> {
        self.plan
    }

    /// Configured non-binary check-node algorithm.
    #[inline]
    #[must_use]
    pub const fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    /// Current message-update schedule across each window decoder.
    #[inline]
    #[must_use]
    pub const fn schedule(&self) -> Schedule {
        self.schedule
    }

    /// Replaces the message-update schedule for every window template decoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if `schedule` is
    /// [`Schedule::LayeredWindow`] with `span == 0`.
    pub fn set_schedule(&mut self, schedule: Schedule) -> Result<(), Error> {
        if matches!(schedule, Schedule::LayeredWindow { span: 0 }) {
            return Err(Error::BeliefPropagation(DecodeError::InvalidScheduleSpan));
        }
        self.schedule = schedule;
        for dec in &mut self.decoders {
            dec.set_schedule(schedule)?;
        }
        Ok(())
    }

    /// Configured maximum belief-propagation iterations per window step.
    #[inline]
    #[must_use]
    pub const fn max_iterations(&self) -> u32 {
        self.max_iterations
    }

    /// Sets the maximum belief-propagation iterations per window step.
    #[inline]
    pub fn set_max_iterations(&mut self, max_iterations: u32) {
        self.max_iterations = max_iterations;
        for dec in &mut self.decoders {
            dec.set_max_iterations(max_iterations);
        }
    }

    /// Whether early parity-check termination is enabled within each window step.
    #[inline]
    #[must_use]
    pub const fn early_termination(&self) -> bool {
        self.early_termination
    }

    /// Enables or disables parity-check early termination within each window step.
    #[inline]
    pub fn set_early_termination(&mut self, enabled: bool) {
        self.early_termination = enabled;
        for dec in &mut self.decoders {
            dec.set_early_termination(enabled);
        }
    }

    /// Allocates a compatible [`QaryWindowWorkspace<F>`] for this decoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`], [`Error::Metric`], or
    /// [`Error::Allocation`] if any workspace buffer reservation fails.
    pub fn workspace(&self) -> Result<QaryWindowWorkspace<F>, Error> {
        let templates = self.plan.templates();
        let mut template_workspaces = try_reserve_vec(templates.len())?;
        let mut template_slabs = try_reserve_vec(templates.len())?;
        for (dec, tpl) in self.decoders.iter().zip(templates) {
            template_workspaces.push(dec.workspace()?);
            template_slabs.push(QarySlab::uniform(tpl.variable_count() as usize)?);
        }
        let template_hard = alloc_boxed_filled(self.plan.max_window_variables(), Elem::<F>::ZERO)?;
        let committed_hard = alloc_boxed_filled(self.plan.meta().mother_vars(), Elem::<F>::ZERO)?;
        Ok(QaryWindowWorkspace {
            template_workspaces: template_workspaces.into_boxed_slice(),
            template_slabs: template_slabs.into_boxed_slice(),
            template_hard,
            committed_hard,
            plan_id: Arc::clone(self.plan.meta().plan_id()),
            algorithm: self.algorithm,
        })
    }

    /// Verifies that `workspace` matches this decoder's [`QaryWindowPlan<F>`]
    /// identity and algorithm family (`SumProduct` vs `ExtendedMinSum`).
    ///
    /// # Panics
    ///
    /// Panics with context if `workspace` was created for a different plan or an
    /// incompatible algorithm family.
    #[track_caller]
    pub fn validate_workspace(&self, workspace: &QaryWindowWorkspace<F>) {
        let alg_compat = matches!(
            (self.algorithm, workspace.algorithm),
            (Algorithm::SumProduct, Algorithm::SumProduct)
                | (
                    Algorithm::ExtendedMinSum { .. },
                    Algorithm::ExtendedMinSum { .. }
                )
        );
        assert!(
            Arc::ptr_eq(self.plan.meta().plan_id(), &workspace.plan_id) && alg_compat,
            "QaryWindowDecoder::validate_workspace: workspace (templates={}, max_window_vars={}, mother_vars={}, algorithm={:?}) is incompatible with decoder (templates={}, max_window_vars={}, mother_vars={}, algorithm={:?})",
            workspace.template_workspaces.len(),
            workspace.template_hard.len(),
            workspace.committed_hard.len(),
            workspace.algorithm,
            self.plan.template_count(),
            self.plan.max_window_variables(),
            self.plan.meta().mother_vars(),
            self.algorithm,
        );
    }

    /// Runs causal sliding-window decoding on normalized q-ary channel
    /// log-likelihoods `observation`, writing hard [`Elem<F>`] decisions into `out`.
    ///
    /// Performs zero heap allocations and commits to `out` transactionally only
    /// after all `L` window steps succeed. Global mother-code check evaluation
    /// determines [`Outcome::Verified`] versus [`Outcome::Tentative`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if any window encounters empty symbol
    /// support or non-finite messages. On error, `out` is left untouched.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` is incompatible with this decoder, or if
    /// `observation.rows()` or `out.len()` differs from `self.code().length()`.
    #[track_caller]
    pub fn decode_soft_into(
        &self,
        observation: QaryView<'_, F>,
        out: &mut [Elem<F>],
        workspace: &mut QaryWindowWorkspace<F>,
    ) -> Result<Outcome<WindowReport>, Error> {
        self.validate_workspace(workspace);
        let meta = self.plan.meta();
        let mother_vars = meta.mother_vars();
        assert_eq!(
            observation.rows(),
            mother_vars,
            "QaryWindowDecoder::decode_soft_into: observation rows {} does not match code length {mother_vars}",
            observation.rows()
        );
        assert_eq!(
            out.len(),
            mother_vars,
            "QaryWindowDecoder::decode_soft_into: out length {} does not match code length {mother_vars}",
            out.len()
        );

        let order = self.order;
        let obs_slice = observation.as_slice();
        let sec_vars = self.plan.section_variables();
        let l = self.plan.coupling_length();
        let mut total_iterations = 0u64;
        let mut unconverged_windows = 0usize;

        for (t, step) in meta.steps().iter().enumerate() {
            let active_start = t * sec_vars;
            let target_end = active_start + sec_vars;

            if !step.has_active_checks {
                for (dst, row) in workspace.committed_hard[active_start..target_end]
                    .iter_mut()
                    .zip(obs_slice[active_start * order..target_end * order].chunks_exact(order))
                {
                    let mut best_idx = 0usize;
                    let mut best_val = row[0];
                    for (idx, &val) in row.iter().enumerate().skip(1) {
                        if val > best_val {
                            best_val = val;
                            best_idx = idx;
                        }
                    }
                    let idx_u128 = u128::try_from(best_idx).expect("usize fits u128");
                    *dst = Elem::<F>::from_index(idx_u128).expect("symbol index fits field order");
                }
            } else {
                let frozen_start = step.a_section * sec_vars;
                let active_end = step.b_section * sec_vars;
                let slab = &mut workspace.template_slabs[step.template_idx];
                {
                    let mut view_mut = slab.as_view_mut();
                    for (local_idx, &sym) in workspace.committed_hard[frozen_start..active_start]
                        .iter()
                        .enumerate()
                    {
                        view_mut.set_row_certain(local_idx, sym);
                    }
                    for (offset, row_slice) in obs_slice[active_start * order..active_end * order]
                        .chunks_exact(order)
                        .enumerate()
                    {
                        view_mut
                            .set_row_log_likelihoods(step.target_local_start + offset, row_slice)
                            .expect("normalized view row");
                    }
                }
                let hard_buf = &mut workspace.template_hard[..step.local_vars];
                let rep = self.decoders[step.template_idx].decode_into(
                    slab.as_view(),
                    &mut workspace.template_workspaces[step.template_idx],
                    hard_buf,
                )?;
                total_iterations = total_iterations.saturating_add(u64::from(rep.iterations));
                if !rep.converged {
                    unconverged_windows += 1;
                }
                workspace.committed_hard[active_start..target_end]
                    .copy_from_slice(&hard_buf[step.target_local_start..step.target_local_end]);
            }
        }

        let graph = self.code.inner().graph();
        let active_checks = meta.mother_active_checks();
        let mut satisfied_checks = 0u32;
        for check in 0..active_checks {
            if graph
                .eval_check_scalar(check, &workspace.committed_hard)
                .is_zero()
            {
                satisfied_checks += 1;
            }
        }
        let converged = satisfied_checks == active_checks;
        let report = WindowReport {
            sections_committed: l,
            total_iterations,
            unconverged_windows,
            satisfied_checks,
            active_checks,
            converged,
        };
        out.copy_from_slice(&workspace.committed_hard);
        if converged {
            Ok(Outcome::Verified(report))
        } else {
            Ok(Outcome::Tentative(report))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::construction::{CouplingBoundary, Protograph};
    use alloc::vec;
    use fgf::binary::{Normal, Polynomial, Rijndael32};
    use fgf::extension::Extension;
    use fgf::{Field, FiniteField};
    use fgraph::weight::Weighted;

    type Gf4 = FiniteField<2, 2, Polynomial<0x7>>;
    type Gf4Normal = FiniteField<2, 2, Normal<0x7, 2>>;
    type Gf32Tower = FiniteField<2, 32, Extension<Rijndael32, 2>>;

    fn weighted_flush_code<F: BinaryField>(length: usize) -> SpatialCode<WeightedCode<F>> {
        let w1 = Weighted::new(Elem::<F>::ONE).unwrap();
        let w2 = Weighted::new(Elem::<F>::from_index(2).unwrap()).unwrap();
        let b0 =
            Protograph::<Weighted<F>>::from_weighted_entries(1, 2, &[(0, 0, 0, w1), (0, 1, 0, w1)])
                .unwrap();
        let b1 = Protograph::<Weighted<F>>::from_weighted_entries(1, 2, &[(0, 0, 0, w2)]).unwrap();
        SpatialCode::couple_weighted(&[b0, b1], length, 1, CouplingBoundary::Terminated).unwrap()
    }

    fn weighted_causality_code<F: BinaryField>(length: usize) -> SpatialCode<WeightedCode<F>> {
        let w1 = Weighted::new(Elem::<F>::ONE).unwrap();
        let w2 = Weighted::new(Elem::<F>::from_index(2).unwrap()).unwrap();
        let b0 =
            Protograph::<Weighted<F>>::from_weighted_entries(1, 2, &[(0, 0, 0, w1), (0, 1, 1, w2)])
                .unwrap();
        let b1 =
            Protograph::<Weighted<F>>::from_weighted_entries(1, 2, &[(0, 0, 1, w2), (0, 1, 0, w1)])
                .unwrap();
        SpatialCode::couple_weighted(&[b0, b1], length, 3, CouplingBoundary::Terminated).unwrap()
    }

    #[test]
    fn order_too_large_configuration_and_ems_decoding() {
        let b32 = Protograph::<Weighted<Gf32Tower>>::from_weighted_entries(0, 1, &[]).unwrap();
        let code32 =
            SpatialCode::couple_weighted(&[b32], 1, 1, CouplingBoundary::Terminated).unwrap();
        let plan32 = QaryWindowPlan::new(&code32, 1).unwrap();
        assert_eq!(
            QaryWindowDecoder::new(
                &code32,
                &plan32,
                Algorithm::SumProduct,
                Schedule::Flooding,
                4,
            )
            .unwrap_err(),
            Error::Metric(MetricError::OrderTooLarge {
                order: Gf32Tower::ORDER
            })
        );

        let code = weighted_causality_code::<Gf4>(4);
        let plan = QaryWindowPlan::new(&code, 2).unwrap();
        assert_eq!(
            QaryWindowDecoder::new(
                &code,
                &plan,
                Algorithm::SumProduct,
                Schedule::LayeredWindow { span: 0 },
                4,
            )
            .unwrap_err(),
            Error::BeliefPropagation(DecodeError::InvalidScheduleSpan)
        );
        assert_eq!(
            QaryWindowDecoder::new(
                &code,
                &plan,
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

        let mut dec =
            QaryWindowDecoder::new(&code, &plan, Algorithm::SumProduct, Schedule::Layered, 8)
                .unwrap();
        assert_eq!(dec.code(), &code);
        assert_eq!(dec.plan().width(), 2);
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
        assert_eq!(ws.mother_variables(), code.length());
        assert_eq!(ws.max_window_variables(), plan.max_window_variables());
        assert_eq!(ws.template_count(), plan.template_count());
        assert_eq!(ws.algorithm(), Algorithm::SumProduct);

        let zeros = vec![Elem::<Gf4>::ZERO; code.length()];
        let slab = QarySlab::<Gf4>::certain(&zeros).unwrap();
        let mut out = vec![Elem::<Gf4>::ONE; code.length()];
        let res = dec
            .decode_soft_into(slab.as_view(), &mut out, &mut ws)
            .unwrap();
        assert!(res.is_verified());
        assert_eq!(out, zeros);

        // Zero iteration budget on conflicting input gives Outcome::Tentative.
        dec.set_max_iterations(0);
        let mut raw = vec![0.0f32; code.length() * Gf4::ORDER as usize];
        for (var_idx, chunk) in raw.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            if var_idx == 0 {
                chunk.copy_from_slice(&[-6.0, 0.0, -6.0, -6.0]);
            } else {
                chunk.copy_from_slice(&[0.0, -6.0, -6.0, -6.0]);
            }
        }
        let bad_slab = QarySlab::<Gf4>::from_log_likelihoods(&raw).unwrap();
        let mut tent_out = vec![Elem::<Gf4>::ZERO; code.length()];
        let tent = dec
            .decode_soft_into(bad_slab.as_view(), &mut tent_out, &mut ws)
            .unwrap();
        assert!(!tent.is_verified());
        assert!(tent.report().unconverged_windows > 0);
        assert!(!tent.report().converged);

        ws.reset();

        // EMS over Normal basis GF(4).
        let norm_code = weighted_causality_code::<Gf4Normal>(4);
        let norm_plan = QaryWindowPlan::new(&norm_code, 2).unwrap();
        let ems_dec = QaryWindowDecoder::new(
            &norm_code,
            &norm_plan,
            Algorithm::ExtendedMinSum { retained: 4 },
            Schedule::Shuffled,
            6,
        )
        .unwrap();
        let mut ems_ws = ems_dec.workspace().unwrap();
        let norm_zeros = vec![Elem::<Gf4Normal>::ZERO; norm_code.length()];
        let norm_slab = QarySlab::<Gf4Normal>::certain(&norm_zeros).unwrap();
        let mut norm_out = vec![Elem::<Gf4Normal>::ONE; norm_code.length()];
        let norm_res = ems_dec
            .decode_soft_into(norm_slab.as_view(), &mut norm_out, &mut ems_ws)
            .unwrap();
        assert!(norm_res.is_verified());
        assert_eq!(norm_out, norm_zeros);
    }

    #[test]
    fn causality_non_leakage_in_qary_window_decoder() {
        let code = weighted_causality_code::<Gf4>(6);
        let sec_vars = code.section_variables();
        let order = Gf4::ORDER as usize;
        let width = 2;
        let plan = QaryWindowPlan::new(&code, width).unwrap();
        let dec = QaryWindowDecoder::new(&code, &plan, Algorithm::SumProduct, Schedule::Layered, 6)
            .unwrap();
        let mut ws_a = dec.workspace().unwrap();
        let mut ws_b = dec.workspace().unwrap();

        let mut base_raw = vec![0.0f32; code.length() * order];
        for (i, row) in base_raw.chunks_exact_mut(order).enumerate() {
            if i % 3 == 0 {
                row.copy_from_slice(&[-0.2, 0.0, -3.0, -3.0]);
            } else {
                row.copy_from_slice(&[0.0, -2.5, -2.5, -2.5]);
            }
        }
        let slab_a = QarySlab::<Gf4>::from_log_likelihoods(&base_raw).unwrap();
        let mut out_a = vec![Elem::<Gf4>::ZERO; code.length()];
        let _ = dec
            .decode_soft_into(slab_a.as_view(), &mut out_a, &mut ws_a)
            .unwrap();

        for t in 0..(code.coupling_length() - width) {
            let mut perturbed = base_raw.clone();
            let future_start = (t + width) * sec_vars;
            for (idx, row) in perturbed[future_start * order..]
                .chunks_exact_mut(order)
                .enumerate()
            {
                let fav = (idx % 3) + 1;
                row.fill(-8.0);
                row[fav] = 0.0;
            }
            let slab_b = QarySlab::<Gf4>::from_log_likelihoods(&perturbed).unwrap();
            let mut out_b = vec![Elem::<Gf4>::ZERO; code.length()];
            let _ = dec
                .decode_soft_into(slab_b.as_view(), &mut out_b, &mut ws_b)
                .unwrap();
            let commit_end = (t + 1) * sec_vars;
            assert_eq!(
                out_a[..commit_end],
                out_b[..commit_end],
                "future perturbation beyond t+width={t}+{width} leaked into committed q-ary prefix"
            );
        }
    }

    #[test]
    fn termination_flush_recovers_last_section_qary_errors() {
        let code = weighted_flush_code::<Gf4>(4);
        let plan = QaryWindowPlan::new(&code, 2).unwrap();
        let dec =
            QaryWindowDecoder::new(&code, &plan, Algorithm::SumProduct, Schedule::Layered, 10)
                .unwrap();
        let mut ws = dec.workspace().unwrap();

        let order = Gf4::ORDER as usize;
        let mut raw = vec![0.0f32; code.length() * order];
        for row in raw.chunks_exact_mut(order) {
            row.copy_from_slice(&[0.0, -6.0, -6.0, -6.0]);
        }
        let last_start = 3 * code.section_variables();
        raw[last_start * order..(last_start + 1) * order].copy_from_slice(&[-2.5, 0.0, -6.0, -6.0]);
        raw[(last_start + 1) * order..(last_start + 2) * order]
            .copy_from_slice(&[-2.5, 0.0, -6.0, -6.0]);

        let slab = QarySlab::<Gf4>::from_log_likelihoods(&raw).unwrap();
        let mut out = vec![Elem::<Gf4>::ONE; code.length()];
        let outcome = dec
            .decode_soft_into(slab.as_view(), &mut out, &mut ws)
            .unwrap();
        assert!(outcome.is_verified());
        assert_eq!(out, vec![Elem::<Gf4>::ZERO; code.length()]);
    }

    #[test]
    fn empty_check_window_step_and_empty_b0_qary_decode() {
        let empty = Protograph::<Weighted<Gf4>>::from_weighted_entries(1, 2, &[]).unwrap();
        let w1 = Weighted::new(Elem::<Gf4>::ONE).unwrap();
        let b1 = Protograph::<Weighted<Gf4>>::from_weighted_entries(
            1,
            2,
            &[(0, 0, 0, w1), (0, 1, 0, w1)],
        )
        .unwrap();

        let no_checks = SpatialCode::couple_weighted(
            &[empty.clone(), empty.clone()],
            3,
            2,
            CouplingBoundary::Terminated,
        )
        .unwrap();
        let empty_plan = QaryWindowPlan::new(&no_checks, 2).unwrap();
        let dec_empty = QaryWindowDecoder::new(
            &no_checks,
            &empty_plan,
            Algorithm::SumProduct,
            Schedule::Flooding,
            4,
        )
        .unwrap();
        let mut ws_empty = dec_empty.workspace().unwrap();
        let s1 = Elem::<Gf4>::from_index(1).unwrap();
        let s2 = Elem::<Gf4>::from_index(2).unwrap();
        let mut raw = vec![0.0f32; no_checks.length() * 4];
        for row in raw.as_chunks_mut::<4>().0 {
            row.copy_from_slice(&[0.0, -4.0, -4.0, -4.0]);
        }
        // Tie between 1 and 2 on coord 1 resolves to lowest index (s1).
        raw[4..8].copy_from_slice(&[-5.0, 0.0, 0.0, -5.0]);
        raw[20..24].copy_from_slice(&[-5.0, -5.0, 0.0, -5.0]);
        let slab = QarySlab::<Gf4>::from_log_likelihoods(&raw).unwrap();
        let mut out = vec![Elem::<Gf4>::ZERO; no_checks.length()];
        let res = dec_empty
            .decode_soft_into(slab.as_view(), &mut out, &mut ws_empty)
            .unwrap();
        assert!(res.is_verified());
        assert_eq!(out[1], s1);
        assert_eq!(out[5], s2);

        let b0_empty =
            SpatialCode::couple_weighted(&[empty, b1], 3, 2, CouplingBoundary::Terminated).unwrap();
        let plan_b0 = QaryWindowPlan::new(&b0_empty, 2).unwrap();
        let dec_b0 = QaryWindowDecoder::new(
            &b0_empty,
            &plan_b0,
            Algorithm::SumProduct,
            Schedule::Layered,
            8,
        )
        .unwrap();
        let mut ws_b0 = dec_b0.workspace().unwrap();
        let mut raw_b0 = vec![0.0f32; b0_empty.length() * 4];
        for row in raw_b0.as_chunks_mut::<4>().0 {
            row.copy_from_slice(&[0.0, -5.0, -5.0, -5.0]);
        }
        raw_b0[0..4].copy_from_slice(&[-0.3, 0.0, -5.0, -5.0]);
        let slab_b0 = QarySlab::<Gf4>::from_log_likelihoods(&raw_b0).unwrap();
        let mut out_b0 = vec![s1; b0_empty.length()];
        let res_b0 = dec_b0
            .decode_soft_into(slab_b0.as_view(), &mut out_b0, &mut ws_b0)
            .unwrap();
        assert!(res_b0.is_verified());
        assert_eq!(out_b0, vec![Elem::<Gf4>::ZERO; b0_empty.length()]);
    }

    #[test]
    fn transactional_failure_rollback_on_contradiction() {
        // L = 4, width = 2: step 0 sees sections 0..2 and commits cleanly,
        // while step 1 encounters section 2's contradictory certain symbols.
        let code = weighted_flush_code::<Gf4>(4);
        let plan = QaryWindowPlan::new(&code, 2).unwrap();
        let dec =
            QaryWindowDecoder::new(&code, &plan, Algorithm::SumProduct, Schedule::Flooding, 4)
                .unwrap();
        let mut ws = dec.workspace().unwrap();

        let s1 = Elem::<Gf4>::from_index(1).unwrap();
        let s2 = Elem::<Gf4>::from_index(2).unwrap();
        let mut syms = vec![Elem::<Gf4>::ZERO; code.length()];
        syms[5] = s1;
        let bad_slab = QarySlab::<Gf4>::certain(&syms).unwrap();

        let sentinel = vec![s2; code.length()];
        let mut out = sentinel.clone();
        let err = dec
            .decode_soft_into(bad_slab.as_view(), &mut out, &mut ws)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::BeliefPropagation(DecodeError::EmptySupport { .. })
        ));
        assert_eq!(out, sentinel);
    }

    #[test]
    #[should_panic(expected = "QaryWindowDecoder::new")]
    fn decoder_panics_on_mismatched_code_and_plan() {
        let code_a = weighted_causality_code::<Gf4>(4);
        let w1 = Weighted::new(Elem::<Gf4>::ONE).unwrap();
        let b0 = Protograph::<Weighted<Gf4>>::from_weighted_entries(
            1,
            2,
            &[(0, 0, 0, w1), (0, 1, 1, w1)],
        )
        .unwrap();
        let b1 = Protograph::<Weighted<Gf4>>::from_weighted_entries(
            1,
            2,
            &[(0, 0, 1, w1), (0, 1, 0, w1)],
        )
        .unwrap();
        let code_b =
            SpatialCode::couple_weighted(&[b0, b1], 4, 3, CouplingBoundary::Terminated).unwrap();
        let plan_a = QaryWindowPlan::new(&code_a, 2).unwrap();
        let _ = QaryWindowDecoder::new(
            &code_b,
            &plan_a,
            Algorithm::SumProduct,
            Schedule::Flooding,
            4,
        );
    }

    #[test]
    #[should_panic(expected = "QaryWindowDecoder::validate_workspace")]
    fn decoder_panics_on_algorithm_mismatch_workspace() {
        let code = weighted_causality_code::<Gf4>(4);
        let plan = QaryWindowPlan::new(&code, 2).unwrap();
        let sp = QaryWindowDecoder::new(&code, &plan, Algorithm::SumProduct, Schedule::Flooding, 4)
            .unwrap();
        let ems = QaryWindowDecoder::new(
            &code,
            &plan,
            Algorithm::ExtendedMinSum { retained: 2 },
            Schedule::Flooding,
            4,
        )
        .unwrap();
        let ws = sp.workspace().unwrap();
        ems.validate_workspace(&ws);
    }

    #[test]
    #[should_panic(expected = "QaryWindowDecoder::validate_workspace")]
    fn decoder_panics_on_plan_mismatch_workspace() {
        let code = weighted_causality_code::<Gf4>(4);
        let plan_a = QaryWindowPlan::new(&code, 2).unwrap();
        let plan_b = QaryWindowPlan::new(&code, 2).unwrap();
        let dec_a =
            QaryWindowDecoder::new(&code, &plan_a, Algorithm::SumProduct, Schedule::Flooding, 4)
                .unwrap();
        let dec_b =
            QaryWindowDecoder::new(&code, &plan_b, Algorithm::SumProduct, Schedule::Flooding, 4)
                .unwrap();
        let ws_b = dec_b.workspace().unwrap();
        dec_a.validate_workspace(&ws_b);
    }

    #[test]
    #[should_panic(expected = "QaryWindowDecoder::decode_soft_into: observation rows")]
    fn decode_panics_on_observation_rows_mismatch() {
        let code = weighted_causality_code::<Gf4>(4);
        let plan = QaryWindowPlan::new(&code, 2).unwrap();
        let dec =
            QaryWindowDecoder::new(&code, &plan, Algorithm::SumProduct, Schedule::Flooding, 4)
                .unwrap();
        let mut ws = dec.workspace().unwrap();
        let slab = QarySlab::<Gf4>::uniform(2).unwrap();
        let mut out = vec![Elem::<Gf4>::ZERO; code.length()];
        let _ = dec.decode_soft_into(slab.as_view(), &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "QaryWindowDecoder::decode_soft_into: out length")]
    fn decode_panics_on_out_length_mismatch() {
        let code = weighted_causality_code::<Gf4>(4);
        let plan = QaryWindowPlan::new(&code, 2).unwrap();
        let dec =
            QaryWindowDecoder::new(&code, &plan, Algorithm::SumProduct, Schedule::Flooding, 4)
                .unwrap();
        let mut ws = dec.workspace().unwrap();
        let slab = QarySlab::<Gf4>::uniform(code.length()).unwrap();
        let mut out = vec![Elem::<Gf4>::ZERO; 1];
        let _ = dec.decode_soft_into(slab.as_view(), &mut out, &mut ws);
    }
}
