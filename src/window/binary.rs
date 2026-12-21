use super::plan::{BinaryWindowPlan, WindowReport, hash_binary_spatial};
use crate::alloc_util::{alloc_boxed_filled, try_reserve_vec};
use crate::code::BinaryCode;
use crate::construction::SpatialCode;
use crate::decode::Outcome;
use crate::error::Error;
use alloc::boxed::Box;
use alloc::sync::Arc;
use bp_engine::binary::{CheckNode, SingleParity, SingleParityAlgorithm};
use bp_engine::{DecodeError, Schedule};
use core::any::TypeId;
use core::marker::PhantomData;
use core::num::NonZeroU32;
use fgf::Elem;
use linear_code::code::Gf1;
use softmetric::llr::Llr;

#[derive(Debug, Clone)]
struct BinaryWarmScratch<L: Llr> {
    c2v: Box<[L]>,
    app_f64: Box<[f64]>,
    app_i32: Box<[i32]>,
    pos_inf: Box<[u32]>,
    neg_inf: Box<[u32]>,
    inbox: Box<[L]>,
    sp_scratch: Box<[f64]>,
}

impl<L: Llr> BinaryWarmScratch<L> {
    fn new(mother_edges: usize, max_vars: usize, max_deg: usize) -> Result<Self, Error> {
        let is_f32 = TypeId::of::<L>() == TypeId::of::<f32>();
        let is_int =
            TypeId::of::<L>() == TypeId::of::<i8>() || TypeId::of::<L>() == TypeId::of::<i16>();
        Ok(Self {
            c2v: alloc_boxed_filled(mother_edges, L::default())?,
            app_f64: alloc_boxed_filled(if is_f32 { max_vars } else { 0 }, 0.0f64)?,
            app_i32: alloc_boxed_filled(if is_int { max_vars } else { 0 }, 0i32)?,
            pos_inf: alloc_boxed_filled(max_vars, 0u32)?,
            neg_inf: alloc_boxed_filled(max_vars, 0u32)?,
            inbox: alloc_boxed_filled(max_deg, L::default())?,
            sp_scratch: alloc_boxed_filled(max_deg, 0.0f64)?,
        })
    }

    fn reset(&mut self) {
        self.c2v.fill(L::default());
        self.app_f64.fill(0.0);
        self.app_i32.fill(0);
        self.pos_inf.fill(0);
        self.neg_inf.fill(0);
        self.inbox.fill(L::default());
        self.sp_scratch.fill(0.0);
    }
}

/// Reusable resident workspace for [`BinaryWindowDecoder`].
///
/// Owns per-template `bp-engine` workspaces plus sliding-window observation,
/// decision, and warm-start message buffers sized by [`BinaryWindowPlan`],
/// enabling zero-allocation steady-state execution in
/// [`BinaryWindowDecoder::decode_bits_into`] and
/// [`BinaryWindowDecoder::decode_soft_into`].
#[derive(Debug, Clone)]
pub struct BinaryWindowWorkspace<L: Llr> {
    template_workspaces: Box<[bp_engine::binary::Workspace<L>]>,
    window_obs: Box<[L]>,
    window_hard: Box<[u8]>,
    committed_hard: Box<[u8]>,
    warm: BinaryWarmScratch<L>,
    plan_id: Arc<()>,
    has_sp_scratch: bool,
}

impl<L: Llr> BinaryWindowWorkspace<L> {
    /// Clears all resident buffers while retaining heap allocations.
    pub fn reset(&mut self) {
        for ws in &mut self.template_workspaces {
            ws.reset();
        }
        self.window_obs.fill(L::default());
        self.window_hard.fill(0);
        self.committed_hard.fill(0);
        self.warm.reset();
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
        self.window_obs.len()
    }

    /// Number of deduplicated template workspaces retained.
    #[inline]
    #[must_use]
    pub const fn template_count(&self) -> usize {
        self.template_workspaces.len()
    }
}

/// Causal terminated sliding-window belief-propagation decoder over a
/// [`SpatialCode<BinaryCode>`].
#[derive(Debug)]
pub struct BinaryWindowDecoder<'c, 'p, L: Llr> {
    code: &'c SpatialCode<BinaryCode>,
    plan: &'p BinaryWindowPlan,
    decoders: Box<[bp_engine::binary::Decoder<'p, SingleParity>]>,
    check: SingleParity,
    schedule: Schedule,
    max_iterations: u32,
    early_termination: bool,
    syndrome_cadence: NonZeroU32,
    _llr: PhantomData<L>,
}

impl<'c, 'p, L: Llr> BinaryWindowDecoder<'c, 'p, L> {
    /// Constructs a prepared binary sliding-window decoder over `code` and `plan`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if `schedule` is invalid (for
    /// example, [`Schedule::LayeredWindow`] with `span == 0`), or
    /// [`Error::Allocation`] if template decoder storage reservation fails.
    ///
    /// # Panics
    ///
    /// Panics if `code` does not structurally match the [`SpatialCode<BinaryCode>`]
    /// used to build `plan`.
    #[track_caller]
    pub fn new(
        code: &'c SpatialCode<BinaryCode>,
        plan: &'p BinaryWindowPlan,
        check: SingleParity,
        schedule: Schedule,
        max_iterations_per_window: u32,
    ) -> Result<Self, Error> {
        let meta = plan.meta();
        meta.assert_matches_code(
            code,
            code.inner().active_check_count(),
            "BinaryWindowDecoder::new",
        );
        meta.assert_code_hash(hash_binary_spatial(code), "BinaryWindowDecoder::new");

        let templates = plan.templates();
        let mut decoders = try_reserve_vec(templates.len())?;
        for tpl in templates {
            decoders.push(bp_engine::binary::Decoder::new(
                tpl,
                check,
                schedule,
                max_iterations_per_window,
            )?);
        }

        Ok(Self {
            code,
            plan,
            decoders: decoders.into_boxed_slice(),
            check,
            schedule,
            max_iterations: max_iterations_per_window,
            early_termination: true,
            syndrome_cadence: NonZeroU32::new(2).unwrap_or(NonZeroU32::MIN),
            _llr: PhantomData,
        })
    }

    /// Borrows the underlying [`SpatialCode<BinaryCode>`].
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'c SpatialCode<BinaryCode> {
        self.code
    }

    /// Borrows the bound [`BinaryWindowPlan`].
    #[inline]
    #[must_use]
    pub const fn plan(&self) -> &'p BinaryWindowPlan {
        self.plan
    }

    /// Configured single-parity check-node update rule.
    #[inline]
    #[must_use]
    pub const fn check(&self) -> SingleParity {
        self.check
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

    /// Whether early syndrome-based termination is enabled within each window step.
    #[inline]
    #[must_use]
    pub const fn early_termination(&self) -> bool {
        self.early_termination
    }

    /// Enables or disables syndrome-based early termination within each window step.
    #[inline]
    pub fn set_early_termination(&mut self, enabled: bool) {
        self.early_termination = enabled;
        for dec in &mut self.decoders {
            dec.set_early_termination(enabled);
        }
    }

    /// Syndrome evaluation cadence when early termination is enabled.
    #[inline]
    #[must_use]
    pub const fn syndrome_cadence(&self) -> NonZeroU32 {
        self.syndrome_cadence
    }

    /// Configures how frequently early termination evaluates check satisfaction.
    #[inline]
    pub fn set_syndrome_cadence(&mut self, cadence: NonZeroU32) {
        self.syndrome_cadence = cadence;
        for dec in &mut self.decoders {
            dec.set_syndrome_cadence(cadence);
        }
    }

    /// Allocates a compatible [`BinaryWindowWorkspace<L>`] for this decoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] or [`Error::Allocation`] if any
    /// workspace buffer reservation fails.
    pub fn workspace(&self) -> Result<BinaryWindowWorkspace<L>, Error> {
        let mut template_workspaces = try_reserve_vec(self.decoders.len())?;
        for dec in &self.decoders {
            template_workspaces.push(dec.workspace::<L>()?);
        }
        let max_window_vars = self.plan.max_window_variables();
        let mother_vars = self.plan.meta().mother_vars();
        let window_obs = alloc_boxed_filled(max_window_vars, L::default())?;
        let window_hard = alloc_boxed_filled(max_window_vars, 0u8)?;
        let committed_hard = alloc_boxed_filled(mother_vars, 0u8)?;
        let has_sp_scratch = matches!(
            self.check.algorithm(),
            SingleParityAlgorithm::SumProduct { .. }
        );
        let warm = BinaryWarmScratch::new(
            self.plan.meta().mother_edges(),
            max_window_vars,
            self.plan.max_window_check_degree(),
        )?;
        Ok(BinaryWindowWorkspace {
            template_workspaces: template_workspaces.into_boxed_slice(),
            window_obs,
            window_hard,
            committed_hard,
            warm,
            plan_id: Arc::clone(self.plan.meta().plan_id()),
            has_sp_scratch,
        })
    }

    /// Verifies that `workspace` belongs to this decoder's [`BinaryWindowPlan`]
    /// and carries sum-product scratch when required.
    ///
    /// # Panics
    ///
    /// Panics with context if `workspace` was created for a different plan or
    /// lacks required sum-product scratch.
    #[track_caller]
    pub fn validate_workspace(&self, workspace: &BinaryWindowWorkspace<L>) {
        let needs_sp = matches!(
            self.check.algorithm(),
            SingleParityAlgorithm::SumProduct { .. }
        );
        assert!(
            Arc::ptr_eq(self.plan.meta().plan_id(), &workspace.plan_id)
                && (!needs_sp || workspace.has_sp_scratch),
            "BinaryWindowDecoder::validate_workspace: workspace (templates={}, max_window_vars={}, mother_vars={}, sum_product_scratch={}) is incompatible with plan (templates={}, max_window_vars={}, mother_vars={}, needs_sum_product_scratch={needs_sp})",
            workspace.template_workspaces.len(),
            workspace.window_obs.len(),
            workspace.committed_hard.len(),
            workspace.has_sp_scratch,
            self.plan.template_count(),
            self.plan.max_window_variables(),
            self.plan.meta().mother_vars(),
        );
    }

    /// Runs causal sliding-window decoding on channel LLRs `observation`,
    /// writing canonical unpacked hard bit decisions (`0 | 1`) into `out`.
    ///
    /// Performs zero heap allocations and commits to `out` transactionally only
    /// after all `L` window steps succeed. Global mother-code check evaluation
    /// determines [`Outcome::Verified`] versus [`Outcome::Tentative`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if any window encounters mid-decode
    /// contradictory `±INFINITY` evidence. On error, `out` is left untouched.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` is incompatible with this decoder, or if
    /// `observation.len()` or `out.len()` differs from `self.code().length()`.
    #[track_caller]
    pub fn decode_bits_into(
        &self,
        observation: &[L],
        out: &mut [u8],
        workspace: &mut BinaryWindowWorkspace<L>,
    ) -> Result<Outcome<WindowReport>, Error> {
        let report = self.decode_core(
            "BinaryWindowDecoder::decode_bits_into",
            observation,
            out.len(),
            workspace,
        )?;
        out.copy_from_slice(&workspace.committed_hard);
        if report.converged {
            Ok(Outcome::Verified(report))
        } else {
            Ok(Outcome::Tentative(report))
        }
    }

    /// Runs causal sliding-window decoding on channel LLRs `observation`,
    /// writing hard [`Elem<Gf1>`] symbol decisions into `out`.
    ///
    /// Performs zero heap allocations and commits to `out` transactionally only
    /// after all `L` window steps succeed. Global mother-code check evaluation
    /// determines [`Outcome::Verified`] versus [`Outcome::Tentative`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if any window encounters mid-decode
    /// contradictory `±INFINITY` evidence. On error, `out` is left untouched.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` is incompatible with this decoder, or if
    /// `observation.len()` or `out.len()` differs from `self.code().length()`.
    #[track_caller]
    pub fn decode_soft_into(
        &self,
        observation: &[L],
        out: &mut [Elem<Gf1>],
        workspace: &mut BinaryWindowWorkspace<L>,
    ) -> Result<Outcome<WindowReport>, Error> {
        let report = self.decode_core(
            "BinaryWindowDecoder::decode_soft_into",
            observation,
            out.len(),
            workspace,
        )?;
        for (dst, &bit) in out.iter_mut().zip(&workspace.committed_hard) {
            *dst = if bit == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            };
        }
        if report.converged {
            Ok(Outcome::Verified(report))
        } else {
            Ok(Outcome::Tentative(report))
        }
    }

    #[track_caller]
    fn decode_core(
        &self,
        op: &str,
        observation: &[L],
        out_len: usize,
        workspace: &mut BinaryWindowWorkspace<L>,
    ) -> Result<WindowReport, Error> {
        self.validate_workspace(workspace);
        let meta = self.plan.meta();
        let mother_vars = meta.mother_vars();
        assert_eq!(
            observation.len(),
            mother_vars,
            "{op}: observation length {} does not match code length {mother_vars}",
            observation.len()
        );
        assert_eq!(
            out_len, mother_vars,
            "{op}: out length {out_len} does not match code length {mother_vars}",
        );

        let sec_vars = self.plan.section_variables();
        let l = self.plan.coupling_length();
        let graph = self.code.inner().graph();
        let mut total_iterations = 0u64;
        let mut unconverged_windows = 0usize;
        let use_warm_layered = matches!(self.schedule, Schedule::Layered)
            && !<SingleParity as CheckNode<L>>::self_corrected(&self.check)
            && (TypeId::of::<L>() == TypeId::of::<f32>()
                || TypeId::of::<L>() == TypeId::of::<i8>()
                || TypeId::of::<L>() == TypeId::of::<i16>());
        if use_warm_layered {
            workspace.warm.c2v.fill(L::default());
        }
        let mut prev_end_check = 0u32;

        for (t, step) in meta.steps().iter().enumerate() {
            let obs_buf = &mut workspace.window_obs[..step.local_vars];
            let hard_buf = &mut workspace.window_hard[..step.local_vars];

            let frozen_start = step.a_section * sec_vars;
            let active_start = t * sec_vars;
            for (local_idx, &bit) in workspace.committed_hard[frozen_start..active_start]
                .iter()
                .enumerate()
            {
                obs_buf[local_idx] = if bit == 0 {
                    L::INFINITY
                } else {
                    L::INFINITY.neg_sat()
                };
            }

            let active_end = step.b_section * sec_vars;
            obs_buf[step.target_local_start..step.local_vars]
                .copy_from_slice(&observation[active_start..active_end]);

            let target_end = active_start + sec_vars;
            if !step.has_active_checks {
                for (dst, &llr) in workspace.committed_hard[active_start..target_end]
                    .iter_mut()
                    .zip(&obs_buf[step.target_local_start..step.target_local_end])
                {
                    *dst = u8::from(llr.is_negative());
                }
            } else if use_warm_layered {
                let first_chk = step.first_global_check;
                let end_chk = first_chk + step.global_check_count;
                let rep = self.decode_warm_layered_step(
                    graph,
                    frozen_start,
                    first_chk,
                    end_chk,
                    prev_end_check,
                    obs_buf,
                    hard_buf,
                    &mut workspace.warm,
                )?;
                prev_end_check = prev_end_check.max(end_chk);
                total_iterations = total_iterations.saturating_add(u64::from(rep.iterations));
                if !rep.converged {
                    unconverged_windows += 1;
                }
                workspace.committed_hard[active_start..target_end]
                    .copy_from_slice(&hard_buf[step.target_local_start..step.target_local_end]);
            } else {
                let rep = self.decoders[step.template_idx].decode_into(
                    obs_buf,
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

        let active_checks = meta.mother_active_checks();
        let mut satisfied_checks = 0u32;
        for check in 0..active_checks {
            if let Some(neighbors) = graph.check_neighbors(check) {
                let mut parity = 0u8;
                for &var in neighbors {
                    parity ^= workspace.committed_hard[var as usize] & 1;
                }
                if parity == 0 {
                    satisfied_checks += 1;
                }
            }
        }
        let converged = satisfied_checks == active_checks;

        Ok(WindowReport {
            sections_committed: l,
            total_iterations,
            unconverged_windows,
            satisfied_checks,
            active_checks,
            converged,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_warm_layered_step(
        &self,
        graph: &fgraph::topology::TannerGraph,
        global_var_start: usize,
        first_chk: u32,
        end_chk: u32,
        prev_end_check: u32,
        obs_buf: &[L],
        hard_buf: &mut [u8],
        warm: &mut BinaryWarmScratch<L>,
    ) -> Result<bp_engine::DecodeReport, Error> {
        let local_vars = obs_buf.len();
        let is_f32 = TypeId::of::<L>() == TypeId::of::<f32>();
        let bound_f64 = f64::from(L::MAX.to_f32());
        let max_int = if TypeId::of::<L>() == TypeId::of::<i8>() {
            63i32
        } else {
            16_383i32
        };

        warm.pos_inf[..local_vars].fill(0);
        warm.neg_inf[..local_vars].fill(0);
        if is_f32 {
            for (lv, &raw) in obs_buf.iter().enumerate() {
                let c = raw.canonicalize();
                if c == L::INFINITY {
                    warm.pos_inf[lv] = 1;
                    warm.app_f64[lv] = 0.0;
                } else if c == L::INFINITY.neg_sat() {
                    warm.neg_inf[lv] = 1;
                    warm.app_f64[lv] = 0.0;
                } else {
                    warm.app_f64[lv] = f64::from(c.to_f32());
                }
            }
        } else {
            for (lv, &raw) in obs_buf.iter().enumerate() {
                let c = raw.canonicalize();
                if c == L::INFINITY {
                    warm.pos_inf[lv] = 1;
                    warm.app_i32[lv] = 0;
                } else if c == L::INFINITY.neg_sat() {
                    warm.neg_inf[lv] = 1;
                    warm.app_i32[lv] = 0;
                } else {
                    #[allow(clippy::cast_possible_truncation)]
                    let v = c.to_f32() as i32;
                    warm.app_i32[lv] = v;
                }
            }
        }

        // Carry overlapping check-to-variable messages from the previous window step.
        let overlap_end = end_chk.min(prev_end_check);
        for chk in first_chk..overlap_end {
            let range = graph.check_edge_range(chk).expect("valid active check");
            let neighbors = graph.check_neighbors(chk).expect("valid active check");
            for (e_idx, &var) in range.zip(neighbors) {
                let lv = var as usize - global_var_start;
                let msg = warm.c2v[e_idx].canonicalize();
                if msg == L::INFINITY {
                    warm.pos_inf[lv] += 1;
                } else if msg == L::INFINITY.neg_sat() {
                    warm.neg_inf[lv] += 1;
                } else if is_f32 {
                    warm.app_f64[lv] += f64::from(msg.to_f32());
                } else {
                    #[allow(clippy::cast_possible_truncation)]
                    let v = msg.to_f32() as i32;
                    warm.app_i32[lv] += v;
                }
                if warm.pos_inf[lv] > 0 && warm.neg_inf[lv] > 0 {
                    return Err(Error::BeliefPropagation(DecodeError::EmptySupport {
                        variable: lv,
                    }));
                }
            }
        }

        let check_count = end_chk - first_chk;
        let cadence = self.syndrome_cadence.get();
        let update_hard = |warm: &BinaryWarmScratch<L>, hard: &mut [u8]| {
            if is_f32 {
                for lv in 0..local_vars {
                    hard[lv] = if warm.pos_inf[lv] > 0 {
                        0
                    } else if warm.neg_inf[lv] > 0 {
                        1
                    } else {
                        u8::from(warm.app_f64[lv] < 0.0)
                    };
                }
            } else {
                for lv in 0..local_vars {
                    hard[lv] = if warm.pos_inf[lv] > 0 {
                        0
                    } else if warm.neg_inf[lv] > 0 {
                        1
                    } else {
                        u8::from(warm.app_i32[lv] < 0)
                    };
                }
            }
        };
        let count_sat = |hard: &[u8]| -> u32 {
            let mut sat = 0u32;
            for chk in first_chk..end_chk {
                let neighbors = graph.check_neighbors(chk).expect("valid active check");
                let mut parity = 0u8;
                for &var in neighbors {
                    parity ^= hard[var as usize - global_var_start];
                }
                sat += u32::from(parity == 0);
            }
            sat
        };

        let mut satisfied = if self.early_termination {
            update_hard(warm, hard_buf);
            count_sat(hard_buf)
        } else {
            0
        };
        let mut iterations = 0u32;

        if !self.early_termination || satisfied != check_count {
            for iter in 1..=self.max_iterations {
                for chk in first_chk..end_chk {
                    let range = graph.check_edge_range(chk).expect("valid active check");
                    let deg = range.len();
                    let neighbors = graph.check_neighbors(chk).expect("valid active check");
                    let inbox = &mut warm.inbox[..deg];

                    for (pos, (e_idx, &var)) in range.clone().zip(neighbors).enumerate() {
                        let lv = var as usize - global_var_start;
                        let old = warm.c2v[e_idx].canonicalize();
                        if old == L::INFINITY {
                            warm.pos_inf[lv] -= 1;
                        } else if old == L::INFINITY.neg_sat() {
                            warm.neg_inf[lv] -= 1;
                        } else if is_f32 {
                            warm.app_f64[lv] -= f64::from(old.to_f32());
                        } else {
                            #[allow(clippy::cast_possible_truncation)]
                            let v = old.to_f32() as i32;
                            warm.app_i32[lv] -= v;
                        }

                        let p = warm.pos_inf[lv];
                        let ng = warm.neg_inf[lv];
                        if p > 0 && ng > 0 {
                            return Err(Error::BeliefPropagation(DecodeError::EmptySupport {
                                variable: lv,
                            }));
                        }
                        inbox[pos] = if p > 0 {
                            L::INFINITY
                        } else if ng > 0 {
                            L::INFINITY.neg_sat()
                        } else if is_f32 {
                            #[allow(clippy::cast_possible_truncation)]
                            let q = (warm.app_f64[lv].clamp(-bound_f64, bound_f64) as f32) + 0.0;
                            L::from_f32(q)
                        } else {
                            #[allow(clippy::cast_precision_loss)]
                            let q = warm.app_i32[lv].clamp(-max_int, max_int) as f32;
                            L::from_f32(q)
                        };
                    }

                    self.check
                        .update_with_scratch(inbox, &mut warm.sp_scratch[..deg]);

                    for (pos, (e_idx, &var)) in range.zip(neighbors).enumerate() {
                        let lv = var as usize - global_var_start;
                        let msg = inbox[pos].canonicalize();
                        warm.c2v[e_idx] = msg;
                        if msg == L::INFINITY {
                            warm.pos_inf[lv] += 1;
                        } else if msg == L::INFINITY.neg_sat() {
                            warm.neg_inf[lv] += 1;
                        } else if is_f32 {
                            warm.app_f64[lv] += f64::from(msg.to_f32());
                        } else {
                            #[allow(clippy::cast_possible_truncation)]
                            let v = msg.to_f32() as i32;
                            warm.app_i32[lv] += v;
                        }
                        if warm.pos_inf[lv] > 0 && warm.neg_inf[lv] > 0 {
                            return Err(Error::BeliefPropagation(DecodeError::EmptySupport {
                                variable: lv,
                            }));
                        }
                    }
                }

                iterations = iter;
                if self.early_termination
                    && (iter.is_multiple_of(cadence) || iter == self.max_iterations)
                {
                    update_hard(warm, hard_buf);
                    satisfied = count_sat(hard_buf);
                    if satisfied == check_count {
                        break;
                    }
                }
            }
        }

        if !self.early_termination
            || (iterations > 0
                && !iterations.is_multiple_of(cadence)
                && iterations != self.max_iterations)
        {
            update_hard(warm, hard_buf);
            satisfied = count_sat(hard_buf);
        }

        Ok(bp_engine::DecodeReport {
            iterations,
            satisfied_checks: satisfied,
            converged: satisfied == check_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::construction::{CouplingBoundary, Protograph};
    use alloc::vec;
    use bp_engine::binary::OMS_BETA_I8;
    use linear_code::code::Code;

    fn flush_test_code(length: usize, lift: usize) -> SpatialCode<BinaryCode> {
        let b0 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0), (0, 1, 0)]).unwrap();
        let b1 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0)]).unwrap();
        SpatialCode::couple_binary(&[b0, b1], length, lift, CouplingBoundary::Terminated).unwrap()
    }

    fn causality_test_code(length: usize) -> SpatialCode<BinaryCode> {
        let b0 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0), (0, 1, 1)]).unwrap();
        let b1 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 1), (0, 1, 0)]).unwrap();
        SpatialCode::couple_binary(&[b0, b1], length, 3, CouplingBoundary::Terminated).unwrap()
    }

    #[test]
    fn configuration_accessors_mutators_and_fixed_point_decode() {
        let code = causality_test_code(4);
        let plan = BinaryWindowPlan::new(&code, 2).unwrap();

        assert_eq!(
            BinaryWindowDecoder::<f32>::new(
                &code,
                &plan,
                SingleParity::sum_product(),
                Schedule::LayeredWindow { span: 0 },
                4,
            )
            .unwrap_err(),
            Error::BeliefPropagation(DecodeError::InvalidScheduleSpan)
        );

        let mut dec = BinaryWindowDecoder::<f32>::new(
            &code,
            &plan,
            SingleParity::sum_product(),
            Schedule::Layered,
            10,
        )
        .unwrap();
        assert_eq!(dec.code(), &code);
        assert_eq!(dec.plan().width(), 2);
        assert_eq!(dec.check(), SingleParity::sum_product());
        assert_eq!(dec.schedule(), Schedule::Layered);
        assert_eq!(dec.max_iterations(), 10);
        assert!(dec.early_termination());
        assert_eq!(dec.syndrome_cadence(), NonZeroU32::new(2).unwrap());

        assert_eq!(
            dec.set_schedule(Schedule::LayeredWindow { span: 0 }),
            Err(Error::BeliefPropagation(DecodeError::InvalidScheduleSpan))
        );
        dec.set_schedule(Schedule::Flooding).unwrap();
        dec.set_max_iterations(12);
        dec.set_early_termination(false);
        dec.set_syndrome_cadence(NonZeroU32::new(1).unwrap());
        assert_eq!(dec.schedule(), Schedule::Flooding);
        assert_eq!(dec.max_iterations(), 12);
        assert!(!dec.early_termination());
        assert_eq!(dec.syndrome_cadence(), NonZeroU32::new(1).unwrap());
        dec.set_early_termination(true);

        let mut ws = dec.workspace().unwrap();
        assert_eq!(ws.mother_variables(), code.length());
        assert_eq!(ws.max_window_variables(), plan.max_window_variables());
        assert_eq!(ws.template_count(), plan.template_count());

        let obs = vec![4.0f32; code.length()];
        let mut soft_out = vec![Elem::<Gf1>::ONE; code.length()];
        let res = dec.decode_soft_into(&obs, &mut soft_out, &mut ws).unwrap();
        assert!(res.is_verified());
        assert_eq!(soft_out, vec![Elem::<Gf1>::ZERO; code.length()]);
        assert_eq!(res.report().sections_committed, 4);
        assert_eq!(res.report().unconverged_windows, 0);
        assert_eq!(res.report().satisfied_checks, res.report().active_checks);
        assert!(res.report().converged);

        // Zero iteration budget on unsatisfied finite signs returns Outcome::Tentative.
        dec.set_max_iterations(0);
        let mut bad_obs = vec![4.0f32; code.length()];
        bad_obs[0] = -4.0;
        let mut tent_bits = vec![0u8; code.length()];
        let tent = dec
            .decode_bits_into(&bad_obs, &mut tent_bits, &mut ws)
            .unwrap();
        assert!(!tent.is_verified());
        assert!(!tent.report().converged);
        assert!(tent.report().unconverged_windows > 0);
        assert!(tent.report().satisfied_checks < tent.report().active_checks);

        ws.reset();

        // Fixed-point i8 OMS decode.
        let dec_i8 = BinaryWindowDecoder::<i8>::new(
            &code,
            &plan,
            SingleParity::offset_min_sum(OMS_BETA_I8),
            Schedule::Shuffled,
            8,
        )
        .unwrap();
        let mut ws_i8 = dec_i8.workspace().unwrap();
        let obs_i8 = vec![20i8; code.length()];
        let mut bits_i8 = vec![1u8; code.length()];
        let res_i8 = dec_i8
            .decode_bits_into(&obs_i8, &mut bits_i8, &mut ws_i8)
            .unwrap();
        assert!(res_i8.is_verified());
        assert_eq!(bits_i8, vec![0u8; code.length()]);
    }

    #[test]
    fn causality_non_leakage_across_all_causal_steps() {
        let code = causality_test_code(6);
        let sec_vars = code.section_variables();
        let width = 2;
        let plan = BinaryWindowPlan::new(&code, width).unwrap();
        let dec = BinaryWindowDecoder::<f32>::new(
            &code,
            &plan,
            SingleParity::sum_product(),
            Schedule::Layered,
            6,
        )
        .unwrap();
        let mut ws_a = dec.workspace().unwrap();
        let mut ws_b = dec.workspace().unwrap();

        let mut base_obs = vec![1.5f32; code.length()];
        for (i, slot) in base_obs.iter_mut().enumerate() {
            if i % 3 == 0 {
                *slot = -0.3;
            }
        }
        let mut out_a = vec![0u8; code.length()];
        let _ = dec
            .decode_bits_into(&base_obs, &mut out_a, &mut ws_a)
            .unwrap();

        for t in 0..(code.coupling_length() - width) {
            let mut perturbed = base_obs.clone();
            let future_start = (t + width) * sec_vars;
            for (idx, slot) in perturbed[future_start..].iter_mut().enumerate() {
                *slot = if idx % 2 == 0 { -12.0 } else { 12.0 };
            }
            let mut out_b = vec![0u8; code.length()];
            let _ = dec
                .decode_bits_into(&perturbed, &mut out_b, &mut ws_b)
                .unwrap();
            let commit_end = (t + 1) * sec_vars;
            assert_eq!(
                out_a[..commit_end],
                out_b[..commit_end],
                "future perturbation beyond t+width={t}+{width} leaked into committed prefix"
            );
        }
    }

    #[test]
    fn termination_flush_recovers_last_section_errors() {
        let code = flush_test_code(4, 1);
        let plan = BinaryWindowPlan::new(&code, 2).unwrap();
        let dec = BinaryWindowDecoder::<f32>::new(
            &code,
            &plan,
            SingleParity::sum_product(),
            Schedule::Layered,
            10,
        )
        .unwrap();
        let mut ws = dec.workspace().unwrap();

        // Both bits in last section L-1=3 are strongly corrupted to 1;
        // check section 3 (x_{2,0} + x_{3,0} + x_{3,1} = 0) would accept [1, 1]
        // without the trailing termination check section 4 (x_{3,0} = 0).
        let mut obs = vec![6.0f32; code.length()];
        let last_start = 3 * code.section_variables();
        obs[last_start] = -2.5;
        obs[last_start + 1] = -2.5;

        let mut out = vec![Elem::<Gf1>::ONE; code.length()];
        let outcome = dec.decode_soft_into(&obs, &mut out, &mut ws).unwrap();
        assert!(outcome.is_verified());
        assert_eq!(out, vec![Elem::<Gf1>::ZERO; code.length()]);
    }

    #[test]
    fn empty_check_window_step_and_empty_b0_decode() {
        let empty = Protograph::<()>::from_entries(1, 2, &[]).unwrap();
        let b1 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0), (0, 1, 0)]).unwrap();

        let no_checks = SpatialCode::couple_binary(
            &[empty.clone(), empty.clone()],
            3,
            2,
            CouplingBoundary::Terminated,
        )
        .unwrap();
        let plan_empty = BinaryWindowPlan::new(&no_checks, 2).unwrap();
        let dec_empty = BinaryWindowDecoder::<f32>::new(
            &no_checks,
            &plan_empty,
            SingleParity::min_sum(),
            Schedule::Flooding,
            4,
        )
        .unwrap();
        let mut ws_empty = dec_empty.workspace().unwrap();
        let mut obs = vec![2.0f32; no_checks.length()];
        obs[1] = -2.0;
        obs[5] = -3.0;
        let mut out_bits = vec![0u8; no_checks.length()];
        let out = dec_empty
            .decode_bits_into(&obs, &mut out_bits, &mut ws_empty)
            .unwrap();
        assert!(out.is_verified());
        assert_eq!(out_bits[1], 1);
        assert_eq!(out_bits[5], 1);

        let b0_empty =
            SpatialCode::couple_binary(&[empty, b1], 3, 2, CouplingBoundary::Terminated).unwrap();
        let plan_b0 = BinaryWindowPlan::new(&b0_empty, 2).unwrap();
        let dec_b0 = BinaryWindowDecoder::<f32>::new(
            &b0_empty,
            &plan_b0,
            SingleParity::sum_product(),
            Schedule::Layered,
            8,
        )
        .unwrap();
        let mut ws_b0 = dec_b0.workspace().unwrap();
        let mut obs_b0 = vec![5.0f32; b0_empty.length()];
        obs_b0[0] = -0.4;
        let mut out_soft = vec![Elem::<Gf1>::ONE; b0_empty.length()];
        let res_b0 = dec_b0
            .decode_soft_into(&obs_b0, &mut out_soft, &mut ws_b0)
            .unwrap();
        assert!(res_b0.is_verified());
        assert_eq!(out_soft, vec![Elem::<Gf1>::ZERO; b0_empty.length()]);
    }

    #[test]
    fn transactional_failure_rollback_on_contradiction() {
        // L = 4, width = 2: step 0 sees sections 0..2 and commits cleanly,
        // while step 1 sees section 2's contradictory +/-INF evidence and fails.
        let code = flush_test_code(4, 1);
        let plan = BinaryWindowPlan::new(&code, 2).unwrap();
        let dec = BinaryWindowDecoder::<f32>::new(
            &code,
            &plan,
            SingleParity::min_sum(),
            Schedule::Flooding,
            4,
        )
        .unwrap();
        let mut ws = dec.workspace().unwrap();

        let mut obs = vec![5.0f32; code.length()];
        obs[0] = f32::INFINITY;
        obs[1] = f32::NEG_INFINITY;

        let sentinel_bits = vec![7u8; code.length()];
        let mut out_bits = sentinel_bits.clone();
        let err = dec
            .decode_bits_into(&obs, &mut out_bits, &mut ws)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::BeliefPropagation(DecodeError::EmptySupport { .. })
        ));
        assert_eq!(out_bits, sentinel_bits);

        let sentinel_soft = vec![Elem::<Gf1>::ONE; code.length()];
        let mut out_soft = sentinel_soft.clone();
        let err_soft = dec
            .decode_soft_into(&obs, &mut out_soft, &mut ws)
            .unwrap_err();
        assert!(matches!(
            err_soft,
            Error::BeliefPropagation(DecodeError::EmptySupport { .. })
        ));
        assert_eq!(out_soft, sentinel_soft);
    }

    #[test]
    #[should_panic(expected = "BinaryWindowDecoder::new")]
    fn decoder_panics_on_mismatched_code_and_plan() {
        let code_a = causality_test_code(4);
        let b0 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 1), (0, 1, 0)]).unwrap();
        let b1 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0), (0, 1, 1)]).unwrap();
        let code_b =
            SpatialCode::couple_binary(&[b0, b1], 4, 3, CouplingBoundary::Terminated).unwrap();
        let plan_a = BinaryWindowPlan::new(&code_a, 2).unwrap();
        let _ = BinaryWindowDecoder::<f32>::new(
            &code_b,
            &plan_a,
            SingleParity::min_sum(),
            Schedule::Flooding,
            4,
        );
    }

    #[test]
    #[should_panic(expected = "BinaryWindowDecoder::validate_workspace")]
    fn decoder_panics_on_mismatched_plan_workspace() {
        let code = causality_test_code(4);
        let plan_a = BinaryWindowPlan::new(&code, 2).unwrap();
        let plan_b = BinaryWindowPlan::new(&code, 2).unwrap();
        let dec_a = BinaryWindowDecoder::<f32>::new(
            &code,
            &plan_a,
            SingleParity::min_sum(),
            Schedule::Flooding,
            4,
        )
        .unwrap();
        let dec_b = BinaryWindowDecoder::<f32>::new(
            &code,
            &plan_b,
            SingleParity::min_sum(),
            Schedule::Flooding,
            4,
        )
        .unwrap();
        let ws_b = dec_b.workspace().unwrap();
        dec_a.validate_workspace(&ws_b);
    }

    #[test]
    #[should_panic(expected = "BinaryWindowDecoder::validate_workspace")]
    fn decoder_panics_when_missing_sum_product_scratch() {
        let code = causality_test_code(4);
        let plan = BinaryWindowPlan::new(&code, 2).unwrap();
        let ms_dec = BinaryWindowDecoder::<f32>::new(
            &code,
            &plan,
            SingleParity::min_sum(),
            Schedule::Flooding,
            4,
        )
        .unwrap();
        let sp_dec = BinaryWindowDecoder::<f32>::new(
            &code,
            &plan,
            SingleParity::sum_product(),
            Schedule::Flooding,
            4,
        )
        .unwrap();
        let ws = ms_dec.workspace().unwrap();
        sp_dec.validate_workspace(&ws);
    }

    #[test]
    #[should_panic(expected = "BinaryWindowDecoder::decode_bits_into: observation length")]
    fn decode_bits_panics_on_observation_length_mismatch() {
        let code = causality_test_code(4);
        let plan = BinaryWindowPlan::new(&code, 2).unwrap();
        let dec = BinaryWindowDecoder::<f32>::new(
            &code,
            &plan,
            SingleParity::min_sum(),
            Schedule::Flooding,
            4,
        )
        .unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut out = vec![0u8; code.length()];
        let _ = dec.decode_bits_into(&[1.0; 2], &mut out, &mut ws);
    }

    #[test]
    fn warm_layered_fixed_point_and_non_converged_paths() {
        let code = causality_test_code(4);
        let plan = BinaryWindowPlan::new(&code, 2).unwrap();
        let mut dec_i8 = BinaryWindowDecoder::<i8>::new(
            &code,
            &plan,
            SingleParity::offset_min_sum(OMS_BETA_I8),
            Schedule::Layered,
            4,
        )
        .unwrap();
        let mut ws_i8 = dec_i8.workspace().unwrap();
        let mut obs_i8 = vec![16i8; code.length()];
        obs_i8[0] = -4;
        let mut out_i8 = vec![0u8; code.length()];
        assert!(
            dec_i8
                .decode_bits_into(&obs_i8, &mut out_i8, &mut ws_i8)
                .unwrap()
                .is_verified()
        );
        dec_i8.set_early_termination(false);
        assert!(
            dec_i8
                .decode_bits_into(&obs_i8, &mut out_i8, &mut ws_i8)
                .unwrap()
                .is_verified()
        );
        ws_i8.reset();
        let flush_code = flush_test_code(4, 1);
        let flush_plan = BinaryWindowPlan::new(&flush_code, 2).unwrap();
        let dec_flush_i8 = BinaryWindowDecoder::<i8>::new(
            &flush_code,
            &flush_plan,
            SingleParity::offset_min_sum(OMS_BETA_I8),
            Schedule::Layered,
            4,
        )
        .unwrap();
        let mut ws_flush_i8 = dec_flush_i8.workspace().unwrap();
        let mut bad_i8 = vec![16i8; flush_code.length()];
        bad_i8[0] = i8::MAX;
        bad_i8[1] = -i8::MAX;
        let mut bad_out = vec![0u8; flush_code.length()];
        let err = dec_flush_i8
            .decode_bits_into(&bad_i8, &mut bad_out, &mut ws_flush_i8)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::BeliefPropagation(DecodeError::EmptySupport { .. })
        ));
    }

    #[test]
    #[should_panic(expected = "BinaryWindowDecoder::decode_soft_into: out length")]
    fn decode_soft_panics_on_out_length_mismatch() {
        let code = causality_test_code(4);
        let plan = BinaryWindowPlan::new(&code, 2).unwrap();
        let dec = BinaryWindowDecoder::<f32>::new(
            &code,
            &plan,
            SingleParity::min_sum(),
            Schedule::Flooding,
            4,
        )
        .unwrap();
        let mut ws = dec.workspace().unwrap();
        let obs = vec![1.0f32; code.length()];
        let mut out = vec![Elem::<Gf1>::ZERO; 1];
        let _ = dec.decode_soft_into(&obs, &mut out, &mut ws);
    }
}
