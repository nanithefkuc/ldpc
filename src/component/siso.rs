use super::generalized::GeneralizedCode;
use super::local::{LocalCode, MAX_COMPONENT_RANK};
use crate::alloc_util::{alloc_boxed_filled, alloc_vec_filled, try_reserve_vec};
use crate::decode::{BpReport, Outcome};
use crate::error::Error;
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use bp_engine::binary::CheckNode;
use bp_engine::{DecodeError, Schedule};
use core::cell::{Cell, RefCell};
use core::marker::PhantomData;
use core::num::NonZeroU32;
use fgf::Elem;
use fgraph::topology::TannerGraph;
use linear_code::code::Gf1;
use softmetric::llr::Llr;

#[derive(Debug, Clone)]
struct TrellisScratch {
    alpha: Box<[f64]>,
    beta_cur: Box<[f64]>,
    beta_next: Box<[f64]>,
    w0: Box<[f64]>,
    w1: Box<[f64]>,
}

/// Reusable resident workspace for [`ComponentDecoder`].
///
/// Bound to the specific [`ComponentDecoder`] instance that created it via an
/// internal plan identity. Retains all heap allocations across decodes and
/// clears output visibility (`aposteriori() == None`) when a mid-decode
/// contradiction or infeasible component occurs.
#[derive(Debug, Clone)]
pub struct ComponentWorkspace<L: Llr> {
    plan_id: Arc<()>,
    inner: bp_engine::binary::Workspace<L>,
    hard_scratch: Box<[u8]>,
    trellis: TrellisScratch,
}

impl<L: Llr> ComponentWorkspace<L> {
    /// Clears all resident buffers while retaining heap allocations.
    pub fn reset(&mut self) {
        self.inner.reset();
        self.hard_scratch.fill(0);
    }

    /// Most recent a-posteriori LLRs if the last decode completed cleanly.
    ///
    /// Returns `None` before the first decode, after [`Self::reset`], or after
    /// an infeasible-component or contradiction failure.
    #[inline]
    #[must_use]
    pub fn aposteriori(&self) -> Option<&[L]> {
        self.inner.aposteriori()
    }

    /// Most recent hard bit decisions (`0 | 1`) if the last decode completed cleanly.
    #[inline]
    #[must_use]
    pub fn hard_decisions(&self) -> Option<&[u8]> {
        self.inner.hard_decisions()
    }

    /// Configured variable count capacity.
    #[inline]
    #[must_use]
    pub const fn variables(&self) -> usize {
        self.inner.variables()
    }

    /// Configured super-graph edge count capacity.
    #[inline]
    #[must_use]
    pub const fn edges(&self) -> usize {
        self.inner.edges()
    }

    /// Maximum super-check degree accommodated without reallocation.
    #[inline]
    #[must_use]
    pub const fn max_check_degree(&self) -> usize {
        self.inner.max_check_degree()
    }
}

#[derive(Debug, Clone)]
struct ComponentTable {
    rank: usize,
    col_masks: Box<[u32]>,
}

/// Prepared generalized LDPC decoder executing exact log-domain syndrome-trellis
/// MAP updates at every super-check of a [`GeneralizedCode`].
///
/// All super-checks sharing the same degree must present the same canonical
/// RREF subspace ([`LocalCode::canonical_rref`]); component ranks are bounded by
/// [`MAX_COMPONENT_RANK`].
#[derive(Debug)]
pub struct ComponentDecoder<'g, L: Llr> {
    code: &'g GeneralizedCode,
    plan_id: Arc<()>,
    tables: Box<[Option<ComponentTable>]>,
    max_degree: usize,
    max_alpha_len: usize,
    max_states: usize,
    scale: f32,
    schedule: Schedule,
    max_iterations: u32,
    early_termination: bool,
    syndrome_cadence: NonZeroU32,
    _llr: PhantomData<L>,
}

impl<'g, L: Llr> ComponentDecoder<'g, L> {
    /// Constructs a prepared generalized syndrome-trellis MAP decoder over `code`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::BeliefPropagation`] if `schedule` is invalid (for
    ///   example, [`Schedule::LayeredWindow`] with `span == 0`).
    /// - Returns [`Error::ComponentStateSpace`] if any super-check has rank
    ///   exceeding [`MAX_COMPONENT_RANK`] or trellis storage overflows.
    /// - Returns [`Error::AmbiguousComponentRule`] if two super-checks of the
    ///   same degree have distinct [`LocalCode::canonical_rref`] subspaces.
    /// - Returns [`Error::Capacity`] or [`Error::Allocation`] if lookup tables
    ///   cannot be represented or reserved.
    ///
    /// # Panics
    ///
    /// Panics unless `scale` is finite and strictly positive.
    #[track_caller]
    pub fn new(
        code: &'g GeneralizedCode,
        scale: f32,
        schedule: Schedule,
        max_iterations: u32,
    ) -> Result<Self, Error> {
        assert!(
            scale.is_finite() && scale > 0.0,
            "ComponentDecoder::new: scale must be finite and positive"
        );
        validate_schedule(schedule)?;

        let max_degree = code.super_graph().max_check_degree() as usize;
        let tables_len = max_degree.checked_add(1).ok_or(Error::Capacity {
            rows: code.super_check_count(),
            cols: max_degree,
        })?;
        let mut seen: Vec<Option<&LocalCode>> = alloc_vec_filled(tables_len, None)?;
        let mut tables: Vec<Option<ComponentTable>> = alloc_vec_filled(tables_len, None)?;

        let mut max_alpha_len = 0usize;
        let mut max_states = 0usize;

        for comp in code.components() {
            let degree = comp.width();
            let rank = comp.rank();
            if rank > MAX_COMPONENT_RANK {
                return Err(Error::ComponentStateSpace { degree, rank });
            }
            let rank_u32 =
                u32::try_from(rank).map_err(|_| Error::ComponentStateSpace { degree, rank })?;
            let states = 1usize
                .checked_shl(rank_u32)
                .ok_or(Error::ComponentStateSpace { degree, rank })?;
            let alpha_len = degree
                .checked_add(1)
                .and_then(|steps| steps.checked_mul(states))
                .ok_or(Error::ComponentStateSpace { degree, rank })?;

            if let Some(existing) = seen[degree] {
                if comp.canonical_rref() != existing.canonical_rref() {
                    return Err(Error::AmbiguousComponentRule { degree });
                }
                continue;
            }

            let mut masks = try_reserve_vec::<u32>(degree)?;
            for col in 0..degree {
                masks.push(
                    comp.col_syndrome_mask(col)
                        .expect("rank <= MAX_COMPONENT_RANK guarantees column masks"),
                );
            }
            seen[degree] = Some(comp);
            tables[degree] = Some(ComponentTable {
                rank,
                col_masks: masks.into_boxed_slice(),
            });
            max_alpha_len = max_alpha_len.max(alpha_len);
            max_states = max_states.max(states);
        }

        Ok(Self {
            code,
            plan_id: Arc::new(()),
            tables: tables.into_boxed_slice(),
            max_degree,
            max_alpha_len,
            max_states,
            scale,
            schedule,
            max_iterations,
            early_termination: true,
            syndrome_cadence: NonZeroU32::new(2).unwrap_or(NonZeroU32::MIN),
            _llr: PhantomData,
        })
    }

    /// Borrows the underlying [`GeneralizedCode`].
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'g GeneralizedCode {
        self.code
    }

    /// Configured LLR scale factor (representation units per natural LLR unit).
    #[inline]
    #[must_use]
    pub const fn scale(&self) -> f32 {
        self.scale
    }

    /// Current message-update schedule.
    #[inline]
    #[must_use]
    pub const fn schedule(&self) -> Schedule {
        self.schedule
    }

    /// Replaces the message-update schedule.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] if `schedule` is
    /// [`Schedule::LayeredWindow`] with `span == 0`.
    pub fn set_schedule(&mut self, schedule: Schedule) -> Result<(), Error> {
        validate_schedule(schedule)?;
        self.schedule = schedule;
        Ok(())
    }

    /// Configured maximum number of message-passing iterations.
    #[inline]
    #[must_use]
    pub const fn max_iterations(&self) -> u32 {
        self.max_iterations
    }

    /// Sets the maximum number of message-passing iterations.
    #[inline]
    pub fn set_max_iterations(&mut self, max_iterations: u32) {
        self.max_iterations = max_iterations;
    }

    /// Whether early syndrome-based termination is enabled.
    #[inline]
    #[must_use]
    pub const fn early_termination(&self) -> bool {
        self.early_termination
    }

    /// Enables or disables syndrome-based early termination.
    #[inline]
    pub fn set_early_termination(&mut self, enabled: bool) {
        self.early_termination = enabled;
    }

    /// Syndrome evaluation cadence when early termination is enabled.
    #[inline]
    #[must_use]
    pub const fn syndrome_cadence(&self) -> NonZeroU32 {
        self.syndrome_cadence
    }

    /// Configures how frequently early termination evaluates super-check satisfaction.
    #[inline]
    pub fn set_syndrome_cadence(&mut self, cadence: NonZeroU32) {
        self.syndrome_cadence = cadence;
    }

    /// Allocates a compatible [`ComponentWorkspace<L>`] for this decoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BeliefPropagation`] or [`Error::Allocation`] if any
    /// workspace or syndrome-trellis buffer reservation fails.
    pub fn workspace(&self) -> Result<ComponentWorkspace<L>, Error> {
        let inner = bp_engine::binary::Decoder::new(
            self.code.super_graph(),
            ComponentCheckProbe,
            self.schedule,
            self.max_iterations,
        )?
        .workspace::<L>()?;
        let n = self.code.variable_count();
        let hard_scratch = alloc_boxed_filled(n, 0u8)?;
        let alpha = alloc_boxed_filled(self.max_alpha_len, 0.0f64)?;
        let beta_cur = alloc_boxed_filled(self.max_states, 0.0f64)?;
        let beta_next = alloc_boxed_filled(self.max_states, 0.0f64)?;
        let w0 = alloc_boxed_filled(self.max_degree, 0.0f64)?;
        let w1 = alloc_boxed_filled(self.max_degree, 0.0f64)?;
        Ok(ComponentWorkspace {
            plan_id: Arc::clone(&self.plan_id),
            inner,
            hard_scratch,
            trellis: TrellisScratch {
                alpha,
                beta_cur,
                beta_next,
                w0,
                w1,
            },
        })
    }

    /// Verifies that `workspace` was created by this decoder and matches its
    /// geometry and trellis capacities.
    ///
    /// # Panics
    ///
    /// Panics with context if `workspace` belongs to a different
    /// [`ComponentDecoder`] or has incompatible buffer capacities.
    #[track_caller]
    pub fn validate_workspace(&self, workspace: &ComponentWorkspace<L>) {
        let vars = self.code.variable_count();
        let edges = self.code.super_graph().edge_count() as usize;
        assert!(
            Arc::ptr_eq(&self.plan_id, &workspace.plan_id)
                && workspace.inner.variables() == vars
                && workspace.inner.edges() == edges
                && workspace.inner.max_check_degree() >= self.max_degree
                && workspace.hard_scratch.len() == vars
                && workspace.trellis.alpha.len() >= self.max_alpha_len
                && workspace.trellis.beta_cur.len() >= self.max_states
                && workspace.trellis.beta_next.len() >= self.max_states
                && workspace.trellis.w0.len() >= self.max_degree
                && workspace.trellis.w1.len() >= self.max_degree,
            "ComponentDecoder::validate_workspace: workspace does not match this decoder (got vars={}, edges={}, max_check_degree={}; expected vars={vars}, edges={edges}, max_check_degree={})",
            workspace.inner.variables(),
            workspace.inner.edges(),
            workspace.inner.max_check_degree(),
            self.max_degree,
        );
    }

    /// Decodes channel LLRs `observation` into typed [`Elem<Gf1>`] hard decisions.
    ///
    /// Both [`Outcome::Verified`] and [`Outcome::Tentative`] write a complete
    /// hard candidate to `out`; any `Err` failure leaves `out` untouched and
    /// clears `workspace.aposteriori()`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InfeasibleComponent`] if incoming hard `±INFINITY`
    ///   evidence eliminates every valid codeword of a super-check.
    /// - Returns [`Error::BeliefPropagation`] if mid-decode propagation
    ///   encounters contradictory `±INFINITY` evidence at a variable node.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` was not prepared by this decoder, or if
    /// `observation.len()` or `out.len()` differs from `self.code().variable_count()`.
    #[track_caller]
    pub fn decode_soft_into(
        &self,
        observation: &[L],
        out: &mut [Elem<Gf1>],
        workspace: &mut ComponentWorkspace<L>,
    ) -> Result<Outcome<BpReport>, Error> {
        let outcome = self.decode_core(
            "ComponentDecoder::decode_soft_into",
            observation,
            out.len(),
            workspace,
        )?;
        for (dst, &bit) in out.iter_mut().zip(&workspace.hard_scratch) {
            *dst = if bit == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            };
        }
        Ok(outcome)
    }

    /// Decodes channel LLRs `observation` directly into canonical unpacked bytes (`0 | 1`).
    ///
    /// Both [`Outcome::Verified`] and [`Outcome::Tentative`] write a complete
    /// hard bit vector to `out`; any `Err` failure leaves `out` untouched and
    /// clears `workspace.aposteriori()`.
    ///
    /// # Errors
    ///
    /// - Returns [`Error::InfeasibleComponent`] if incoming hard `±INFINITY`
    ///   evidence eliminates every valid codeword of a super-check.
    /// - Returns [`Error::BeliefPropagation`] if mid-decode propagation
    ///   encounters contradictory `±INFINITY` evidence at a variable node.
    ///
    /// # Panics
    ///
    /// Panics if `workspace` was not prepared by this decoder, or if
    /// `observation.len()` or `out.len()` differs from `self.code().variable_count()`.
    #[track_caller]
    pub fn decode_bits_into(
        &self,
        observation: &[L],
        out: &mut [u8],
        workspace: &mut ComponentWorkspace<L>,
    ) -> Result<Outcome<BpReport>, Error> {
        let outcome = self.decode_core(
            "ComponentDecoder::decode_bits_into",
            observation,
            out.len(),
            workspace,
        )?;
        out.copy_from_slice(&workspace.hard_scratch);
        Ok(outcome)
    }

    #[track_caller]
    fn decode_core(
        &self,
        op: &str,
        observation: &[L],
        out_len: usize,
        workspace: &mut ComponentWorkspace<L>,
    ) -> Result<Outcome<BpReport>, Error> {
        self.validate_workspace(workspace);
        let n = self.code.variable_count();
        assert_eq!(
            observation.len(),
            n,
            "{op}: observation length {} does not match code length {n}",
            observation.len()
        );
        assert_eq!(
            out_len, n,
            "{op}: out length {out_len} does not match code length {n}",
        );

        let infeasible = Cell::new(None);
        let res = {
            let scratch = RefCell::new(&mut workspace.trellis);
            let adapter = ComponentAdapter {
                code: self.code,
                tables: &self.tables,
                scale: self.scale,
                infeasible: &infeasible,
                scratch: &scratch,
            };
            let mut engine = bp_engine::binary::Decoder::new(
                self.code.super_graph(),
                adapter,
                self.schedule,
                self.max_iterations,
            )?;
            engine.set_early_termination(self.early_termination);
            engine.set_syndrome_cadence(self.syndrome_cadence);
            engine.decode_into(
                observation,
                &mut workspace.inner,
                &mut workspace.hard_scratch,
            )
        };

        if let Some(degree) = infeasible.get() {
            workspace.reset();
            return Err(Error::InfeasibleComponent { degree });
        }
        let report = match res {
            Ok(report) => report,
            Err(err) => {
                workspace.reset();
                return Err(Error::BeliefPropagation(err));
            }
        };

        let verified = self
            .code
            .expanded()
            .graph()
            .is_codeword_hard(&workspace.hard_scratch);
        let satisfied = self.code.satisfied_super_checks(&workspace.hard_scratch);
        let active = self.code.super_graph().check_count();
        let bp_report = BpReport {
            iterations: report.iterations,
            satisfied_checks: satisfied,
            active_checks: active,
            converged: verified,
        };
        if verified {
            Ok(Outcome::Verified(bp_report))
        } else {
            Ok(Outcome::Tentative(bp_report))
        }
    }
}

#[inline]
fn validate_schedule(schedule: Schedule) -> Result<(), Error> {
    if matches!(schedule, Schedule::LayeredWindow { span: 0 }) {
        return Err(Error::BeliefPropagation(DecodeError::InvalidScheduleSpan));
    }
    Ok(())
}

#[inline]
fn logaddexp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        b
    } else if b == f64::NEG_INFINITY {
        a
    } else {
        let m = a.max(b);
        let diff = (a - b).abs();
        if diff > 37.0 {
            m
        } else {
            m + (-diff).exp().ln_1p()
        }
    }
}

#[derive(Debug)]
struct ComponentCheckProbe;

impl<L: Llr> CheckNode<L> for ComponentCheckProbe {
    fn update(&self, _inbox: &mut [L]) {}

    fn satisfied(&self, _hard_bits: &mut dyn Iterator<Item = bool>) -> bool {
        false
    }
}

#[derive(Debug)]
struct ComponentAdapter<'a, 'w, 'g> {
    code: &'g GeneralizedCode,
    tables: &'a [Option<ComponentTable>],
    scale: f32,
    infeasible: &'a Cell<Option<usize>>,
    scratch: &'a RefCell<&'w mut TrellisScratch>,
}

impl ComponentAdapter<'_, '_, '_> {
    fn update_prob_domain<L: Llr>(
        &self,
        inbox: &mut [L],
        col_masks: &[u32],
        states: usize,
        scale: f64,
        scratch: &mut TrellisScratch,
    ) {
        let d = inbox.len();
        let p0 = &mut scratch.w0[..d];
        let p1 = &mut scratch.w1[..d];
        let alpha = &mut scratch.alpha[..d * states];
        let bound = f64::from(L::MAX.to_f32());

        // Forward sweep: alpha[i] holds state likelihoods before edge `i`.
        // Step 0 starts from state 0 with probability 1.0.
        let alpha0 = &mut alpha[..states];
        alpha0[0] = 1.0;
        alpha0[1..states].fill(0.0);

        let mut final_zero = 0.0f64;
        for (i, &mask_u32) in col_masks.iter().enumerate() {
            let mask = mask_u32 as usize;
            let w0 = p0[i];
            let w1 = p1[i];
            if i + 1 == d {
                let prev = &alpha[i * states..(i + 1) * states];
                final_zero = prev[0] * w0 + prev[mask] * w1;
            } else if i == 0 {
                let (_, after) = alpha.split_at_mut(states);
                let next = &mut after[..states];
                next.fill(0.0);
                next[0] = w0;
                next[mask] += w1;
            } else {
                let (before, after) = alpha.split_at_mut((i + 1) * states);
                let prev = &before[i * states..];
                let next = &mut after[..states];
                let mut row_max = 0.0f64;
                for (s, next_s) in next.iter_mut().enumerate() {
                    let v = prev[s] * w0 + prev[s ^ mask] * w1;
                    *next_s = v;
                    if v > row_max {
                        row_max = v;
                    }
                }
                if row_max == 0.0 {
                    self.infeasible.set(Some(d));
                    inbox.fill(L::default());
                    return;
                }
                if row_max > 1e100 || row_max < 1e-100 {
                    let inv = 1.0 / row_max;
                    for next_s in next.iter_mut() {
                        *next_s *= inv;
                    }
                }
            }
        }

        if final_zero == 0.0 {
            self.infeasible.set(Some(d));
            inbox.fill(L::default());
            return;
        }

        // Backward sweep over i = d-1 .. 0.
        let mut beta_cur = &mut scratch.beta_cur[..states];
        let mut beta_next = &mut scratch.beta_next[..states];
        for i in (0..d).rev() {
            let mask = col_masks[i] as usize;
            let alpha_row = &alpha[i * states..(i + 1) * states];

            let (sum0, sum1) = if i + 1 == d {
                (alpha_row[0], alpha_row[mask])
            } else {
                let mut s0 = 0.0f64;
                let mut s1 = 0.0f64;
                for (s, &a) in alpha_row.iter().enumerate() {
                    s0 += a * beta_next[s];
                    s1 += a * beta_next[s ^ mask];
                }
                (s0, s1)
            };

            inbox[i] = match (sum0 > 0.0, sum1 > 0.0) {
                (false, false) => {
                    self.infeasible.set(Some(d));
                    inbox.fill(L::default());
                    return;
                }
                (true, false) => L::INFINITY,
                (false, true) => L::INFINITY.neg_sat(),
                (true, true) => {
                    let ext = ((sum0 / sum1).ln() * scale).clamp(-bound, bound);
                    #[allow(clippy::cast_possible_truncation)]
                    let ext_f32 = ext as f32;
                    L::from_f32(ext_f32).canonicalize()
                }
            };

            if i > 0 {
                let w0 = p0[i];
                let w1 = p1[i];
                if i + 1 == d {
                    beta_cur.fill(0.0);
                    beta_cur[0] = w0;
                    beta_cur[mask] += w1;
                } else {
                    let mut row_max = 0.0f64;
                    for (s, bc) in beta_cur.iter_mut().enumerate() {
                        let v = beta_next[s] * w0 + beta_next[s ^ mask] * w1;
                        *bc = v;
                        if v > row_max {
                            row_max = v;
                        }
                    }
                    if row_max > 1e100 || row_max < 1e-100 {
                        let inv = 1.0 / row_max;
                        for bc in beta_cur.iter_mut() {
                            *bc *= inv;
                        }
                    }
                }
                core::mem::swap(&mut beta_cur, &mut beta_next);
            }
        }
    }

    fn update_log_domain<L: Llr>(
        &self,
        inbox: &mut [L],
        col_masks: &[u32],
        states: usize,
        scale: f64,
        scratch: &mut TrellisScratch,
    ) {
        let d = inbox.len();
        let alpha = &mut scratch.alpha[..(d + 1) * states];
        alpha[0] = 0.0;
        alpha[1..states].fill(f64::NEG_INFINITY);

        for (i, &mask_u32) in col_masks.iter().enumerate() {
            let mask = mask_u32 as usize;
            let w0 = scratch.w0[i];
            let w1 = scratch.w1[i];
            let (before, after) = alpha.split_at_mut((i + 1) * states);
            let prev = &before[i * states..];
            let next = &mut after[..states];
            let mut row_max = f64::NEG_INFINITY;
            for (s, next_s) in next.iter_mut().enumerate() {
                let v = logaddexp(prev[s] + w0, prev[s ^ mask] + w1);
                *next_s = v;
                row_max = row_max.max(v);
            }
            if row_max.is_finite() && !(-32.0..=32.0).contains(&row_max) {
                for next_s in next.iter_mut() {
                    if next_s.is_finite() {
                        *next_s -= row_max;
                    }
                }
            }
        }

        if !alpha[d * states].is_finite() {
            self.infeasible.set(Some(d));
            inbox.fill(L::default());
            return;
        }

        let mut beta_cur = &mut scratch.beta_cur[..states];
        let mut beta_next = &mut scratch.beta_next[..states];
        beta_next[0] = 0.0;
        beta_next[1..states].fill(f64::NEG_INFINITY);

        let bound = f64::from(L::MAX.to_f32());

        for i in (0..d).rev() {
            let mask = col_masks[i] as usize;
            let alpha_row = &alpha[i * states..(i + 1) * states];

            let mut m0 = f64::NEG_INFINITY;
            let mut m1 = f64::NEG_INFINITY;
            for (s, &a) in alpha_row.iter().enumerate() {
                if a == f64::NEG_INFINITY {
                    continue;
                }
                let b0 = beta_next[s];
                if b0 != f64::NEG_INFINITY {
                    m0 = m0.max(a + b0);
                }
                let b1 = beta_next[s ^ mask];
                if b1 != f64::NEG_INFINITY {
                    m1 = m1.max(a + b1);
                }
            }

            let mut sum0 = 0.0f64;
            let mut sum1 = 0.0f64;
            if m0.is_finite() || m1.is_finite() {
                for (s, &a) in alpha_row.iter().enumerate() {
                    if a == f64::NEG_INFINITY {
                        continue;
                    }
                    if m0.is_finite() {
                        let b0 = beta_next[s];
                        if b0 != f64::NEG_INFINITY {
                            sum0 += ((a + b0) - m0).exp();
                        }
                    }
                    if m1.is_finite() {
                        let b1 = beta_next[s ^ mask];
                        if b1 != f64::NEG_INFINITY {
                            sum1 += ((a + b1) - m1).exp();
                        }
                    }
                }
            }

            let z0 = if m0.is_finite() {
                m0 + sum0.ln()
            } else {
                f64::NEG_INFINITY
            };
            let z1 = if m1.is_finite() {
                m1 + sum1.ln()
            } else {
                f64::NEG_INFINITY
            };

            inbox[i] = match (z0.is_finite(), z1.is_finite()) {
                (false, false) => {
                    self.infeasible.set(Some(d));
                    inbox.fill(L::default());
                    return;
                }
                (true, false) => L::INFINITY,
                (false, true) => L::INFINITY.neg_sat(),
                (true, true) => {
                    let ext = ((z0 - z1) * scale).clamp(-bound, bound);
                    #[allow(clippy::cast_possible_truncation)]
                    let ext_f32 = ext as f32;
                    L::from_f32(ext_f32).canonicalize()
                }
            };

            if i > 0 {
                let w0 = scratch.w0[i];
                let w1 = scratch.w1[i];
                let mut row_max = f64::NEG_INFINITY;
                for (s, bc) in beta_cur.iter_mut().enumerate() {
                    let v = logaddexp(beta_next[s] + w0, beta_next[s ^ mask] + w1);
                    *bc = v;
                    row_max = row_max.max(v);
                }
                if row_max.is_finite() && !(-32.0..=32.0).contains(&row_max) {
                    for bc in beta_cur.iter_mut() {
                        if bc.is_finite() {
                            *bc -= row_max;
                        }
                    }
                }
                core::mem::swap(&mut beta_cur, &mut beta_next);
            }
        }
    }
}

impl<L: Llr> CheckNode<L> for ComponentAdapter<'_, '_, '_> {
    fn update(&self, inbox: &mut [L]) {
        if self.infeasible.get().is_some() {
            return;
        }
        let d = inbox.len();
        let table = self.tables[d]
            .as_ref()
            .expect("super-graph degree must match a registered component table");
        if table.rank == 0 {
            inbox.fill(L::default());
            return;
        }

        let states = 1usize << table.rank;
        let mut scratch_ref = self.scratch.borrow_mut();
        let scratch: &mut TrellisScratch = *scratch_ref;
        let scale = f64::from(self.scale);

        let mut total_abs_ell = 0.0f64;
        for (i, &raw) in inbox.iter().enumerate() {
            let c = raw.canonicalize();
            if c == L::INFINITY {
                scratch.w0[i] = 0.0;
                scratch.w1[i] = f64::NEG_INFINITY;
            } else if c == L::INFINITY.neg_sat() {
                scratch.w0[i] = f64::NEG_INFINITY;
                scratch.w1[i] = 0.0;
            } else {
                let ell = f64::from(c.to_f32()) / scale;
                total_abs_ell += ell.abs();
                scratch.w0[i] = 0.0f64.min(ell);
                scratch.w1[i] = 0.0f64.min(-ell);
            }
        }

        // Exact probability-domain fast path: when sum(|ell|) <= 200 and d <= 64,
        // every product of likelihoods stays far inside normal f64 range
        // ([exp(-400), 2^64]) with zero catastrophic cancellation.
        if d <= 64 && total_abs_ell <= 200.0 {
            for i in 0..d {
                let w0 = scratch.w0[i];
                let w1 = scratch.w1[i];
                scratch.w0[i] = if w0 == 0.0 {
                    1.0
                } else if w0 == f64::NEG_INFINITY {
                    0.0
                } else {
                    w0.exp()
                };
                scratch.w1[i] = if w1 == 0.0 {
                    1.0
                } else if w1 == f64::NEG_INFINITY {
                    0.0
                } else {
                    w1.exp()
                };
            }
            self.update_prob_domain(inbox, &table.col_masks, states, scale, scratch);
        } else {
            self.update_log_domain(inbox, &table.col_masks, states, scale, scratch);
        }
    }

    #[inline]
    fn output_is_canonical(&self) -> bool {
        true
    }

    fn satisfied(&self, hard_bits: &mut dyn Iterator<Item = bool>) -> bool {
        let mut stack = [0u8; 256];
        let mut d = 0usize;
        for bit in hard_bits {
            if d >= stack.len() {
                return false;
            }
            stack[d] = u8::from(bit);
            d += 1;
        }
        let Some(Some(table)) = self.tables.get(d) else {
            return false;
        };
        let mut syndrome = 0u32;
        for (&bit, &mask) in stack[..d].iter().zip(&table.col_masks) {
            if bit != 0 {
                syndrome ^= mask;
            }
        }
        syndrome == 0
    }

    #[inline]
    fn satisfied_checks(&self, _graph: &TannerGraph, hard: &[u8]) -> u32 {
        self.code.satisfied_super_checks(hard)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::BinaryEncoder;
    use alloc::{format, vec};
    use bp_engine::binary::SingleParity;
    use gfm::bits::BitMatrix;
    use linear_code::code::Dimension;

    fn assert_send_sync<T: Send + Sync>() {}

    fn enumerate_codewords(comp: &LocalCode) -> Vec<Vec<u8>> {
        let w = comp.width();
        let total = 1usize << w;
        let mut out = Vec::new();
        for pat in 0..total {
            let mut bits = vec![0u8; w];
            for (i, slot) in bits.iter_mut().enumerate() {
                *slot = ((pat >> i) & 1) as u8;
            }
            if comp.contains_bits(&bits) {
                out.push(bits);
            }
        }
        out
    }

    fn oracle_extrinsic_and_posterior<L: Llr>(
        codewords: &[Vec<u8>],
        obs: &[L],
        scale: f32,
    ) -> Option<(Vec<L>, Vec<f64>)> {
        let d = obs.len();
        let scale_f64 = f64::from(scale);
        let mut w0 = vec![0.0f64; d];
        let mut w1 = vec![0.0f64; d];
        for (i, &raw) in obs.iter().enumerate() {
            let c = raw.canonicalize();
            if c == L::INFINITY {
                w0[i] = 0.0;
                w1[i] = f64::NEG_INFINITY;
            } else if c == L::INFINITY.neg_sat() {
                w0[i] = f64::NEG_INFINITY;
                w1[i] = 0.0;
            } else {
                let ell = f64::from(c.to_f32()) / scale_f64;
                w0[i] = 0.0f64.min(ell);
                w1[i] = 0.0f64.min(-ell);
            }
        }

        let cw_weights: Vec<f64> = codewords
            .iter()
            .map(|cw| {
                let mut acc = 0.0f64;
                for (j, &bit) in cw.iter().enumerate() {
                    let w = if bit == 0 { w0[j] } else { w1[j] };
                    if w == f64::NEG_INFINITY {
                        return f64::NEG_INFINITY;
                    }
                    acc += w;
                }
                acc
            })
            .collect();

        if cw_weights.iter().all(|&w| !w.is_finite()) {
            return None;
        }

        let bound = f64::from(L::MAX.to_f32());
        let mut ext_out = Vec::with_capacity(d);
        let mut post_f64_out = Vec::with_capacity(d);

        for i in 0..d {
            let mut z0_ext = f64::NEG_INFINITY;
            let mut z1_ext = f64::NEG_INFINITY;
            let mut z0_post = f64::NEG_INFINITY;
            let mut z1_post = f64::NEG_INFINITY;

            for (cw, &full_w) in codewords.iter().zip(&cw_weights) {
                let mut ext_w = 0.0f64;
                let mut ok = true;
                for (j, &bit) in cw.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let w = if bit == 0 { w0[j] } else { w1[j] };
                    if w == f64::NEG_INFINITY {
                        ok = false;
                        break;
                    }
                    ext_w += w;
                }
                if ok {
                    if cw[i] == 0 {
                        z0_ext = logaddexp(z0_ext, ext_w);
                    } else {
                        z1_ext = logaddexp(z1_ext, ext_w);
                    }
                }
                if full_w.is_finite() {
                    if cw[i] == 0 {
                        z0_post = logaddexp(z0_post, full_w);
                    } else {
                        z1_post = logaddexp(z1_post, full_w);
                    }
                }
            }

            let ext_llr = match (z0_ext.is_finite(), z1_ext.is_finite()) {
                (false, false) => return None,
                (true, false) => L::INFINITY,
                (false, true) => L::INFINITY.neg_sat(),
                (true, true) => {
                    let v = ((z0_ext - z1_ext) * scale_f64).clamp(-bound, bound);
                    L::from_f32(v as f32).canonicalize()
                }
            };
            ext_out.push(ext_llr);

            let post_f64 = match (z0_post.is_finite(), z1_post.is_finite()) {
                (true, false) => f64::INFINITY,
                (false, true) => f64::NEG_INFINITY,
                (true, true) => ((z0_post - z1_post) * scale_f64).clamp(-bound, bound),
                (false, false) => unreachable!("feasible support has a finite side"),
            };
            post_f64_out.push(post_f64);
        }

        Some((ext_out, post_f64_out))
    }

    fn verify_against_oracle<L: Llr>(comp: &LocalCode, obs: &[L], scale: f32, schedule: Schedule) {
        let d = comp.width();
        let sockets: Vec<u32> = (0..d as u32).collect();
        let code = GeneralizedCode::new(d, &[(&sockets, comp.clone())]).unwrap();
        let codewords = enumerate_codewords(comp);

        let mut dec = code.component_decoder::<L>(scale, schedule, 1).unwrap();
        dec.set_early_termination(false);
        let mut ws = dec.workspace().unwrap();
        let mut out = vec![0u8; d];
        let _ = dec.decode_bits_into(obs, &mut out, &mut ws).unwrap();
        let post = ws.aposteriori().unwrap();

        let (oracle_ext, oracle_post_f64) =
            oracle_extrinsic_and_posterior(&codewords, obs, scale).expect("feasible test case");

        for i in 0..d {
            let expected_llr = obs[i].canonicalize().add_sat(oracle_ext[i]);
            assert_eq!(
                post[i], expected_llr,
                "coordinate {i} LLR mismatch (got {:?}, expected {:?})",
                post[i], expected_llr
            );
            if oracle_post_f64[i].is_infinite() {
                assert!(post[i].is_infinite());
                assert_eq!(post[i].is_negative(), oracle_post_f64[i].is_sign_negative());
            } else {
                assert!(
                    !post[i].is_infinite(),
                    "finite MAP posterior must not fabricate sentinel at coordinate {i}"
                );
                let tol = if core::any::TypeId::of::<L>() == core::any::TypeId::of::<f32>() {
                    1.0e-4f64
                } else {
                    1.5f64
                };
                assert!(
                    (f64::from(post[i].to_f32()) - oracle_post_f64[i]).abs() <= tol,
                    "coordinate {i} f64 MAP mismatch: got {}, expected {}",
                    post[i].to_f32(),
                    oracle_post_f64[i]
                );
            }
        }
    }

    #[test]
    fn exact_map_oracle_hamming_and_extended_hamming() {
        assert_send_sync::<ComponentDecoder<'_, f32>>();
        assert_send_sync::<ComponentWorkspace<f32>>();

        let h74 = LocalCode::hamming(3).unwrap();
        let h84 = LocalCode::extended_hamming(3).unwrap();

        // Finite f32 LLRs at scale = 1.0 and scale = 0.5 (including non-codeword & codeword inputs).
        let obs7_noncw = [1.2f32, -0.7, 0.35, 2.1, -1.4, 0.0, 0.85];
        let obs7_cw = [-2.3f32, -1.9, -1.7, 2.4, 1.8, 2.1, 1.5];
        verify_against_oracle(&h74, &obs7_noncw, 1.0, Schedule::Flooding);
        verify_against_oracle(&h74, &obs7_noncw, 0.5, Schedule::Layered);
        verify_against_oracle(&h74, &obs7_cw, 1.0, Schedule::Flooding);

        let obs8_noncw = [-0.6f32, 1.3, -1.1, 0.4, 0.9, -2.0, 1.7, -0.25];
        verify_against_oracle(&h84, &obs8_noncw, 1.0, Schedule::Flooding);
        verify_against_oracle(&h84, &obs8_noncw, 0.5, Schedule::Layered);

        // Fixed-point i8 (including noncanonical -128) and i16 quantization.
        let obs7_i8: [i8; 7] = [6, -128, 3, 12, -5, 0, 8];
        verify_against_oracle(&h74, &obs7_i8, 4.0, Schedule::Flooding);
        let obs8_i8: [i8; 8] = [-4, 11, -9, 3, 7, -14, 10, -2];
        verify_against_oracle(&h84, &obs8_i8, 4.0, Schedule::Flooding);

        let obs7_i16: [i16; 7] = [90, -55, 24, 140, -110, 0, 62];
        verify_against_oracle(&h74, &obs7_i16, 64.0, Schedule::Flooding);
        let obs8_i16: [i16; 8] = [-45, 85, -70, 30, 60, -130, 115, -18];
        verify_against_oracle(&h84, &obs8_i16, 64.0, Schedule::Flooding);

        // Hard ±INFINITY sentinels constraining partial support on [7,4] and [8,4].
        // Pins bits 0..=5 of [1, 1, 1, 0, 0, 0, 0] -> bit 6 uniquely forced to +INFINITY; bit 0 forced -INFINITY.
        let obs7_inf = [
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            0.0,
        ];
        verify_against_oracle(&h74, &obs7_inf, 1.0, Schedule::Flooding);

        // Partial pins leaving multiple valid codewords and mixed finite/sentinel posteriors.
        let obs8_inf = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.8,
            -0.4,
            1.1,
            f32::INFINITY,
            -0.7,
            0.5,
        ];
        verify_against_oracle(&h84, &obs8_inf, 1.0, Schedule::Flooding);

        let obs7_inf_i8 = [
            -<i8 as Llr>::INFINITY,
            <i8 as Llr>::INFINITY,
            7i8,
            -3,
            <i8 as Llr>::INFINITY,
            5,
            -4,
        ];
        verify_against_oracle(&h74, &obs7_inf_i8, 4.0, Schedule::Flooding);

        let obs8_inf_i16 = [
            <i16 as Llr>::INFINITY,
            -<i16 as Llr>::INFINITY,
            40i16,
            -25,
            60,
            <i16 as Llr>::INFINITY,
            -35,
            20,
        ];
        verify_against_oracle(&h84, &obs8_inf_i16, 64.0, Schedule::Flooding);

        // Cross-check single-parity local component against SingleParity::sum_product_scaled.
        let spc = LocalCode::single_parity(5).unwrap();
        let spc_code = GeneralizedCode::new(5, &[(&[0, 1, 2, 3, 4], spc)]).unwrap();
        let obs5 = [1.4f32, -0.9, 2.2, -1.7, 0.6];
        let mut comp_dec = spc_code
            .component_decoder::<f32>(0.5, Schedule::Flooding, 1)
            .unwrap();
        comp_dec.set_early_termination(false);
        let mut comp_ws = comp_dec.workspace().unwrap();
        let mut out5 = [0u8; 5];
        let _ = comp_dec
            .decode_bits_into(&obs5, &mut out5, &mut comp_ws)
            .unwrap();

        let mut sp_dec = spc_code
            .expanded_decoder::<f32>(SingleParity::sum_product_scaled(0.5), Schedule::Flooding, 1)
            .unwrap();
        sp_dec.set_early_termination(false);
        let mut sp_ws = sp_dec.workspace().unwrap();
        let _ = sp_dec
            .decode_bits_into(&obs5, &mut out5, &mut sp_ws)
            .unwrap();
        for (a, b) in comp_ws
            .aposteriori()
            .unwrap()
            .iter()
            .zip(sp_ws.aposteriori().unwrap())
        {
            assert!((a - b).abs() < 1.0e-5, "SPC mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn homogeneous_and_heterogeneous_gldpc_across_all_schedules() {
        let schedules = [
            Schedule::Flooding,
            Schedule::Layered,
            Schedule::Shuffled,
            Schedule::LayeredWindow { span: 1 },
            Schedule::LayeredWindow { span: 2 },
        ];

        // Homogeneous: two [7,4] Hamming super-checks sharing variable 0 over 13 variables.
        let h74 = LocalCode::hamming(3).unwrap();
        let homo_graph = TannerGraph::from_csr(
            13,
            &[0, 7, 14],
            &[0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12],
        )
        .unwrap();
        let homo_code = GeneralizedCode::homogeneous(homo_graph, h74.clone()).unwrap();
        let homo_cw = [1u8, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0];
        let mut homo_obs: Vec<f32> = homo_cw
            .iter()
            .map(|&b| if b == 0 { 4.0 } else { -4.0 })
            .collect();
        // Two flipped weak coordinates inside super-check 0 (var 0 shared, var 2 private).
        homo_obs[0] = 0.3;
        homo_obs[2] = 0.3;

        let expected_elems: Vec<Elem<Gf1>> = homo_cw
            .iter()
            .map(|&b| {
                if b == 0 {
                    Elem::<Gf1>::ZERO
                } else {
                    Elem::<Gf1>::ONE
                }
            })
            .collect();

        for &sched in &schedules {
            let dec = homo_code.component_decoder::<f32>(1.0, sched, 10).unwrap();
            let mut ws = dec.workspace().unwrap();
            assert_eq!(ws.variables(), 13);
            assert_eq!(ws.edges(), 14);
            assert_eq!(ws.max_check_degree(), 7);

            let mut soft_out = vec![Elem::<Gf1>::ZERO; 13];
            let res = dec
                .decode_soft_into(&homo_obs, &mut soft_out, &mut ws)
                .unwrap();
            assert!(res.is_verified(), "schedule {sched:?} failed to verify");
            assert_eq!(res.report().active_checks, 2);
            assert_eq!(res.report().satisfied_checks, 2);
            assert!(res.report().converged);
            assert_eq!(soft_out, expected_elems);
            assert_eq!(ws.hard_decisions(), Some(&homo_cw[..]));

            let mut bits_out = vec![9u8; 13];
            let res_bits = dec
                .decode_bits_into(&homo_obs, &mut bits_out, &mut ws)
                .unwrap();
            assert!(res_bits.is_verified());
            assert_eq!(bits_out, homo_cw);
        }

        // Heterogeneous: [7,4] Hamming + [8,4] extended Hamming + [4,3] SPC over 16 variables.
        let h84 = LocalCode::extended_hamming(3).unwrap();
        let spc4 = LocalCode::single_parity(4).unwrap();
        let hetero_code = GeneralizedCode::new(
            16,
            &[
                (&[0, 1, 2, 3, 4, 5, 6], h74),
                (&[0, 7, 8, 9, 10, 11, 12, 13], h84),
                (&[1, 7, 14, 15], spc4),
            ],
        )
        .unwrap();
        let cert = hetero_code.certify().unwrap();
        let enc = BinaryEncoder::new(&cert).unwrap();
        let mut enc_ws = enc.workspace().unwrap();
        let msg: Vec<u8> = (0..cert.dimension()).map(|i| (i & 1) as u8).collect();
        let mut hetero_cw = vec![0u8; 16];
        enc.encode_bits_into(&msg, &mut hetero_cw, &mut enc_ws)
            .unwrap();
        assert!(hetero_code.expanded().is_codeword_hard(&hetero_cw).unwrap());

        let mut hetero_obs: Vec<f32> = hetero_cw
            .iter()
            .map(|&b| if b == 0 { 4.0 } else { -4.0 })
            .collect();
        // Flip one coordinate per component check weakly.
        for &idx in &[2usize, 9, 14] {
            hetero_obs[idx] = if hetero_cw[idx] == 0 { -0.4 } else { 0.4 };
        }

        for &sched in &schedules {
            let dec = hetero_code
                .component_decoder::<f32>(1.0, sched, 12)
                .unwrap();
            let mut ws = dec.workspace().unwrap();
            let mut bits_out = vec![9u8; 16];
            let res = dec
                .decode_bits_into(&hetero_obs, &mut bits_out, &mut ws)
                .unwrap();
            assert!(res.is_verified(), "hetero schedule {sched:?} failed");
            assert_eq!(res.report().active_checks, 3);
            assert_eq!(res.report().satisfied_checks, 3);
            assert_eq!(bits_out, hetero_cw);
        }

        // Zero iteration budget on unsatisfied input yields Outcome::Tentative.
        let mut zero_iter_dec = homo_code
            .component_decoder::<f32>(1.0, Schedule::Flooding, 0)
            .unwrap();
        let mut ws = zero_iter_dec.workspace().unwrap();
        let mut soft_tent = vec![Elem::<Gf1>::ZERO; 13];
        let tent = zero_iter_dec
            .decode_soft_into(&homo_obs, &mut soft_tent, &mut ws)
            .unwrap();
        assert!(!tent.is_verified());
        assert!(!tent.report().converged);
        assert_eq!(tent.report().iterations, 0);
        assert!(tent.report().satisfied_checks < 2);
        zero_iter_dec.set_max_iterations(4);
        assert!(
            zero_iter_dec
                .decode_soft_into(&homo_obs, &mut soft_tent, &mut ws)
                .unwrap()
                .is_verified()
        );
    }

    #[test]
    fn rank_zero_and_redundant_same_degree_components() {
        let h_zero = BitMatrix::zeros(2, 4).unwrap();
        let comp_zero = LocalCode::from_parity_check(h_zero).unwrap();
        assert_eq!(comp_zero.rank(), 0);

        let code = GeneralizedCode::new(4, &[(&[0, 1, 2, 3], comp_zero)]).unwrap();
        let mut dec = code
            .component_decoder::<f32>(1.0, Schedule::Flooding, 2)
            .unwrap();
        dec.set_early_termination(false);
        let mut ws = dec.workspace().unwrap();
        let obs = [1.5f32, -2.0, f32::INFINITY, f32::NEG_INFINITY];
        let mut out = [9u8; 4];
        let res = dec.decode_bits_into(&obs, &mut out, &mut ws).unwrap();
        assert!(res.is_verified());
        assert_eq!(out, [0, 1, 0, 1]);
        assert_eq!(ws.aposteriori(), Some(&obs[..]));

        // Two degree-7 checks sharing the exact canonical RREF (second has redundant + zero rows).
        let h74 = LocalCode::hamming(3).unwrap();
        let mut h_red = BitMatrix::zeros(5, 7).unwrap();
        for r in 0..3 {
            for c in 0..7 {
                if h74.raw_matrix().get(r, c) {
                    h_red.set(r, c, true);
                }
            }
        }
        for c in 0..7 {
            let v = h74.raw_matrix().get(0, c) ^ h74.raw_matrix().get(2, c);
            h_red.set(3, c, v);
        }
        let comp_red = LocalCode::from_parity_check(h_red).unwrap();
        let red_code = GeneralizedCode::new(
            13,
            &[
                (&[0, 1, 2, 3, 4, 5, 6], h74),
                (&[0, 7, 8, 9, 10, 11, 12], comp_red),
            ],
        )
        .unwrap();
        let dec_red = red_code
            .component_decoder::<f32>(1.0, Schedule::Layered, 4)
            .unwrap();
        let mut ws_red = dec_red.workspace().unwrap();
        let mut out_red = [0u8; 13];
        assert!(
            dec_red
                .decode_bits_into(&[2.0; 13], &mut out_red, &mut ws_red)
                .unwrap()
                .is_verified()
        );
    }

    #[test]
    fn infeasible_component_and_empty_support_preserve_outputs_and_recover() {
        let h74 = LocalCode::hamming(3).unwrap();
        let graph = TannerGraph::from_csr(
            13,
            &[0, 7, 14],
            &[0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12],
        )
        .unwrap();
        let code = GeneralizedCode::homogeneous(graph, h74).unwrap();

        // Weight-1 hard support on check 0 violates minimum distance 3 of Hamming [7,4].
        let infeasible_obs = [
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            3.0,
            3.0,
            3.0,
            3.0,
            3.0,
            3.0,
        ];

        for sched in [
            Schedule::Flooding,
            Schedule::Layered,
            Schedule::Shuffled,
            Schedule::LayeredWindow { span: 1 },
        ] {
            let dec = code.component_decoder::<f32>(1.0, sched, 4).unwrap();
            let mut ws = dec.workspace().unwrap();
            // Seed workspace with a successful decode first to ensure failure clears it cleanly.
            let mut soft = [Elem::<Gf1>::ZERO; 13];
            assert!(
                dec.decode_soft_into(&[2.0; 13], &mut soft, &mut ws)
                    .unwrap()
                    .is_verified()
            );
            assert!(ws.aposteriori().is_some());

            let mut sentinel_soft = [Elem::<Gf1>::ONE; 13];
            let err = dec
                .decode_soft_into(&infeasible_obs, &mut sentinel_soft, &mut ws)
                .unwrap_err();
            assert_eq!(err, Error::InfeasibleComponent { degree: 7 });
            assert_eq!(sentinel_soft, [Elem::<Gf1>::ONE; 13]);
            assert!(ws.aposteriori().is_none());
            assert!(ws.hard_decisions().is_none());

            // Subsequent valid decode on the same workspace succeeds without corruption.
            let mut bits = [9u8; 13];
            let ok = dec
                .decode_bits_into(&[3.0; 13], &mut bits, &mut ws)
                .unwrap();
            assert!(ok.is_verified());
            assert_eq!(bits, [0u8; 13]);
            assert!(ws.aposteriori().is_some());
        }

        // Fixed-point i8 infeasible check also leaves out untouched.
        let dec_i8 = code
            .component_decoder::<i8>(4.0, Schedule::Flooding, 4)
            .unwrap();
        let mut ws_i8 = dec_i8.workspace().unwrap();
        let inf_i8 = [
            <i8 as Llr>::INFINITY,
            <i8 as Llr>::INFINITY,
            <i8 as Llr>::INFINITY,
            -<i8 as Llr>::INFINITY,
            <i8 as Llr>::INFINITY,
            <i8 as Llr>::INFINITY,
            <i8 as Llr>::INFINITY,
            8,
            8,
            8,
            8,
            8,
            8,
        ];
        let mut bits_i8 = [7u8; 13];
        assert_eq!(
            dec_i8
                .decode_bits_into(&inf_i8, &mut bits_i8, &mut ws_i8)
                .unwrap_err(),
            Error::InfeasibleComponent { degree: 7 }
        );
        assert_eq!(bits_i8, [7u8; 13]);
        assert!(ws_i8.aposteriori().is_none());

        // Variable-node contradiction (EmptySupport) when two locally feasible checks disagree on ±INF.
        let rep = LocalCode::single_parity(2).unwrap();
        let chain = GeneralizedCode::new(3, &[(&[0, 1], rep.clone()), (&[1, 2], rep)]).unwrap();
        let dec_chain = chain
            .component_decoder::<f32>(1.0, Schedule::Flooding, 4)
            .unwrap();
        let mut ws_chain = dec_chain.workspace().unwrap();
        let mut out_chain = [5u8; 3];
        let err_chain = dec_chain
            .decode_bits_into(
                &[f32::INFINITY, 0.0, f32::NEG_INFINITY],
                &mut out_chain,
                &mut ws_chain,
            )
            .unwrap_err();
        assert_eq!(
            err_chain,
            Error::BeliefPropagation(DecodeError::EmptySupport { variable: 1 })
        );
        assert_eq!(out_chain, [5u8; 3]);
        assert!(ws_chain.aposteriori().is_none());
    }

    #[test]
    fn validation_errors_accessors_and_edge_cases() {
        // AmbiguousComponentRule: two degree-7 checks with distinct subspaces.
        let h74 = LocalCode::hamming(3).unwrap();
        let spc7 = LocalCode::single_parity(7).unwrap();
        let ambig = GeneralizedCode::new(
            14,
            &[
                (&[0, 1, 2, 3, 4, 5, 6], h74.clone()),
                (&[7, 8, 9, 10, 11, 12, 13], spc7),
            ],
        )
        .unwrap();
        assert_eq!(
            ComponentDecoder::<f32>::new(&ambig, 1.0, Schedule::Layered, 4).unwrap_err(),
            Error::AmbiguousComponentRule { degree: 7 }
        );

        // ComponentStateSpace: rank > MAX_COMPONENT_RANK.
        let over_rank = MAX_COMPONENT_RANK + 1;
        let over_width = over_rank + 1;
        let mut h_over = BitMatrix::zeros(over_rank, over_width).unwrap();
        for r in 0..over_rank {
            h_over.set(r, r, true);
            h_over.set(r, over_width - 1, true);
        }
        let over_comp = LocalCode::from_parity_check(h_over).unwrap();
        let sockets: Vec<u32> = (0..over_width as u32).collect();
        let over_code = GeneralizedCode::new(over_width, &[(&sockets, over_comp)]).unwrap();
        assert_eq!(
            ComponentDecoder::<f32>::new(&over_code, 1.0, Schedule::Layered, 4).unwrap_err(),
            Error::ComponentStateSpace {
                degree: over_width,
                rank: over_rank,
            }
        );

        // Exact boundary rank == MAX_COMPONENT_RANK works cleanly.
        let max_width = MAX_COMPONENT_RANK + 1;
        let mut h_max = BitMatrix::zeros(MAX_COMPONENT_RANK, max_width).unwrap();
        for r in 0..MAX_COMPONENT_RANK {
            h_max.set(r, r, true);
            h_max.set(r, max_width - 1, true);
        }
        let max_comp = LocalCode::from_parity_check(h_max).unwrap();
        let max_sockets: Vec<u32> = (0..max_width as u32).collect();
        let max_code = GeneralizedCode::new(max_width, &[(&max_sockets, max_comp)]).unwrap();
        let max_dec = ComponentDecoder::<f32>::new(&max_code, 1.0, Schedule::Layered, 2).unwrap();
        let mut max_ws = max_dec.workspace().unwrap();
        let mut max_out = vec![1u8; max_width];
        assert!(
            max_dec
                .decode_bits_into(&vec![2.0; max_width], &mut max_out, &mut max_ws)
                .unwrap()
                .is_verified()
        );
        assert_eq!(max_out, vec![0u8; max_width]);

        // InvalidScheduleSpan at construction and via set_schedule.
        let single_code = GeneralizedCode::new(7, &[(&[0, 1, 2, 3, 4, 5, 6], h74)]).unwrap();
        assert_eq!(
            ComponentDecoder::<f32>::new(&single_code, 1.0, Schedule::LayeredWindow { span: 0 }, 4)
                .unwrap_err(),
            Error::BeliefPropagation(DecodeError::InvalidScheduleSpan)
        );

        let mut dec =
            ComponentDecoder::<f32>::new(&single_code, 0.75, Schedule::Layered, 8).unwrap();
        assert_eq!(dec.code(), &single_code);
        assert!((dec.scale() - 0.75).abs() < f32::EPSILON);
        assert_eq!(dec.schedule(), Schedule::Layered);
        assert_eq!(dec.max_iterations(), 8);
        assert!(dec.early_termination());
        assert_eq!(dec.syndrome_cadence(), NonZeroU32::new(2).unwrap());

        assert_eq!(
            dec.set_schedule(Schedule::LayeredWindow { span: 0 }),
            Err(Error::BeliefPropagation(DecodeError::InvalidScheduleSpan))
        );
        dec.set_schedule(Schedule::Flooding).unwrap();
        dec.set_max_iterations(10);
        dec.set_early_termination(false);
        dec.set_syndrome_cadence(NonZeroU32::new(3).unwrap());
        assert_eq!(dec.schedule(), Schedule::Flooding);
        assert_eq!(dec.max_iterations(), 10);
        assert!(!dec.early_termination());
        assert_eq!(dec.syndrome_cadence(), NonZeroU32::new(3).unwrap());

        let mut ws = dec.workspace().unwrap();
        let ws_clone = ws.clone();
        dec.validate_workspace(&ws_clone);
        ws.reset();
        assert!(ws.aposteriori().is_none());
        assert!(!format!("{dec:?}").is_empty());
        assert!(!format!("{ws:?}").is_empty());

        // Empty super-check endpoint decodes trivially.
        let empty = GeneralizedCode::new(3, &[]).unwrap();
        let empty_dec = empty
            .component_decoder::<f32>(1.0, Schedule::Flooding, 4)
            .unwrap();
        let mut empty_ws = empty_dec.workspace().unwrap();
        let mut empty_out = [0u8; 3];
        let empty_res = empty_dec
            .decode_bits_into(&[1.0, -1.0, 2.0], &mut empty_out, &mut empty_ws)
            .unwrap();
        assert!(empty_res.is_verified());
        assert_eq!(empty_res.report().active_checks, 0);
        assert_eq!(empty_out, [0, 1, 0]);

        // Direct coverage of ComponentAdapter::satisfied and ComponentCheckProbe.
        let probe = ComponentCheckProbe;
        let mut dummy = [0.0f32; 2];
        <ComponentCheckProbe as CheckNode<f32>>::update(&probe, &mut dummy);
        assert!(!<ComponentCheckProbe as CheckNode<f32>>::satisfied(
            &probe,
            &mut [false, true].into_iter(),
        ));
        let infeasible = Cell::new(None);
        let mut trellis = ws.trellis.clone();
        let scratch = RefCell::new(&mut trellis);
        let adapter = ComponentAdapter {
            code: &single_code,
            tables: &dec.tables,
            scale: dec.scale,
            infeasible: &infeasible,
            scratch: &scratch,
        };
        assert!(<ComponentAdapter<'_, '_, '_> as CheckNode<f32>>::satisfied(
            &adapter,
            &mut [true, true, true, false, false, false, false].into_iter(),
        ));
        assert!(
            !<ComponentAdapter<'_, '_, '_> as CheckNode<f32>>::satisfied(
                &adapter,
                &mut [true, false, false, false, false, false, false].into_iter(),
            )
        );
        assert!(
            !<ComponentAdapter<'_, '_, '_> as CheckNode<f32>>::satisfied(
                &adapter,
                &mut [false, false].into_iter(),
            )
        );
        assert!(
            !<ComponentAdapter<'_, '_, '_> as CheckNode<f32>>::satisfied(
                &adapter,
                &mut (0..260).map(|_| false),
            )
        );
    }

    #[test]
    #[should_panic(expected = "ComponentDecoder::new: scale must be finite and positive")]
    fn new_panics_on_zero_scale() {
        let code = GeneralizedCode::new(3, &[]).unwrap();
        let _ = ComponentDecoder::<f32>::new(&code, 0.0, Schedule::Flooding, 4);
    }

    #[test]
    #[should_panic(expected = "ComponentDecoder::new: scale must be finite and positive")]
    fn new_panics_on_non_finite_scale() {
        let code = GeneralizedCode::new(3, &[]).unwrap();
        let _ = ComponentDecoder::<f32>::new(&code, f32::NAN, Schedule::Flooding, 4);
    }

    #[test]
    #[should_panic(expected = "ComponentDecoder::new: scale must be finite and positive")]
    fn new_panics_on_negative_scale() {
        let code = GeneralizedCode::new(3, &[]).unwrap();
        let _ = ComponentDecoder::<f32>::new(&code, -1.0, Schedule::Flooding, 4);
    }

    #[test]
    #[should_panic(expected = "ComponentDecoder::validate_workspace: workspace")]
    fn validate_workspace_panics_for_other_decoder() {
        let h74 = LocalCode::hamming(3).unwrap();
        let code = GeneralizedCode::new(7, &[(&[0, 1, 2, 3, 4, 5, 6], h74)]).unwrap();
        let dec_a = ComponentDecoder::<f32>::new(&code, 1.0, Schedule::Layered, 4).unwrap();
        let dec_b = ComponentDecoder::<f32>::new(&code, 1.0, Schedule::Layered, 4).unwrap();
        let ws_b = dec_b.workspace().unwrap();
        dec_a.validate_workspace(&ws_b);
    }

    #[test]
    #[should_panic(
        expected = "ComponentDecoder::decode_soft_into: observation length 3 does not match code length 7"
    )]
    fn decode_soft_panics_on_observation_length_mismatch() {
        let h74 = LocalCode::hamming(3).unwrap();
        let code = GeneralizedCode::new(7, &[(&[0, 1, 2, 3, 4, 5, 6], h74)]).unwrap();
        let dec = ComponentDecoder::<f32>::new(&code, 1.0, Schedule::Layered, 4).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut out = [Elem::<Gf1>::ZERO; 7];
        let _ = dec.decode_soft_into(&[1.0; 3], &mut out, &mut ws);
    }

    #[test]
    fn high_magnitude_llrs_exercise_log_domain_fallback_and_infeasibility() {
        let h74 = LocalCode::hamming(3).unwrap();
        let code = GeneralizedCode::new(7, &[(&[0, 1, 2, 3, 4, 5, 6], h74)]).unwrap();
        let dec = ComponentDecoder::<f32>::new(&code, 1.0, Schedule::Layered, 4).unwrap();
        let mut ws = dec.workspace().unwrap();
        // sum(|ell|) = 7 * 100 = 700 > 200 triggers the log-domain trellis path.
        let mut obs = [100.0f32; 7];
        obs[0] = -40.0;
        let mut out = [0u8; 7];
        let res = dec.decode_bits_into(&obs, &mut out, &mut ws).unwrap();
        assert!(res.is_verified());
        assert_eq!(out, [0u8; 7]);

        // Infeasible hard pins on the log-domain path.
        let mut bad = [100.0f32; 7];
        bad[0] = f32::INFINITY;
        bad[1] = f32::INFINITY;
        bad[2] = f32::INFINITY;
        bad[3] = f32::NEG_INFINITY;
        bad[4] = f32::INFINITY;
        bad[5] = f32::INFINITY;
        bad[6] = f32::INFINITY;
        let mut sentinel = [7u8; 7];
        assert_eq!(
            dec.decode_bits_into(&bad, &mut sentinel, &mut ws),
            Err(Error::InfeasibleComponent { degree: 7 })
        );
        assert_eq!(sentinel, [7u8; 7]);
    }

    #[test]
    #[should_panic(
        expected = "ComponentDecoder::decode_bits_into: out length 5 does not match code length 7"
    )]
    fn decode_bits_panics_on_out_length_mismatch() {
        let h74 = LocalCode::hamming(3).unwrap();
        let code = GeneralizedCode::new(7, &[(&[0, 1, 2, 3, 4, 5, 6], h74)]).unwrap();
        let dec = ComponentDecoder::<f32>::new(&code, 1.0, Schedule::Layered, 4).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut out = [0u8; 5];
        let _ = dec.decode_bits_into(&[1.0; 7], &mut out, &mut ws);
    }
}
