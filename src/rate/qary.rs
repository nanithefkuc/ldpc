use super::plan::{RatePlan, transmit_elems_into, validate_harq_schedule};
use crate::alloc_util::alloc_boxed_filled;
use crate::error::Error;
use alloc::boxed::Box;
use fgf::{Elem, Field, FieldElem};
use ratematch::schedule::{Schedule, Shortening};
use softmetric::MetricError;
use softmetric::qary::{QarySlab, QaryView};

const STACK_ZERO_ORDER: usize = 256;
const ZERO_ROW: [f32; STACK_ZERO_ORDER] = [0.0; STACK_ZERO_ORDER];

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn project_qary_diff(acc: f64, row_max: f64) -> f32 {
    if acc == f64::NEG_INFINITY {
        f32::NEG_INFINITY
    } else {
        let diff = (acc - row_max) as f32;
        if diff == 0.0 {
            0.0
        } else if diff == f32::NEG_INFINITY || diff < -f32::MAX {
            -f32::MAX
        } else {
            diff
        }
    }
}

/// Gathers transmitted weighted [`Elem<F>`] symbols from `codeword` into `out`
/// according to `plan`.
///
/// Verifies zero-shortening filler constraints (`codeword[s].is_zero()`) across
/// all shortened coordinates before modifying `out`.
///
/// # Errors
///
/// Returns [`Error::FillerMismatch`] naming the smallest shortened coordinate
/// holding a nonzero symbol; `out` is left untouched on error.
///
/// # Panics
///
/// Panics if `codeword.len() != plan.code_len()` or `out.len() != plan.tx_len()`.
#[track_caller]
pub fn transmit_weighted_into<F: Field>(
    plan: &RatePlan,
    codeword: &[Elem<F>],
    out: &mut [Elem<F>],
) -> Result<(), Error> {
    transmit_elems_into("transmit_weighted_into", plan, codeword, out)
}

/// Dematches and combines single-shot q-ary log-likelihood rows into mother-domain
/// coordinate-major `out`.
///
/// Allocates zero heap memory and is globally transactional:
/// - Pass 1 scans all multi-observation fibres (`fibre.len() > 1`) in ascending
///   coordinate order and returns [`Error::ContradictoryEvidence`] without
///   touching `out` if any coordinate has empty surviving symbol support.
/// - Pass 2 writes normalized rows (`0.0` at [`Elem::ZERO`] and `-∞` elsewhere
///   for shortened coordinates; all `0.0` for punctured coordinates; direct copy
///   for single observations; widened `f64` sums normalized with `-f32::MAX`
///   underflow clamping for multi-observation fibres).
///
/// # Errors
///
/// Returns [`Error::Metric`] (`MetricError::OrderTooLarge`) if `F::ORDER`
/// exceeds `usize`, or [`Error::ContradictoryEvidence`] naming the smallest
/// mother coordinate whose combined symbol support is empty.
///
/// # Panics
///
/// Panics if `received.rows() != plan.tx_len()`, `plan.code_len() * q`
/// overflows `usize`, or `out.len() != plan.code_len() * q`.
#[track_caller]
pub fn dematch_qary_into<F: Field>(
    plan: &RatePlan,
    received: QaryView<'_, F>,
    out: &mut [f32],
) -> Result<(), Error> {
    let order = usize::try_from(F::ORDER)
        .map_err(|_| Error::Metric(MetricError::OrderTooLarge { order: F::ORDER }))?;
    let n = plan.code_len();
    let m = plan.tx_len();
    assert_eq!(
        received.rows(),
        m,
        "dematch_qary_into: received rows {} does not match tx_len {m}",
        received.rows()
    );
    let expected_out = n
        .checked_mul(order)
        .expect("dematch_qary_into: code_len * order overflows usize");
    assert_eq!(
        out.len(),
        expected_out,
        "dematch_qary_into: out length {} does not match code_len * order ({expected_out})",
        out.len()
    );

    let schedule = plan.schedule();
    let shortening = plan.shortening();
    let rx = received.as_slice();
    let zero_idx =
        usize::try_from(Elem::<F>::ZERO.to_index()).expect("validated field order fits usize");

    if schedule.is_injective() {
        if order <= STACK_ZERO_ORDER {
            schedule.scatter_rows_into(rx, order, &ZERO_ROW[..order], out);
        } else {
            out.fill(0.0);
            for (j, &code_idx) in schedule.tx_to_code().iter().enumerate() {
                let dst_off = code_idx as usize * order;
                let src_off = j * order;
                out[dst_off..dst_off + order].copy_from_slice(&rx[src_off..src_off + order]);
            }
        }
        for &s in shortening.indices() {
            let coord = s as usize;
            let dst = &mut out[coord * order..(coord + 1) * order];
            dst.fill(f32::NEG_INFINITY);
            dst[zero_idx] = 0.0;
        }
        return Ok(());
    }

    // Pass 1: globally transactional empty-support preflight across all coordinates.
    for i in 0..n {
        let fibre = schedule.fibre(i);
        if fibre.len() <= 1 {
            continue;
        }
        let any_survives = (0..order).any(|sym| {
            fibre
                .iter()
                .all(|&j| rx[j as usize * order + sym] != f32::NEG_INFINITY)
        });
        if !any_survives {
            return Err(Error::ContradictoryEvidence { coordinate: i });
        }
    }

    // Pass 2: normalize and write each coordinate row without allocating.
    let has_shortening = !shortening.is_empty();
    for (i, dst) in out.chunks_exact_mut(order).enumerate() {
        if has_shortening && shortening.contains(i) {
            dst.fill(f32::NEG_INFINITY);
            dst[zero_idx] = 0.0;
            continue;
        }
        let fibre = schedule.fibre(i);
        if fibre.is_empty() {
            dst.fill(0.0);
        } else if fibre.len() == 1 {
            let j = fibre[0] as usize;
            dst.copy_from_slice(&rx[j * order..(j + 1) * order]);
        } else {
            let mut max_val = f64::NEG_INFINITY;
            for sym in 0..order {
                let mut sum = 0.0f64;
                for &j in fibre {
                    let v = rx[j as usize * order + sym];
                    if v == f32::NEG_INFINITY {
                        sum = f64::NEG_INFINITY;
                        break;
                    }
                    sum += f64::from(v);
                }
                if sum > max_val {
                    max_val = sum;
                }
            }
            debug_assert!(max_val.is_finite());

            for (sym, slot) in dst.iter_mut().enumerate() {
                let mut sum = 0.0f64;
                for &j in fibre {
                    let v = rx[j as usize * order + sym];
                    if v == f32::NEG_INFINITY {
                        sum = f64::NEG_INFINITY;
                        break;
                    }
                    sum += f64::from(v);
                }
                *slot = project_qary_diff(sum, max_val);
            }
        }
    }

    Ok(())
}

/// Stateful multi-round non-binary q-ary HARQ log-likelihood combiner.
///
/// Accumulates widened `f64` per-symbol log-likelihood sums across rounds,
/// stages each round in preallocated buffers so any contradiction leaves state
/// untouched, and exposes the normalized mother-domain [`QaryView`] via
/// [`Self::channel`].
#[derive(Debug, PartialEq)]
pub struct QaryHarq<F: Field> {
    shortening: Shortening,
    order: usize,
    accumulated: Box<[f64]>,
    staged_acc: Box<[f64]>,
    obs_count: Box<[u32]>,
    row_buf: Box<[f32]>,
    channel: QarySlab<F>,
    rounds: u32,
    max_obs: u32,
}

impl<F: Field> QaryHarq<F> {
    /// Allocates a q-ary HARQ combiner for `shortening.code_len()` mother
    /// coordinates, pre-seeding shortened coordinates with certainty at
    /// [`Elem::ZERO`].
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::Metric`] (`MetricError::OrderTooLarge`) if `F::ORDER` exceeds `usize`,
    /// - [`Error::Capacity`] if `code_len * F::ORDER` overflows `usize`,
    /// - [`Error::Allocation`] or [`Error::Metric`] if buffer reservation fails.
    pub fn new(shortening: Shortening) -> Result<Self, Error> {
        let order = usize::try_from(F::ORDER)
            .map_err(|_| Error::Metric(MetricError::OrderTooLarge { order: F::ORDER }))?;
        let n = shortening.code_len();
        let total = n.checked_mul(order).ok_or(Error::Capacity {
            rows: n,
            cols: order,
        })?;
        let accumulated = alloc_boxed_filled(total, 0.0f64)?;
        let staged_acc = alloc_boxed_filled(total, 0.0f64)?;
        let obs_count = alloc_boxed_filled(n, 0u32)?;
        let row_buf = alloc_boxed_filled(order, 0.0f32)?;
        let channel = QarySlab::<F>::uniform(n)?;
        let mut harq = Self {
            shortening,
            order,
            accumulated,
            staged_acc,
            obs_count,
            row_buf,
            channel,
            rounds: 0,
            max_obs: 0,
        };
        harq.reset();
        Ok(harq)
    }

    /// Resets accumulated observations and rounds to zero while restoring
    /// shortened zero-symbol certainty and retaining heap buffers.
    pub fn reset(&mut self) {
        self.accumulated.fill(0.0);
        self.staged_acc.fill(0.0);
        self.obs_count.fill(0);
        self.row_buf.fill(0.0);
        let zero_idx =
            usize::try_from(Elem::<F>::ZERO.to_index()).expect("validated field order fits usize");
        let mut view_mut = self.channel.as_view_mut();
        view_mut.fill_uniform();
        for &s in self.shortening.indices() {
            let coord = s as usize;
            let row = &mut self.accumulated[coord * self.order..(coord + 1) * self.order];
            row.fill(f64::NEG_INFINITY);
            row[zero_idx] = 0.0;
            view_mut.set_row_certain(coord, Elem::<F>::ZERO);
        }
        self.rounds = 0;
        self.max_obs = 0;
    }

    /// Transactionally combines one retransmission round `(schedule, received)`
    /// into the q-ary HARQ state without allocating.
    ///
    /// Checks follow exact precedence:
    /// 1. `received.rows() != schedule.tx_len()` panics (`E3`).
    /// 2. `schedule.code_len() != self.shortening().code_len()` returns
    ///    [`Error::IncompatibleRound`].
    /// 3. Invalid shortening overlap returns [`Error::RateMatch`].
    /// 4. Round or per-coordinate [`MAX_EVIDENCE_OBS`](super::MAX_EVIDENCE_OBS)
    ///    overflow returns [`Error::EvidenceCapacity`].
    /// 5. Empty surviving symbol support on any mother coordinate returns
    ///    [`Error::ContradictoryEvidence`] at the smallest offending coordinate.
    ///
    /// On any `Err`, all accumulators, counts, rounds, and [`Self::channel`]
    /// remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::IncompatibleRound`], [`Error::RateMatch`],
    /// [`Error::EvidenceCapacity`], [`Error::ContradictoryEvidence`], or
    /// [`Error::Metric`].
    ///
    /// # Panics
    ///
    /// Panics if `received.rows() != schedule.tx_len()`.
    #[track_caller]
    pub fn combine(&mut self, schedule: &Schedule, received: QaryView<'_, F>) -> Result<(), Error> {
        assert_eq!(
            received.rows(),
            schedule.tx_len(),
            "QaryHarq::combine: received rows {} does not match schedule tx_len {}",
            received.rows(),
            schedule.tx_len()
        );
        validate_harq_schedule(
            &self.shortening,
            self.rounds,
            &self.obs_count,
            self.max_obs,
            schedule,
        )?;

        let order = self.order;
        let n = self.shortening.code_len();
        if self.rounds == 0 && schedule.is_injective() {
            let rx = received.as_slice();
            let mut view_mut = self.channel.as_view_mut();
            for (j, &code_idx) in schedule.tx_to_code().iter().enumerate() {
                let i = code_idx as usize;
                let rx_row = &rx[j * order..(j + 1) * order];
                let acc_row = &mut self.accumulated[i * order..(i + 1) * order];
                for (acc_slot, &rx_val) in acc_row.iter_mut().zip(rx_row) {
                    *acc_slot = if rx_val == f32::NEG_INFINITY {
                        f64::NEG_INFINITY
                    } else {
                        f64::from(rx_val)
                    };
                }
                self.obs_count[i] = 1;
                view_mut.set_row_log_likelihoods(i, rx_row)?;
            }
            if !schedule.tx_to_code().is_empty() {
                self.max_obs = 1;
            }
            self.rounds = 1;
            return Ok(());
        }

        self.staged_acc.copy_from_slice(&self.accumulated);
        schedule.accumulate_rows_assign(
            received.as_slice(),
            order,
            &mut self.staged_acc,
            |acc_row, rx_row| {
                for (acc_slot, &rx_val) in acc_row.iter_mut().zip(rx_row) {
                    if rx_val == f32::NEG_INFINITY {
                        *acc_slot = f64::NEG_INFINITY;
                    } else if *acc_slot != f64::NEG_INFINITY {
                        *acc_slot += f64::from(rx_val);
                    }
                }
            },
        );

        for i in 0..n {
            let row = &self.staged_acc[i * order..(i + 1) * order];
            let mut row_max = f64::NEG_INFINITY;
            for &v in row {
                if v > row_max {
                    row_max = v;
                }
            }
            if !row_max.is_finite() {
                return Err(Error::ContradictoryEvidence { coordinate: i });
            }
        }

        core::mem::swap(&mut self.accumulated, &mut self.staged_acc);
        let mut max_obs = self.max_obs;
        for i in 0..n {
            let mult = schedule.multiplicity(i);
            if mult == 0 {
                continue;
            }
            let count = self.obs_count[i]
                + u32::try_from(mult).expect("validated round multiplicity fits u32");
            self.obs_count[i] = count;
            if count > max_obs {
                max_obs = count;
            }
            let acc_row = &self.accumulated[i * order..(i + 1) * order];
            let mut row_max = f64::NEG_INFINITY;
            for &v in acc_row {
                if v > row_max {
                    row_max = v;
                }
            }
            for (dst, &acc) in self.row_buf.iter_mut().zip(acc_row) {
                *dst = project_qary_diff(acc, row_max);
            }
            self.channel
                .as_view_mut()
                .set_row_log_likelihoods(i, &self.row_buf)?;
        }
        self.max_obs = max_obs;
        self.rounds += 1;
        Ok(())
    }

    /// Borrows the configured mother-domain [`Shortening`] annotation.
    #[inline]
    #[must_use]
    pub const fn shortening(&self) -> &Shortening {
        &self.shortening
    }

    /// Number of successfully combined HARQ rounds.
    #[inline]
    #[must_use]
    pub const fn rounds(&self) -> u32 {
        self.rounds
    }

    /// Borrows the normalized mother-domain channel log-likelihood view.
    #[inline]
    #[must_use]
    pub fn channel(&self) -> QaryView<'_, F> {
        self.channel.as_view()
    }

    /// Number of received channel observations accumulated at mother `coordinate`.
    ///
    /// # Panics
    ///
    /// Panics if `coordinate >= self.shortening().code_len()`.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn observation_count(&self, coordinate: usize) -> u32 {
        let bound = self.shortening.code_len();
        assert!(
            coordinate < bound,
            "QaryHarq::observation_count: coordinate {coordinate} out of range for code_len {bound}"
        );
        self.obs_count[coordinate]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rate::plan::MAX_EVIDENCE_OBS;
    use alloc::vec;
    use fgf::FiniteField;
    use fgf::binary::{Normal, Polynomial, Rijndael64};
    use fgf::extension::Extension;
    use ratematch::RateMatchError;

    type Gf4 = FiniteField<2, 2, Polynomial<0x7>>;
    type Gf4Normal = FiniteField<2, 2, Normal<0x7, 2>>;
    type Gf9 = FiniteField<2, 9, Polynomial<0x203>>;
    type Gf64Tower = FiniteField<2, 64, Extension<Rijndael64, 2>>;

    #[test]
    fn transmit_weighted_checks_shortening_filler_first() {
        let sched = Schedule::from_indices(4, &[2, 1]).unwrap();
        let sh = Shortening::new(4, &[3, 0]).unwrap();
        let plan = RatePlan::new(sched, sh).unwrap();

        let s1 = Elem::<Gf4>::from_index(1).unwrap();
        let s2 = Elem::<Gf4>::from_index(2).unwrap();
        let cw = [Elem::<Gf4>::ZERO, s1, s2, Elem::<Gf4>::ZERO];
        let mut out = [Elem::<Gf4>::ZERO; 2];
        transmit_weighted_into(&plan, &cw, &mut out).unwrap();
        assert_eq!(out, [s2, s1]);

        let bad_cw = [s1, s1, s2, s2];
        let sentinel = [s2; 2];
        let mut fail_out = sentinel;
        assert_eq!(
            transmit_weighted_into(&plan, &bad_cw, &mut fail_out),
            Err(Error::FillerMismatch { coordinate: 0 })
        );
        assert_eq!(fail_out, sentinel);
    }

    #[test]
    fn dematch_qary_covers_all_modes_clamping_and_late_contradiction_rollback() {
        assert_eq!(
            QaryHarq::<Gf64Tower>::new(Shortening::new(0, &[]).unwrap()).unwrap_err(),
            Error::Metric(MetricError::OrderTooLarge {
                order: Gf64Tower::ORDER
            })
        );

        // Empty endpoint: code_len = 0, tx_len = 0
        let empty_plan = RatePlan::unshortened(Schedule::identity(0).unwrap()).unwrap();
        let empty_rx = QarySlab::<Gf4>::uniform(0).unwrap();
        dematch_qary_into(&empty_plan, empty_rx.as_view(), &mut []).unwrap();

        // coord 0: shortened -> [0.0, -inf, -inf, -inf]
        // coord 1: punctured -> [0.0, 0.0, 0.0, 0.0]
        // coord 2: single obs -> copied
        // coord 3: multi obs -> widened sum with underflow clamping to -f32::MAX
        let sched = Schedule::from_indices(4, &[3, 2, 3]).unwrap();
        let sh = Shortening::new(4, &[0]).unwrap();
        let plan = RatePlan::new(sched, sh).unwrap();

        let rx = QarySlab::<Gf4Normal>::from_log_likelihoods(&[
            0.0,
            -2.0e38,
            -2.5,
            f32::NEG_INFINITY, // coord 3 obs 0
            -1.0,
            0.0,
            -3.0,
            -4.0, // coord 2 obs 0
            0.0,
            -2.0e38,
            -1.5,
            -2.0, // coord 3 obs 1 -> sym 0 = 0.0, sym 1 = -4e38 -> -f32::MAX, sym 2 = -4.0
        ])
        .unwrap();
        let mut out = [99.0f32; 16];
        dematch_qary_into(&plan, rx.as_view(), &mut out).unwrap();
        assert_eq!(
            &out[0..4],
            &[0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY]
        );
        assert_eq!(&out[4..8], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(&out[8..12], &[-1.0, 0.0, -3.0, -4.0]);
        assert_eq!(&out[12..16], &[0.0, -f32::MAX, -4.0, f32::NEG_INFINITY]);
        assert!(QaryView::<Gf4Normal>::from_normalized(&out).is_ok());

        // Late-coordinate contradiction at coord 3: coord 2 is valid, coord 3 has disjoint support.
        // Out must stay 100% untouched.
        let bad_rx = QarySlab::<Gf4Normal>::from_log_likelihoods(&[
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY, // coord 3 obs 0: only sym 0
            0.0,
            -1.0,
            -2.0,
            -3.0, // coord 2 obs 0: valid
            f32::NEG_INFINITY,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY, // coord 3 obs 1: only sym 1
        ])
        .unwrap();
        let sentinel = [123.0f32; 16];
        let mut fail_out = sentinel;
        assert_eq!(
            dematch_qary_into(&plan, bad_rx.as_view(), &mut fail_out),
            Err(Error::ContradictoryEvidence { coordinate: 3 })
        );
        assert_eq!(fail_out, sentinel);
    }

    #[test]
    fn qary_harq_late_row_rollback_widened_diff_and_error_precedence() {
        let sh = Shortening::new(4, &[3]).unwrap();
        let mut harq = QaryHarq::<Gf4>::new(sh).unwrap();
        assert_eq!(harq.rounds(), 0);
        assert_eq!(harq.shortening().indices(), &[3]);
        assert_eq!(
            harq.channel().row(3).unwrap().as_slice(),
            &[0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY]
        );

        // Round 1: coords 0, 1, 2
        let r1 = Schedule::keep(4, &[0, 1, 2]).unwrap();
        let rx1 = QarySlab::<Gf4>::from_log_likelihoods(&[
            0.0,
            -2.0e38,
            -2.0,
            -3.0, // coord 0
            -1.0,
            0.0,
            -2.0,
            -3.0, // coord 1
            0.0,
            f32::NEG_INFINITY,
            -1.0,
            -2.0, // coord 2: sym 1 impossible
        ])
        .unwrap();
        harq.combine(&r1, rx1.as_view()).unwrap();
        assert_eq!(harq.rounds(), 1);
        assert_eq!(harq.observation_count(0), 1);
        assert_eq!(harq.observation_count(2), 1);

        // Round 2 hits late-row contradiction on coord 2 while updating coord 0 validly!
        let r2 = Schedule::keep(4, &[0, 2]).unwrap();
        let rx2_bad = QarySlab::<Gf4>::from_log_likelihoods(&[
            -2.0e38,
            0.0,
            -1.0,
            -1.0, // coord 0: valid
            f32::NEG_INFINITY,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY, // coord 2: only sym 1 -> contradiction!
        ])
        .unwrap();
        let snapshot = harq.channel().as_slice().to_vec();
        assert_eq!(
            harq.combine(&r2, rx2_bad.as_view()),
            Err(Error::ContradictoryEvidence { coordinate: 2 })
        );
        // Full rollback verified:
        assert_eq!(harq.rounds(), 1);
        assert_eq!(harq.observation_count(0), 1);
        assert_eq!(harq.observation_count(2), 1);
        assert_eq!(harq.channel().as_slice(), snapshot.as_slice());

        // Valid Round 2 on coord 0 shifts winner to sym 2, plus underflow clamp when < -f32::MAX.
        let r2_coord0 = Schedule::keep(4, &[0]).unwrap();
        let rx2_ok = QarySlab::<Gf4>::from_log_likelihoods(&[-2.0e38, 0.0, -1.0, -1.0]).unwrap();
        harq.combine(&r2_coord0, rx2_ok.as_view()).unwrap();
        assert_eq!(harq.rounds(), 2);
        assert_eq!(harq.observation_count(0), 2);
        assert_eq!(
            harq.channel().row(0).unwrap().as_slice(),
            &[-2.0e38, -2.0e38, 0.0, -1.0]
        );

        // Three rounds where all 3 surviving symbols accumulate to -4e38 (< -f32::MAX):
        // projecting diff in f64 before casting prevents spurious -inf / ImpossibleRow!
        let mut extreme = QaryHarq::<Gf4>::new(Shortening::new(1, &[]).unwrap()).unwrap();
        let id1 = Schedule::identity(1).unwrap();
        let e1 = QarySlab::<Gf4>::from_log_likelihoods(&[0.0, -2.0e38, -2.0e38, f32::NEG_INFINITY])
            .unwrap();
        let e2 = QarySlab::<Gf4>::from_log_likelihoods(&[-2.0e38, 0.0, -2.0e38, f32::NEG_INFINITY])
            .unwrap();
        let e3 = QarySlab::<Gf4>::from_log_likelihoods(&[-2.0e38, -2.0e38, 0.0, f32::NEG_INFINITY])
            .unwrap();
        extreme.combine(&id1, e1.as_view()).unwrap();
        extreme.combine(&id1, e2.as_view()).unwrap();
        extreme.combine(&id1, e3.as_view()).unwrap();
        assert_eq!(
            extreme.channel().row(0).unwrap().as_slice(),
            &[0.0, 0.0, 0.0, f32::NEG_INFINITY]
        );

        // Also check underflow clamping to -f32::MAX in QaryHarq::combine.
        let mut clamp_harq = QaryHarq::<Gf4>::new(Shortening::new(1, &[]).unwrap()).unwrap();
        clamp_harq.combine(&id1, e1.as_view()).unwrap();
        clamp_harq.combine(&id1, e1.as_view()).unwrap();
        assert_eq!(
            clamp_harq.channel().row(0).unwrap().as_slice(),
            &[0.0, -f32::MAX, -f32::MAX, f32::NEG_INFINITY]
        );

        harq.reset();
        assert_eq!(harq.rounds(), 0);
        assert_eq!(harq.observation_count(0), 0);
        assert_eq!(harq.channel().row(0).unwrap().as_slice(), &[0.0; 4]);
        assert_eq!(
            harq.channel().row(3).unwrap().as_slice(),
            &[0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY]
        );

        // Error precedence (M5): IncompatibleRound > RateMatch > EvidenceCapacity > ContradictoryEvidence
        let wrong_code_sched = Schedule::from_indices(2, &[0, 0]).unwrap();
        let rx_2 = QarySlab::<Gf4>::from_log_likelihoods(&[
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ])
        .unwrap();
        assert_eq!(
            harq.combine(&wrong_code_sched, rx_2.as_view()),
            Err(Error::IncompatibleRound)
        );

        let mut overlap_idx = vec![0u32; (MAX_EVIDENCE_OBS as usize) + 1];
        overlap_idx.push(3);
        let overlap_sched = Schedule::from_indices(4, &overlap_idx).unwrap();
        let rx_overlap = QarySlab::<Gf4>::uniform(overlap_sched.tx_len()).unwrap();
        assert_eq!(
            harq.combine(&overlap_sched, rx_overlap.as_view()),
            Err(Error::RateMatch(RateMatchError::ShortenedTransmitted {
                index: 3
            }))
        );

        let cap_sched =
            Schedule::from_indices(4, &vec![0u32; (MAX_EVIDENCE_OBS as usize) + 1]).unwrap();
        let mut cap_raw = vec![0.0f32; cap_sched.tx_len() * 4];
        cap_raw[1..4].fill(f32::NEG_INFINITY);
        cap_raw[4] = f32::NEG_INFINITY;
        cap_raw[6..8].fill(f32::NEG_INFINITY);
        let rx_cap = QarySlab::<Gf4>::from_log_likelihoods(&cap_raw).unwrap();
        assert_eq!(
            harq.combine(&cap_sched, rx_cap.as_view()),
            Err(Error::EvidenceCapacity)
        );

        harq.rounds = u32::MAX;
        let empty_sched = Schedule::keep(4, &[]).unwrap();
        let rx_empty = QarySlab::<Gf4>::uniform(0).unwrap();
        assert_eq!(
            harq.combine(&empty_sched, rx_empty.as_view()),
            Err(Error::EvidenceCapacity)
        );
    }

    #[test]
    fn dematch_qary_injective_stack_and_fallback_branches() {
        // Stack path (order = 4 <= STACK_ZERO_ORDER): bijective, punctured, shortened.
        let bij = RatePlan::unshortened(Schedule::permutation(&[2, 0, 1]).unwrap()).unwrap();
        let bij_rx = QarySlab::<Gf4>::from_log_likelihoods(&[
            0.0,
            -1.0,
            -2.0,
            -3.0,
            -2.0,
            0.0,
            -1.0,
            f32::NEG_INFINITY,
            -3.0,
            -2.0,
            0.0,
            -1.0,
        ])
        .unwrap();
        let mut bij_out = [9.0f32; 12];
        dematch_qary_into(&bij, bij_rx.as_view(), &mut bij_out).unwrap();
        assert_eq!(&bij_out[0..4], &[-2.0, 0.0, -1.0, f32::NEG_INFINITY]);
        assert_eq!(&bij_out[4..8], &[-3.0, -2.0, 0.0, -1.0]);
        assert_eq!(&bij_out[8..12], &[0.0, -1.0, -2.0, -3.0]);

        let inj_plan = RatePlan::new(
            Schedule::keep(4, &[3, 1]).unwrap(),
            Shortening::new(4, &[0]).unwrap(),
        )
        .unwrap();
        let inj_rx = QarySlab::<Gf4>::from_log_likelihoods(&[
            0.0,
            -1.0,
            -2.0,
            f32::NEG_INFINITY,
            -3.0,
            0.0,
            -1.0,
            -2.0,
        ])
        .unwrap();
        let mut inj_out = [9.0f32; 16];
        dematch_qary_into(&inj_plan, inj_rx.as_view(), &mut inj_out).unwrap();
        assert_eq!(
            &inj_out[0..4],
            &[0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY]
        );
        assert_eq!(&inj_out[4..8], &[-3.0, 0.0, -1.0, -2.0]);
        assert_eq!(&inj_out[8..12], &[0.0; 4]);
        assert_eq!(&inj_out[12..16], &[0.0, -1.0, -2.0, f32::NEG_INFINITY]);

        // Fallback path (order = 512 > STACK_ZERO_ORDER): punctured + shortened + transmitted.
        let order = usize::try_from(Gf9::ORDER).unwrap();
        let mut raw_fb = vec![-1.0f32; 2 * order];
        raw_fb[5] = 0.0;
        raw_fb[order + 7] = 0.0;
        let fb_rx = QarySlab::<Gf9>::from_log_likelihoods(&raw_fb).unwrap();
        let mut fb_out = vec![99.0f32; 4 * order];
        dematch_qary_into(&inj_plan, fb_rx.as_view(), &mut fb_out).unwrap();
        assert_eq!(fb_out[0], 0.0);
        assert!(fb_out[1..order].iter().all(|&v| v == f32::NEG_INFINITY));
        assert_eq!(&fb_out[order..2 * order], &raw_fb[order..2 * order]);
        assert!(fb_out[2 * order..3 * order].iter().all(|&v| v == 0.0));
        assert_eq!(&fb_out[3 * order..4 * order], &raw_fb[0..order]);
    }

    fn combine_qary_reference<F: Field>(
        harq: &mut QaryHarq<F>,
        schedule: &Schedule,
        received: QaryView<'_, F>,
    ) -> Result<(), Error> {
        let order = harq.order;
        let n = harq.shortening.code_len();
        harq.staged_acc.copy_from_slice(&harq.accumulated);
        schedule.accumulate_rows_assign(
            received.as_slice(),
            order,
            &mut harq.staged_acc,
            |acc_row, rx_row| {
                for (acc_slot, &rx_val) in acc_row.iter_mut().zip(rx_row) {
                    if rx_val == f32::NEG_INFINITY {
                        *acc_slot = f64::NEG_INFINITY;
                    } else if *acc_slot != f64::NEG_INFINITY {
                        *acc_slot += f64::from(rx_val);
                    }
                }
            },
        );
        for i in 0..n {
            let row = &harq.staged_acc[i * order..(i + 1) * order];
            let mut row_max = f64::NEG_INFINITY;
            for &v in row {
                if v > row_max {
                    row_max = v;
                }
            }
            if !row_max.is_finite() {
                return Err(Error::ContradictoryEvidence { coordinate: i });
            }
        }
        core::mem::swap(&mut harq.accumulated, &mut harq.staged_acc);
        let mut max_obs = harq.max_obs;
        for i in 0..n {
            let mult = schedule.multiplicity(i);
            if mult == 0 {
                continue;
            }
            let count = harq.obs_count[i] + u32::try_from(mult).unwrap();
            harq.obs_count[i] = count;
            if count > max_obs {
                max_obs = count;
            }
            let acc_row = &harq.accumulated[i * order..(i + 1) * order];
            let mut row_max = f64::NEG_INFINITY;
            for &v in acc_row {
                if v > row_max {
                    row_max = v;
                }
            }
            for (dst, &acc) in harq.row_buf.iter_mut().zip(acc_row) {
                *dst = project_qary_diff(acc, row_max);
            }
            harq.channel
                .as_view_mut()
                .set_row_log_likelihoods(i, &harq.row_buf)?;
        }
        harq.max_obs = max_obs;
        harq.rounds += 1;
        Ok(())
    }

    #[test]
    fn qary_harq_fast_path_matches_reference_and_smallest_contradiction() {
        let mut fast = QaryHarq::<Gf4>::new(Shortening::new(4, &[3]).unwrap()).unwrap();
        let mut slow = QaryHarq::<Gf4>::new(Shortening::new(4, &[3]).unwrap()).unwrap();

        // Empty round 0 leaves max_obs == 0.
        let empty = Schedule::keep(4, &[]).unwrap();
        let empty_rx = QarySlab::<Gf4>::uniform(0).unwrap();
        fast.combine(&empty, empty_rx.as_view()).unwrap();
        assert_eq!(fast.rounds(), 1);
        assert_eq!(fast.max_obs, 0);
        fast.reset();
        assert_eq!(fast, slow);

        // Round 1 (rounds == 0 && injective) takes fast path.
        let r1 = Schedule::keep(4, &[2, 0]).unwrap();
        let rx1 = QarySlab::<Gf4>::from_log_likelihoods(&[
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ])
        .unwrap();
        fast.combine(&r1, rx1.as_view()).unwrap();
        combine_qary_reference(&mut slow, &r1, rx1.as_view()).unwrap();
        assert_eq!(fast.rounds(), slow.rounds());
        assert_eq!(fast.max_obs, slow.max_obs);
        assert_eq!(fast.obs_count, slow.obs_count);
        assert_eq!(fast.accumulated, slow.accumulated);
        assert_eq!(fast.channel().as_slice(), slow.channel().as_slice());

        // Cross-round contradiction lists coord 2 before coord 0: must report coord 0 and rollback.
        let rx_bad = QarySlab::<Gf4>::from_log_likelihoods(&[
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
        let snap_chan = fast.channel().as_slice().to_vec();
        let snap_acc = fast.accumulated.to_vec();
        let snap_obs = fast.obs_count.to_vec();
        assert_eq!(
            fast.combine(&r1, rx_bad.as_view()),
            Err(Error::ContradictoryEvidence { coordinate: 0 })
        );
        assert_eq!(fast.rounds(), 1);
        assert_eq!(fast.max_obs, 1);
        assert_eq!(fast.obs_count.as_ref(), snap_obs.as_slice());
        assert_eq!(fast.accumulated.as_ref(), snap_acc.as_slice());
        assert_eq!(fast.channel().as_slice(), snap_chan.as_slice());

        // Round 2 updates staged_acc/row_buf -> full derived PartialEq equality holds.
        let r2 = Schedule::keep(4, &[1, 0]).unwrap();
        let rx2 = QarySlab::<Gf4>::from_log_likelihoods(&[
            -1.0,
            0.0,
            -2.0,
            -3.0,
            f32::NEG_INFINITY,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ])
        .unwrap();
        fast.combine(&r2, rx2.as_view()).unwrap();
        combine_qary_reference(&mut slow, &r2, rx2.as_view()).unwrap();
        assert_eq!(fast, slow);

        // max_obs == MAX_EVIDENCE_OBS exercises fallback scan.
        fast.obs_count[0] = MAX_EVIDENCE_OBS;
        fast.max_obs = MAX_EVIDENCE_OBS;
        let r_other = Schedule::keep(4, &[1]).unwrap();
        let rx_other = QarySlab::<Gf4>::uniform(1).unwrap();
        fast.combine(&r_other, rx_other.as_view()).unwrap();
        let r_full = Schedule::keep(4, &[0]).unwrap();
        assert_eq!(
            fast.combine(&r_full, rx_other.as_view()),
            Err(Error::EvidenceCapacity)
        );
    }

    #[test]
    #[should_panic(
        expected = "QaryHarq::combine: received rows 1 does not match schedule tx_len 2"
    )]
    fn qary_harq_panics_before_incompatible_round() {
        let mut harq = QaryHarq::<Gf4>::new(Shortening::new(3, &[]).unwrap()).unwrap();
        let wrong_len = Schedule::identity(2).unwrap();
        let rx = QarySlab::<Gf4>::uniform(1).unwrap();
        let _ = harq.combine(&wrong_len, rx.as_view());
    }

    #[test]
    #[should_panic(
        expected = "QaryHarq::observation_count: coordinate 3 out of range for code_len 3"
    )]
    fn qary_observation_count_panics_out_of_range() {
        let harq = QaryHarq::<Gf4>::new(Shortening::new(3, &[]).unwrap()).unwrap();
        let _ = harq.observation_count(3);
    }

    #[test]
    #[should_panic(
        expected = "dematch_qary_into: out length 8 does not match code_len * order (12)"
    )]
    fn dematch_qary_panics_on_out_len() {
        let plan = RatePlan::unshortened(Schedule::identity(3).unwrap()).unwrap();
        let rx = QarySlab::<Gf4>::uniform(3).unwrap();
        let mut out = [0.0f32; 8];
        let _ = dematch_qary_into(&plan, rx.as_view(), &mut out);
    }
}
