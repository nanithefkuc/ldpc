use super::plan::{RatePlan, transmit_elems_into, validate_harq_schedule};
use crate::alloc_util::alloc_boxed_filled;
use crate::code::validate_bits_slice;
use crate::error::Error;
use alloc::boxed::Box;
use fgf::Elem;
use linear_code::code::Gf1;
use ratematch::schedule::{Schedule, Shortening};
use softmetric::llr::{Evidence, Llr};

/// Gathers transmitted binary [`Elem<Gf1>`] symbols from `codeword` into `out`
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
pub fn transmit_binary_into(
    plan: &RatePlan,
    codeword: &[Elem<Gf1>],
    out: &mut [Elem<Gf1>],
) -> Result<(), Error> {
    transmit_elems_into("transmit_binary_into", plan, codeword, out)
}

/// Gathers transmitted unpacked binary bytes (`0 | 1`) from `codeword` into `out`
/// according to `plan`.
///
/// Validates canonical bit values (`0 | 1`) across all of `codeword` and checks
/// zero-shortening filler constraints (`codeword[s] == 0`) before modifying
/// `out`.
///
/// # Errors
///
/// Returns [`Error::InvalidBit`] if any byte in `codeword` is greater than `1`,
/// or [`Error::FillerMismatch`] naming the smallest shortened coordinate holding
/// `1`. On error, `out` is left untouched.
///
/// # Panics
///
/// Panics if `codeword.len() != plan.code_len()` or `out.len() != plan.tx_len()`.
#[track_caller]
pub fn transmit_bits_into(plan: &RatePlan, codeword: &[u8], out: &mut [u8]) -> Result<(), Error> {
    let n = plan.code_len();
    let m = plan.tx_len();
    assert_eq!(
        codeword.len(),
        n,
        "transmit_bits_into: codeword length {} does not match code_len {n}",
        codeword.len()
    );
    assert_eq!(
        out.len(),
        m,
        "transmit_bits_into: out length {} does not match tx_len {m}",
        out.len()
    );
    validate_bits_slice(codeword)?;
    for &s in plan.shortening().indices() {
        let coord = s as usize;
        if codeword[coord] != 0 {
            return Err(Error::FillerMismatch { coordinate: coord });
        }
    }
    plan.schedule().gather_into(codeword, out);
    Ok(())
}

/// Dematches and combines single-shot received binary LLRs into mother-domain `out`.
///
/// Performs a globally transactional preflight across all mother coordinates
/// before writing `out`, allocates zero heap memory, sets shortened coordinates
/// to `L::INFINITY` (known bit `0`), sets punctured coordinates to neutral
/// `L::default()`, and accumulates multi-occurrence fibres using widened
/// [`Evidence<L>`].
///
/// # Errors
///
/// Returns [`Error::ContradictoryEvidence`] naming the smallest mother
/// coordinate receiving both `+INFINITY` and `-INFINITY` certainties; on error,
/// `out` is left untouched.
///
/// # Panics
///
/// Panics if `received.len() != plan.tx_len()` or `out.len() != plan.code_len()`.
#[track_caller]
pub fn dematch_binary_into<L: Llr>(
    plan: &RatePlan,
    received: &[L],
    out: &mut [L],
) -> Result<(), Error> {
    let n = plan.code_len();
    let m = plan.tx_len();
    assert_eq!(
        received.len(),
        m,
        "dematch_binary_into: received length {} does not match tx_len {m}",
        received.len()
    );
    assert_eq!(
        out.len(),
        n,
        "dematch_binary_into: out length {} does not match code_len {n}",
        out.len()
    );

    let schedule = plan.schedule();
    let shortening = plan.shortening();

    // Pass 1: contradiction preflight across every coordinate before touching `out`.
    for i in 0..n {
        let fibre = schedule.fibre(i);
        if fibre.is_empty() {
            continue;
        }
        let mut has_pos_inf = shortening.contains(i);
        let mut has_neg_inf = false;
        for &j in fibre {
            let v = received[j as usize].canonicalize();
            if v.is_infinite() {
                if v.is_negative() {
                    has_neg_inf = true;
                } else {
                    has_pos_inf = true;
                }
            }
            if has_pos_inf && has_neg_inf {
                return Err(Error::ContradictoryEvidence { coordinate: i });
            }
        }
    }

    // Pass 2: stack-local widened accumulation with zero heap allocation.
    for (i, slot) in out.iter_mut().enumerate() {
        if shortening.contains(i) {
            *slot = L::INFINITY;
            continue;
        }
        let fibre = schedule.fibre(i);
        if fibre.is_empty() {
            *slot = L::default();
        } else if fibre.len() == 1 {
            *slot = received[fibre[0] as usize].canonicalize();
        } else {
            let mut ev = Evidence::<L>::default();
            for &j in fibre {
                ev.add(received[j as usize]);
            }
            *slot = ev.posterior();
        }
    }
    Ok(())
}

/// Stateful multi-round binary HARQ soft-evidence combiner.
///
/// Accumulates widened per-coordinate [`Evidence<L>`] across retransmission
/// rounds without saturation-induced cancellation loss, validates each round
/// transactionally before mutating state, and exposes the combined mother-domain
/// LLR buffer via [`Self::channel`].
#[derive(Debug, PartialEq)]
pub struct BinaryHarq<L: Llr> {
    shortening: Shortening,
    evidence: Box<[Evidence<L>]>,
    pos_inf: Box<[u32]>,
    neg_inf: Box<[u32]>,
    obs_count: Box<[u32]>,
    channel: Box<[L]>,
    rounds: u32,
}

impl<L: Llr> BinaryHarq<L> {
    /// Allocates a binary HARQ combiner for `shortening.code_len()` mother
    /// coordinates, pre-seeding shortened coordinates with `L::INFINITY`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Allocation`] if any backing buffer reservation fails.
    pub fn new(shortening: Shortening) -> Result<Self, Error> {
        let n = shortening.code_len();
        let evidence = alloc_boxed_filled(n, Evidence::default())?;
        let pos_inf = alloc_boxed_filled(n, 0u32)?;
        let neg_inf = alloc_boxed_filled(n, 0u32)?;
        let obs_count = alloc_boxed_filled(n, 0u32)?;
        let channel = alloc_boxed_filled(n, L::default())?;
        let mut harq = Self {
            shortening,
            evidence,
            pos_inf,
            neg_inf,
            obs_count,
            channel,
            rounds: 0,
        };
        harq.reset();
        Ok(harq)
    }

    /// Resets accumulated observations and rounds to zero while restoring
    /// shortened `L::INFINITY` certainty and retaining heap buffers.
    pub fn reset(&mut self) {
        self.evidence.fill(Evidence::default());
        self.pos_inf.fill(0);
        self.neg_inf.fill(0);
        self.obs_count.fill(0);
        self.channel.fill(L::default());
        for &s in self.shortening.indices() {
            let idx = s as usize;
            self.evidence[idx] = Evidence::new(L::INFINITY);
            self.pos_inf[idx] = 1;
            self.channel[idx] = L::INFINITY;
        }
        self.rounds = 0;
    }

    /// Transactionally combines one retransmission round `(schedule, received)`
    /// into the HARQ state.
    ///
    /// Checks follow exact precedence:
    /// 1. `received.len() != schedule.tx_len()` panics (`E3`).
    /// 2. `schedule.code_len() != self.shortening().code_len()` returns
    ///    [`Error::IncompatibleRound`].
    /// 3. Invalid shortening overlap returns [`Error::RateMatch`].
    /// 4. Round or per-coordinate [`MAX_EVIDENCE_OBS`](super::MAX_EVIDENCE_OBS)
    ///    overflow returns [`Error::EvidenceCapacity`].
    /// 5. Contradictory `±INFINITY` evidence returns
    ///    [`Error::ContradictoryEvidence`] at the smallest offending coordinate.
    ///
    /// On any `Err`, all HARQ accumulators, counts, rounds, and [`Self::channel`]
    /// remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::IncompatibleRound`], [`Error::RateMatch`],
    /// [`Error::EvidenceCapacity`], or [`Error::ContradictoryEvidence`].
    ///
    /// # Panics
    ///
    /// Panics if `received.len() != schedule.tx_len()`.
    #[track_caller]
    pub fn combine(&mut self, schedule: &Schedule, received: &[L]) -> Result<(), Error> {
        assert_eq!(
            received.len(),
            schedule.tx_len(),
            "BinaryHarq::combine: received length {} does not match schedule tx_len {}",
            received.len(),
            schedule.tx_len()
        );
        validate_harq_schedule(&self.shortening, self.rounds, &self.obs_count, schedule)?;

        let n = self.shortening.code_len();
        for i in 0..n {
            let fibre = schedule.fibre(i);
            if fibre.is_empty() {
                continue;
            }
            let mut pos = self.pos_inf[i] > 0;
            let mut neg = self.neg_inf[i] > 0;
            for &j in fibre {
                let v = received[j as usize].canonicalize();
                if v.is_infinite() {
                    if v.is_negative() {
                        neg = true;
                    } else {
                        pos = true;
                    }
                }
                if pos && neg {
                    return Err(Error::ContradictoryEvidence { coordinate: i });
                }
            }
        }

        for i in 0..n {
            let fibre = schedule.fibre(i);
            if fibre.is_empty() {
                continue;
            }
            let ev = &mut self.evidence[i];
            for &j in fibre {
                let v = received[j as usize].canonicalize();
                if v.is_infinite() {
                    if v.is_negative() {
                        self.neg_inf[i] += 1;
                    } else {
                        self.pos_inf[i] += 1;
                    }
                }
                ev.add(v);
            }
            self.obs_count[i] +=
                u32::try_from(fibre.len()).expect("validated round multiplicity fits u32");
            self.channel[i] = ev.posterior();
        }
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

    /// Borrows the current combined mother-domain LLR slice (`len == code_len()`).
    #[inline]
    #[must_use]
    pub fn channel(&self) -> &[L] {
        &self.channel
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
            "BinaryHarq::observation_count: coordinate {coordinate} out of range for code_len {bound}"
        );
        self.obs_count[coordinate]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rate::plan::MAX_EVIDENCE_OBS;
    use alloc::vec;
    use ratematch::RateMatchError;

    #[test]
    fn transmit_binary_and_bits_validate_before_mutating() {
        let sched = Schedule::from_indices(5, &[3, 1, 3]).unwrap();
        let sh = Shortening::new(5, &[4, 0]).unwrap();
        let plan = RatePlan::new(sched, sh).unwrap();

        let cw = [
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ONE,
            Elem::<Gf1>::ZERO,
            Elem::<Gf1>::ZERO,
        ];
        let mut tx_elem = [Elem::<Gf1>::ZERO; 3];
        transmit_binary_into(&plan, &cw, &mut tx_elem).unwrap();
        assert_eq!(
            tx_elem,
            [Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE, Elem::<Gf1>::ZERO]
        );

        let mut bad_cw = cw;
        bad_cw[4] = Elem::<Gf1>::ONE;
        bad_cw[0] = Elem::<Gf1>::ONE;
        let sentinel_elem = [Elem::<Gf1>::ONE; 3];
        let mut out_elem = sentinel_elem;
        assert_eq!(
            transmit_binary_into(&plan, &bad_cw, &mut out_elem),
            Err(Error::FillerMismatch { coordinate: 0 })
        );
        assert_eq!(out_elem, sentinel_elem);

        let mut tx_bits = [9u8; 3];
        transmit_bits_into(&plan, &[0, 1, 1, 0, 0], &mut tx_bits).unwrap();
        assert_eq!(tx_bits, [0, 1, 0]);

        let sentinel_bits = [7u8; 3];
        let mut out_bits = sentinel_bits;
        assert_eq!(
            transmit_bits_into(&plan, &[1, 2, 0, 0, 0], &mut out_bits),
            Err(Error::InvalidBit { index: 1, value: 2 })
        );
        assert_eq!(out_bits, sentinel_bits);

        assert_eq!(
            transmit_bits_into(&plan, &[0, 1, 0, 0, 1], &mut out_bits),
            Err(Error::FillerMismatch { coordinate: 4 })
        );
        assert_eq!(out_bits, sentinel_bits);
    }

    #[test]
    fn dematch_binary_single_shot_widened_and_transactional_contradiction() {
        // coord 0: shortened -> +INF
        // coord 1: punctured -> 0
        // coord 2: single obs -> rx[1] = -7
        // coord 3: multi obs -> 60 + 60 - 60 = 60 (widened i8!)
        let sched = Schedule::from_indices(4, &[3, 2, 3, 3]).unwrap();
        let sh = Shortening::new(4, &[0]).unwrap();
        let plan = RatePlan::new(sched, sh).unwrap();

        let mut out = [0i8; 4];
        dematch_binary_into(&plan, &[60i8, -7, 60, -60], &mut out).unwrap();
        assert_eq!(out, [<i8 as Llr>::INFINITY, 0, -7, 60]);

        // Contradiction at coord 3 must leave `out` completely untouched.
        let sentinel = [42i8; 4];
        let mut fail_out = sentinel;
        assert_eq!(
            dematch_binary_into(
                &plan,
                &[<i8 as Llr>::INFINITY, 5, -<i8 as Llr>::INFINITY, 1],
                &mut fail_out
            ),
            Err(Error::ContradictoryEvidence { coordinate: 3 })
        );
        assert_eq!(fail_out, sentinel);
    }

    #[test]
    fn harq_widened_accumulation_reset_and_error_precedence() {
        // Widened 60 + 60 - 60 = 60 in i8 HARQ.
        let sh = Shortening::new(4, &[3]).unwrap();
        let mut harq = BinaryHarq::<i8>::new(sh).unwrap();
        assert_eq!(harq.rounds(), 0);
        assert_eq!(harq.shortening().indices(), &[3]);
        assert_eq!(harq.channel(), &[0, 0, 0, <i8 as Llr>::INFINITY]);
        assert_eq!(harq.observation_count(0), 0);
        assert_eq!(harq.observation_count(3), 0);

        let r1 = Schedule::keep(4, &[0, 2]).unwrap();
        let r2 = Schedule::keep(4, &[0, 1]).unwrap();
        let r3 = Schedule::keep(4, &[0]).unwrap();
        harq.combine(&r1, &[60, -10]).unwrap();
        assert_eq!(harq.rounds(), 1);
        assert_eq!(harq.channel(), &[60, 0, -10, <i8 as Llr>::INFINITY]);

        harq.combine(&r2, &[60, 5]).unwrap();
        assert_eq!(harq.rounds(), 2);
        // Clamped channel saturates to i8::MAX_LLR == 63, while widened accumulator holds 120.
        assert_eq!(harq.channel(), &[63, 5, -10, <i8 as Llr>::INFINITY]);
        assert_eq!(harq.observation_count(0), 2);
        assert_eq!(harq.observation_count(1), 1);

        harq.combine(&r3, &[-60]).unwrap();
        assert_eq!(harq.rounds(), 3);
        assert_eq!(harq.channel(), &[60, 5, -10, <i8 as Llr>::INFINITY]);
        assert_eq!(harq.observation_count(0), 3);

        // Cross-round contradiction rollback: coord 0 has +INF in round 4, -INF in round 5.
        harq.combine(&r3, &[<i8 as Llr>::INFINITY]).unwrap();
        let pre_fail_rounds = harq.rounds();
        let pre_fail_chan = harq.channel().to_vec();
        let r_multi = Schedule::from_indices(4, &[1, 0]).unwrap();
        assert_eq!(
            harq.combine(&r_multi, &[12, -<i8 as Llr>::INFINITY]),
            Err(Error::ContradictoryEvidence { coordinate: 0 })
        );
        assert_eq!(harq.rounds(), pre_fail_rounds);
        assert_eq!(harq.channel(), pre_fail_chan.as_slice());
        assert_eq!(harq.observation_count(1), 1);

        // Reset restores initial certainty and zeroes rounds/counts while retaining buffers.
        harq.reset();
        assert_eq!(harq.rounds(), 0);
        assert_eq!(harq.observation_count(0), 0);
        assert_eq!(harq.channel(), &[0, 0, 0, <i8 as Llr>::INFINITY]);

        // Widened i16 (16_000 + 16_000 - 16_000 = 16_000) and f32 (9e5 + 9e5 - 9e5 = 9e5).
        let mut h16 = BinaryHarq::<i16>::new(Shortening::new(1, &[]).unwrap()).unwrap();
        let s1 = Schedule::identity(1).unwrap();
        h16.combine(&s1, &[16_000]).unwrap();
        h16.combine(&s1, &[16_000]).unwrap();
        assert_eq!(h16.channel()[0], 16_383);
        h16.combine(&s1, &[-16_000]).unwrap();
        assert_eq!(h16.channel()[0], 16_000);

        let mut hf32 = BinaryHarq::<f32>::new(Shortening::new(1, &[]).unwrap()).unwrap();
        hf32.combine(&s1, &[9.0e5]).unwrap();
        hf32.combine(&s1, &[9.0e5]).unwrap();
        assert_eq!(hf32.channel()[0], 1.0e6);
        hf32.combine(&s1, &[-9.0e5]).unwrap();
        assert_eq!(hf32.channel()[0], 9.0e5);
    }

    #[test]
    fn binary_harq_error_precedence_and_capacity() {
        let sh = Shortening::new(3, &[2]).unwrap();
        let mut harq = BinaryHarq::<f32>::new(sh).unwrap();

        // 2. IncompatibleRound beats RateMatch / EvidenceCapacity / ContradictoryEvidence.
        let wrong_len_sched = Schedule::from_indices(2, &[0, 0]).unwrap();
        assert_eq!(
            harq.combine(&wrong_len_sched, &[f32::INFINITY, f32::NEG_INFINITY]),
            Err(Error::IncompatibleRound)
        );

        // 3. RateMatch(ShortenedTransmitted) beats EvidenceCapacity / ContradictoryEvidence.
        let mut big_bad_idx = vec![0u32; (MAX_EVIDENCE_OBS as usize) + 1];
        big_bad_idx.push(2);
        let overlap_and_cap = Schedule::from_indices(3, &big_bad_idx).unwrap();
        let mut big_rx = vec![0.0f32; overlap_and_cap.tx_len()];
        big_rx[0] = f32::INFINITY;
        big_rx[1] = f32::NEG_INFINITY;
        assert_eq!(
            harq.combine(&overlap_and_cap, &big_rx),
            Err(Error::RateMatch(RateMatchError::ShortenedTransmitted {
                index: 2
            }))
        );

        // 4. EvidenceCapacity beats ContradictoryEvidence (via obs_count > MAX_EVIDENCE_OBS).
        let cap_sched =
            Schedule::from_indices(3, &vec![0u32; (MAX_EVIDENCE_OBS as usize) + 1]).unwrap();
        let mut cap_rx = vec![1.0f32; cap_sched.tx_len()];
        cap_rx[0] = f32::INFINITY;
        cap_rx[1] = f32::NEG_INFINITY;
        assert_eq!(
            harq.combine(&cap_sched, &cap_rx),
            Err(Error::EvidenceCapacity)
        );
        assert_eq!(harq.rounds(), 0);

        // 4b. rounds == u32::MAX triggers EvidenceCapacity even with empty schedule.
        harq.rounds = u32::MAX;
        let empty_tx = Schedule::keep(3, &[]).unwrap();
        assert_eq!(harq.combine(&empty_tx, &[]), Err(Error::EvidenceCapacity));
        harq.reset();

        // 5. ContradictoryEvidence returns smallest offending coordinate.
        let two_bad = Schedule::from_indices(3, &[1, 0, 1, 0]).unwrap();
        assert_eq!(
            harq.combine(
                &two_bad,
                &[
                    f32::INFINITY,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY
                ],
            ),
            Err(Error::ContradictoryEvidence { coordinate: 0 })
        );
    }

    #[test]
    #[should_panic(
        expected = "BinaryHarq::combine: received length 1 does not match schedule tx_len 2"
    )]
    fn combine_panics_before_incompatible_round() {
        let mut harq = BinaryHarq::<f32>::new(Shortening::new(3, &[]).unwrap()).unwrap();
        let wrong_len_sched = Schedule::identity(2).unwrap();
        let _ = harq.combine(&wrong_len_sched, &[0.0]);
    }

    #[test]
    #[should_panic(
        expected = "BinaryHarq::observation_count: coordinate 3 out of range for code_len 3"
    )]
    fn observation_count_panics_out_of_range() {
        let harq = BinaryHarq::<f32>::new(Shortening::new(3, &[]).unwrap()).unwrap();
        let _ = harq.observation_count(3);
    }

    #[test]
    #[should_panic(expected = "dematch_binary_into: out length 2 does not match code_len 3")]
    fn dematch_panics_on_out_len() {
        let plan = RatePlan::unshortened(Schedule::identity(3).unwrap()).unwrap();
        let mut out = [0.0f32; 2];
        let _ = dematch_binary_into(&plan, &[0.0; 3], &mut out);
    }
}
