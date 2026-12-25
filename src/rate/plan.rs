use crate::error::Error;
use fgf::{Elem, Field, FieldElem};
use ratematch::schedule::{BoundSchedule, Schedule, Shortening};

/// Maximum total observations accumulated per mother coordinate across HARQ rounds.
pub const MAX_EVIDENCE_OBS: u32 = 1 << 20;

/// Verified pairing of a transmitted [`Schedule`] with a compatible
/// mother-domain [`Shortening`] annotation.
#[derive(Debug, PartialEq, Eq)]
pub struct RatePlan {
    schedule: Schedule,
    shortening: Shortening,
}

impl RatePlan {
    /// Validates that `shortening` and `schedule` share the same mother-codeword
    /// length and are disjoint, returning a bound [`RatePlan`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::RateMatch`] if `shortening.code_len() != schedule.code_len()`
    /// or any shortened coordinate is transmitted by `schedule`.
    pub fn new(schedule: Schedule, shortening: Shortening) -> Result<Self, Error> {
        let _ = shortening.bind(&schedule)?;
        Ok(Self {
            schedule,
            shortening,
        })
    }

    /// Constructs a [`RatePlan`] with no shortened coordinates for `schedule`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RateMatch`] if creating the empty [`Shortening`] fails.
    pub fn unshortened(schedule: Schedule) -> Result<Self, Error> {
        let shortening = Shortening::new(schedule.code_len(), &[])?;
        Ok(Self {
            schedule,
            shortening,
        })
    }

    /// Borrows the transmitted coordinate [`Schedule`].
    #[inline]
    #[must_use]
    pub const fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    /// Borrows the mother-domain [`Shortening`] annotation.
    #[inline]
    #[must_use]
    pub const fn shortening(&self) -> &Shortening {
        &self.shortening
    }

    /// Returns a [`BoundSchedule`] pairing [`Self::schedule`] and [`Self::shortening`].
    #[inline]
    #[must_use]
    pub fn bound(&self) -> BoundSchedule<'_> {
        self.shortening
            .bind(&self.schedule)
            .expect("RatePlan invariant: schedule and shortening are compatible and disjoint")
    }

    /// Mother-codeword domain length `N`.
    #[inline]
    #[must_use]
    pub fn code_len(&self) -> usize {
        self.schedule.code_len()
    }

    /// Transmitted block length `M`.
    #[inline]
    #[must_use]
    pub fn tx_len(&self) -> usize {
        self.schedule.tx_len()
    }

    /// Number of punctured mother coordinates (omitted from transmission and not shortened).
    #[inline]
    #[must_use]
    pub fn punctured_count(&self) -> usize {
        self.schedule.omitted_count() - self.shortening.count()
    }

    /// Number of shortened mother coordinates.
    #[inline]
    #[must_use]
    pub fn shortened_count(&self) -> usize {
        self.shortening.count()
    }
}

#[track_caller]
pub(crate) fn transmit_elems_into<F: Field>(
    op: &str,
    plan: &RatePlan,
    codeword: &[Elem<F>],
    out: &mut [Elem<F>],
) -> Result<(), Error> {
    let n = plan.code_len();
    let m = plan.tx_len();
    assert_eq!(
        codeword.len(),
        n,
        "{op}: codeword length {} does not match code_len {n}",
        codeword.len()
    );
    assert_eq!(
        out.len(),
        m,
        "{op}: out length {} does not match tx_len {m}",
        out.len()
    );
    for &s in plan.shortening().indices() {
        let coord = s as usize;
        if !codeword[coord].is_zero() {
            return Err(Error::FillerMismatch { coordinate: coord });
        }
    }
    plan.schedule().gather_into(codeword, out);
    Ok(())
}

pub(crate) fn validate_harq_schedule(
    shortening: &Shortening,
    rounds: u32,
    obs_count: &[u32],
    max_obs: u32,
    schedule: &Schedule,
) -> Result<(), Error> {
    if schedule.code_len() != shortening.code_len() {
        return Err(Error::IncompatibleRound);
    }
    let _ = shortening.bind(schedule)?;
    if rounds == u32::MAX {
        return Err(Error::EvidenceCapacity);
    }
    if let Ok(max_mult_u32) = u32::try_from(schedule.max_multiplicity())
        && max_mult_u32 <= MAX_EVIDENCE_OBS - max_obs
    {
        return Ok(());
    }
    for (i, &count) in obs_count.iter().enumerate() {
        let mult = schedule.multiplicity(i);
        let Ok(mult_u32) = u32::try_from(mult) else {
            return Err(Error::EvidenceCapacity);
        };
        if mult_u32 > MAX_EVIDENCE_OBS - count {
            return Err(Error::EvidenceCapacity);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratematch::RateMatchError;
    use ratematch::schedule::Coordinate;

    #[test]
    fn rate_plan_construction_and_queries() {
        assert_eq!(MAX_EVIDENCE_OBS, 1 << 20);

        let sched = Schedule::from_indices(6, &[4, 1, 4]).unwrap();
        let sh = Shortening::new(6, &[5, 2]).unwrap();
        let plan = RatePlan::new(sched, sh).unwrap();
        assert_eq!(plan.code_len(), 6);
        assert_eq!(plan.tx_len(), 3);
        assert_eq!(plan.shortened_count(), 2);
        assert_eq!(plan.punctured_count(), 2);
        assert_eq!(plan.schedule().tx_to_code(), &[4, 1, 4]);
        assert_eq!(plan.shortening().indices(), &[2, 5]);

        let bound = plan.bound();
        assert_eq!(bound.classify(0), Coordinate::Punctured);
        assert_eq!(bound.classify(1), Coordinate::Transmitted);
        assert_eq!(bound.classify(2), Coordinate::Shortened);
        assert_eq!(bound.classify(3), Coordinate::Punctured);
        assert_eq!(bound.classify(4), Coordinate::Transmitted);
        assert_eq!(bound.classify(5), Coordinate::Shortened);

        let unsh = RatePlan::unshortened(Schedule::drop(4, &[1]).unwrap()).unwrap();
        assert_eq!(unsh.code_len(), 4);
        assert_eq!(unsh.tx_len(), 3);
        assert_eq!(unsh.shortened_count(), 0);
        assert_eq!(unsh.punctured_count(), 1);

        let len_err = RatePlan::new(
            Schedule::identity(4).unwrap(),
            Shortening::new(5, &[]).unwrap(),
        )
        .unwrap_err();
        assert_eq!(
            len_err,
            Error::RateMatch(RateMatchError::LengthMismatch {
                expected: 5,
                got: 4
            })
        );

        let overlap_err = RatePlan::new(
            Schedule::from_indices(4, &[3, 1]).unwrap(),
            Shortening::new(4, &[3, 1]).unwrap(),
        )
        .unwrap_err();
        assert_eq!(
            overlap_err,
            Error::RateMatch(RateMatchError::ShortenedTransmitted { index: 1 })
        );
    }
}
