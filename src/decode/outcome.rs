/// Soft-decision verification outcome returned by LDPC decoders.
///
/// Matches the planned ecosystem `SoftOutcome` contract: both [`Verified`](Self::Verified)
/// and [`Tentative`](Self::Tentative) commit a complete hard codeword candidate
/// to the caller output slice, while `Err` failures leave caller outputs
/// unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Outcome<R> {
    /// Output satisfies all parity constraints of the code presentation.
    Verified(R),
    /// Iteration budget expired without satisfying every constraint; output holds
    /// the final hard decision.
    Tentative(R),
}

impl<R> Outcome<R> {
    /// Returns `true` when the outcome is [`Outcome::Verified`].
    #[inline]
    #[must_use]
    pub const fn is_verified(&self) -> bool {
        matches!(self, Self::Verified(_))
    }

    /// Borrows the inner report payload.
    #[inline]
    #[must_use]
    pub const fn report(&self) -> &R {
        match self {
            Self::Verified(r) | Self::Tentative(r) => r,
        }
    }

    /// Consumes the outcome, returning the inner report payload.
    #[inline]
    #[must_use]
    pub fn into_report(self) -> R {
        match self {
            Self::Verified(r) | Self::Tentative(r) => r,
        }
    }
}

/// Summary report produced by whole-graph belief-propagation decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BpReport {
    /// Number of BP iterations executed.
    pub iterations: u32,
    /// Number of active checks satisfied by the emitted hard decision.
    pub satisfied_checks: u32,
    /// Total number of active checks evaluated.
    pub active_checks: u32,
    /// Whether every active check was satisfied.
    pub converged: bool,
}
