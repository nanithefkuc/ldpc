use super::{BinaryCode, WeightedCode};
use alloc::boxed::Box;
use fgf::Field;
use linear_code::code::{Code, Dimension, Gf1, Membership, Symbol, Syndrome};

pub(crate) mod private {
    pub trait Sealed {}
}

/// Sealed capability for binary sparse presentations (`BinaryCode`, `GeneralizedCode`,
/// `SpatialCode<BinaryCode>`).
///
/// Preserves the concrete presentation identity inside [`Certified`] and systematic
/// encoders while exposing the underlying scalar [`BinaryCode`].
pub trait BinaryPresentation: private::Sealed + Code<Field = Gf1> + Membership + Syndrome {
    /// Borrows the authoritative scalar [`BinaryCode`] presentation.
    fn binary_code(&self) -> &BinaryCode;
}

/// Sealed capability for weighted sparse presentations (`WeightedCode<F>`,
/// `SpatialCode<WeightedCode<F>>`).
pub trait WeightedPresentation<F: Field>:
    private::Sealed + Code<Field = F> + Membership + Syndrome
{
    /// Borrows the authoritative scalar [`WeightedCode<F>`] presentation.
    fn weighted_code(&self) -> &WeightedCode<F>;
}

/// An algebraic presentation wrapped with a certified exact check rank, an
/// independent subset of active check rows, and a deterministic ascending
/// default information set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Certified<C> {
    inner: C,
    rank: usize,
    independent_active_rows: Box<[u32]>,
    default_info_set: Box<[usize]>,
}

impl<C: Code> Certified<C> {
    pub(crate) fn from_parts(
        inner: C,
        rank: usize,
        independent_active_rows: Box<[u32]>,
        default_info_set: Box<[usize]>,
    ) -> Self {
        debug_assert_eq!(independent_active_rows.len(), rank);
        debug_assert_eq!(default_info_set.len(), inner.length() - rank);
        Self {
            inner,
            rank,
            independent_active_rows,
            default_info_set,
        }
    }

    /// Borrows the underlying code presentation.
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &C {
        &self.inner
    }

    /// Unwraps the certified wrapper, returning the underlying presentation.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> C {
        self.inner
    }

    /// Exact rank `r = rank(H)` of the parity-check presentation.
    #[inline]
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Ascending active check row indices (`len == rank()`) forming an independent row basis.
    #[inline]
    #[must_use]
    pub fn independent_active_rows(&self) -> &[u32] {
        &self.independent_active_rows
    }

    /// Deterministic, strictly ascending default information set of length `dimension()`.
    #[inline]
    #[must_use]
    pub fn default_information_set(&self) -> &[usize] {
        &self.default_info_set
    }
}

impl<C: Code> Code for Certified<C> {
    type Field = C::Field;

    fn length(&self) -> usize {
        self.inner.length()
    }
}

impl<C: Code> Dimension for Certified<C> {
    fn dimension(&self) -> usize {
        self.inner.length() - self.rank
    }
}

impl<C: Membership> Membership for Certified<C> {
    type Workspace = C::Workspace;
    type Error = C::Error;

    fn membership_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        self.inner.membership_workspace()
    }

    fn contains(
        &self,
        word: &[Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<bool, Self::Error> {
        self.inner.contains(word, workspace)
    }
}

impl<C: Syndrome> Syndrome for Certified<C> {
    type Workspace = C::Workspace;
    type Error = C::Error;

    fn check_count(&self) -> usize {
        self.inner.check_count()
    }

    fn syndrome_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        self.inner.syndrome_workspace()
    }

    fn syndrome_into(
        &self,
        word: &[Symbol<Self>],
        out: &mut [Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        self.inner.syndrome_into(word, out, workspace)
    }
}
