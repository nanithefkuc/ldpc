//! Crate-wide error taxonomy for `ldpc`.
//!
//! Fallible construction, validation, encoding preparation, belief
//! propagation, erasure recovery, and HARQ combining return [`Error`]. Structural
//! misuse (wrong caller slice lengths, out-of-range or duplicated indices in
//! operational APIs, or mismatched prepared workspaces) panics with context per
//! the ecosystem `A3` contract.

use core::fmt;

/// Checked error returned by `ldpc` operations.
///
/// The enum is `#[non_exhaustive]`; match with a wildcard arm.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Sparse graph topology or generator error forwarded from `fgraph`.
    Graph(fgraph::GraphError),
    /// Linear-code matrix or information-set error forwarded from `linear-code`.
    Matrix(linear_code::error::CodeError),
    /// Likelihood or field-order error forwarded from `softmetric`.
    Metric(softmetric::MetricError),
    /// Coordinate schedule or shortening error forwarded from `ratematch`.
    RateMatch(ratematch::RateMatchError),
    /// Belief-propagation configuration or runtime error forwarded from `bp-engine`.
    BeliefPropagation(bp_engine::DecodeError),
    /// Requested code, lifted matrix, or workspace geometry exceeds capacity.
    Capacity {
        /// Row count (or first dimension) of the rejected geometry.
        rows: usize,
        /// Column count (or second dimension) of the rejected geometry.
        cols: usize,
    },
    /// Fallible exact heap reservation failed.
    Allocation {
        /// Requested reservation size in bytes.
        bytes: usize,
    },
    /// Circulant lifting factor `Z` was zero.
    InvalidLift {
        /// Rejected lifting factor.
        lift: usize,
    },
    /// Protograph circulant shift was invalid for the requested lifting factor.
    InvalidShift {
        /// Rejected shift value.
        shift: i32,
        /// Configured lifting factor (`0` during shift-matrix validation).
        lift: usize,
    },
    /// Spatially-coupled protograph sequence or coupling length was invalid.
    InvalidCoupling {
        /// Requested coupling length `L`.
        length: usize,
        /// Coupling memory `mu`.
        memory: usize,
    },
    /// Requested PEG variable degree exceeded the available check count.
    InvalidDegree {
        /// Variable index carrying the invalid degree.
        variable: usize,
        /// Requested variable degree.
        degree: usize,
        /// Available check count.
        checks: usize,
    },
    /// Hamming or extended-Hamming order `r` was outside the supported range `2..=16`.
    InvalidHammingOrder {
        /// Rejected Hamming redundancy order `r`.
        order: usize,
    },
    /// Super-check socket count disagreed with the assigned local component code width.
    ComponentWidth {
        /// Super-check index.
        check: usize,
        /// Supplied socket degree.
        degree: usize,
        /// Required local component width.
        width: usize,
    },
    /// Component rank or trellis state-space size exceeded `MAX_COMPONENT_RANK` or capacity.
    ComponentStateSpace {
        /// Component block width.
        degree: usize,
        /// Independent check rank of the component code.
        rank: usize,
    },
    /// Distinct same-degree super-checks required different local subspaces for component MAP.
    AmbiguousComponentRule {
        /// Colliding super-check degree.
        degree: usize,
    },
    /// Incoming hard evidence made a GLDPC component constraint infeasible.
    InfeasibleComponent {
        /// Degree of the infeasible component check.
        degree: usize,
    },
    /// Sliding-window width did not satisfy causal termination constraints.
    InvalidWindow {
        /// Requested window width in variable sections.
        width: usize,
        /// Spatially-coupled memory `mu`.
        memory: usize,
    },
    /// Sliding-window decoding was requested on a tail-biting coupled code.
    UnsupportedWindowBoundary,
    /// An unpacked binary byte was neither `0` nor `1`.
    InvalidBit {
        /// Coordinate index containing the invalid byte.
        index: usize,
        /// Rejected byte value (`>= 2`).
        value: u8,
    },
    /// A mother codeword violated its zero-shortening filler constraint at transmit.
    FillerMismatch {
        /// Shortened coordinate holding a non-zero symbol.
        coordinate: usize,
    },
    /// An incoming HARQ schedule had a different mother-code length than the HARQ state.
    IncompatibleRound,
    /// Accumulating another HARQ round would exceed per-coordinate or round counters.
    EvidenceCapacity,
    /// Incoming or accumulated evidence produced contradictory certainties or empty support.
    ContradictoryEvidence {
        /// Smallest mother coordinate with empty surviving support.
        coordinate: usize,
    },
    /// Observed survivors and checks are algebraically inconsistent.
    InconsistentObservations,
    /// Consistent erasure system has strictly lower rank than unknown count.
    Underdetermined {
        /// Number of remaining erased coordinates.
        unknowns: usize,
        /// Achieved rank over the erased columns.
        rank: usize,
    },
    /// Strict CSR check offset array did not start at `0`.
    NonzeroCsrStart {
        /// Initial offset at index `0`.
        actual: usize,
    },
    /// Strict CSR column entry slice contained trailing entries past the final offset.
    TrailingCsrEntries {
        /// Final offset in `check_offsets`, giving the expected entry count.
        expected: usize,
        /// Actual length of `check_vars` supplied by the caller.
        actual: usize,
    },
}

impl Error {
    #[inline]
    pub(crate) fn from_gfm_capacity(err: gfm::CapacityError) -> Self {
        Self::Capacity {
            rows: err.rows,
            cols: err.cols,
        }
    }
}

impl From<fgraph::GraphError> for Error {
    #[inline]
    fn from(err: fgraph::GraphError) -> Self {
        Self::Graph(err)
    }
}

impl From<linear_code::error::CodeError> for Error {
    #[inline]
    fn from(err: linear_code::error::CodeError) -> Self {
        Self::Matrix(err)
    }
}

impl From<softmetric::MetricError> for Error {
    #[inline]
    fn from(err: softmetric::MetricError) -> Self {
        Self::Metric(err)
    }
}

impl From<ratematch::RateMatchError> for Error {
    #[inline]
    fn from(err: ratematch::RateMatchError) -> Self {
        Self::RateMatch(err)
    }
}

impl From<bp_engine::DecodeError> for Error {
    #[inline]
    fn from(err: bp_engine::DecodeError) -> Self {
        Self::BeliefPropagation(err)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(err) => write!(f, "graph error: {err}"),
            Self::Matrix(err) => write!(f, "matrix error: {err}"),
            Self::Metric(err) => write!(f, "metric error: {err}"),
            Self::RateMatch(err) => write!(f, "rate-match error: {err}"),
            Self::BeliefPropagation(err) => write!(f, "belief-propagation error: {err}"),
            Self::Capacity { rows, cols } => {
                write!(f, "geometry ({rows}x{cols}) exceeds capacity")
            }
            Self::Allocation { bytes } => {
                write!(f, "failed to allocate {bytes} bytes")
            }
            Self::InvalidLift { lift } => {
                write!(f, "invalid lifting factor {lift}: must be positive")
            }
            Self::InvalidShift { shift, lift } => {
                write!(
                    f,
                    "invalid circulant shift {shift} for lifting factor {lift}"
                )
            }
            Self::InvalidCoupling { length, memory } => {
                write!(
                    f,
                    "invalid spatial coupling configuration (length {length}, memory {memory})"
                )
            }
            Self::InvalidDegree {
                variable,
                degree,
                checks,
            } => write!(
                f,
                "variable {variable} degree {degree} exceeds available check count {checks}"
            ),
            Self::InvalidHammingOrder { order } => {
                write!(f, "unsupported Hamming order {order}: expected 2..=16")
            }
            Self::ComponentWidth {
                check,
                degree,
                width,
            } => write!(
                f,
                "super-check {check} has degree {degree}, expected component width {width}"
            ),
            Self::ComponentStateSpace { degree, rank } => write!(
                f,
                "component width {degree} with rank {rank} exceeds trellis state-space limits"
            ),
            Self::AmbiguousComponentRule { degree } => write!(
                f,
                "super-checks of degree {degree} have distinct local component subspaces"
            ),
            Self::InfeasibleComponent { degree } => write!(
                f,
                "component check of degree {degree} received infeasible hard support"
            ),
            Self::InvalidWindow { width, memory } => write!(
                f,
                "invalid sliding window width {width} for coupling memory {memory}"
            ),
            Self::UnsupportedWindowBoundary => {
                write!(
                    f,
                    "sliding-window decoding requires terminated spatial coupling"
                )
            }
            Self::InvalidBit { index, value } => {
                write!(
                    f,
                    "invalid binary byte {value} at coordinate {index}: expected 0 or 1"
                )
            }
            Self::FillerMismatch { coordinate } => {
                write!(
                    f,
                    "shortened coordinate {coordinate} is nonzero in transmitted codeword"
                )
            }
            Self::IncompatibleRound => {
                write!(
                    f,
                    "HARQ round schedule mother length does not match HARQ state"
                )
            }
            Self::EvidenceCapacity => {
                write!(f, "HARQ observation capacity exceeded")
            }
            Self::ContradictoryEvidence { coordinate } => {
                write!(
                    f,
                    "contradictory certainty or empty support at coordinate {coordinate}"
                )
            }
            Self::InconsistentObservations => {
                write!(f, "observed symbols violate parity constraints")
            }
            Self::Underdetermined { unknowns, rank } => {
                write!(
                    f,
                    "erasure system is underdetermined: {unknowns} unknowns with rank {rank}"
                )
            }
            Self::NonzeroCsrStart { actual } => {
                write!(f, "CSR offsets must start at 0, got {actual}")
            }
            Self::TrailingCsrEntries { expected, actual } => write!(
                f,
                "CSR column entries length {actual} exceeds final offset {expected}"
            ),
        }
    }
}

impl core::error::Error for Error {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            #[cfg(feature = "std")]
            Self::Graph(err) => Some(err),
            #[cfg(not(feature = "std"))]
            Self::Graph(_) => None,
            Self::Matrix(err) => Some(err),
            Self::Metric(err) => Some(err),
            Self::RateMatch(err) => Some(err),
            Self::BeliefPropagation(err) => Some(err),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Error;
    use alloc::format;
    use core::error::Error as CoreError;
    use fgraph::GraphError;
    use linear_code::error::CodeError;
    use ratematch::RateMatchError;
    use softmetric::MetricError;

    #[test]
    fn all_variants_format_and_chain_sources() {
        let bp_err = bp_engine::DecodeError::InvalidScheduleSpan;
        let variants: [Error; 27] = [
            Error::from(GraphError::EmptySupport),
            Error::from(CodeError::NotInformationSet),
            Error::from(MetricError::ImpossibleRow { row: 0 }),
            Error::from(RateMatchError::NotBijective),
            Error::from(bp_err),
            Error::Capacity { rows: 2, cols: 3 },
            Error::Allocation { bytes: 1024 },
            Error::InvalidLift { lift: 0 },
            Error::InvalidShift { shift: -2, lift: 4 },
            Error::InvalidCoupling {
                length: 0,
                memory: 1,
            },
            Error::InvalidDegree {
                variable: 0,
                degree: 5,
                checks: 4,
            },
            Error::InvalidHammingOrder { order: 1 },
            Error::ComponentWidth {
                check: 0,
                degree: 3,
                width: 7,
            },
            Error::ComponentStateSpace {
                degree: 31,
                rank: 20,
            },
            Error::AmbiguousComponentRule { degree: 7 },
            Error::InfeasibleComponent { degree: 7 },
            Error::InvalidWindow {
                width: 1,
                memory: 2,
            },
            Error::UnsupportedWindowBoundary,
            Error::InvalidBit { index: 3, value: 2 },
            Error::FillerMismatch { coordinate: 5 },
            Error::IncompatibleRound,
            Error::EvidenceCapacity,
            Error::ContradictoryEvidence { coordinate: 1 },
            Error::InconsistentObservations,
            Error::Underdetermined {
                unknowns: 4,
                rank: 2,
            },
            Error::NonzeroCsrStart { actual: 1 },
            Error::TrailingCsrEntries {
                expected: 2,
                actual: 3,
            },
        ];
        for err in &variants {
            assert!(!format!("{err}").is_empty());
        }
        assert!(variants[1].source().is_some());
        assert!(variants[2].source().is_some());
        assert!(variants[3].source().is_some());
        assert!(variants[4].source().is_some());
        assert!(variants[5].source().is_none());
        assert!(variants[25].source().is_none());
        assert!(variants[26].source().is_none());
        assert_eq!(
            format!("{}", variants[25]),
            "CSR offsets must start at 0, got 1"
        );
        assert_eq!(
            format!("{}", variants[26]),
            "CSR column entries length 3 exceeds final offset 2"
        );
        let cap_err = gfm::bits::BitMatrix::zeros(usize::MAX, 1).unwrap_err();
        let cap = Error::from_gfm_capacity(cap_err);
        assert_eq!(
            cap,
            Error::Capacity {
                rows: usize::MAX,
                cols: 1
            }
        );
    }
}
