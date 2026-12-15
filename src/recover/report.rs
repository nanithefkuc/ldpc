/// Summary report produced by erasure recovery operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveryReport {
    /// Total number of erased coordinates supplied.
    pub erased_count: usize,
    /// Number of erased coordinates resolved directly by degree-one peeling.
    pub peeled_count: usize,
    /// Number of remaining erased coordinates passed to the `Hybrid` solver.
    pub residual_unknowns: usize,
    /// Number of residual parity-check rows in the reduced `Hybrid` system.
    pub residual_rows: usize,
}
