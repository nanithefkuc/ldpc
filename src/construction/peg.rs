use crate::alloc_util::{alloc_vec_filled, try_reserve_vec};
use crate::code::{BinaryCode, WeightedCode};
use crate::error::Error;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU32;
use fgf::Field;
use fgraph::generate::{SplitMix64, sample_nonzero, seed_for};
use fgraph::topology::{TannerGraph, WeightedTannerGraph};
use fgraph::weight::Weighted;

const PEG_TOPO_DOMAIN: u64 = 0x5045_475F_544F_504F;
const PEG_WEIGHT_DOMAIN: u64 = 0x5045_475F_5747_4854;

struct PegTopology {
    variables: u32,
    logical_checks: usize,
    active_offsets: Vec<usize>,
    active_vars: Vec<u32>,
    active_to_logical: Option<Box<[u32]>>,
}

/// Constructs a deterministic binary Tanner graph via Progressive Edge Growth
/// (PEG) with variable degree profile `variable_degrees`.
///
/// The variable count is `variable_degrees.len()`. Each variable `v = 0..n`
/// attaches `variable_degrees[v]` edges to distinct checks by exhaustive
/// alternating BFS maximizing local girth (unreachable checks first, then
/// maximum BFS distance, then minimum current check degree, with ascending
/// tie-breaking and zero PRNG draws for singleton candidate sets). Empty
/// check rows are omitted from the active graph while `logical_check_count`
/// remains `checks`.
///
/// # Errors
///
/// Returns [`Error::Capacity`] if `checks`, `variable_degrees.len()`, or the
/// total edge count exceeds `u32`, [`Error::InvalidDegree`] if any degree
/// exceeds `checks`, or [`Error::Allocation`] / [`Error::Graph`] on storage
/// failure.
pub fn peg_binary(
    checks: usize,
    variable_degrees: &[usize],
    seed: u64,
) -> Result<BinaryCode, Error> {
    let topo = build_peg_topology(checks, variable_degrees, seed)?;
    let graph = TannerGraph::from_csr(topo.variables, &topo.active_offsets, &topo.active_vars)?;
    Ok(BinaryCode::from_graph_with_mapping(
        graph,
        topo.logical_checks,
        topo.active_to_logical,
    ))
}

/// Constructs a deterministic weighted Tanner graph over `F` via Progressive
/// Edge Growth (PEG) with variable degree profile `variable_degrees`.
///
/// Topology construction is identical to [`peg_binary`] and completely
/// invariant to `F`; non-zero edge weights are then sampled independently via
/// [`fgraph::generate::sample_nonzero`] in canonical CSR edge order.
///
/// # Errors
///
/// Returns [`Error::Capacity`] if `checks`, `variable_degrees.len()`, or the
/// total edge count exceeds `u32`, [`Error::InvalidDegree`] if any degree
/// exceeds `checks`, or [`Error::Allocation`] / [`Error::Graph`] on storage
/// failure.
pub fn peg_weighted<F: Field>(
    checks: usize,
    variable_degrees: &[usize],
    seed: u64,
) -> Result<WeightedCode<F>, Error> {
    let topo = build_peg_topology(checks, variable_degrees, seed)?;
    let mut weight_rng = SplitMix64::new(seed_for(seed, PEG_WEIGHT_DOMAIN));
    let mut weights = try_reserve_vec::<Weighted<F>>(topo.active_vars.len())?;
    for _ in 0..topo.active_vars.len() {
        weights.push(sample_nonzero::<F>(&mut weight_rng));
    }
    let graph = WeightedTannerGraph::from_csr(
        topo.variables,
        &topo.active_offsets,
        &topo.active_vars,
        &weights,
    )?;
    Ok(WeightedCode::from_graph_with_mapping(
        graph,
        topo.logical_checks,
        topo.active_to_logical,
    ))
}

fn build_peg_topology(
    checks: usize,
    variable_degrees: &[usize],
    seed: u64,
) -> Result<PegTopology, Error> {
    let variables = variable_degrees.len();
    let _ = u32::try_from(checks).map_err(|_| Error::Capacity {
        rows: checks,
        cols: variables,
    })?;
    let vars_u32 = u32::try_from(variables).map_err(|_| Error::Capacity {
        rows: checks,
        cols: variables,
    })?;

    let mut total_edges = 0usize;
    for (variable, &degree) in variable_degrees.iter().enumerate() {
        if degree > checks {
            return Err(Error::InvalidDegree {
                variable,
                degree,
                checks,
            });
        }
        total_edges = total_edges.checked_add(degree).ok_or(Error::Capacity {
            rows: checks,
            cols: variables,
        })?;
    }
    let _ = u32::try_from(total_edges).map_err(|_| Error::Capacity {
        rows: checks,
        cols: variables,
    })?;

    if total_edges == 0 {
        let active_to_logical = if checks > 0 {
            Some(Box::new([]) as Box<[u32]>)
        } else {
            None
        };
        return Ok(PegTopology {
            variables: vars_u32,
            logical_checks: checks,
            active_offsets: vec![0],
            active_vars: Vec::new(),
            active_to_logical,
        });
    }

    let checks_plus_one = checks.checked_add(1).ok_or(Error::Capacity {
        rows: checks,
        cols: variables,
    })?;

    let mut var_adj = try_reserve_vec::<Vec<u32>>(variables)?;
    for &degree in variable_degrees {
        var_adj.push(try_reserve_vec::<u32>(degree)?);
    }
    let mut check_adj = alloc_vec_filled(checks, Vec::<u32>::new())?;
    let mut var_visited = alloc_vec_filled(variables, 0u32)?;
    let mut check_dist = alloc_vec_filled(checks, u32::MAX)?;
    let mut var_queue = Vec::<u32>::new();
    let mut check_queue = Vec::<u32>::new();
    let mut candidates = Vec::<u32>::new();
    let mut topo_rng = SplitMix64::new(seed_for(seed, PEG_TOPO_DOMAIN));
    let mut stamp = 0u32;

    for (v, &degree) in variable_degrees.iter().enumerate() {
        let v_u32 = u32::try_from(v).expect("validated variable index fits u32");
        for _ in 0..degree {
            stamp += 1;
            var_visited[v] = stamp;
            var_queue.clear();
            var_queue.push(v_u32);

            let mut depth = 0u32;
            while !var_queue.is_empty() {
                check_queue.clear();
                let next_dist = depth + 1;
                for &u in &var_queue {
                    for &c in &var_adj[u as usize] {
                        let c_idx = c as usize;
                        if check_dist[c_idx] == u32::MAX {
                            check_dist[c_idx] = next_dist;
                            check_queue.push(c);
                        }
                    }
                }
                var_queue.clear();
                for &c in &check_queue {
                    for &w in &check_adj[c as usize] {
                        let w_idx = w as usize;
                        if var_visited[w_idx] != stamp {
                            var_visited[w_idx] = stamp;
                            var_queue.push(w);
                        }
                    }
                }
                depth = next_dist;
            }

            let mut best_dist = 0u32;
            let mut best_deg = usize::MAX;
            candidates.clear();
            for (c_idx, dist_slot) in check_dist.iter_mut().enumerate() {
                let dist = *dist_slot;
                *dist_slot = u32::MAX;
                if dist == 1 {
                    continue;
                }
                let deg = check_adj[c_idx].len();
                if dist > best_dist || (dist == best_dist && deg < best_deg) {
                    best_dist = dist;
                    best_deg = deg;
                    candidates.clear();
                    candidates.push(c_idx as u32);
                } else if dist == best_dist && deg == best_deg {
                    candidates.push(c_idx as u32);
                }
            }

            let chosen = if candidates.len() == 1 {
                candidates[0]
            } else {
                let bound = NonZeroU32::new(
                    u32::try_from(candidates.len()).expect("candidate count fits u32"),
                )
                .expect("degree <= checks ensures at least one admissible check");
                candidates[topo_rng.below(bound) as usize]
            };

            var_adj[v].push(chosen);
            let chosen_adj = &mut check_adj[chosen as usize];
            chosen_adj.try_reserve(1).map_err(|_| Error::Allocation {
                bytes: core::mem::size_of::<u32>(),
            })?;
            chosen_adj.push(v_u32);
        }
    }

    let mut active_offsets = try_reserve_vec::<usize>(checks_plus_one)?;
    active_offsets.push(0);
    let mut active_vars = try_reserve_vec::<u32>(total_edges)?;
    let mut mapping = try_reserve_vec::<u32>(checks.min(total_edges))?;

    for (c, vars) in check_adj.iter().enumerate() {
        if vars.is_empty() {
            continue;
        }
        active_vars.extend_from_slice(vars);
        active_offsets.push(active_vars.len());
        mapping.push(u32::try_from(c).expect("validated check index fits u32"));
    }

    let active_to_logical = if mapping.len() < checks {
        Some(mapping.into_boxed_slice())
    } else {
        None
    };

    Ok(PegTopology {
        variables: vars_u32,
        logical_checks: checks,
        active_offsets,
        active_vars,
        active_to_logical,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::FiniteField;
    use fgf::binary::{AES, Polynomial};
    use fgf::prime::Mersenne31;

    type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

    #[test]
    fn degenerate_zero_checks_and_zero_degrees() {
        let empty = peg_binary(0, &[], 0).unwrap();
        assert_eq!(empty.variable_count(), 0);
        assert_eq!(empty.logical_check_count(), 0);
        assert_eq!(empty.active_check_count(), 0);
        assert!(empty.active_to_logical().is_none());

        let zero_checks = peg_binary(0, &[0, 0, 0], 99).unwrap();
        assert_eq!(zero_checks.variable_count(), 3);
        assert_eq!(zero_checks.logical_check_count(), 0);
        assert_eq!(zero_checks.active_check_count(), 0);
        assert!(zero_checks.active_to_logical().is_none());

        let w_zero_checks = peg_weighted::<Gf256>(0, &[0, 0], 99).unwrap();
        assert_eq!(w_zero_checks.variable_count(), 2);
        assert_eq!(w_zero_checks.logical_check_count(), 0);
        assert_eq!(w_zero_checks.active_check_count(), 0);

        let all_unused = peg_binary(4, &[0, 0], 1).unwrap();
        assert_eq!(all_unused.variable_count(), 2);
        assert_eq!(all_unused.logical_check_count(), 4);
        assert_eq!(all_unused.active_check_count(), 0);
        assert_eq!(all_unused.active_to_logical(), Some(&[][..]));
    }

    #[test]
    fn unused_checks_preserved_and_singleton_consumes_zero_draws() {
        // Checks = 3, degrees = [1, 1, 1, 2]:
        // v = 0 draws from [0, 1, 2]; v = 1 draws from remaining 2;
        // v = 2 sees a singleton [last] -> consumes ZERO RNG draws;
        // v = 3 edge 0 draws from [0, 1, 2] using the 3rd RNG draw!
        let seed = 42u64;
        let code = peg_binary(3, &[1, 1, 1, 2], seed).unwrap();
        let mut rng = SplitMix64::new(seed_for(seed, PEG_TOPO_DOMAIN));
        let p0 = rng.below(NonZeroU32::new(3).unwrap());
        let p1 = rng.below(NonZeroU32::new(2).unwrap());
        let p3_first = rng.below(NonZeroU32::new(3).unwrap());

        let mut remaining = alloc::vec![0u32, 1, 2];
        let c0 = remaining.remove(p0 as usize);
        let c1 = remaining.remove(p1 as usize);
        let c2 = remaining[0];
        assert!(code.graph().check_neighbors(c0).unwrap().contains(&0));
        assert!(code.graph().check_neighbors(c1).unwrap().contains(&1));
        assert!(code.graph().check_neighbors(c2).unwrap().contains(&2));
        // v = 3's first edge must land in `p3_first` (proving v = 2 drew nothing).
        assert!(code.graph().check_neighbors(p3_first).unwrap().contains(&3));

        // Partial usage preserves logical_checks and active_to_logical.
        let sparse = peg_binary(6, &[1, 1], 123).unwrap();
        assert_eq!(sparse.logical_check_count(), 6);
        assert_eq!(sparse.active_check_count(), 2);
        assert_eq!(sparse.active_to_logical().unwrap().len(), 2);
        assert_eq!(sparse.edge_count(), 2);
    }

    #[test]
    fn peg_topology_is_deterministic_field_invariant_and_high_girth() {
        let degrees = [3usize; 6];
        let bin_a = peg_binary(12, &degrees, 0xDEAD_BEEF).unwrap();
        let bin_b = peg_binary(12, &degrees, 0xDEAD_BEEF).unwrap();
        let w256 = peg_weighted::<Gf256>(12, &degrees, 0xDEAD_BEEF).unwrap();
        let wm31 = peg_weighted::<Mersenne31>(12, &degrees, 0xDEAD_BEEF).unwrap();

        assert_eq!(bin_a, bin_b);
        assert_eq!(bin_a.graph(), w256.graph().topology());
        assert_eq!(w256.graph().topology(), wm31.graph().topology());
        assert_eq!(bin_a.active_to_logical(), w256.active_to_logical());
        assert_eq!(bin_a.edge_count(), 18);

        // Verify no 4-cycles (every pair of distinct checks shares <= 1 variable).
        let g = bin_a.graph();
        for c1 in 0..g.check_count() {
            let n1 = g.check_neighbors(c1).unwrap();
            for c2 in (c1 + 1)..g.check_count() {
                let n2 = g.check_neighbors(c2).unwrap();
                let shared = n1.iter().filter(|v| n2.contains(v)).count();
                assert!(shared <= 1, "4-cycle between checks {c1} and {c2}");
            }
        }

        // Different seed produces distinct weighted graph, and certification works.
        let w256_other = peg_weighted::<Gf256>(12, &degrees, 0xCAFE_BABE).unwrap();
        assert_ne!(w256.graph().weights(), w256_other.graph().weights());
        assert!(w256.certify().is_ok());
        assert!(wm31.certify().is_ok());
    }

    #[test]
    fn peg_validation_errors() {
        assert_eq!(
            peg_binary(3, &[2, 4], 0),
            Err(Error::InvalidDegree {
                variable: 1,
                degree: 4,
                checks: 3
            })
        );
        assert_eq!(
            peg_binary(0, &[0, 1], 0),
            Err(Error::InvalidDegree {
                variable: 1,
                degree: 1,
                checks: 0
            })
        );
        assert_eq!(
            peg_weighted::<Gf256>(2, &[3], 0),
            Err(Error::InvalidDegree {
                variable: 0,
                degree: 3,
                checks: 2
            })
        );
        let res_edges = peg_binary(u32::MAX as usize, &[u32::MAX as usize, 1], 0);
        assert!(matches!(res_edges, Err(Error::Capacity { .. })));
        if let Some(too_many) = (u32::MAX as usize).checked_add(1) {
            assert_eq!(
                peg_binary(too_many, &[], 0),
                Err(Error::Capacity {
                    rows: too_many,
                    cols: 0
                })
            );
        }
    }
}
