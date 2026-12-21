use crate::alloc_util::{alloc_boxed_filled, alloc_vec_filled, try_reserve_vec};
use crate::error::Error;
use alloc::boxed::Box;
use alloc::vec::Vec;
use bp_engine::DecodeReport;
use bp_engine::binary::{SingleParity, SingleParityAlgorithm};
use core::any::TypeId;
use core::num::NonZeroU32;
use fgraph::topology::TannerGraph;
use softmetric::llr::Llr;
use softmetric::ops;

#[inline]
const fn rotr_z(x: u64, shift: u32, z: u32, mask: u64) -> u64 {
    if shift == 0 {
        x
    } else {
        ((x >> shift) | (x << (z - shift))) & mask
    }
}

#[inline]
const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Safe `Z`-lane layered belief-propagation plan for quasi-cyclic binary
/// `TannerGraph`s whose base rows contain no duplicate base columns (`2 <= Z <= 64`).
///
/// Composes `softmetric::ops::min_sum_extrinsic_striped` inside `#![forbid(unsafe_code)]`
/// for `MinSum`, `NormalizedMinSum`, and `OffsetMinSum` check rules.
#[derive(Debug, Clone)]
pub(crate) struct QcLayeredPlan {
    z: usize,
    stride: usize,
    mask: u64,
    m_b: usize,
    n_b: usize,
    base_edges: usize,
    max_deg: usize,
    norm: f32,
    offset: f32,
    layer_ptr: Box<[usize]>,
    layer_edges: Box<[(u16, u8)]>,
}

#[derive(Debug, Clone)]
pub(crate) struct QcLayeredWorkspace<L: Llr> {
    app_f32: Box<[f32]>,
    q_ext_f32: Box<[f32]>,
    edge_f32: Box<[f32]>,
    q_f32: Box<[f32]>,
    app_i32: Box<[i32]>,
    q_ext_i32: Box<[i32]>,
    edge_i8: Box<[i8]>,
    q_i8: Box<[i8]>,
    edge_i16: Box<[i16]>,
    q_i16: Box<[i16]>,
    app_out: Box<[L]>,
    sign_words: Box<[u64]>,
    z: usize,
    stride: usize,
    base_edges: usize,
    max_deg: usize,
}

impl<L: Llr> QcLayeredWorkspace<L> {
    pub(crate) fn new(plan: &QcLayeredPlan) -> Result<Self, Error> {
        let n = plan.n_b * plan.z;
        let q_len = plan.max_deg * plan.stride;
        let edge_len = plan.base_edges * plan.stride;
        let is_f32 = TypeId::of::<L>() == TypeId::of::<f32>();
        let is_i8 = TypeId::of::<L>() == TypeId::of::<i8>();
        let is_i16 = TypeId::of::<L>() == TypeId::of::<i16>();
        let is_int = is_i8 || is_i16;
        Ok(Self {
            app_f32: alloc_boxed_filled(if is_f32 { n } else { 0 }, 0.0f32)?,
            q_ext_f32: alloc_boxed_filled(if is_f32 { q_len } else { 0 }, 0.0f32)?,
            edge_f32: alloc_boxed_filled(if is_f32 { edge_len } else { 0 }, 0.0f32)?,
            q_f32: alloc_boxed_filled(if is_f32 { q_len } else { 0 }, 0.0f32)?,
            app_i32: alloc_boxed_filled(if is_int { n } else { 0 }, 0i32)?,
            q_ext_i32: alloc_boxed_filled(if is_int { q_len } else { 0 }, 0i32)?,
            edge_i8: alloc_boxed_filled(if is_i8 { edge_len } else { 0 }, 0i8)?,
            q_i8: alloc_boxed_filled(if is_i8 { q_len } else { 0 }, 0i8)?,
            edge_i16: alloc_boxed_filled(if is_i16 { edge_len } else { 0 }, 0i16)?,
            q_i16: alloc_boxed_filled(if is_i16 { q_len } else { 0 }, 0i16)?,
            app_out: alloc_boxed_filled(n, L::default())?,
            sign_words: alloc_boxed_filled(plan.n_b, 0u64)?,
            z: plan.z,
            stride: plan.stride,
            base_edges: plan.base_edges,
            max_deg: plan.max_deg,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.app_f32.fill(0.0);
        self.q_ext_f32.fill(0.0);
        self.edge_f32.fill(0.0);
        self.q_f32.fill(0.0);
        self.app_i32.fill(0);
        self.q_ext_i32.fill(0);
        self.edge_i8.fill(0);
        self.q_i8.fill(0);
        self.edge_i16.fill(0);
        self.q_i16.fill(0);
        self.app_out.fill(L::default());
        self.sign_words.fill(0);
    }

    #[inline]
    pub(crate) fn matches(&self, plan: &QcLayeredPlan) -> bool {
        self.z == plan.z
            && self.stride == plan.stride
            && self.base_edges == plan.base_edges
            && self.max_deg >= plan.max_deg
            && self.sign_words.len() == plan.n_b
            && self.app_out.len() == plan.n_b * plan.z
    }

    #[inline]
    pub(crate) fn aposteriori(&self) -> &[L] {
        &self.app_out
    }
}

impl QcLayeredPlan {
    pub(crate) fn try_build(
        graph: &TannerGraph,
        check: SingleParity,
    ) -> Result<Option<Self>, Error> {
        let (norm, offset) = match check.algorithm() {
            SingleParityAlgorithm::MinSum => (1.0f32, 0.0f32),
            SingleParityAlgorithm::NormalizedMinSum { alpha } => (alpha, 0.0f32),
            SingleParityAlgorithm::OffsetMinSum { beta } => (1.0f32, beta),
            SingleParityAlgorithm::SelfCorrectedMinSum { .. }
            | SingleParityAlgorithm::SumProduct { .. }
            | _ => return Ok(None),
        };
        let m = graph.check_count() as usize;
        let n = graph.variable_count() as usize;
        if m < 2 || n < 2 || graph.max_variable_degree() > 65_535 {
            return Ok(None);
        }
        let g = gcd(m, n);
        if g < 2 {
            return Ok(None);
        }

        let mut candidates = Vec::new();
        let limit = g.min(64);
        for z in (2..=limit).rev() {
            if g.is_multiple_of(z) && n / z <= usize::from(u16::MAX) {
                candidates.push(z);
            }
        }
        if candidates.is_empty() {
            return Ok(None);
        }

        let mut expected = Vec::new();
        for z in candidates {
            if let Some(plan) = Self::try_build_for_z(graph, z, norm, offset, &mut expected)? {
                return Ok(Some(plan));
            }
        }
        Ok(None)
    }

    fn try_build_for_z(
        graph: &TannerGraph,
        z: usize,
        norm: f32,
        offset: f32,
        expected: &mut Vec<u32>,
    ) -> Result<Option<Self>, Error> {
        let m = graph.check_count() as usize;
        let n = graph.variable_count() as usize;
        let m_b = m / z;
        let n_b = n / z;

        let mut layer_ptr = try_reserve_vec(m_b + 1)?;
        layer_ptr.push(0usize);
        let mut layer_edges = Vec::<(u16, u8)>::new();
        let mut max_deg = 0usize;
        let mut col_seen = alloc_vec_filled(n_b, false)?;

        for b in 0..m_b {
            let row0 = (b * z) as u32;
            let Some(neighbors0) = graph.check_neighbors(row0) else {
                return Ok(None);
            };
            if neighbors0.len() < 2 {
                return Ok(None);
            }
            let row_start = layer_edges.len();
            col_seen.fill(false);
            for &var in neighbors0 {
                let cb = (var as usize) / z;
                let shift = (var as usize) % z;
                // Require distinct base columns within each layer so all Z lane
                // updates touch disjoint variable coordinates without aliasing.
                if col_seen[cb] {
                    return Ok(None);
                }
                col_seen[cb] = true;
                layer_edges.push((
                    u16::try_from(cb).expect("n_b fits u16"),
                    u8::try_from(shift).expect("z <= 64"),
                ));
            }

            let edges_b = &layer_edges[row_start..];
            for phase in 1..z {
                let row_i = (b * z + phase) as u32;
                let Some(neighbors_i) = graph.check_neighbors(row_i) else {
                    return Ok(None);
                };
                if neighbors_i.len() != edges_b.len() {
                    return Ok(None);
                }
                expected.clear();
                for &(cb, shift) in edges_b {
                    let v = usize::from(cb) * z + (phase + usize::from(shift)) % z;
                    expected.push(u32::try_from(v).expect("n fits u32"));
                }
                expected.sort_unstable();
                if expected.as_slice() != neighbors_i {
                    return Ok(None);
                }
            }

            max_deg = max_deg.max(edges_b.len());
            layer_ptr.push(layer_edges.len());
        }

        let mask = if z == 64 { u64::MAX } else { (1u64 << z) - 1 };
        let stride = z.next_multiple_of(16);
        let base_edges = layer_edges.len();

        Ok(Some(Self {
            z,
            stride,
            mask,
            m_b,
            n_b,
            base_edges,
            max_deg,
            norm,
            offset,
            layer_ptr: layer_ptr.into_boxed_slice(),
            layer_edges: layer_edges.into_boxed_slice(),
        }))
    }

    #[inline]
    fn check_syndrome(&self, sign_words: &[u64]) -> (bool, u32) {
        let z_u32 = u32::try_from(self.z).expect("z <= 64");
        let mask = self.mask;
        let mut unsatisfied = 0u32;
        for b in 0..self.m_b {
            let start = self.layer_ptr[b];
            let end = self.layer_ptr[b + 1];
            let mut syn = 0u64;
            for &(cb, shift) in &self.layer_edges[start..end] {
                syn ^= rotr_z(sign_words[cb as usize], u32::from(shift), z_u32, mask);
            }
            unsatisfied += syn.count_ones();
        }
        let total_checks = (self.m_b * self.z) as u32;
        (unsatisfied == 0, total_checks - unsatisfied)
    }

    #[inline]
    fn is_codeword(&self, sign_words: &[u64]) -> bool {
        let z_u32 = u32::try_from(self.z).expect("z <= 64");
        let mask = self.mask;
        for b in 0..self.m_b {
            let start = self.layer_ptr[b];
            let end = self.layer_ptr[b + 1];
            let mut syn = 0u64;
            for &(cb, shift) in &self.layer_edges[start..end] {
                syn ^= rotr_z(sign_words[cb as usize], u32::from(shift), z_u32, mask);
            }
            if syn != 0 {
                return false;
            }
        }
        true
    }

    #[inline]
    fn update_sign_words_f32(&self, app: &[f32], sign_words: &mut [u64]) {
        let z = self.z;
        for (cb, slot) in sign_words.iter_mut().enumerate() {
            let base = cb * z;
            let mut bits = 0u64;
            for (i, &val) in app[base..base + z].iter().enumerate() {
                bits |= u64::from(val < 0.0) << i;
            }
            *slot = bits;
        }
    }

    #[inline]
    fn update_sign_words_i32(&self, app: &[i32], sign_words: &mut [u64]) {
        let z = self.z;
        for (cb, slot) in sign_words.iter_mut().enumerate() {
            let base = cb * z;
            let mut bits = 0u64;
            for (i, &val) in app[base..base + z].iter().enumerate() {
                bits |= u64::from(val < 0) << i;
            }
            *slot = bits;
        }
    }

    /// Runs finite-evidence `Z`-lane layered decoding.
    ///
    /// Returns `None` if any channel observation is infinite or `L` is not a
    /// specialized fast-path type, allowing the caller to fall back cleanly to
    /// `bp-engine`.
    pub(crate) fn decode_finite<L: Llr>(
        &self,
        channel: &[L],
        max_iterations: u32,
        early_termination: bool,
        syndrome_cadence: NonZeroU32,
        ws: &mut QcLayeredWorkspace<L>,
        out: &mut [u8],
    ) -> Option<DecodeReport> {
        if TypeId::of::<L>() == TypeId::of::<f32>() {
            for (dst, &raw) in ws.app_f32.iter_mut().zip(channel) {
                let c = raw.canonicalize();
                if c.is_infinite() {
                    return None;
                }
                *dst = c.to_f32();
            }
            return Some(self.decode_f32(
                max_iterations,
                early_termination,
                syndrome_cadence,
                ws,
                out,
            ));
        }
        if TypeId::of::<L>() == TypeId::of::<i8>() {
            for (dst, &raw) in ws.app_i32.iter_mut().zip(channel) {
                let c = raw.canonicalize();
                if c.is_infinite() {
                    return None;
                }
                #[allow(clippy::cast_possible_truncation)]
                let val = c.to_f32() as i32;
                *dst = val;
            }
            return Some(self.decode_i8(
                max_iterations,
                early_termination,
                syndrome_cadence,
                ws,
                out,
            ));
        }
        if TypeId::of::<L>() == TypeId::of::<i16>() {
            for (dst, &raw) in ws.app_i32.iter_mut().zip(channel) {
                let c = raw.canonicalize();
                if c.is_infinite() {
                    return None;
                }
                #[allow(clippy::cast_possible_truncation)]
                let val = c.to_f32() as i32;
                *dst = val;
            }
            return Some(self.decode_i16(
                max_iterations,
                early_termination,
                syndrome_cadence,
                ws,
                out,
            ));
        }
        None
    }

    fn decode_f32<L: Llr>(
        &self,
        max_iterations: u32,
        early_termination: bool,
        syndrome_cadence: NonZeroU32,
        ws: &mut QcLayeredWorkspace<L>,
        out: &mut [u8],
    ) -> DecodeReport {
        let z = self.z;
        let stride = self.stride;
        let bound = L::MAX.to_f32();
        let total_checks = (self.m_b * z) as u32;

        ws.edge_f32.fill(0.0);

        let cadence = syndrome_cadence.get();
        let mut iterations = 0u32;
        let mut converged = if early_termination {
            self.update_sign_words_f32(&ws.app_f32, &mut ws.sign_words);
            self.is_codeword(&ws.sign_words)
        } else {
            false
        };

        if !converged {
            for iter in 1..=max_iterations {
                for b in 0..self.m_b {
                    let start = self.layer_ptr[b];
                    let end = self.layer_ptr[b + 1];
                    let deg = end - start;
                    let edges = &self.layer_edges[start..end];
                    let e_base = start * stride;

                    for (k, &(cb, shift)) in edges.iter().enumerate() {
                        let v_base = usize::from(cb) * z;
                        let s = usize::from(shift);
                        let e_row = &ws.edge_f32[e_base + k * stride..e_base + k * stride + z];
                        let q_row = &mut ws.q_f32[k * stride..k * stride + z];
                        let q_ext = &mut ws.q_ext_f32[k * stride..k * stride + z];
                        let app_blk = &ws.app_f32[v_base..v_base + z];

                        if s == 0 {
                            for (((qe, q), &a), &e) in q_ext
                                .iter_mut()
                                .zip(q_row.iter_mut())
                                .zip(app_blk)
                                .zip(e_row)
                            {
                                let ext = a - e;
                                *qe = ext;
                                *q = ext.clamp(-bound, bound) + 0.0;
                            }
                        } else {
                            let (lo, hi) = app_blk.split_at(s);
                            let split = z - s;
                            for (((qe, q), &a), &e) in q_ext[..split]
                                .iter_mut()
                                .zip(q_row[..split].iter_mut())
                                .zip(hi)
                                .zip(&e_row[..split])
                            {
                                let ext = a - e;
                                *qe = ext;
                                *q = ext.clamp(-bound, bound) + 0.0;
                            }
                            for (((qe, q), &a), &e) in q_ext[split..]
                                .iter_mut()
                                .zip(q_row[split..].iter_mut())
                                .zip(lo)
                                .zip(&e_row[split..])
                            {
                                let ext = a - e;
                                *qe = ext;
                                *q = ext.clamp(-bound, bound) + 0.0;
                            }
                        }
                    }

                    ops::min_sum_extrinsic_striped(
                        &mut ws.q_f32[..deg * stride],
                        deg,
                        stride,
                        self.norm,
                        self.offset,
                    );

                    for (k, &(cb, shift)) in edges.iter().enumerate() {
                        let v_base = usize::from(cb) * z;
                        let s = usize::from(shift);
                        let e_row = &mut ws.edge_f32[e_base + k * stride..e_base + k * stride + z];
                        let q_row = &ws.q_f32[k * stride..k * stride + z];
                        let q_ext = &ws.q_ext_f32[k * stride..k * stride + z];
                        let app_blk = &mut ws.app_f32[v_base..v_base + z];

                        e_row.copy_from_slice(q_row);
                        if s == 0 {
                            for ((a, &qe), &q) in app_blk.iter_mut().zip(q_ext).zip(q_row) {
                                *a = qe + q;
                            }
                        } else {
                            let (lo, hi) = app_blk.split_at_mut(s);
                            let split = z - s;
                            for ((a, &qe), &q) in
                                hi.iter_mut().zip(&q_ext[..split]).zip(&q_row[..split])
                            {
                                *a = qe + q;
                            }
                            for ((a, &qe), &q) in
                                lo.iter_mut().zip(&q_ext[split..]).zip(&q_row[split..])
                            {
                                *a = qe + q;
                            }
                        }
                    }
                }
                iterations = iter;
                if early_termination && (iter.is_multiple_of(cadence) || iter == max_iterations) {
                    self.update_sign_words_f32(&ws.app_f32, &mut ws.sign_words);
                    if self.is_codeword(&ws.sign_words) {
                        converged = true;
                        break;
                    }
                }
            }
        }

        let satisfied_checks = if converged {
            total_checks
        } else {
            self.update_sign_words_f32(&ws.app_f32, &mut ws.sign_words);
            self.check_syndrome(&ws.sign_words).1
        };
        for ((dst_app, dst_bit), &val) in ws.app_out.iter_mut().zip(out.iter_mut()).zip(&ws.app_f32)
        {
            let clamped = val.clamp(-bound, bound) + 0.0;
            *dst_app = L::from_f32(clamped);
            *dst_bit = u8::from(val < 0.0);
        }
        DecodeReport {
            iterations,
            satisfied_checks,
            converged,
        }
    }

    fn decode_i8<L: Llr>(
        &self,
        max_iterations: u32,
        early_termination: bool,
        syndrome_cadence: NonZeroU32,
        ws: &mut QcLayeredWorkspace<L>,
        out: &mut [u8],
    ) -> DecodeReport {
        let z = self.z;
        let stride = self.stride;
        let total_checks = (self.m_b * z) as u32;
        const MAX_INT: i32 = 63;

        ws.edge_i8.fill(0);

        let cadence = syndrome_cadence.get();
        let mut iterations = 0u32;
        let mut converged = if early_termination {
            self.update_sign_words_i32(&ws.app_i32, &mut ws.sign_words);
            self.is_codeword(&ws.sign_words)
        } else {
            false
        };

        if !converged {
            for iter in 1..=max_iterations {
                for b in 0..self.m_b {
                    let start = self.layer_ptr[b];
                    let end = self.layer_ptr[b + 1];
                    let deg = end - start;
                    let edges = &self.layer_edges[start..end];
                    let e_base = start * stride;

                    for (k, &(cb, shift)) in edges.iter().enumerate() {
                        let v_base = usize::from(cb) * z;
                        let s = usize::from(shift);
                        let e_row = &ws.edge_i8[e_base + k * stride..e_base + k * stride + z];
                        let q_row = &mut ws.q_i8[k * stride..k * stride + z];
                        let q_ext = &mut ws.q_ext_i32[k * stride..k * stride + z];
                        let app_blk = &ws.app_i32[v_base..v_base + z];

                        if s == 0 {
                            for (((qe, q), &a), &e) in q_ext
                                .iter_mut()
                                .zip(q_row.iter_mut())
                                .zip(app_blk)
                                .zip(e_row)
                            {
                                let ext = a - i32::from(e);
                                *qe = ext;
                                #[allow(clippy::cast_possible_truncation)]
                                let clamped = ext.clamp(-MAX_INT, MAX_INT) as i8;
                                *q = clamped;
                            }
                        } else {
                            let (lo, hi) = app_blk.split_at(s);
                            let split = z - s;
                            for (((qe, q), &a), &e) in q_ext[..split]
                                .iter_mut()
                                .zip(q_row[..split].iter_mut())
                                .zip(hi)
                                .zip(&e_row[..split])
                            {
                                let ext = a - i32::from(e);
                                *qe = ext;
                                #[allow(clippy::cast_possible_truncation)]
                                let clamped = ext.clamp(-MAX_INT, MAX_INT) as i8;
                                *q = clamped;
                            }
                            for (((qe, q), &a), &e) in q_ext[split..]
                                .iter_mut()
                                .zip(q_row[split..].iter_mut())
                                .zip(lo)
                                .zip(&e_row[split..])
                            {
                                let ext = a - i32::from(e);
                                *qe = ext;
                                #[allow(clippy::cast_possible_truncation)]
                                let clamped = ext.clamp(-MAX_INT, MAX_INT) as i8;
                                *q = clamped;
                            }
                        }
                    }

                    ops::min_sum_extrinsic_striped(
                        &mut ws.q_i8[..deg * stride],
                        deg,
                        stride,
                        self.norm,
                        self.offset,
                    );

                    for (k, &(cb, shift)) in edges.iter().enumerate() {
                        let v_base = usize::from(cb) * z;
                        let s = usize::from(shift);
                        let e_row = &mut ws.edge_i8[e_base + k * stride..e_base + k * stride + z];
                        let q_row = &ws.q_i8[k * stride..k * stride + z];
                        let q_ext = &ws.q_ext_i32[k * stride..k * stride + z];
                        let app_blk = &mut ws.app_i32[v_base..v_base + z];

                        e_row.copy_from_slice(q_row);
                        if s == 0 {
                            for ((a, &qe), &q) in app_blk.iter_mut().zip(q_ext).zip(q_row) {
                                *a = qe + i32::from(q);
                            }
                        } else {
                            let (lo, hi) = app_blk.split_at_mut(s);
                            let split = z - s;
                            for ((a, &qe), &q) in
                                hi.iter_mut().zip(&q_ext[..split]).zip(&q_row[..split])
                            {
                                *a = qe + i32::from(q);
                            }
                            for ((a, &qe), &q) in
                                lo.iter_mut().zip(&q_ext[split..]).zip(&q_row[split..])
                            {
                                *a = qe + i32::from(q);
                            }
                        }
                    }
                }
                iterations = iter;
                if early_termination && (iter.is_multiple_of(cadence) || iter == max_iterations) {
                    self.update_sign_words_i32(&ws.app_i32, &mut ws.sign_words);
                    if self.is_codeword(&ws.sign_words) {
                        converged = true;
                        break;
                    }
                }
            }
        }

        let satisfied_checks = if converged {
            total_checks
        } else {
            self.update_sign_words_i32(&ws.app_i32, &mut ws.sign_words);
            self.check_syndrome(&ws.sign_words).1
        };
        for ((dst_app, dst_bit), &val) in ws.app_out.iter_mut().zip(out.iter_mut()).zip(&ws.app_i32)
        {
            #[allow(clippy::cast_precision_loss)]
            let clamped = val.clamp(-MAX_INT, MAX_INT) as f32;
            *dst_app = L::from_f32(clamped);
            *dst_bit = u8::from(val < 0);
        }
        DecodeReport {
            iterations,
            satisfied_checks,
            converged,
        }
    }

    fn decode_i16<L: Llr>(
        &self,
        max_iterations: u32,
        early_termination: bool,
        syndrome_cadence: NonZeroU32,
        ws: &mut QcLayeredWorkspace<L>,
        out: &mut [u8],
    ) -> DecodeReport {
        let z = self.z;
        let stride = self.stride;
        let total_checks = (self.m_b * z) as u32;
        const MAX_INT: i32 = 16_383;

        ws.edge_i16.fill(0);

        let cadence = syndrome_cadence.get();
        let mut iterations = 0u32;
        let mut converged = if early_termination {
            self.update_sign_words_i32(&ws.app_i32, &mut ws.sign_words);
            self.is_codeword(&ws.sign_words)
        } else {
            false
        };

        if !converged {
            for iter in 1..=max_iterations {
                for b in 0..self.m_b {
                    let start = self.layer_ptr[b];
                    let end = self.layer_ptr[b + 1];
                    let deg = end - start;
                    let edges = &self.layer_edges[start..end];
                    let e_base = start * stride;

                    for (k, &(cb, shift)) in edges.iter().enumerate() {
                        let v_base = usize::from(cb) * z;
                        let s = usize::from(shift);
                        let e_row = &ws.edge_i16[e_base + k * stride..e_base + k * stride + z];
                        let q_row = &mut ws.q_i16[k * stride..k * stride + z];
                        let q_ext = &mut ws.q_ext_i32[k * stride..k * stride + z];
                        let app_blk = &ws.app_i32[v_base..v_base + z];

                        if s == 0 {
                            for (((qe, q), &a), &e) in q_ext
                                .iter_mut()
                                .zip(q_row.iter_mut())
                                .zip(app_blk)
                                .zip(e_row)
                            {
                                let ext = a - i32::from(e);
                                *qe = ext;
                                #[allow(clippy::cast_possible_truncation)]
                                let clamped = ext.clamp(-MAX_INT, MAX_INT) as i16;
                                *q = clamped;
                            }
                        } else {
                            let (lo, hi) = app_blk.split_at(s);
                            let split = z - s;
                            for (((qe, q), &a), &e) in q_ext[..split]
                                .iter_mut()
                                .zip(q_row[..split].iter_mut())
                                .zip(hi)
                                .zip(&e_row[..split])
                            {
                                let ext = a - i32::from(e);
                                *qe = ext;
                                #[allow(clippy::cast_possible_truncation)]
                                let clamped = ext.clamp(-MAX_INT, MAX_INT) as i16;
                                *q = clamped;
                            }
                            for (((qe, q), &a), &e) in q_ext[split..]
                                .iter_mut()
                                .zip(q_row[split..].iter_mut())
                                .zip(lo)
                                .zip(&e_row[split..])
                            {
                                let ext = a - i32::from(e);
                                *qe = ext;
                                #[allow(clippy::cast_possible_truncation)]
                                let clamped = ext.clamp(-MAX_INT, MAX_INT) as i16;
                                *q = clamped;
                            }
                        }
                    }

                    ops::min_sum_extrinsic_striped(
                        &mut ws.q_i16[..deg * stride],
                        deg,
                        stride,
                        self.norm,
                        self.offset,
                    );

                    for (k, &(cb, shift)) in edges.iter().enumerate() {
                        let v_base = usize::from(cb) * z;
                        let s = usize::from(shift);
                        let e_row = &mut ws.edge_i16[e_base + k * stride..e_base + k * stride + z];
                        let q_row = &ws.q_i16[k * stride..k * stride + z];
                        let q_ext = &ws.q_ext_i32[k * stride..k * stride + z];
                        let app_blk = &mut ws.app_i32[v_base..v_base + z];

                        e_row.copy_from_slice(q_row);
                        if s == 0 {
                            for ((a, &qe), &q) in app_blk.iter_mut().zip(q_ext).zip(q_row) {
                                *a = qe + i32::from(q);
                            }
                        } else {
                            let (lo, hi) = app_blk.split_at_mut(s);
                            let split = z - s;
                            for ((a, &qe), &q) in
                                hi.iter_mut().zip(&q_ext[..split]).zip(&q_row[..split])
                            {
                                *a = qe + i32::from(q);
                            }
                            for ((a, &qe), &q) in
                                lo.iter_mut().zip(&q_ext[split..]).zip(&q_row[split..])
                            {
                                *a = qe + i32::from(q);
                            }
                        }
                    }
                }
                iterations = iter;
                if early_termination && (iter.is_multiple_of(cadence) || iter == max_iterations) {
                    self.update_sign_words_i32(&ws.app_i32, &mut ws.sign_words);
                    if self.is_codeword(&ws.sign_words) {
                        converged = true;
                        break;
                    }
                }
            }
        }

        let satisfied_checks = if converged {
            total_checks
        } else {
            self.update_sign_words_i32(&ws.app_i32, &mut ws.sign_words);
            self.check_syndrome(&ws.sign_words).1
        };
        for ((dst_app, dst_bit), &val) in ws.app_out.iter_mut().zip(out.iter_mut()).zip(&ws.app_i32)
        {
            #[allow(clippy::cast_precision_loss)]
            let clamped = val.clamp(-MAX_INT, MAX_INT) as f32;
            *dst_app = L::from_f32(clamped);
            *dst_bit = u8::from(val < 0);
        }
        DecodeReport {
            iterations,
            satisfied_checks,
            converged,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::construction::wifi_802_11n_rate_half;
    use crate::decode::BinaryDecoder;
    use alloc::vec;
    use bp_engine::Schedule;
    use bp_engine::binary::{OMS_BETA_F32, OMS_BETA_I8, OMS_BETA_I16, SingleParity};

    #[test]
    fn qc_layered_matches_engine_across_llr_types_and_rules() {
        let cert = wifi_802_11n_rate_half();
        let code = cert.inner();

        // f32 OMS, NMS, MS (including early_termination = false and non-converged report).
        for check in [
            SingleParity::offset_min_sum(OMS_BETA_F32),
            SingleParity::normalized_min_sum(0.75),
            SingleParity::min_sum(),
        ] {
            let mut dec = BinaryDecoder::<f32>::new(code, check, Schedule::Layered, 4).unwrap();
            let mut ws = dec.workspace().unwrap();
            let mut obs = vec![2.5f32; 648];
            obs[0] = -1.5;
            let mut out = vec![0u8; 648];
            let res = dec.decode_bits_into(&obs, &mut out, &mut ws).unwrap();
            assert!(res.is_verified());
            assert!(ws.aposteriori().is_some());
            assert_eq!(ws.hard_decisions(), Some(out.as_slice()));

            // Early termination disabled runs all iterations and reports satisfied checks.
            dec.set_early_termination(false);
            dec.set_max_iterations(0);
            let mut bad_obs = vec![2.0f32; 648];
            bad_obs[0] = -2.0;
            let tent = dec.decode_bits_into(&bad_obs, &mut out, &mut ws).unwrap();
            assert!(!tent.is_verified());
            assert!(tent.report().satisfied_checks < tent.report().active_checks);

            // Infinite observation falls back cleanly to bp-engine.
            let mut inf_obs = vec![4.0f32; 648];
            inf_obs[0] = f32::INFINITY;
            let inf_res = dec.decode_bits_into(&inf_obs, &mut out, &mut ws).unwrap();
            assert!(inf_res.is_verified());

            ws.reset();
            assert!(ws.aposteriori().is_none());
            assert!(ws.hard_decisions().is_none());
        }

        // i8 and i16 OMS (converged, non-converged, infinite fallback, and reset).
        let mut dec_i8 = BinaryDecoder::<i8>::new(
            code,
            SingleParity::offset_min_sum(OMS_BETA_I8),
            Schedule::Layered,
            5,
        )
        .unwrap();
        let mut ws_i8 = dec_i8.workspace().unwrap();
        let mut obs_i8 = vec![16i8; 648];
        obs_i8[1] = -8;
        let mut out_i8 = vec![0u8; 648];
        assert!(
            dec_i8
                .decode_bits_into(&obs_i8, &mut out_i8, &mut ws_i8)
                .unwrap()
                .is_verified()
        );
        assert!(ws_i8.aposteriori().is_some());
        dec_i8.set_early_termination(false);
        dec_i8.set_max_iterations(0);
        let mut bad_i8 = vec![16i8; 648];
        bad_i8[0] = -16;
        assert!(
            !dec_i8
                .decode_bits_into(&bad_i8, &mut out_i8, &mut ws_i8)
                .unwrap()
                .is_verified()
        );
        let mut inf_i8 = vec![16i8; 648];
        inf_i8[0] = i8::MAX;
        assert!(
            dec_i8
                .decode_bits_into(&inf_i8, &mut out_i8, &mut ws_i8)
                .unwrap()
                .is_verified()
        );
        ws_i8.reset();

        let mut dec_i16 = BinaryDecoder::<i16>::new(
            code,
            SingleParity::offset_min_sum(OMS_BETA_I16),
            Schedule::Layered,
            5,
        )
        .unwrap();
        let mut ws_i16 = dec_i16.workspace().unwrap();
        let mut obs_i16 = vec![2048i16; 648];
        obs_i16[2] = -512;
        let mut out_i16 = vec![0u8; 648];
        assert!(
            dec_i16
                .decode_bits_into(&obs_i16, &mut out_i16, &mut ws_i16)
                .unwrap()
                .is_verified()
        );
        let mut inf_i16 = vec![2048i16; 648];
        inf_i16[0] = i16::MAX;
        assert!(
            dec_i16
                .decode_bits_into(&inf_i16, &mut out_i16, &mut ws_i16)
                .unwrap()
                .is_verified()
        );
        dec_i16.set_schedule(Schedule::Flooding).unwrap();
        assert!(
            dec_i16
                .decode_bits_into(&obs_i16, &mut out_i16, &mut ws_i16)
                .unwrap()
                .is_verified()
        );
    }
}
