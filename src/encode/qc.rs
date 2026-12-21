use crate::alloc_util::{alloc_vec_filled, try_reserve_vec};
use crate::error::Error;
use alloc::boxed::Box;
use alloc::vec::Vec;
use fgf::Elem;
use fgraph::topology::TannerGraph;
use linear_code::code::Gf1;

#[inline]
const fn rotr_z(x: u64, shift: u32, z: u32, mask: u64) -> u64 {
    if shift == 0 {
        x
    } else {
        ((x >> shift) | (x << (z - shift))) & mask
    }
}

#[inline]
const fn rotl_z(x: u64, shift: u32, z: u32, mask: u64) -> u64 {
    if shift == 0 {
        x
    } else {
        ((x << shift) | (x >> (z - shift))) & mask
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

/// Safe bit-sliced encoder for quasi-cyclic dual-diagonal parity-check codes
/// with lifting factor `2 <= Z <= 64`.
///
/// Exploits the block structure `H[a*Z + i, b*Z + ((i + s) % Z)] = 1` where
/// parity blocks `1..m_b` form an identity dual-diagonal and the mod-2 sum of
/// shifts in parity block `0` collapses to a single circulant shift `I(s_phi)`.
#[derive(Clone)]
pub(crate) struct QcDualDiagEncoder {
    z: u32,
    mask: u64,
    m_b: usize,
    k_b: usize,
    s_phi: u32,
    info_contiguous: bool,
    parity_start: Option<usize>,
    info_coords: Box<[usize]>,
    parity_coords: Box<[u32]>,
    info_row_ptr: Box<[usize]>,
    info_edges: Box<[(u16, u8)]>,
    p0_row_ptr: Box<[usize]>,
    p0_shifts: Box<[u8]>,
}

pub(crate) struct QcDualDiagWorkspace {
    m_blocks: Vec<u64>,
    a_blocks: Vec<u64>,
}

impl QcDualDiagWorkspace {
    pub(crate) fn new(k_b: usize, m_b: usize) -> Result<Self, Error> {
        Ok(Self {
            m_blocks: alloc_vec_filled(k_b, 0u64)?,
            a_blocks: alloc_vec_filled(m_b, 0u64)?,
        })
    }
}

impl QcDualDiagEncoder {
    pub(crate) fn try_build(
        graph: &TannerGraph,
        indep_rows: &[u32],
        info_set: &[usize],
        var_to_info_idx: &[u32],
        parity_cols: &[u32],
    ) -> Result<Option<Self>, Error> {
        let r = indep_rows.len();
        let k = info_set.len();
        let n = graph.variable_count() as usize;
        if r < 4 || k == 0 || parity_cols.len() != r {
            return Ok(None);
        }

        let g = gcd(r, k);
        if g < 2 {
            return Ok(None);
        }

        // Candidate lifting factors Z in [2, 64] dividing both r and k, largest first.
        let mut candidates = Vec::new();
        let limit = g.min(64);
        for z in (2..=limit).rev() {
            if g.is_multiple_of(z)
                && r / z >= 2
                && r / z <= usize::from(u16::MAX)
                && k / z <= usize::from(u16::MAX)
            {
                candidates.push(z);
            }
        }
        if candidates.is_empty() {
            return Ok(None);
        }

        let mut var_to_p_idx = alloc_vec_filled(n, u32::MAX)?;
        for (pos, &col) in parity_cols.iter().enumerate() {
            var_to_p_idx[col as usize] = u32::try_from(pos).expect("r fits u32");
        }

        let mut expected_vars = Vec::new();
        for z in candidates {
            if let Some(enc) = Self::try_build_for_z(
                graph,
                indep_rows,
                info_set,
                var_to_info_idx,
                parity_cols,
                &var_to_p_idx,
                z,
                &mut expected_vars,
            )? {
                return Ok(Some(enc));
            }
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_build_for_z(
        graph: &TannerGraph,
        indep_rows: &[u32],
        info_set: &[usize],
        var_to_info_idx: &[u32],
        parity_cols: &[u32],
        var_to_p_idx: &[u32],
        z: usize,
        expected_vars: &mut Vec<u32>,
    ) -> Result<Option<Self>, Error> {
        let r = indep_rows.len();
        let k = info_set.len();
        let m_b = r / z;
        let k_b = k / z;

        let mut info_row_ptr = try_reserve_vec(m_b + 1)?;
        info_row_ptr.push(0usize);
        let mut info_edges = Vec::<(u16, u8)>::new();
        let mut p0_row_ptr = try_reserve_vec(m_b + 1)?;
        p0_row_ptr.push(0usize);
        let mut p0_shifts = Vec::<u8>::new();
        let mut p0_parity = [0u8; 64];

        for b in 0..m_b {
            let row0 = indep_rows[b * z];
            let Some(neighbors0) = graph.check_neighbors(row0) else {
                return Ok(None);
            };
            let mut has_diag_b = b == 0;
            let mut has_diag_next = b + 1 == m_b;

            let row_info_start = info_edges.len();
            let row_p0_start = p0_shifts.len();

            for &var in neighbors0 {
                let v_idx = var as usize;
                let info_idx = var_to_info_idx[v_idx];
                if info_idx != u32::MAX {
                    let ib = (info_idx as usize) / z;
                    let shift = (info_idx as usize) % z;
                    info_edges.push((
                        u16::try_from(ib).expect("k_b fits u16"),
                        u8::try_from(shift).expect("z <= 64"),
                    ));
                } else {
                    let p_idx = var_to_p_idx[v_idx];
                    if p_idx == u32::MAX {
                        return Ok(None);
                    }
                    let pb = (p_idx as usize) / z;
                    let shift = (p_idx as usize) % z;
                    if pb == 0 {
                        p0_shifts.push(u8::try_from(shift).expect("z <= 64"));
                        p0_parity[shift] ^= 1;
                    } else if pb == b && shift == 0 && b > 0 && !has_diag_b {
                        has_diag_b = true;
                    } else if pb == b + 1 && shift == 0 && b + 1 < m_b && !has_diag_next {
                        has_diag_next = true;
                    } else {
                        return Ok(None);
                    }
                }
            }

            if !has_diag_b || !has_diag_next {
                return Ok(None);
            }

            // Verify every phase i in 1..z matches the exact shifted edge set.
            let info_slice = &info_edges[row_info_start..];
            let p0_slice = &p0_shifts[row_p0_start..];
            for phase in 1..z {
                let row_i = indep_rows[b * z + phase];
                let Some(neighbors_i) = graph.check_neighbors(row_i) else {
                    return Ok(None);
                };
                if neighbors_i.len() != neighbors0.len() {
                    return Ok(None);
                }
                expected_vars.clear();
                for &(ib, shift) in info_slice {
                    let col_pos = usize::from(ib) * z + (phase + usize::from(shift)) % z;
                    expected_vars.push(u32::try_from(info_set[col_pos]).expect("n fits u32"));
                }
                for &shift in p0_slice {
                    let col_pos = (phase + usize::from(shift)) % z;
                    expected_vars.push(parity_cols[col_pos]);
                }
                if b > 0 {
                    expected_vars.push(parity_cols[b * z + phase]);
                }
                if b + 1 < m_b {
                    expected_vars.push(parity_cols[(b + 1) * z + phase]);
                }
                expected_vars.sort_unstable();
                if expected_vars.as_slice() != neighbors_i {
                    return Ok(None);
                }
            }

            info_row_ptr.push(info_edges.len());
            p0_row_ptr.push(p0_shifts.len());
        }

        // The XOR sum of all m_b block rows cancels dual-diagonal p_1..p_{m_b-1}
        // and must leave a single circulant shift I(s_phi) on p_0.
        let mut s_phi = None;
        for (shift, &bit) in p0_parity[..z].iter().enumerate() {
            if bit != 0 {
                if s_phi.is_some() {
                    return Ok(None);
                }
                s_phi = Some(u32::try_from(shift).expect("z <= 64"));
            }
        }
        let Some(s_phi) = s_phi else {
            return Ok(None);
        };

        let info_contiguous = info_set.iter().enumerate().all(|(i, &c)| i == c);
        let p_first = parity_cols[0] as usize;
        let parity_start = parity_cols
            .iter()
            .enumerate()
            .all(|(i, &c)| c as usize == p_first + i)
            .then_some(p_first);

        let z_u32 = u32::try_from(z).expect("z <= 64");
        let mask = if z == 64 {
            u64::MAX
        } else {
            (1u64 << z_u32) - 1
        };

        Ok(Some(Self {
            z: z_u32,
            mask,
            m_b,
            k_b,
            s_phi,
            info_contiguous,
            parity_start,
            info_coords: if info_contiguous {
                Box::new([])
            } else {
                info_set.to_vec().into_boxed_slice()
            },
            parity_coords: if parity_start.is_some() {
                Box::new([])
            } else {
                parity_cols.to_vec().into_boxed_slice()
            },
            info_row_ptr: info_row_ptr.into_boxed_slice(),
            info_edges: info_edges.into_boxed_slice(),
            p0_row_ptr: p0_row_ptr.into_boxed_slice(),
            p0_shifts: p0_shifts.into_boxed_slice(),
        }))
    }

    #[inline]
    pub(crate) const fn k_b(&self) -> usize {
        self.k_b
    }

    #[inline]
    pub(crate) const fn m_b(&self) -> usize {
        self.m_b
    }

    #[inline]
    fn compute_a_and_p0(&self, ws: &mut QcDualDiagWorkspace) -> u64 {
        let z = self.z;
        let mask = self.mask;
        let mut a_xor = 0u64;
        for b in 0..self.m_b {
            let start = self.info_row_ptr[b];
            let end = self.info_row_ptr[b + 1];
            let mut acc = 0u64;
            for &(ib, shift) in &self.info_edges[start..end] {
                acc ^= rotr_z(ws.m_blocks[ib as usize], u32::from(shift), z, mask);
            }
            ws.a_blocks[b] = acc;
            a_xor ^= acc;
        }
        rotl_z(a_xor, self.s_phi, z, mask)
    }

    #[inline]
    fn p0_contrib(&self, b: usize, p0: u64) -> u64 {
        let z = self.z;
        let mask = self.mask;
        let start = self.p0_row_ptr[b];
        let end = self.p0_row_ptr[b + 1];
        let mut acc = 0u64;
        for &shift in &self.p0_shifts[start..end] {
            acc ^= rotr_z(p0, u32::from(shift), z, mask);
        }
        acc
    }

    pub(crate) fn encode_elems(
        &self,
        message: &[Elem<Gf1>],
        out: &mut [Elem<Gf1>],
        ws: &mut QcDualDiagWorkspace,
    ) {
        let z = self.z as usize;
        for (b, slot) in ws.m_blocks.iter_mut().enumerate() {
            let base = b * z;
            let mut word = 0u64;
            for j in 0..z {
                word |= u64::from(!message[base + j].is_zero()) << j;
            }
            *slot = word;
        }

        let p0 = self.compute_a_and_p0(ws);
        if self.info_contiguous {
            out[..message.len()].copy_from_slice(message);
        } else {
            for (&coord, &sym) in self.info_coords.iter().zip(message) {
                out[coord] = sym;
            }
        }

        let lut = [Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE];
        if let Some(p_start) = self.parity_start {
            let dst = &mut out[p_start..p_start + z];
            for (j, slot) in dst.iter_mut().enumerate() {
                *slot = lut[((p0 >> j) & 1) as usize];
            }
            let mut p_cur = 0u64;
            for (b, &a_val) in ws.a_blocks[..self.m_b - 1].iter().enumerate() {
                p_cur ^= a_val ^ self.p0_contrib(b, p0);
                let dst_b = &mut out[p_start + (b + 1) * z..p_start + (b + 2) * z];
                for (j, slot) in dst_b.iter_mut().enumerate() {
                    *slot = lut[((p_cur >> j) & 1) as usize];
                }
            }
        } else {
            for j in 0..z {
                out[self.parity_coords[j] as usize] = lut[((p0 >> j) & 1) as usize];
            }
            let mut p_cur = 0u64;
            for (b, &a_val) in ws.a_blocks[..self.m_b - 1].iter().enumerate() {
                p_cur ^= a_val ^ self.p0_contrib(b, p0);
                let base = (b + 1) * z;
                for j in 0..z {
                    out[self.parity_coords[base + j] as usize] = lut[((p_cur >> j) & 1) as usize];
                }
            }
        }
    }

    pub(crate) fn encode_bits(
        &self,
        message_bits: &[u8],
        out_bits: &mut [u8],
        ws: &mut QcDualDiagWorkspace,
    ) -> Result<(), Error> {
        let z = self.z as usize;
        let mut any_bad = 0u8;
        for (b, slot) in ws.m_blocks.iter_mut().enumerate() {
            let base = b * z;
            let mut word = 0u64;
            for (j, &bit) in message_bits[base..base + z].iter().enumerate() {
                any_bad |= bit;
                word |= u64::from(bit) << j;
            }
            *slot = word;
        }
        if any_bad > 1 {
            let (index, &value) = message_bits
                .iter()
                .enumerate()
                .find(|&(_, &v)| v > 1)
                .expect("any_bad > 1 guarantees an invalid byte");
            return Err(Error::InvalidBit { index, value });
        }

        let p0 = self.compute_a_and_p0(ws);
        if self.info_contiguous {
            out_bits[..message_bits.len()].copy_from_slice(message_bits);
        } else {
            for (&coord, &bit) in self.info_coords.iter().zip(message_bits) {
                out_bits[coord] = bit;
            }
        }

        if let Some(p_start) = self.parity_start {
            let dst = &mut out_bits[p_start..p_start + z];
            for (j, slot) in dst.iter_mut().enumerate() {
                *slot = ((p0 >> j) & 1) as u8;
            }
            let mut p_cur = 0u64;
            for (b, &a_val) in ws.a_blocks[..self.m_b - 1].iter().enumerate() {
                p_cur ^= a_val ^ self.p0_contrib(b, p0);
                let dst_b = &mut out_bits[p_start + (b + 1) * z..p_start + (b + 2) * z];
                for (j, slot) in dst_b.iter_mut().enumerate() {
                    *slot = ((p_cur >> j) & 1) as u8;
                }
            }
        } else {
            for j in 0..z {
                out_bits[self.parity_coords[j] as usize] = ((p0 >> j) & 1) as u8;
            }
            let mut p_cur = 0u64;
            for (b, &a_val) in ws.a_blocks[..self.m_b - 1].iter().enumerate() {
                p_cur ^= a_val ^ self.p0_contrib(b, p0);
                let base = (b + 1) * z;
                for j in 0..z {
                    out_bits[self.parity_coords[base + j] as usize] = ((p_cur >> j) & 1) as u8;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::code::BinaryCode;
    use crate::construction::Protograph;
    use crate::encode::BinaryEncoder;
    use crate::error::Error;
    use alloc::vec;
    use alloc::vec::Vec;
    use fgf::Elem;
    use linear_code::code::{Dimension, Gf1, Membership};

    #[test]
    fn qc_encoder_invalid_bit_and_non_zero_s_phi_and_reordered_info() {
        // 3x6 protograph, Z = 4: p_0 has single shift 2 across rows (s_phi = 2 != 0).
        let proto = Protograph::<()>::from_entries(
            3,
            6,
            &[
                (0, 0, 1),
                (0, 1, 0),
                (0, 2, 3),
                (0, 3, 2),
                (0, 4, 0),
                (1, 0, 0),
                (1, 2, 1),
                (1, 4, 0),
                (1, 5, 0),
                (2, 1, 2),
                (2, 3, 1),
                (2, 3, 2),
                (2, 5, 0),
            ],
        )
        .unwrap();
        let code: BinaryCode = proto.lift_binary(4).unwrap();
        let cert = code.certify().unwrap();
        // Swap two Z=4 info blocks so info_contiguous is false while still QC-aligned.
        let mut info: Vec<usize> = (0..cert.dimension()).collect();
        for i in 0..4 {
            info.swap(i, 4 + i);
        }
        let enc = BinaryEncoder::systematic(&cert, &info).unwrap();
        let mut ws = enc.workspace().unwrap();
        let mut bad = vec![0u8; cert.dimension()];
        bad[3] = 2;
        let mut sentinel = vec![9u8; 24];
        assert_eq!(
            enc.encode_bits_into(&bad, &mut sentinel, &mut ws),
            Err(Error::InvalidBit { index: 3, value: 2 })
        );
        assert!(sentinel.iter().all(|&b| b == 9));

        let msg_bits: Vec<u8> = (0..cert.dimension()).map(|i| (i % 2) as u8).collect();
        let mut cw_bits = vec![0u8; 24];
        enc.encode_bits_into(&msg_bits, &mut cw_bits, &mut ws)
            .unwrap();
        assert!(code.is_codeword_hard(&cw_bits).unwrap());
        let msg_elems: Vec<Elem<Gf1>> = msg_bits
            .iter()
            .map(|&b| {
                if b == 0 {
                    Elem::<Gf1>::ZERO
                } else {
                    Elem::<Gf1>::ONE
                }
            })
            .collect();
        let mut cw_elems = vec![Elem::<Gf1>::ZERO; 24];
        enc.encode_into(&msg_elems, &mut cw_elems, &mut ws).unwrap();
        assert!(cert.contains(&cw_elems, &mut ()).unwrap());
    }
}
