use super::protograph::Protograph;
use crate::code::{BinaryCode, Certified};

const WIFI_802_11N_BASE_ROWS: usize = 12;
const WIFI_802_11N_BASE_COLS: usize = 24;
const WIFI_802_11N_LIFT: usize = 27;

const WIFI_802_11N_RATE_HALF_ENTRIES: [(usize, usize, u32); 88] = [
    (0, 0, 0),
    (0, 4, 0),
    (0, 5, 0),
    (0, 8, 0),
    (0, 11, 0),
    (0, 12, 1),
    (0, 13, 0),
    (1, 0, 22),
    (1, 1, 0),
    (1, 4, 17),
    (1, 6, 0),
    (1, 7, 0),
    (1, 8, 12),
    (1, 13, 0),
    (1, 14, 0),
    (2, 0, 6),
    (2, 2, 0),
    (2, 4, 10),
    (2, 8, 24),
    (2, 10, 0),
    (2, 14, 0),
    (2, 15, 0),
    (3, 0, 2),
    (3, 3, 0),
    (3, 4, 20),
    (3, 8, 25),
    (3, 9, 0),
    (3, 15, 0),
    (3, 16, 0),
    (4, 0, 23),
    (4, 4, 3),
    (4, 8, 0),
    (4, 10, 9),
    (4, 11, 11),
    (4, 16, 0),
    (4, 17, 0),
    (5, 0, 24),
    (5, 2, 23),
    (5, 3, 1),
    (5, 4, 17),
    (5, 6, 3),
    (5, 8, 10),
    (5, 17, 0),
    (5, 18, 0),
    (6, 0, 25),
    (6, 4, 8),
    (6, 8, 7),
    (6, 9, 18),
    (6, 12, 0),
    (6, 18, 0),
    (6, 19, 0),
    (7, 0, 13),
    (7, 1, 24),
    (7, 4, 0),
    (7, 6, 8),
    (7, 8, 6),
    (7, 19, 0),
    (7, 20, 0),
    (8, 0, 7),
    (8, 1, 20),
    (8, 3, 16),
    (8, 4, 22),
    (8, 5, 10),
    (8, 8, 23),
    (8, 20, 0),
    (8, 21, 0),
    (9, 0, 11),
    (9, 4, 19),
    (9, 8, 13),
    (9, 10, 3),
    (9, 11, 17),
    (9, 21, 0),
    (9, 22, 0),
    (10, 0, 25),
    (10, 2, 8),
    (10, 4, 23),
    (10, 5, 18),
    (10, 7, 14),
    (10, 8, 9),
    (10, 22, 0),
    (10, 23, 0),
    (11, 0, 3),
    (11, 4, 16),
    (11, 7, 2),
    (11, 8, 25),
    (11, 9, 5),
    (11, 12, 1),
    (11, 23, 0),
];

/// Returns the IEEE 802.11n-2009 `12 x 24` base protograph for rate `1/2`,
/// block length `648`, and lifting factor `Z = 27`.
#[must_use]
pub fn wifi_802_11n_rate_half_protograph() -> Protograph<()> {
    Protograph::<()>::from_entries(
        WIFI_802_11N_BASE_ROWS,
        WIFI_802_11N_BASE_COLS,
        &WIFI_802_11N_RATE_HALF_ENTRIES,
    )
    .expect("IEEE 802.11n rate-1/2 protograph entries are within 12x24")
}

/// Constructs and certifies the IEEE 802.11n-2009 `N = 648, K = 324, Z = 27`
/// rate-`1/2` binary QC-LDPC code (`rank = 324`, `dimension = 324`).
#[must_use]
pub fn wifi_802_11n_rate_half() -> Certified<BinaryCode> {
    wifi_802_11n_rate_half_protograph()
        .lift_binary(WIFI_802_11N_LIFT)
        .expect("IEEE 802.11n rate-1/2 protograph lifts cleanly at Z=27")
        .certify()
        .expect("IEEE 802.11n rate-1/2 code certification fits memory")
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::Elem;
    use gfm::bits::{BitMatrix, Ple, PleScratch, SolveScratch};
    use linear_code::code::{Code, Dimension, Gf1, Membership, Syndrome};

    #[test]
    fn wifi_802_11n_rate_half_properties_and_full_rank_parity_block() {
        let proto = wifi_802_11n_rate_half_protograph();
        assert_eq!(proto.base_rows(), 12);
        assert_eq!(proto.base_cols(), 24);
        assert_eq!(proto.edge_count(), 88);

        let certified = wifi_802_11n_rate_half();
        assert_eq!(certified.length(), 648);
        assert_eq!(certified.rank(), 324);
        assert_eq!(certified.dimension(), 324);
        assert_eq!(certified.check_count(), 324);
        assert_eq!(certified.independent_active_rows().len(), 324);
        assert_eq!(certified.default_information_set().len(), 324);
        assert!(
            (0..324).eq(certified.default_information_set().iter().copied()),
            "default information set should preserve leading systematic coordinates"
        );

        let inner = certified.inner();
        assert_eq!(inner.variable_count(), 648);
        assert_eq!(inner.logical_check_count(), 324);
        assert_eq!(inner.active_check_count(), 324);
        assert!(inner.active_to_logical().is_none());
        assert_eq!(inner.edge_count(), 88 * 27);

        // Independently verify systematic parity block H[:, 324..648] is invertible
        // and solves a non-trivial systematic codeword.
        let h = inner.to_bit_matrix().unwrap();
        let mut h_p = BitMatrix::zeros(324, 324).unwrap();
        let mut rhs = BitMatrix::zeros(324, 1).unwrap();
        let mut msg = [0u8; 324];
        for (idx, slot) in msg.iter_mut().enumerate() {
            *slot = u8::from(idx % 5 == 0 || idx % 17 == 3);
        }
        for r in 0..324 {
            let mut acc = false;
            for (c, &bit) in msg.iter().enumerate() {
                if h.get(r, c) && bit != 0 {
                    acc = !acc;
                }
                if h.get(r, 324 + c) {
                    h_p.set(r, c, true);
                }
            }
            rhs.set(r, 0, acc);
        }

        let mut ple_scratch = PleScratch::new();
        let ple = Ple::decompose(h_p, &mut ple_scratch);
        assert_eq!(ple.rank(), 324);

        let mut parity = BitMatrix::zeros(324, 1).unwrap();
        let mut solve_scratch = SolveScratch::new();
        ple.solve_into(&rhs, &mut parity, &mut solve_scratch)
            .unwrap();

        let mut word = [Elem::<Gf1>::ZERO; 648];
        for (i, &bit) in msg.iter().enumerate() {
            if bit != 0 {
                word[i] = Elem::<Gf1>::ONE;
            }
            if parity.get(i, 0) {
                word[324 + i] = Elem::<Gf1>::ONE;
            }
        }
        assert!(certified.contains(&word, &mut ()).unwrap());
        let mut syn = [Elem::<Gf1>::ONE; 324];
        certified.syndrome_into(&word, &mut syn, &mut ()).unwrap();
        assert_eq!(syn, [Elem::<Gf1>::ZERO; 324]);
    }
}
