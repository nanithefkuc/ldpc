//! Steady-state allocation proofs (`A4`), counted via a thread-local
//! `GlobalAlloc` shim (`Counting`) matching `UNSAFE.md`.
//!
//! All steady-state cases execute sequentially in one `#[test]` so worker
//! scheduling cannot perturb the thread-local counter.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use bp_engine::binary::{OMS_BETA_I8, OMS_BETA_I16, SingleParity};
use bp_engine::nonbinary::Algorithm;
use bp_engine::{DecodeError, Schedule};
use fgf::binary::{AES, Polynomial};
use fgf::prime::Mersenne31;
use fgf::{Elem, FieldElem, FiniteField};
use gfm::bits::BitMatrix;
use gfm::dense::Matrix;
use ldpc::code::{BinaryCode, WeightedCode};
#[cfg(feature = "std")]
use ldpc::component::{GeneralizedCode, LocalCode};
use ldpc::construction::{CouplingBoundary, Protograph, SpatialCode, wifi_802_11n_rate_half};
use ldpc::decode::{BatchWorkspace, BinaryDecoder, BpReport, QaryDecoder, decode_batch_into};
use ldpc::encode::{BinaryEncoder, WeightedEncoder};
use ldpc::error::Error;
use ldpc::rate::{
    BinaryHarq, QaryHarq, RatePlan, dematch_binary_into, dematch_qary_into, transmit_binary_into,
    transmit_bits_into, transmit_weighted_into,
};
use ldpc::recover::{BinaryRecoveryPlan, WeightedRecoveryPlan};
use ldpc::window::{BinaryWindowDecoder, BinaryWindowPlan, QaryWindowDecoder, QaryWindowPlan};
use linear_code::code::Code;
use linear_code::code::Gf1;
use ratematch::schedule::{Schedule as RateSchedule, Shortening};
use softmetric::llr::Llr;
use softmetric::qary::QarySlab;

type Gf4 = FiniteField<2, 2, Polynomial<0x7>>;
type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

thread_local! {
    // `const`-initialized per-thread counter avoids lazy TLS init inside the
    // global allocator hook so `try_with` never re-enters `alloc`.
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn alloc_count() -> usize {
    ALLOCS.with(Cell::get)
}

fn record_alloc() {
    let _ = ALLOCS.try_with(|n| n.set(n.get().wrapping_add(1)));
}

struct Counting;

// SAFETY:
// ALLOCATION CONTRACT
// SINCE: `alloc`, `alloc_zeroed`, `dealloc`, and `realloc` forward unchanged
//        layouts and pointers to `std::alloc::System`.
// THUS: allocation results and deallocation behavior satisfy `GlobalAlloc`.
// THREAD SAFETY & UNWINDING
// SINCE: `ALLOCS` is a `const`-initialized thread-local `Cell` updated with
//        `try_with` and `wrapping_add`, and `std::alloc::System` is thread-safe.
// THUS: allocator hooks never re-enter `alloc`, race, or unwind.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `layout` satisfies the caller precondition of `GlobalAlloc::alloc`.
        // THUS: delegating `layout` to `System::alloc` is sound.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `layout` satisfies the caller precondition of `GlobalAlloc::alloc_zeroed`.
        // THUS: delegating `layout` to `System::alloc_zeroed` is sound.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `ptr` was allocated by `System` with this identical `layout`
        //        per the `GlobalAlloc::dealloc` precondition.
        // THUS: delegating `(ptr, layout)` to `System::dealloc` is sound.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `ptr` and `layout` come from `System` per `GlobalAlloc::realloc`,
        //        and `new_size` is forwarded unchanged.
        // THUS: delegating `(ptr, layout, new_size)` to `System::realloc` is sound.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    let before = alloc_count();
    let res = f();
    let delta = alloc_count().wrapping_sub(before);
    assert_eq!(delta, 0, "{label} performed {delta} heap allocations");
    res
}

fn m31(val: u32) -> Elem<Mersenne31> {
    Elem::<Mersenne31>::from_raw(val)
}

fn binary_encoders_never_allocate() {
    // 1. Trivial endpoint (k = 0 and k = n).
    let zero_code = BinaryCode::from_csr(4, &[0, 1, 2, 3, 4], &[0, 1, 2, 3])
        .unwrap()
        .certify()
        .unwrap();
    let z_enc = BinaryEncoder::new(&zero_code).unwrap();
    let mut z_ws = z_enc.workspace().unwrap();
    let mut z_cw = [Elem::<Gf1>::ONE; 4];
    let mut z_bits = [9u8; 4];
    let mut z_packed = [0xAAu8; 1];
    assert_zero_allocs("BinaryEncoder trivial k=0 encode_into", || {
        z_enc.encode_into(&[], &mut z_cw, &mut z_ws).unwrap();
    });
    assert_zero_allocs("BinaryEncoder trivial k=0 encode_bits_into", || {
        z_enc.encode_bits_into(&[], &mut z_bits, &mut z_ws).unwrap();
    });
    assert_zero_allocs("BinaryEncoder trivial k=0 encode_packed_into", || {
        z_enc
            .encode_packed_into(&[], &mut z_packed, &mut z_ws)
            .unwrap();
    });

    let full_code = BinaryCode::from_csr(4, &[0], &[])
        .unwrap()
        .certify()
        .unwrap();
    let f_enc = BinaryEncoder::systematic(&full_code, &[3, 1, 2, 0]).unwrap();
    let mut f_ws = f_enc.workspace().unwrap();
    let f_msg = [
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
    ];
    let f_msg_bits = [1u8, 0, 1, 0];
    let f_msg_packed = [0b0101u8];
    assert_zero_allocs("BinaryEncoder trivial k=n encode_into", || {
        f_enc.encode_into(&f_msg, &mut z_cw, &mut f_ws).unwrap();
    });
    assert_zero_allocs("BinaryEncoder trivial k=n encode_bits_into", || {
        f_enc
            .encode_bits_into(&f_msg_bits, &mut z_bits, &mut f_ws)
            .unwrap();
    });
    assert_zero_allocs("BinaryEncoder trivial k=n encode_packed_into", || {
        f_enc
            .encode_packed_into(&f_msg_packed, &mut z_packed, &mut f_ws)
            .unwrap();
    });

    // 2. Pure triangular RU (g = 0): staircase parity block.
    let mut h_tri = BitMatrix::zeros(4, 8).unwrap();
    for r in 0..4 {
        h_tri.set(r, r, true);
        h_tri.set(r, 4 + r, true);
        if r > 0 {
            h_tri.set(r, 4 + r - 1, true);
        }
    }
    let cert_tri = BinaryCode::from_parity_check(&h_tri)
        .unwrap()
        .certify()
        .unwrap();
    let enc_tri = BinaryEncoder::systematic(&cert_tri, &[0, 1, 2, 3]).unwrap();
    let mut ws_tri = enc_tri.workspace().unwrap();
    let msg_tri = [
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ONE,
    ];
    let msg_tri_bits = [1u8, 0, 1, 1];
    let bad_tri_bits = [1u8, 2, 1, 0];
    let msg_tri_packed = [0b1101u8];
    let mut cw_tri = [Elem::<Gf1>::ZERO; 8];
    let mut cw_tri_bits = [0u8; 8];
    let mut cw_tri_packed = [0u8; 1];
    assert_zero_allocs("BinaryEncoder g=0 encode_into", || {
        enc_tri
            .encode_into(black_box(&msg_tri), &mut cw_tri, &mut ws_tri)
            .unwrap();
    });
    assert_zero_allocs("BinaryEncoder g=0 encode_bits_into", || {
        enc_tri
            .encode_bits_into(black_box(&msg_tri_bits), &mut cw_tri_bits, &mut ws_tri)
            .unwrap();
    });
    assert_zero_allocs("BinaryEncoder g=0 encode_bits_into InvalidBit", || {
        assert_eq!(
            enc_tri.encode_bits_into(&bad_tri_bits, &mut cw_tri_bits, &mut ws_tri),
            Err(Error::InvalidBit { index: 1, value: 2 })
        );
    });
    assert_zero_allocs("BinaryEncoder g=0 encode_packed_into", || {
        enc_tri
            .encode_packed_into(black_box(&msg_tri_packed), &mut cw_tri_packed, &mut ws_tri)
            .unwrap();
    });

    // 3. Monomial Schur accumulator (g > 0).
    let z = 4;
    let r = 4 * z;
    let k = 4 * z;
    let mut h_acc = BitMatrix::zeros(r, k + r).unwrap();
    for b in 0..4 {
        for j in 0..z {
            h_acc.set(b * z + j, b * z + j, true);
            h_acc.set(b * z + j, ((b + 1) % 4) * z + (j + 1) % z, true);
            if b < 3 {
                h_acc.set(b * z + j, k + (b + 1) * z + j, true);
            }
            if b > 0 {
                h_acc.set(b * z + j, k + b * z + j, true);
            }
        }
    }
    for j in 0..z {
        h_acc.set(j, k + (j + 1) % z, true);
        h_acc.set(2 * z + j, k + (j + 1) % z, true);
        h_acc.set(3 * z + j, k + (j + 1) % z, true);
    }
    let cert_acc = BinaryCode::from_parity_check(&h_acc)
        .unwrap()
        .certify()
        .unwrap();
    let acc_info: Vec<usize> = (0..k).collect();
    let enc_acc = BinaryEncoder::systematic(&cert_acc, &acc_info).unwrap();
    let mut ws_acc = enc_acc.workspace().unwrap();
    let msg_acc = vec![Elem::<Gf1>::ONE; k];
    let msg_acc_bits = vec![1u8; k];
    let msg_acc_packed = vec![0xFFu8; k.div_ceil(8)];
    let mut cw_acc = vec![Elem::<Gf1>::ZERO; k + r];
    let mut cw_acc_bits = vec![0u8; k + r];
    let mut cw_acc_packed = vec![0u8; (k + r).div_ceil(8)];
    assert_zero_allocs("BinaryEncoder accumulator encode_into", || {
        enc_acc
            .encode_into(&msg_acc, &mut cw_acc, &mut ws_acc)
            .unwrap();
    });
    assert_zero_allocs("BinaryEncoder accumulator encode_bits_into", || {
        enc_acc
            .encode_bits_into(&msg_acc_bits, &mut cw_acc_bits, &mut ws_acc)
            .unwrap();
    });
    assert_zero_allocs("BinaryEncoder accumulator encode_packed_into", || {
        enc_acc
            .encode_packed_into(&msg_acc_packed, &mut cw_acc_packed, &mut ws_acc)
            .unwrap();
    });

    // 4. RU g > 0 on IEEE 802.11n Wi-Fi (648, 324).
    let wifi = wifi_802_11n_rate_half();
    let wifi_info: Vec<usize> = (0..324).collect();
    let wifi_enc = BinaryEncoder::systematic(&wifi, &wifi_info).unwrap();
    let mut wifi_ws = wifi_enc.workspace().unwrap();
    let wifi_msg: Vec<Elem<Gf1>> = (0usize..324)
        .map(|i| {
            if i.is_multiple_of(3) {
                Elem::<Gf1>::ONE
            } else {
                Elem::<Gf1>::ZERO
            }
        })
        .collect();
    let wifi_msg_bits: Vec<u8> = (0usize..324)
        .map(|i| u8::from(i.is_multiple_of(3)))
        .collect();
    let wifi_msg_packed = vec![0x5Au8; 324usize.div_ceil(8)];
    let mut wifi_cw = vec![Elem::<Gf1>::ZERO; 648];
    let mut wifi_cw_bits = vec![0u8; 648];
    let mut wifi_cw_packed = vec![0u8; 648usize.div_ceil(8)];
    assert_zero_allocs("BinaryEncoder Wi-Fi RU g>0 encode_into", || {
        wifi_enc
            .encode_into(black_box(&wifi_msg), &mut wifi_cw, &mut wifi_ws)
            .unwrap();
    });
    assert_zero_allocs("BinaryEncoder Wi-Fi RU g>0 encode_bits_into", || {
        wifi_enc
            .encode_bits_into(black_box(&wifi_msg_bits), &mut wifi_cw_bits, &mut wifi_ws)
            .unwrap();
    });
    assert_zero_allocs("BinaryEncoder Wi-Fi RU g>0 encode_packed_into", || {
        wifi_enc
            .encode_packed_into(
                black_box(&wifi_msg_packed),
                &mut wifi_cw_packed,
                &mut wifi_ws,
            )
            .unwrap();
    });

    // 5. GeneralSystematic fallback (20 disjoint blocks of J_6 - I_6 => g = 80 > max_gap = 64).
    let blocks = 20usize;
    let r_gen = blocks * 6;
    let k_gen = 16usize;
    let mut h_gen = BitMatrix::zeros(r_gen, k_gen + r_gen).unwrap();
    for blk in 0..blocks {
        let base = blk * 6;
        for i in 0..6 {
            h_gen.set(base + i, (base + i) % k_gen, true);
            for j in 0..6 {
                if i != j {
                    h_gen.set(base + i, k_gen + base + j, true);
                }
            }
        }
    }
    let cert_gen = BinaryCode::from_parity_check(&h_gen)
        .unwrap()
        .certify()
        .unwrap();
    let gen_info: Vec<usize> = (0..k_gen).collect();
    let enc_gen = BinaryEncoder::systematic(&cert_gen, &gen_info).unwrap();
    let mut ws_gen = enc_gen.workspace().unwrap();
    let msg_gen = vec![Elem::<Gf1>::ONE; k_gen];
    let msg_gen_bits = vec![1u8; k_gen];
    let msg_gen_packed = vec![0xA5u8; k_gen.div_ceil(8)];
    let mut cw_gen = vec![Elem::<Gf1>::ZERO; k_gen + r_gen];
    let mut cw_gen_bits = vec![0u8; k_gen + r_gen];
    let mut cw_gen_packed = vec![0u8; (k_gen + r_gen).div_ceil(8)];
    assert_zero_allocs("BinaryEncoder general systematic encode_into", || {
        enc_gen
            .encode_into(black_box(&msg_gen), &mut cw_gen, &mut ws_gen)
            .unwrap();
    });
    assert_zero_allocs("BinaryEncoder general systematic encode_bits_into", || {
        enc_gen
            .encode_bits_into(black_box(&msg_gen_bits), &mut cw_gen_bits, &mut ws_gen)
            .unwrap();
    });
    assert_zero_allocs(
        "BinaryEncoder general systematic encode_packed_into",
        || {
            enc_gen
                .encode_packed_into(black_box(&msg_gen_packed), &mut cw_gen_packed, &mut ws_gen)
                .unwrap();
        },
    );
}

fn weighted_encoders_never_allocate() {
    // 1. Mersenne31 pure triangular (g = 0), RU g > 0 (3*(J_7 - I_7)), and GeneralSystematic.
    let mut h_tri = Matrix::<Mersenne31>::zeros(4, 7).unwrap();
    for r in 0..4 {
        h_tri.set(r, r % 3, m31(3 + r as u32));
        h_tri.set(r, 3 + r, m31(7 + r as u32));
        if r > 0 {
            h_tri.set(r, 3 + r - 1, m31(11 + r as u32));
        }
    }
    let cert_tri = WeightedCode::from_parity_check(&h_tri)
        .unwrap()
        .certify()
        .unwrap();
    let enc_tri = WeightedEncoder::systematic(&cert_tri, &[2, 0, 1]).unwrap();
    let mut ws_tri = enc_tri.workspace().unwrap();
    let msg_tri = [m31(17), m31(29), m31(43)];
    let mut cw_tri = [m31(0); 7];
    assert_zero_allocs("WeightedEncoder M31 g=0 encode_into", || {
        enc_tri
            .encode_into(black_box(&msg_tri), &mut cw_tri, &mut ws_tri)
            .unwrap();
    });

    let mut h_ru = Matrix::<Mersenne31>::zeros(7, 14).unwrap();
    for row in 0..7 {
        h_ru.set(row, row, m31(2 + row as u32));
        for col in 0..7 {
            if row != col {
                h_ru.set(row, 7 + col, m31(3));
            }
        }
    }
    let cert_ru = WeightedCode::from_parity_check(&h_ru)
        .unwrap()
        .certify()
        .unwrap();
    let info_ru: Vec<usize> = (0..7).collect();
    let enc_ru = WeightedEncoder::systematic(&cert_ru, &info_ru).unwrap();
    let mut ws_ru = enc_ru.workspace().unwrap();
    let msg_ru = [m31(11); 7];
    let mut cw_ru = [m31(0); 14];
    assert_zero_allocs("WeightedEncoder M31 RU encode_into", || {
        enc_ru
            .encode_into(black_box(&msg_ru), &mut cw_ru, &mut ws_ru)
            .unwrap();
    });

    let g_blocks = 20usize;
    let r_gen = g_blocks * 7;
    let k_gen = 16usize;
    let mut h_gen = Matrix::<Mersenne31>::zeros(r_gen, k_gen + r_gen).unwrap();
    for blk in 0..g_blocks {
        let base = blk * 7;
        for i in 0..7 {
            h_gen.set(base + i, (base + i) % k_gen, m31(4));
            for j in 0..7 {
                if i != j {
                    h_gen.set(base + i, k_gen + base + j, Elem::<Mersenne31>::ONE);
                }
            }
        }
    }
    let cert_gen = WeightedCode::from_parity_check(&h_gen)
        .unwrap()
        .certify()
        .unwrap();
    let info_gen: Vec<usize> = (0..k_gen).collect();
    let enc_gen = WeightedEncoder::systematic(&cert_gen, &info_gen).unwrap();
    let mut ws_gen = enc_gen.workspace().unwrap();
    let msg_gen = vec![m31(19); k_gen];
    let mut cw_gen = vec![m31(0); k_gen + r_gen];
    assert_zero_allocs("WeightedEncoder M31 general systematic encode_into", || {
        enc_gen
            .encode_into(black_box(&msg_gen), &mut cw_gen, &mut ws_gen)
            .unwrap();
    });

    // 2. GF(256) RU encoder (even 6x6 J_6 - I_6 block is nonsingular in char 2).
    let g = Elem::<Gf256>::from_index(3).unwrap();
    let mut h256 = Matrix::<Gf256>::zeros(6, 12).unwrap();
    for row in 0..6 {
        h256.set(row, row, g.pow(u128::try_from(row).unwrap() + 1));
        for col in 0..6 {
            if row != col {
                h256.set(row, 6 + col, g);
            }
        }
    }
    let cert256 = WeightedCode::from_parity_check(&h256)
        .unwrap()
        .certify()
        .unwrap();
    let enc256 = WeightedEncoder::systematic(&cert256, &[0, 1, 2, 3, 4, 5]).unwrap();
    let mut ws256 = enc256.workspace().unwrap();
    let msg256 = [Elem::<Gf256>::from_raw(0x12); 6];
    let mut cw256 = [Elem::<Gf256>::ZERO; 12];
    assert_zero_allocs("WeightedEncoder GF(256) encode_into", || {
        enc256
            .encode_into(black_box(&msg256), &mut cw256, &mut ws256)
            .unwrap();
    });
}

fn binary_and_qary_decoders_never_allocate() {
    let bin_code = BinaryCode::from_csr(
        6,
        &[0, 3, 6, 9],
        &[
            0, 1, 2, //
            2, 3, 4, //
            0, 4, 5, //
        ],
    )
    .unwrap();
    let bin_bad_code = BinaryCode::from_csr(2, &[0, 2], &[0, 1]).unwrap();

    for check in [
        SingleParity::sum_product(),
        SingleParity::offset_min_sum(OMS_BETA_I16),
    ] {
        for schedule in [
            Schedule::Flooding,
            Schedule::Layered,
            Schedule::Shuffled,
            Schedule::LayeredWindow { span: 1 },
        ] {
            let dec_f32 = BinaryDecoder::<f32>::new(&bin_code, check, schedule, 8).unwrap();
            let mut ws_f32 = dec_f32.workspace().unwrap();
            let obs_f32 = [1.5f32, -0.2, 0.7, 2.1, -0.8, 1.2];
            let mut bits_out = [0u8; 6];
            let mut soft_out = [Elem::<Gf1>::ZERO; 6];
            assert_zero_allocs("BinaryDecoder<f32> decode_bits_into", || {
                dec_f32
                    .decode_bits_into(black_box(&obs_f32), &mut bits_out, &mut ws_f32)
                    .unwrap();
            });
            assert_zero_allocs("BinaryDecoder<f32> decode_soft_into", || {
                dec_f32
                    .decode_soft_into(black_box(&obs_f32), &mut soft_out, &mut ws_f32)
                    .unwrap();
            });

            let dec_i16 = BinaryDecoder::<i16>::new(&bin_code, check, schedule, 8).unwrap();
            let mut ws_i16 = dec_i16.workspace().unwrap();
            let obs_i16 = [300i16, -50, 180, 400, -210, 290];
            assert_zero_allocs("BinaryDecoder<i16> decode_bits_into", || {
                dec_i16
                    .decode_bits_into(black_box(&obs_i16), &mut bits_out, &mut ws_i16)
                    .unwrap();
            });

            let dec_i8 = BinaryDecoder::<i8>::new(
                &bin_code,
                SingleParity::offset_min_sum(OMS_BETA_I8),
                schedule,
                8,
            )
            .unwrap();
            let mut ws_i8 = dec_i8.workspace().unwrap();
            let obs_i8 = [12i8, -3, 7, 16, -6, 10];
            assert_zero_allocs("BinaryDecoder<i8> decode_soft_into", || {
                dec_i8
                    .decode_soft_into(black_box(&obs_i8), &mut soft_out, &mut ws_i8)
                    .unwrap();
            });
        }
    }

    // Binary EmptySupport error path + replay.
    let err_dec = BinaryDecoder::<f32>::new(
        &bin_bad_code,
        SingleParity::min_sum(),
        Schedule::Flooding,
        4,
    )
    .unwrap();
    let mut err_ws = err_dec.workspace().unwrap();
    let mut err_bits = [7u8; 2];
    let mut err_soft = [Elem::<Gf1>::ONE; 2];
    assert_zero_allocs("BinaryDecoder EmptySupport decode_bits_into", || {
        assert!(matches!(
            err_dec.decode_bits_into(
                &[f32::INFINITY, f32::NEG_INFINITY],
                &mut err_bits,
                &mut err_ws,
            ),
            Err(Error::BeliefPropagation(DecodeError::EmptySupport { .. }))
        ));
    });
    assert_zero_allocs("BinaryDecoder EmptySupport decode_soft_into", || {
        assert!(matches!(
            err_dec.decode_soft_into(
                &[f32::INFINITY, f32::NEG_INFINITY],
                &mut err_soft,
                &mut err_ws,
            ),
            Err(Error::BeliefPropagation(DecodeError::EmptySupport { .. }))
        ));
    });
    assert_zero_allocs("BinaryDecoder replay after EmptySupport", || {
        assert!(
            err_dec
                .decode_bits_into(&[4.0, 4.0], &mut err_bits, &mut err_ws)
                .unwrap()
                .is_verified()
        );
    });

    // Serial batch decode (success + EmptySupport).
    let batch_dec = BinaryDecoder::<f32>::new(
        &bin_bad_code,
        SingleParity::sum_product(),
        Schedule::Layered,
        4,
    )
    .unwrap();
    let mut batch_ws = BatchWorkspace::new(&batch_dec, 2).unwrap();
    let batch_ok = [4.0f32, 4.0, -4.0, -4.0];
    let batch_err = [4.0f32, 4.0, f32::INFINITY, f32::NEG_INFINITY];
    let mut batch_out = [Elem::<Gf1>::ZERO; 4];
    let init_r = BpReport {
        iterations: 0,
        satisfied_checks: 0,
        active_checks: 0,
        converged: false,
    };
    let mut batch_reports = [init_r; 2];
    assert_zero_allocs("decode_batch_into success", || {
        decode_batch_into(
            &batch_dec,
            black_box(&batch_ok),
            &mut batch_out,
            &mut batch_reports,
            &mut batch_ws,
        )
        .unwrap();
    });
    assert_zero_allocs("decode_batch_into EmptySupport", || {
        assert!(matches!(
            decode_batch_into(
                &batch_dec,
                black_box(&batch_err),
                &mut batch_out,
                &mut batch_reports,
                &mut batch_ws,
            ),
            Err(Error::BeliefPropagation(DecodeError::EmptySupport { .. }))
        ));
    });

    // QaryDecoder SumProduct + EMS (success + EmptySupport).
    let mut h_q = Matrix::<Gf4>::zeros(1, 3).unwrap();
    h_q.set(0, 0, Elem::<Gf4>::ONE);
    h_q.set(0, 1, Elem::<Gf4>::from_index(2).unwrap());
    h_q.set(0, 2, Elem::<Gf4>::ONE);
    let q_code = WeightedCode::from_parity_check(&h_q).unwrap();

    let s1 = Elem::<Gf4>::from_index(1).unwrap();
    let s2 = Elem::<Gf4>::from_index(2).unwrap();
    let ok_slab = QarySlab::<Gf4>::from_log_likelihoods(&[
        -0.3, 0.0, -4.0, -4.0, //
        -8.0, 0.0, -8.0, -8.0, //
        -8.0, -8.0, 0.0, -8.0, //
    ])
    .unwrap();
    let bad_slab = QarySlab::<Gf4>::from_log_likelihoods(&[
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ])
    .unwrap();
    let mut q_out = [Elem::<Gf4>::ZERO; 3];
    for alg in [
        Algorithm::SumProduct,
        Algorithm::ExtendedMinSum { retained: 3 },
    ] {
        for schedule in [
            Schedule::Flooding,
            Schedule::Layered,
            Schedule::Shuffled,
            Schedule::LayeredWindow { span: 1 },
        ] {
            let dec = QaryDecoder::<Gf4>::new(&q_code, alg, schedule, 6).unwrap();
            let mut ws = dec.workspace().unwrap();
            assert_zero_allocs("QaryDecoder decode_soft_into success", || {
                let res = dec
                    .decode_soft_into(ok_slab.as_view(), &mut q_out, &mut ws)
                    .unwrap();
                assert!(res.is_verified());
            });
            assert_eq!(q_out, [Elem::<Gf4>::ZERO, s1, s2]);
            assert_zero_allocs("QaryDecoder decode_soft_into EmptySupport", || {
                assert!(matches!(
                    dec.decode_soft_into(bad_slab.as_view(), &mut q_out, &mut ws),
                    Err(Error::BeliefPropagation(DecodeError::EmptySupport { .. }))
                ));
            });
            assert_zero_allocs("QaryDecoder replay after EmptySupport", || {
                let res = dec
                    .decode_soft_into(ok_slab.as_view(), &mut q_out, &mut ws)
                    .unwrap();
                assert!(res.is_verified());
            });
        }
    }
}

#[cfg(feature = "std")]
fn component_decoder_never_allocates() {
    let h74 = LocalCode::hamming(3).unwrap();
    let graph = fgraph::topology::TannerGraph::from_csr(
        13,
        &[0, 7, 14],
        &[0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12],
    )
    .unwrap();
    let gldpc = GeneralizedCode::homogeneous(graph, h74).unwrap();

    let cw = [1u8, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0];
    let mut obs: Vec<f32> = cw
        .iter()
        .map(|&b| if b == 0 { 4.0 } else { -4.0 })
        .collect();
    obs[0] = 0.3;
    obs[2] = 0.3;

    let infeasible_obs = [
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        3.0,
        3.0,
        3.0,
        3.0,
        3.0,
        3.0,
    ];

    let mut out_bits = [0u8; 13];
    let mut out_soft = [Elem::<Gf1>::ZERO; 13];
    for schedule in [
        Schedule::Flooding,
        Schedule::Layered,
        Schedule::Shuffled,
        Schedule::LayeredWindow { span: 1 },
    ] {
        let dec = gldpc.component_decoder::<f32>(1.0, schedule, 10).unwrap();
        let mut ws = dec.workspace().unwrap();
        assert_zero_allocs("ComponentDecoder decode_bits_into success", || {
            assert!(
                dec.decode_bits_into(black_box(&obs), &mut out_bits, &mut ws)
                    .unwrap()
                    .is_verified()
            );
        });
        assert_zero_allocs("ComponentDecoder decode_soft_into success", || {
            assert!(
                dec.decode_soft_into(black_box(&obs), &mut out_soft, &mut ws)
                    .unwrap()
                    .is_verified()
            );
        });
        assert_zero_allocs(
            "ComponentDecoder decode_bits_into InfeasibleComponent",
            || {
                assert_eq!(
                    dec.decode_bits_into(black_box(&infeasible_obs), &mut out_bits, &mut ws),
                    Err(Error::InfeasibleComponent { degree: 7 })
                );
            },
        );
        assert_zero_allocs(
            "ComponentDecoder decode_soft_into InfeasibleComponent",
            || {
                assert_eq!(
                    dec.decode_soft_into(black_box(&infeasible_obs), &mut out_soft, &mut ws),
                    Err(Error::InfeasibleComponent { degree: 7 })
                );
            },
        );
        assert_zero_allocs("ComponentDecoder replay after InfeasibleComponent", || {
            assert!(
                dec.decode_bits_into(black_box(&obs), &mut out_bits, &mut ws)
                    .unwrap()
                    .is_verified()
            );
        });
    }

    // Variable-node EmptySupport inside ComponentDecoder.
    let rep = LocalCode::single_parity(2).unwrap();
    let chain = GeneralizedCode::new(3, &[(&[0, 1], rep.clone()), (&[1, 2], rep)]).unwrap();
    let cdec = chain
        .component_decoder::<f32>(1.0, Schedule::Flooding, 4)
        .unwrap();
    let mut cws = cdec.workspace().unwrap();
    let mut cout = [0u8; 3];
    assert_zero_allocs("ComponentDecoder EmptySupport", || {
        assert!(matches!(
            cdec.decode_bits_into(
                &[f32::INFINITY, 0.0, f32::NEG_INFINITY],
                &mut cout,
                &mut cws,
            ),
            Err(Error::BeliefPropagation(DecodeError::EmptySupport { .. }))
        ));
    });
}

fn sliding_window_decoders_never_allocate() {
    // Binary SC-LDPC L = 5, mu = 1, Z = 2, W = 2 (covers boundary, interior, flush).
    let b0 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0), (0, 1, 1)]).unwrap();
    let b1 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 1), (0, 1, 0)]).unwrap();
    let sc_bin = SpatialCode::couple_binary(&[b0, b1], 5, 2, CouplingBoundary::Terminated).unwrap();
    let bin_plan = BinaryWindowPlan::new(&sc_bin, 2).unwrap();
    let bin_dec = BinaryWindowDecoder::<f32>::new(
        &sc_bin,
        &bin_plan,
        SingleParity::sum_product(),
        Schedule::Layered,
        8,
    )
    .unwrap();
    let mut bin_ws = bin_dec.workspace().unwrap();
    let bin_obs = vec![4.0f32; sc_bin.length()];
    let mut bin_err_obs = bin_obs.clone();
    bin_err_obs[0] = f32::INFINITY;
    bin_err_obs[3] = f32::NEG_INFINITY;
    let mut bin_bits = vec![0u8; sc_bin.length()];
    let mut bin_soft = vec![Elem::<Gf1>::ZERO; sc_bin.length()];

    assert_zero_allocs("BinaryWindowDecoder decode_bits_into success", || {
        assert!(
            bin_dec
                .decode_bits_into(black_box(&bin_obs), &mut bin_bits, &mut bin_ws)
                .unwrap()
                .is_verified()
        );
    });
    assert_zero_allocs("BinaryWindowDecoder decode_soft_into success", || {
        assert!(
            bin_dec
                .decode_soft_into(black_box(&bin_obs), &mut bin_soft, &mut bin_ws)
                .unwrap()
                .is_verified()
        );
    });
    assert_zero_allocs("BinaryWindowDecoder decode_bits_into EmptySupport", || {
        assert!(matches!(
            bin_dec.decode_bits_into(&bin_err_obs, &mut bin_bits, &mut bin_ws),
            Err(Error::BeliefPropagation(DecodeError::EmptySupport { .. }))
        ));
    });
    assert_zero_allocs("BinaryWindowDecoder replay after EmptySupport", || {
        assert!(
            bin_dec
                .decode_soft_into(black_box(&bin_obs), &mut bin_soft, &mut bin_ws)
                .unwrap()
                .is_verified()
        );
    });

    // Empty-check window step (empty B0 with active B1).
    let empty_b0 = Protograph::<()>::from_entries(1, 2, &[]).unwrap();
    let active_b1 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0), (0, 1, 0)]).unwrap();
    let sc_empty_step =
        SpatialCode::couple_binary(&[empty_b0, active_b1], 3, 2, CouplingBoundary::Terminated)
            .unwrap();
    let emp_plan = BinaryWindowPlan::new(&sc_empty_step, 2).unwrap();
    let emp_dec = BinaryWindowDecoder::<f32>::new(
        &sc_empty_step,
        &emp_plan,
        SingleParity::min_sum(),
        Schedule::Flooding,
        4,
    )
    .unwrap();
    let mut emp_ws = emp_dec.workspace().unwrap();
    let emp_obs = vec![3.0f32; sc_empty_step.length()];
    let mut emp_out = vec![0u8; sc_empty_step.length()];
    assert_zero_allocs("BinaryWindowDecoder empty-check step", || {
        assert!(
            emp_dec
                .decode_bits_into(black_box(&emp_obs), &mut emp_out, &mut emp_ws)
                .unwrap()
                .is_verified()
        );
    });

    // Q-ary SC-LDPC window decoder (SumProduct + EMS, boundary + interior + flush + empty-check).
    let w1 = fgraph::weight::Weighted::new(Elem::<Gf4>::ONE).unwrap();
    let w2 = fgraph::weight::Weighted::new(Elem::<Gf4>::from_index(2).unwrap()).unwrap();
    let wb0 = Protograph::<fgraph::weight::Weighted<Gf4>>::from_weighted_entries(
        1,
        2,
        &[(0, 0, 0, w1), (0, 1, 0, w1)],
    )
    .unwrap();
    let wb1 =
        Protograph::<fgraph::weight::Weighted<Gf4>>::from_weighted_entries(1, 2, &[(0, 0, 0, w2)])
            .unwrap();
    let sc_q =
        SpatialCode::couple_weighted(&[wb0, wb1.clone()], 4, 1, CouplingBoundary::Terminated)
            .unwrap();
    let q_plan = QaryWindowPlan::new(&sc_q, 2).unwrap();
    let q_dec =
        QaryWindowDecoder::<Gf4>::new(&sc_q, &q_plan, Algorithm::SumProduct, Schedule::Layered, 8)
            .unwrap();
    let mut q_ws = q_dec.workspace().unwrap();
    let q_zeros = vec![Elem::<Gf4>::ZERO; sc_q.length()];
    let q_ok_slab = QarySlab::<Gf4>::certain(&q_zeros).unwrap();
    let mut q_bad_syms = q_zeros.clone();
    q_bad_syms[5] = Elem::<Gf4>::from_index(1).unwrap();
    let q_bad_slab = QarySlab::<Gf4>::certain(&q_bad_syms).unwrap();
    let mut q_out = vec![Elem::<Gf4>::ZERO; sc_q.length()];

    assert_zero_allocs("QaryWindowDecoder decode_soft_into success", || {
        assert!(
            q_dec
                .decode_soft_into(q_ok_slab.as_view(), &mut q_out, &mut q_ws)
                .unwrap()
                .is_verified()
        );
    });
    assert_zero_allocs("QaryWindowDecoder decode_soft_into EmptySupport", || {
        assert!(matches!(
            q_dec.decode_soft_into(q_bad_slab.as_view(), &mut q_out, &mut q_ws),
            Err(Error::BeliefPropagation(DecodeError::EmptySupport { .. }))
        ));
    });
    assert_zero_allocs("QaryWindowDecoder replay after EmptySupport", || {
        assert!(
            q_dec
                .decode_soft_into(q_ok_slab.as_view(), &mut q_out, &mut q_ws)
                .unwrap()
                .is_verified()
        );
    });

    // Q-ary empty-check step.
    let q_empty_b0 =
        Protograph::<fgraph::weight::Weighted<Gf4>>::from_weighted_entries(1, 2, &[]).unwrap();
    let sc_q_emp =
        SpatialCode::couple_weighted(&[q_empty_b0, wb1], 3, 1, CouplingBoundary::Terminated)
            .unwrap();
    let q_emp_plan = QaryWindowPlan::new(&sc_q_emp, 2).unwrap();
    let q_emp_dec = QaryWindowDecoder::<Gf4>::new(
        &sc_q_emp,
        &q_emp_plan,
        Algorithm::ExtendedMinSum { retained: 3 },
        Schedule::Flooding,
        4,
    )
    .unwrap();
    let mut q_emp_ws = q_emp_dec.workspace().unwrap();
    let q_emp_slab = QarySlab::<Gf4>::uniform(sc_q_emp.length()).unwrap();
    let mut q_emp_out = vec![Elem::<Gf4>::ZERO; sc_q_emp.length()];
    assert_zero_allocs("QaryWindowDecoder empty-check step", || {
        assert!(
            q_emp_dec
                .decode_soft_into(q_emp_slab.as_view(), &mut q_emp_out, &mut q_emp_ws)
                .unwrap()
                .is_verified()
        );
    });
}

fn recovery_plans_never_allocate() {
    // Binary code supporting empty, peel-only, dense-fallback stopping set,
    // survivor inconsistency, touching inconsistency, and replay after failure.
    let mut h = BitMatrix::zeros(4, 5).unwrap();
    h.set(0, 0, true);
    h.set(0, 1, true);
    h.set(0, 2, true);
    h.set(1, 0, true);
    h.set(1, 3, true);
    h.set(2, 2, true);
    h.set(2, 3, true);
    h.set(2, 4, true);
    h.set(3, 0, true);
    h.set(3, 1, true);
    h.set(3, 2, true);
    h.set(3, 4, true);
    let bcode = BinaryCode::from_parity_check(&h).unwrap();
    let cw_b = [
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
    ];
    let mut out_b = [Elem::<Gf1>::ZERO; 5];

    // Empty plan.
    let p_empty = BinaryRecoveryPlan::new(&bcode, &[]).unwrap();
    let mut ws_empty = p_empty.workspace().unwrap();
    let mut bad_b = cw_b;
    bad_b[4] = Elem::<Gf1>::ONE;
    assert_zero_allocs("BinaryRecoveryPlan empty ok", || {
        p_empty
            .recover_into(&cw_b, &mut out_b, &mut ws_empty)
            .unwrap();
    });
    assert_zero_allocs("BinaryRecoveryPlan empty inconsistent", || {
        assert_eq!(
            p_empty.recover_into(&bad_b, &mut out_b, &mut ws_empty),
            Err(Error::InconsistentObservations)
        );
    });

    // Peel-only plan ([1]).
    let p_peel = BinaryRecoveryPlan::new(&bcode, &[1]).unwrap();
    let mut ws_peel = p_peel.workspace().unwrap();
    let mut rx_peel = cw_b;
    rx_peel[1] = Elem::<Gf1>::ONE;
    assert_zero_allocs("BinaryRecoveryPlan peel-only", || {
        p_peel
            .recover_into(&rx_peel, &mut out_b, &mut ws_peel)
            .unwrap();
    });
    assert_eq!(out_b, cw_b);

    // Dense stopping-set plan ([0, 1]).
    let p_dense = BinaryRecoveryPlan::new(&bcode, &[0, 1]).unwrap();
    let mut ws_dense = p_dense.workspace().unwrap();
    let mut rx_dense = cw_b;
    rx_dense[0] = Elem::<Gf1>::ZERO;
    rx_dense[1] = Elem::<Gf1>::ONE;
    let rx_touch_bad = [
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
    ];
    assert_zero_allocs("BinaryRecoveryPlan dense ok", || {
        p_dense
            .recover_into(&rx_dense, &mut out_b, &mut ws_dense)
            .unwrap();
    });
    assert_eq!(out_b, cw_b);
    assert_zero_allocs("BinaryRecoveryPlan survivor inconsistent", || {
        assert_eq!(
            p_dense.recover_into(&bad_b, &mut out_b, &mut ws_dense),
            Err(Error::InconsistentObservations)
        );
    });
    assert_zero_allocs("BinaryRecoveryPlan touching Hybrid inconsistent", || {
        assert_eq!(
            p_dense.recover_into(&rx_touch_bad, &mut out_b, &mut ws_dense),
            Err(Error::InconsistentObservations)
        );
    });
    assert_zero_allocs("BinaryRecoveryPlan replay after failure", || {
        p_dense
            .recover_into(&rx_dense, &mut out_b, &mut ws_dense)
            .unwrap();
    });
    assert_eq!(out_b, cw_b);

    // Weighted Mersenne31 recovery plan (empty, peel-only, dense, inconsistent, replay).
    let mut hm = Matrix::<Mersenne31>::zeros(4, 5).unwrap();
    hm.set(0, 0, m31(2));
    hm.set(0, 1, m31(3));
    hm.set(0, 2, m31(5));
    hm.set(1, 0, m31(7));
    hm.set(1, 3, m31(11));
    hm.set(2, 2, m31(1));
    hm.set(2, 3, m31(2));
    hm.set(2, 4, m31(1));
    hm.set(3, 0, m31(2));
    hm.set(3, 1, m31(3));
    hm.set(3, 2, m31(5));
    hm.set(3, 4, m31(13));
    let wcode = WeightedCode::from_parity_check(&hm).unwrap();
    let x4 = m31(0);
    let x3 = m31(7);
    let x2 = m31(14).neg();
    let x0 = m31(11).mul(x3).neg().div(m31(7));
    let x1 = (m31(2).mul(x0).add(m31(5).mul(x2))).neg().div(m31(3));
    let cw_m = [x0, x1, x2, x3, x4];
    let mut out_m = [m31(0); 5];

    let pm_empty = WeightedRecoveryPlan::new(&wcode, &[]).unwrap();
    let mut wsm_empty = pm_empty.workspace().unwrap();
    assert_zero_allocs("WeightedRecoveryPlan M31 empty ok", || {
        pm_empty
            .recover_into(&cw_m, &mut out_m, &mut wsm_empty)
            .unwrap();
    });

    let pm_peel = WeightedRecoveryPlan::new(&wcode, &[1]).unwrap();
    let mut wsm_peel = pm_peel.workspace().unwrap();
    let mut rxm_peel = cw_m;
    rxm_peel[1] = m31(0);
    assert_zero_allocs("WeightedRecoveryPlan M31 peel-only", || {
        pm_peel
            .recover_into(&rxm_peel, &mut out_m, &mut wsm_peel)
            .unwrap();
    });
    assert_eq!(out_m, cw_m);

    let pm_dense = WeightedRecoveryPlan::new(&wcode, &[0, 1]).unwrap();
    let mut wsm_dense = pm_dense.workspace().unwrap();
    let mut rxm_dense = cw_m;
    rxm_dense[0] = m31(999);
    rxm_dense[1] = m31(888);
    let bad_rx_m = [m31(0), m31(0), m31(3).neg(), m31(1), m31(1)];
    assert_zero_allocs("WeightedRecoveryPlan M31 dense inconsistent", || {
        assert_eq!(
            pm_dense.recover_into(&bad_rx_m, &mut out_m, &mut wsm_dense),
            Err(Error::InconsistentObservations)
        );
    });
    assert_zero_allocs("WeightedRecoveryPlan M31 replay after failure", || {
        pm_dense
            .recover_into(&rxm_dense, &mut out_m, &mut wsm_dense)
            .unwrap();
    });
    assert_eq!(out_m, cw_m);

    // Weighted GF(256) recovery plan.
    let g = Elem::<Gf256>::from_index(5).unwrap();
    let mut h256 = Matrix::<Gf256>::zeros(1, 3).unwrap();
    h256.set(0, 0, Elem::<Gf256>::ONE);
    h256.set(0, 1, g);
    h256.set(0, 2, g.mul(g));
    let c256 = WeightedCode::from_parity_check(&h256).unwrap();
    let p256 = WeightedRecoveryPlan::new(&c256, &[0]).unwrap();
    let mut ws256 = p256.workspace().unwrap();
    let y1 = Elem::<Gf256>::from_raw(0x13);
    let y2 = Elem::<Gf256>::from_raw(0x27);
    let y0 = g.mul(y1).add(g.mul(g).mul(y2));
    let mut out256 = [Elem::<Gf256>::ZERO; 3];
    assert_zero_allocs("WeightedRecoveryPlan GF(256) ok", || {
        p256.recover_into(&[Elem::<Gf256>::ZERO, y1, y2], &mut out256, &mut ws256)
            .unwrap();
    });
    assert_eq!(out256, [y0, y1, y2]);
}

fn rate_matching_and_harq_never_allocate() {
    let sched = RateSchedule::from_indices(4, &[3, 2, 3, 3]).unwrap();
    let sh = Shortening::new(4, &[0]).unwrap();
    let plan = RatePlan::new(sched, Shortening::new(4, &[0]).unwrap()).unwrap();

    // Transmit binary, bits, weighted (success + error paths).
    let cw_gf1 = [
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
    ];
    let bad_cw_gf1 = [
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ONE,
        Elem::<Gf1>::ZERO,
        Elem::<Gf1>::ONE,
    ];
    let mut tx_gf1 = [Elem::<Gf1>::ZERO; 4];
    assert_zero_allocs("transmit_binary_into ok", || {
        transmit_binary_into(&plan, &cw_gf1, &mut tx_gf1).unwrap();
    });
    assert_zero_allocs("transmit_binary_into FillerMismatch", || {
        assert_eq!(
            transmit_binary_into(&plan, &bad_cw_gf1, &mut tx_gf1),
            Err(Error::FillerMismatch { coordinate: 0 })
        );
    });

    let mut tx_bits = [0u8; 4];
    assert_zero_allocs("transmit_bits_into ok", || {
        transmit_bits_into(&plan, &[0, 1, 0, 1], &mut tx_bits).unwrap();
    });
    assert_zero_allocs("transmit_bits_into InvalidBit", || {
        assert_eq!(
            transmit_bits_into(&plan, &[0, 2, 0, 1], &mut tx_bits),
            Err(Error::InvalidBit { index: 1, value: 2 })
        );
    });

    let s1 = Elem::<Gf4>::from_index(1).unwrap();
    let mut tx_q = [Elem::<Gf4>::ZERO; 4];
    assert_zero_allocs("transmit_weighted_into ok", || {
        transmit_weighted_into(
            &plan,
            &[Elem::<Gf4>::ZERO, s1, Elem::<Gf4>::ZERO, s1],
            &mut tx_q,
        )
        .unwrap();
    });
    assert_zero_allocs("transmit_weighted_into FillerMismatch", || {
        assert_eq!(
            transmit_weighted_into(&plan, &[s1, s1, Elem::<Gf4>::ZERO, s1], &mut tx_q),
            Err(Error::FillerMismatch { coordinate: 0 })
        );
    });

    // Single-shot dematch binary & q-ary (success + late-row ContradictoryEvidence).
    let mut dematch_i8 = [0i8; 4];
    assert_zero_allocs("dematch_binary_into i8 ok", || {
        dematch_binary_into(&plan, &[60i8, -7, 60, -60], &mut dematch_i8).unwrap();
    });
    assert_zero_allocs("dematch_binary_into i8 ContradictoryEvidence", || {
        assert_eq!(
            dematch_binary_into(
                &plan,
                &[<i8 as Llr>::INFINITY, 5, -<i8 as Llr>::INFINITY, 1],
                &mut dematch_i8,
            ),
            Err(Error::ContradictoryEvidence { coordinate: 3 })
        );
    });

    let rx_q_ok = QarySlab::<Gf4>::from_log_likelihoods(&[
        0.0, -2.0, -3.0, -4.0, //
        -1.0, 0.0, -3.0, -4.0, //
        0.0, -1.0, -2.0, -4.0, //
        0.0, -2.0, -3.0, -4.0, //
    ])
    .unwrap();
    let rx_q_bad = QarySlab::<Gf4>::from_log_likelihoods(&[
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -1.0,
        -2.0,
        -3.0,
        f32::NEG_INFINITY,
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -1.0,
        -2.0,
        -3.0,
    ])
    .unwrap();
    let mut dematch_q = [0.0f32; 16];
    assert_zero_allocs("dematch_qary_into ok", || {
        dematch_qary_into(&plan, rx_q_ok.as_view(), &mut dematch_q).unwrap();
    });
    assert_zero_allocs("dematch_qary_into late ContradictoryEvidence", || {
        assert_eq!(
            dematch_qary_into(&plan, rx_q_bad.as_view(), &mut dematch_q),
            Err(Error::ContradictoryEvidence { coordinate: 3 })
        );
    });

    // Stateful BinaryHarq: accepted -> ContradictoryEvidence -> IncompatibleRound -> accepted -> reset.
    let mut b_harq = BinaryHarq::<i8>::new(Shortening::new(4, &[0]).unwrap()).unwrap();
    let r_ok = RateSchedule::keep(4, &[1, 3]).unwrap();
    let r_inf = RateSchedule::keep(4, &[3]).unwrap();
    let r_wrong = RateSchedule::identity(3).unwrap();
    assert_zero_allocs("BinaryHarq combine accepted 1", || {
        b_harq.combine(&r_ok, &[12, 60]).unwrap();
    });
    assert_zero_allocs("BinaryHarq combine accepted +INF", || {
        b_harq.combine(&r_inf, &[<i8 as Llr>::INFINITY]).unwrap();
    });
    assert_zero_allocs("BinaryHarq combine rejected ContradictoryEvidence", || {
        assert_eq!(
            b_harq.combine(&r_ok, &[5, -<i8 as Llr>::INFINITY]),
            Err(Error::ContradictoryEvidence { coordinate: 3 })
        );
    });
    assert_zero_allocs("BinaryHarq combine rejected IncompatibleRound", || {
        assert_eq!(
            b_harq.combine(&r_wrong, &[1, 2, 3]),
            Err(Error::IncompatibleRound)
        );
    });
    assert_zero_allocs("BinaryHarq combine accepted after rejections", || {
        b_harq.combine(&r_ok, &[8, <i8 as Llr>::INFINITY]).unwrap();
    });
    assert_zero_allocs("BinaryHarq reset and replay", || {
        b_harq.reset();
        b_harq.combine(&r_ok, &[10, -20]).unwrap();
    });

    // Stateful QaryHarq: accepted -> ContradictoryEvidence -> IncompatibleRound -> accepted -> reset.
    let mut q_harq = QaryHarq::<Gf4>::new(sh).unwrap();
    let q_r1_rx = QarySlab::<Gf4>::from_log_likelihoods(&[
        0.0,
        f32::NEG_INFINITY,
        -1.0,
        -2.0,
        0.0,
        -1.0,
        -2.0,
        -3.0,
    ])
    .unwrap();
    let q_bad_rx = QarySlab::<Gf4>::from_log_likelihoods(&[
        f32::NEG_INFINITY,
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -1.0,
        -2.0,
        -3.0,
    ])
    .unwrap();
    let q_wrong_rx = QarySlab::<Gf4>::uniform(3).unwrap();
    assert_zero_allocs("QaryHarq combine accepted", || {
        q_harq.combine(&r_ok, q_r1_rx.as_view()).unwrap();
    });
    assert_zero_allocs("QaryHarq combine rejected ContradictoryEvidence", || {
        assert_eq!(
            q_harq.combine(&r_ok, q_bad_rx.as_view()),
            Err(Error::ContradictoryEvidence { coordinate: 1 })
        );
    });
    assert_zero_allocs("QaryHarq combine rejected IncompatibleRound", || {
        assert_eq!(
            q_harq.combine(&r_wrong, q_wrong_rx.as_view()),
            Err(Error::IncompatibleRound)
        );
    });
    assert_zero_allocs("QaryHarq combine accepted after rejections", || {
        q_harq.combine(&r_ok, q_r1_rx.as_view()).unwrap();
    });
    assert_zero_allocs("QaryHarq reset and replay", || {
        q_harq.reset();
        q_harq.combine(&r_ok, q_r1_rx.as_view()).unwrap();
    });

    // Injective fast-path dematch and HARQ combining.
    let inj_plan = RatePlan::new(
        RateSchedule::keep(4, &[3, 1]).unwrap(),
        Shortening::new(4, &[0]).unwrap(),
    )
    .unwrap();
    let mut inj_f32 = [0.0f32; 4];
    assert_zero_allocs("dematch_binary_into injective f32", || {
        dematch_binary_into(&inj_plan, &[1.5f32, -2.5], &mut inj_f32).unwrap();
    });
    let mut inj_i8 = [0i8; 4];
    assert_zero_allocs("dematch_binary_into injective i8", || {
        dematch_binary_into(&inj_plan, &[12i8, -9], &mut inj_i8).unwrap();
    });
    let mut inj_q_out = [0.0f32; 16];
    assert_zero_allocs("dematch_qary_into injective Gf4", || {
        dematch_qary_into(&inj_plan, q_r1_rx.as_view(), &mut inj_q_out).unwrap();
    });
    let q256_rx = QarySlab::<Gf256>::uniform(2).unwrap();
    let mut inj_q256_out = vec![0.0f32; 4 * usize::try_from(<Gf256 as fgf::Field>::ORDER).unwrap()];
    assert_zero_allocs("dematch_qary_into injective Gf256", || {
        dematch_qary_into(&inj_plan, q256_rx.as_view(), &mut inj_q256_out).unwrap();
    });

    let mut b_fast = BinaryHarq::<f32>::new(Shortening::new(4, &[0]).unwrap()).unwrap();
    let r_inj = RateSchedule::keep(4, &[3, 1]).unwrap();
    let r_rep = RateSchedule::from_indices(4, &[1, 3, 1]).unwrap();
    assert_zero_allocs("BinaryHarq injective rounds==0 fast path", || {
        b_fast.combine(&r_inj, &[1.0, -2.0]).unwrap();
    });
    assert_zero_allocs("BinaryHarq injective !has_rx_inf fast path", || {
        b_fast.combine(&r_inj, &[2.0, f32::NEG_INFINITY]).unwrap();
    });
    assert_zero_allocs(
        "BinaryHarq has_rx_inf all_finite injective fast path",
        || {
            b_fast.combine(&r_inj, &[3.0, -1.0]).unwrap();
        },
    );
    assert_zero_allocs(
        "BinaryHarq has_rx_inf all_finite non-injective fast path",
        || {
            b_fast.combine(&r_rep, &[1.0, 2.0, -0.5]).unwrap();
        },
    );

    let mut q_fast = QaryHarq::<Gf4>::new(Shortening::new(4, &[0]).unwrap()).unwrap();
    assert_zero_allocs("QaryHarq injective rounds==0 fast path", || {
        q_fast.combine(&r_inj, q_r1_rx.as_view()).unwrap();
    });
    assert_zero_allocs("QaryHarq injective rounds>0 accepted", || {
        q_fast.combine(&r_inj, q_r1_rx.as_view()).unwrap();
    });
    assert_zero_allocs("QaryHarq injective rounds>0 rejected", || {
        assert_eq!(
            q_fast.combine(&r_inj, q_bad_rx.as_view()),
            Err(Error::ContradictoryEvidence { coordinate: 3 })
        );
    });
}

#[test]
fn steady_state_paths_are_allocation_free() {
    // Warm up process-wide `LazyLock` SIMD backend selection (which allocates
    // once when `SIMD_BACKEND` is set in the environment).
    let mut dummy_wht = [0.0f32; 4];
    softmetric::ops::hadamard_in_place(&mut dummy_wht);
    let mut dummy_i8 = [0i8; 4];
    softmetric::ops::canonicalize_in_place(&mut dummy_i8);

    binary_encoders_never_allocate();
    weighted_encoders_never_allocate();
    binary_and_qary_decoders_never_allocate();
    #[cfg(feature = "std")]
    component_decoder_never_allocates();
    sliding_window_decoders_never_allocate();
    recovery_plans_never_allocate();
    rate_matching_and_harq_never_allocate();

    // Sanity check: confirm `Counting` detects real heap allocations.
    let before = alloc_count();
    let probe = black_box(Vec::<u8>::with_capacity(64));
    assert!(alloc_count() > before);
    drop(probe);
}
