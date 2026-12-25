//! Public-API Criterion benchmarks for `ldpc`.

#![forbid(unsafe_code)]

use std::hint::black_box;

use bp_engine::Schedule;
use bp_engine::binary::SingleParity;
use bp_engine::nonbinary::Algorithm;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use fgf::binary::Polynomial;
use fgf::prime::Mersenne31;
use fgf::{Elem, Field, FieldElem, FiniteField};
use ldpc::code::{BinaryCode, WeightedCode};
#[cfg(feature = "std")]
use ldpc::component::{ComponentDecoder, GeneralizedCode, LocalCode};
use ldpc::construction::{
    CouplingBoundary, Protograph, SpatialCode, peg_weighted, wifi_802_11n_rate_half,
};
use ldpc::decode::{BatchWorkspace, BinaryDecoder, BpReport, QaryDecoder, decode_batch_into};
use ldpc::encode::{BinaryEncoder, WeightedEncoder};
use ldpc::rate::{BinaryHarq, QaryHarq, RatePlan, dematch_binary_into, dematch_qary_into};
use ldpc::recover::{BinaryRecoveryPlan, WeightedRecoveryPlan};
use ldpc::window::{BinaryWindowDecoder, BinaryWindowPlan};
use linear_code::code::{Code, Dimension, Gf1};
use ratematch::schedule::{Schedule as RateSchedule, Shortening};
use softmetric::channel::awgn_llr_into;
use softmetric::llr::Llr;
use softmetric::qary::QarySlab;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::pattern::PatternSampler;
use wchannel::rng::{Domain, FrameAddress, Seed};

type Gf16 = FiniteField<2, 4, Polynomial<0x13>>;

const BATCH_FRAMES: usize = 64;

fn deterministic_bits_u8(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Seed::new(seed).stream(0).rng(Domain::Source);
    (0..len).map(|_| (rng.next_u64() & 1) as u8).collect()
}

fn deterministic_bits_gf1(len: usize, seed: u64) -> Vec<Elem<Gf1>> {
    let mut rng = Seed::new(seed).stream(0).rng(Domain::Source);
    (0..len)
        .map(|_| {
            if (rng.next_u64() & 1) == 0 {
                Elem::<Gf1>::ZERO
            } else {
                Elem::<Gf1>::ONE
            }
        })
        .collect()
}

fn noisy_bpsk_llrs(bits: &[u8], sigma: f32, seed: u64) -> Vec<f32> {
    let mut ch = BiAwgn::new(Seed::new(seed).stream(0), sigma).unwrap();
    let received = ch.apply(Bits::unpacked(bits)).unwrap();
    let mut llrs = vec![0.0f32; bits.len()];
    awgn_llr_into(&received, ch.variance(), &mut llrs);
    llrs
}

fn bench_wifi_codec(c: &mut Criterion) {
    let certified = wifi_802_11n_rate_half();
    let code: &BinaryCode = certified.inner();
    let n = certified.length();
    let k = certified.dimension();

    let encoder = BinaryEncoder::new(&certified).unwrap();
    let mut enc_ws = encoder.workspace().unwrap();
    let msg_gf1 = deterministic_bits_gf1(k, 0x5749_4649_0001);
    let mut enc_out_gf1 = vec![Elem::<Gf1>::ZERO; n];

    let msg_bits = deterministic_bits_u8(k, 0x5749_4649_0002);
    let mut cw_bits = vec![0u8; n];
    encoder
        .encode_bits_into(&msg_bits, &mut cw_bits, &mut enc_ws)
        .unwrap();

    let llrs = noisy_bpsk_llrs(&cw_bits, 0.65, 0x5749_4649_0003);

    let dec_sp =
        BinaryDecoder::<f32>::new(code, SingleParity::sum_product(), Schedule::Layered, 20)
            .unwrap();
    let mut ws_sp = dec_sp.workspace().unwrap();

    let dec_nms = BinaryDecoder::<f32>::new(
        code,
        SingleParity::normalized_min_sum(0.75),
        Schedule::Layered,
        20,
    )
    .unwrap();
    let mut ws_nms = dec_nms.workspace().unwrap();
    let mut out_bits = vec![0u8; n];

    let batch_master = Seed::new(0x5749_4649_1000);
    let mut batch_obs = Vec::with_capacity(BATCH_FRAMES * n);
    let mut batch_llrs = vec![0.0f32; n];
    for frame in 0..BATCH_FRAMES {
        let mut ch = BiAwgn::new(
            batch_master.frame(FrameAddress {
                link: 0,
                frame: frame as u64,
            }),
            0.65,
        )
        .unwrap();
        let received = ch.apply(Bits::unpacked(&cw_bits)).unwrap();
        awgn_llr_into(&received, ch.variance(), &mut batch_llrs);
        batch_obs.extend_from_slice(&batch_llrs);
    }
    let mut batch_ws = BatchWorkspace::new(&dec_nms, BATCH_FRAMES).unwrap();
    let mut batch_out = vec![Elem::<Gf1>::ZERO; BATCH_FRAMES * n];
    let mut batch_reports = vec![
        BpReport {
            iterations: 0,
            satisfied_checks: 0,
            active_checks: 0,
            converged: false,
        };
        BATCH_FRAMES
    ];

    let mut group = c.benchmark_group("wifi");
    group.throughput(Throughput::Elements(n as u64));

    group.bench_function("wifi_encode", |b| {
        b.iter(|| {
            encoder
                .encode_into(
                    black_box(&msg_gf1),
                    black_box(&mut enc_out_gf1),
                    &mut enc_ws,
                )
                .unwrap();
        });
    });

    group.bench_function("wifi_decode_sp", |b| {
        b.iter(|| {
            black_box(
                dec_sp
                    .decode_bits_into(black_box(&llrs), black_box(&mut out_bits), &mut ws_sp)
                    .unwrap(),
            );
        });
    });

    group.bench_function("wifi_decode_nms", |b| {
        b.iter(|| {
            black_box(
                dec_nms
                    .decode_bits_into(black_box(&llrs), black_box(&mut out_bits), &mut ws_nms)
                    .unwrap(),
            );
        });
    });

    group.throughput(Throughput::Elements((BATCH_FRAMES * n) as u64));
    group.bench_function("wifi_decode_batch", |b| {
        b.iter(|| {
            decode_batch_into(
                &dec_nms,
                black_box(&batch_obs),
                black_box(&mut batch_out),
                black_box(&mut batch_reports),
                &mut batch_ws,
            )
            .unwrap();
        });
    });

    group.finish();
}

#[cfg(feature = "std")]
fn bench_gldpc_component_map(c: &mut Criterion) {
    let h74 = LocalCode::hamming(3).unwrap();
    let mut entries = Vec::with_capacity(14);
    for col in 0..7usize {
        entries.push((0usize, col, 0u32));
        entries.push((1usize, col, u32::try_from(col).unwrap()));
    }
    let proto = Protograph::<()>::from_entries(2, 7, &entries).unwrap();
    let super_code = proto.lift_binary(19).unwrap();
    let gldpc = GeneralizedCode::homogeneous(super_code.graph().clone(), h74).unwrap();
    let n = gldpc.variable_count();

    let cert = gldpc.certify().unwrap();
    let encoder = BinaryEncoder::new(&cert).unwrap();
    let mut enc_ws = encoder.workspace().unwrap();
    let msg = deterministic_bits_u8(cert.dimension(), 0x474C_4450_0001);
    let mut cw = vec![0u8; n];
    encoder
        .encode_bits_into(&msg, &mut cw, &mut enc_ws)
        .unwrap();

    let llrs = noisy_bpsk_llrs(&cw, 0.55, 0x474C_4450_0002);
    let dec = ComponentDecoder::<f32>::new(&gldpc, 1.0, Schedule::Layered, 10).unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut out = vec![0u8; n];

    let mut group = c.benchmark_group("gldpc");
    group.throughput(Throughput::Elements(n as u64));
    group.bench_function("gldpc_component_map", |b| {
        b.iter(|| {
            black_box(
                dec.decode_bits_into(black_box(&llrs), black_box(&mut out), &mut ws)
                    .unwrap(),
            );
        });
    });
    group.finish();
}

fn bench_sc_window_decode(c: &mut Criterion) {
    let b0 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 0), (0, 1, 1)]).unwrap();
    let b1 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 3), (0, 1, 7)]).unwrap();
    let b2 = Protograph::<()>::from_entries(1, 2, &[(0, 0, 11), (0, 1, 5)]).unwrap();

    let sc_code: SpatialCode<BinaryCode> =
        SpatialCode::couple_binary(&[b0, b1, b2], 12, 16, CouplingBoundary::Terminated).unwrap();
    let n = sc_code.length();
    let cert = sc_code.certify().unwrap();
    let encoder = BinaryEncoder::new(&cert).unwrap();
    let mut enc_ws = encoder.workspace().unwrap();
    let msg = deterministic_bits_u8(cert.dimension(), 0x5343_574E_0001);
    let mut cw = vec![0u8; n];
    encoder
        .encode_bits_into(&msg, &mut cw, &mut enc_ws)
        .unwrap();

    let llrs = noisy_bpsk_llrs(&cw, 0.55, 0x5343_574E_0002);
    let plan = BinaryWindowPlan::new(&sc_code, 5).unwrap();
    let dec = BinaryWindowDecoder::<f32>::new(
        &sc_code,
        &plan,
        SingleParity::sum_product(),
        Schedule::Layered,
        12,
    )
    .unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut out = vec![0u8; n];

    let mut group = c.benchmark_group("window");
    group.throughput(Throughput::Elements(n as u64));
    group.bench_function("sc_window_decode", |b| {
        b.iter(|| {
            black_box(
                dec.decode_bits_into(black_box(&llrs), black_box(&mut out), &mut ws)
                    .unwrap(),
            );
        });
    });
    group.finish();
}

fn bench_qary_gf16(c: &mut Criterion) {
    let n = 128usize;
    let degrees = vec![3usize; n];
    let code: WeightedCode<Gf16> = peg_weighted::<Gf16>(64, &degrees, 0x4746_3136).unwrap();
    let cert = code.certify().unwrap();
    let encoder = WeightedEncoder::new(&cert).unwrap();
    let mut enc_ws = encoder.workspace().unwrap();

    let mut rng = Seed::new(0x4746_3136_0001).stream(0).rng(Domain::Source);
    let msg: Vec<Elem<Gf16>> = (0..cert.dimension())
        .map(|_| Elem::<Gf16>::from_index(u128::from(rng.next_u64() & 0xF)).unwrap())
        .collect();
    let mut cw = vec![Elem::<Gf16>::ZERO; n];
    encoder.encode_into(&msg, &mut cw, &mut enc_ws).unwrap();

    let mut cw_bits = Vec::with_capacity(n * 4);
    for &sym in &cw {
        let raw = usize::try_from(sym.to_index()).unwrap();
        for b in 0..4 {
            cw_bits.push(u8::from((raw >> b) & 1 != 0));
        }
    }
    let mut bit_ch = BiAwgn::new(Seed::new(0x4746_3136_0002).stream(0), 0.55).unwrap();
    let received = bit_ch.apply(Bits::unpacked(&cw_bits)).unwrap();
    let mut bit_llrs = vec![0.0f32; cw_bits.len()];
    awgn_llr_into(&received, bit_ch.variance(), &mut bit_llrs);

    let order = Gf16::ORDER as usize;
    let mut raw_ll = vec![0.0f32; n * order];
    for var in 0..n {
        let bits_slice = &bit_llrs[var * 4..(var + 1) * 4];
        let row = &mut raw_ll[var * order..(var + 1) * order];
        for (sym, slot) in row.iter_mut().enumerate() {
            *slot = bits_slice
                .iter()
                .enumerate()
                .filter(|&(b, _)| (sym >> b) & 1 != 0)
                .map(|(_, &llr)| -llr)
                .sum();
        }
    }
    let slab = QarySlab::<Gf16>::from_log_likelihoods(&raw_ll).unwrap();

    let dec = QaryDecoder::<Gf16>::new(&code, Algorithm::SumProduct, Schedule::Layered, 8).unwrap();
    let mut dec_ws = dec.workspace().unwrap();
    let mut dec_out = vec![Elem::<Gf16>::ZERO; n];

    let mut group = c.benchmark_group("qary");
    group.throughput(Throughput::Elements(n as u64));

    group.bench_function("qary_gf16_encode", |b| {
        b.iter(|| {
            encoder
                .encode_into(black_box(&msg), black_box(&mut cw), &mut enc_ws)
                .unwrap();
        });
    });

    group.bench_function("qary_gf16_decode", |b| {
        b.iter(|| {
            black_box(
                dec.decode_soft_into(
                    black_box(slab.as_view()),
                    black_box(&mut dec_out),
                    &mut dec_ws,
                )
                .unwrap(),
            );
        });
    });

    group.finish();
}

fn bench_erasure_recovery(c: &mut Criterion) {
    let wifi_cert = wifi_802_11n_rate_half();
    let wifi_n = wifi_cert.length();
    let wifi_enc = BinaryEncoder::new(&wifi_cert).unwrap();
    let mut wifi_enc_ws = wifi_enc.workspace().unwrap();
    let wifi_msg = deterministic_bits_gf1(wifi_cert.dimension(), 0x4552_4232_0001);
    let mut wifi_cw = vec![Elem::<Gf1>::ZERO; wifi_n];
    wifi_enc
        .encode_into(&wifi_msg, &mut wifi_cw, &mut wifi_enc_ws)
        .unwrap();

    let wifi_info = wifi_cert.default_information_set();
    let wifi_parity: Vec<usize> = (0..wifi_n)
        .filter(|coord| wifi_info.binary_search(coord).is_err())
        .collect();
    let wifi_sel =
        PatternSampler::new(Seed::new(0x4552_4232_0002).stream(0)).support(wifi_parity.len(), 128);
    let mut wifi_erased: Vec<usize> = wifi_sel.into_iter().map(|i| wifi_parity[i]).collect();
    wifi_erased.sort_unstable();
    let mut wifi_rx = wifi_cw.clone();
    for &coord in &wifi_erased {
        wifi_rx[coord] = Elem::<Gf1>::ZERO;
    }
    let bin_plan = BinaryRecoveryPlan::new(wifi_cert.inner(), &wifi_erased).unwrap();
    let mut bin_ws = bin_plan.workspace().unwrap();
    let mut bin_out = vec![Elem::<Gf1>::ZERO; wifi_n];

    let m31_n = 128usize;
    let m31_degrees = vec![3usize; m31_n];
    let m31_code: WeightedCode<Mersenne31> =
        peg_weighted::<Mersenne31>(64, &m31_degrees, 0x4D31_4552).unwrap();
    let m31_cert = m31_code.certify().unwrap();
    let m31_enc = WeightedEncoder::new(&m31_cert).unwrap();
    let mut m31_enc_ws = m31_enc.workspace().unwrap();
    let m31_msg: Vec<Elem<Mersenne31>> = (0..m31_cert.dimension())
        .map(|i| Elem::<Mersenne31>::from_raw(u32::try_from(i).unwrap() * 17 + 3))
        .collect();
    let mut m31_cw = vec![Elem::<Mersenne31>::ZERO; m31_n];
    m31_enc
        .encode_into(&m31_msg, &mut m31_cw, &mut m31_enc_ws)
        .unwrap();

    let m31_info = m31_cert.default_information_set();
    let m31_parity: Vec<usize> = (0..m31_n)
        .filter(|coord| m31_info.binary_search(coord).is_err())
        .collect();
    let m31_sel = PatternSampler::new(Seed::new(0x4D31_4552_0002).stream(0))
        .support(m31_parity.len(), m31_cert.rank().min(48));
    let mut m31_erased: Vec<usize> = m31_sel.into_iter().map(|i| m31_parity[i]).collect();
    m31_erased.sort_unstable();
    let mut m31_rx = m31_cw.clone();
    for &coord in &m31_erased {
        m31_rx[coord] = Elem::<Mersenne31>::ZERO;
    }
    let m31_plan = WeightedRecoveryPlan::new(&m31_code, &m31_erased).unwrap();
    let mut m31_ws = m31_plan.workspace().unwrap();
    let mut m31_out = vec![Elem::<Mersenne31>::ZERO; m31_n];

    let mut group = c.benchmark_group("recover");
    group.throughput(Throughput::Elements(wifi_n as u64));
    group.bench_function("erasure_recover_binary", |b| {
        b.iter(|| {
            black_box(
                bin_plan
                    .recover_into(black_box(&wifi_rx), black_box(&mut bin_out), &mut bin_ws)
                    .unwrap(),
            );
        });
    });

    group.throughput(Throughput::Elements(m31_n as u64));
    group.bench_function("erasure_recover_m31", |b| {
        b.iter(|| {
            black_box(
                m31_plan
                    .recover_into(black_box(&m31_rx), black_box(&mut m31_out), &mut m31_ws)
                    .unwrap(),
            );
        });
    });
    group.finish();
}

fn bench_harq_combine(c: &mut Criterion) {
    let n = 648usize;
    let shortened: Vec<u32> = (0..24u32).collect();
    let shortening = Shortening::new(n, &shortened).unwrap();
    let round1 = RateSchedule::circular(n, 24, 480, &shortened).unwrap();
    let round2 = RateSchedule::circular(n, 360, 480, &shortened).unwrap();

    let bits1 = deterministic_bits_u8(round1.tx_len(), 0x4841_5251_0001);
    let bits2 = deterministic_bits_u8(round2.tx_len(), 0x4841_5251_0002);
    let rx1 = noisy_bpsk_llrs(&bits1, 0.75, 0x4841_5251_0003);
    let rx2 = noisy_bpsk_llrs(&bits2, 0.75, 0x4841_5251_0004);

    let mut harq = BinaryHarq::<f32>::new(shortening).unwrap();

    let plan_inj = RatePlan::new(
        RateSchedule::circular(n, 24, 480, &shortened).unwrap(),
        Shortening::new(n, &shortened).unwrap(),
    )
    .unwrap();
    let mut dematch_f32_out = vec![0.0f32; n];
    let rx1_i8: Vec<i8> = rx1
        .iter()
        .map(|&v| <i8 as Llr>::from_f32(v * 4.0))
        .collect();
    let mut dematch_i8_out = vec![0i8; n];

    let q_n = 128usize;
    let q_e = 96usize;
    let q_order = Gf16::ORDER as usize;
    let q_round1 = RateSchedule::circular(q_n, 0, q_e, &[]).unwrap();
    let q_round2 = RateSchedule::circular(q_n, 64, q_e, &[]).unwrap();
    let q_plan = RatePlan::unshortened(RateSchedule::circular(q_n, 0, q_e, &[]).unwrap()).unwrap();
    let q_slab = |seed_bits: u64, seed_ch: u64| {
        let bits = deterministic_bits_u8(q_e * 4, seed_bits);
        let bit_llrs = noisy_bpsk_llrs(&bits, 0.65, seed_ch);
        let mut raw_ll = vec![0.0f32; q_e * q_order];
        for var in 0..q_e {
            let bits_slice = &bit_llrs[var * 4..(var + 1) * 4];
            let row = &mut raw_ll[var * q_order..(var + 1) * q_order];
            for (sym, slot) in row.iter_mut().enumerate() {
                *slot = bits_slice
                    .iter()
                    .enumerate()
                    .filter(|&(b, _)| (sym >> b) & 1 != 0)
                    .map(|(_, &llr)| -llr)
                    .sum();
            }
        }
        QarySlab::<Gf16>::from_log_likelihoods(&raw_ll).unwrap()
    };
    let q_rx1 = q_slab(0x4841_5251_0101, 0x4841_5251_0102);
    let q_rx2 = q_slab(0x4841_5251_0103, 0x4841_5251_0104);
    let mut dematch_q_out = vec![0.0f32; q_n * q_order];
    let mut q_harq = QaryHarq::<Gf16>::new(Shortening::new(q_n, &[]).unwrap()).unwrap();

    let total_tx = (round1.tx_len() + round2.tx_len()) as u64;
    let mut group = c.benchmark_group("rate");
    group.throughput(Throughput::Elements(total_tx));
    group.bench_function("harq_combine_binary", |b| {
        b.iter(|| {
            harq.reset();
            harq.combine(black_box(&round1), black_box(&rx1)).unwrap();
            harq.combine(black_box(&round2), black_box(&rx2)).unwrap();
            black_box(harq.channel());
        });
    });

    group.throughput(Throughput::Elements(plan_inj.tx_len() as u64));
    group.bench_function("dematch_binary_injective_f32", |b| {
        b.iter(|| {
            dematch_binary_into(
                black_box(&plan_inj),
                black_box(&rx1),
                black_box(&mut dematch_f32_out),
            )
            .unwrap();
        });
    });
    group.bench_function("dematch_binary_injective_i8", |b| {
        b.iter(|| {
            dematch_binary_into(
                black_box(&plan_inj),
                black_box(&rx1_i8),
                black_box(&mut dematch_i8_out),
            )
            .unwrap();
        });
    });

    group.throughput(Throughput::Elements(q_e as u64));
    group.bench_function("dematch_qary_injective_gf16", |b| {
        b.iter(|| {
            dematch_qary_into(
                black_box(&q_plan),
                black_box(q_rx1.as_view()),
                black_box(&mut dematch_q_out),
            )
            .unwrap();
        });
    });

    group.throughput(Throughput::Elements(
        (q_round1.tx_len() + q_round2.tx_len()) as u64,
    ));
    group.bench_function("harq_combine_qary_gf16", |b| {
        b.iter(|| {
            q_harq.reset();
            q_harq
                .combine(black_box(&q_round1), black_box(q_rx1.as_view()))
                .unwrap();
            q_harq
                .combine(black_box(&q_round2), black_box(q_rx2.as_view()))
                .unwrap();
            black_box(q_harq.channel());
        });
    });
    group.finish();
}

#[cfg(feature = "std")]
criterion_group!(
    benches,
    bench_wifi_codec,
    bench_gldpc_component_map,
    bench_sc_window_decode,
    bench_qary_gf16,
    bench_erasure_recovery,
    bench_harq_combine,
);

#[cfg(not(feature = "std"))]
criterion_group!(
    benches,
    bench_wifi_codec,
    bench_sc_window_decode,
    bench_qary_gf16,
    bench_erasure_recovery,
    bench_harq_combine,
);

criterion_main!(benches);
