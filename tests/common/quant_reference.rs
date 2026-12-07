use super::{quant::{GgmlType, dequant_row}, weights::Tensor};

pub(super) const GEMV_REL_L2_TOLERANCE: f32 = 1e-4;
pub(super) const GEMM_REL_L2_TOLERANCE: f32 = 1e-4;

pub(super) fn f16r(v: f32) -> f32 { half::f16::from_f32(v).to_f32() }

/// Dense prefill reference with FP16 operand rounding and FP32 products and sums.
pub(super) fn prefill_f16_reference(t: &Tensor<'_>, x: &[f32], round: impl Fn(f32) -> f32) -> Vec<f32> {
    let x: Vec<f32> = x.iter().copied().map(&round).collect();
    let mut want = vec![0f32; x.len() / t.cols * t.rows];
    let mut w = vec![0f32; t.cols];
    for row in 0..t.rows {
        t.row(row, &mut w);
        for v in &mut w { *v = round(*v); }
        for (i, xv) in x.chunks_exact(t.cols).enumerate() {
            want[i * t.rows + row] = w.iter().zip(xv).map(|(a, b)| a * b).sum();
        }
    }
    want
}

pub(super) fn xs(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect()
}

/// x as the integer GEMV path sees it: int8 per 32 elements with scale max|x| / 127 (float weight types read x as is).
pub(super) fn as_seen(ty: GgmlType, x: &[f32]) -> Vec<f32> {
    if ty.float_x() { return x.to_vec(); }
    x.chunks(32).flat_map(|b| {
        let mx = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let id = if mx > 0.0 { 127.0 / mx } else { 0.0 };
        b.iter().map(move |v| (v * id).round_ties_even() * (mx / 127.0))
    }).collect()
}

pub(super) fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

/// Random rows of `ty` with finite, non-degenerate block fields. Payload/code bytes stay random; every scale field
/// the CPU dequantizer reads is overwritten at its offset with a value in `[0.01, 0.02)` (`m` / `dmin` as noted):
///
/// | type | block | scale fields (byte offsets) |
/// | --- | --- | --- |
/// | F32 | 4 | one f32 value per element |
/// | F16 | 2 | one f16 value per element |
/// | BF16 | 2 | one bf16 value per element |
/// | Q2_0 | 18 | `d` f16 @0 |
/// | TQ1_0 | 54 | `d` f16 @52 |
/// | TQ2_0 | 66 | `d` f16 @64 |
/// | PTQ1_0 | 28 | `d` f16 @26 |
/// | TQ2_T | 34 | `d` f16 @0 |
/// | TQK6 | 26 | `d` f16 @0 |
/// | TQK7 | 30 | `d` f16 @0 |
/// | Q4_0 | 18 | `d` f16 @0 |
/// | Q5_0 | 22 | `d` f16 @0 |
/// | Q8_0 | 34 | `d` f16 @0 |
/// | Q4_1 | 20 | `d` f16 @0, `m` f16 @2 (`[-0.15, 0.05)`) |
/// | Q5_1 | 24 | `d` f16 @0, `m` f16 @2 (`[-0.15, 0.05)`) |
/// | Q2_K | 84 | `d` f16 @80, `dmin` f16 @82 (16 4-bit scale pairs @0 random) |
/// | Q3_K | 110 | `d` f16 @108 (6-bit scales @96 random) |
/// | Q4_K | 144 | `d` f16 @0, `dmin` f16 @2 (6 4-bit scale pairs @4 random) |
/// | Q5_K | 176 | `d` f16 @0, `dmin` f16 @2 (6 4-bit scale pairs @4 random) |
/// | Q6_K | 210 | `d` f16 @208 (8-bit scales @192 random) |
/// | IQ1_S | 50 | `d` f16 @0 |
/// | IQ1_M | 56 | `d` bits split over the top nibbles of the four u16 scale words @48..56 |
/// | IQ2_XXS | 66 | `d` f16 @0 |
/// | IQ2_XS | 74 | `d` f16 @0 |
/// | IQ2_S | 82 | `d` f16 @0 |
/// | IQ3_XXS | 98 | `d` f16 @0 |
/// | IQ3_S | 110 | `d` f16 @0 |
/// | IQ4_XS | 136 | `d` f16 @0 |
/// | IQ4_NL | 18 | `d` f16 @0 |
///
/// Every produced f32 is asserted finite, so a NaN/inf scale cannot mask a kernel bug later.
pub(super) fn random_tensor(ty: GgmlType, rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(2654435761) | 1;
    let mut rnd = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
    let scale = |rnd: &mut dyn FnMut() -> u32| half::f16::from_f32(0.01 + (rnd() % 100) as f32 * 1e-4).to_le_bytes();
    let data: Vec<u8> = match ty {
        GgmlType::F32 => (0..rows * cols).flat_map(|_| ((rnd() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect(),
        GgmlType::F16 => (0..rows * cols).flat_map(|_| half::f16::from_f32((rnd() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect(),
        GgmlType::BF16 => (0..rows * cols).flat_map(|_| half::bf16::from_f32((rnd() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect(),
        GgmlType::F8E4M3 => (0..rows * cols).map(|_| ((0x28 + (rnd() % 24)) as u8) | (((rnd() & 1) as u8) << 7)).collect(),
        _ => {
            let (bb, n) = (ty.block_bytes(), rows * (cols / ty.block_elems()));
            (0..n).flat_map(|_| {
                let mut b: Vec<u8> = (0..bb).map(|_| rnd() as u8).collect();
                match ty {
                    GgmlType::Q2K => { b[80..82].copy_from_slice(&scale(&mut rnd)); b[82..84].copy_from_slice(&scale(&mut rnd)); }
                    GgmlType::Q3K => b[108..110].copy_from_slice(&scale(&mut rnd)),
                    GgmlType::Q4K | GgmlType::Q5K => { b[0..2].copy_from_slice(&scale(&mut rnd)); b[2..4].copy_from_slice(&scale(&mut rnd)); }
                    GgmlType::Q6K => b[208..210].copy_from_slice(&scale(&mut rnd)),
                    GgmlType::TQ1_0 => b[52..54].copy_from_slice(&scale(&mut rnd)),
                    GgmlType::TQ2_0 => b[64..66].copy_from_slice(&scale(&mut rnd)),
                    GgmlType::PTQ1_0 => b[26..28].copy_from_slice(&scale(&mut rnd)),
                    GgmlType::Q4_1 | GgmlType::Q5_1 => {
                        b[0..2].copy_from_slice(&scale(&mut rnd));
                        b[2..4].copy_from_slice(&half::f16::from_f32(-0.15 + (rnd() % 100) as f32 * 2e-3).to_le_bytes());
                    }
                    GgmlType::IQ1M => {
                        // d is composed from the top nibbles of the four u16 scale words at 48..56 (src/quant/mod.rs:201).
                        let d = half::f16::from_f32(0.01 + (rnd() % 100) as f32 * 1e-4).to_bits();
                        for i in 0..4 {
                            let o = 48 + 2 * i;
                            let w = (u16::from_le_bytes([b[o], b[o + 1]]) & 0x0FFF) | (((d >> (4 * i)) & 0xF) << 12);
                            b[o..o + 2].copy_from_slice(&w.to_le_bytes());
                        }
                    }
                    // Four UE4M3 scales, exponents 3 to 4 (about 0.004 to 0.015).
                    GgmlType::NVFP4 => for v in &mut b[..4] { *v = 0x18 + (rnd() % 16) as u8; },
                    _ => b[0..2].copy_from_slice(&scale(&mut rnd)),
                }
                b
            }).collect()
        }
    };
    let mut values = vec![0f32; rows * cols];
    dequant_row(ty, &data, &mut values);
    assert!(values.iter().all(|v| v.is_finite()), "{}: random block produced a non-finite value", ty.name());
    data
}
