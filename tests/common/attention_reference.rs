pub(super) const DECODE_REL_L2_TOLERANCE: f32 = 1e-5;

pub(super) fn fp16_bits(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect()
}

/// One query over a causal prefix, with FP32 Q and the stored FP16 K/V bits.
/// Compute one stable softmax per head in f64, independently of GPU tiling and splits.
pub(super) fn decode_f64(q: &[f32], k: &[u16], v: &[u16], nkv: usize, hd: usize, scale: f32) -> Vec<f32> {
    let nh = q.len() / hd;
    let stride = nkv * hd;
    let positions = k.len() / stride;
    let f16 = |bits| f64::from(half::f16::from_bits(bits).to_f32());
    let mut out = Vec::with_capacity(q.len());
    for (h, qh) in q.chunks_exact(hd).enumerate() {
        let offset = (h / (nh / nkv)) * hd;
        let scores: Vec<f64> = (0..positions).map(|p| {
            qh.iter().zip(&k[p * stride + offset..][..hd])
                .map(|(&q, &k)| f64::from(q) * f16(k)).sum::<f64>() * f64::from(scale)
        }).collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let denom: f64 = weights.iter().sum();
        out.extend((0..hd).map(|d| {
            (weights.iter().enumerate().map(|(p, w)| w * f16(v[p * stride + offset + d]))
                .sum::<f64>() / denom) as f32
        }));
    }
    out
}
