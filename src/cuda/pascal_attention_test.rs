use anyhow::Context;
use cudarc::driver::{PushKernelArg, sys};

use super::attention_reference::{DECODE_REL_L2_TOLERANCE, decode_f64, fp16_bits};
use super::quant_reference::{rel_l2, xs};
use super::{ATT_SPLITS, ATT_SPLITS_1, Gpu, cfg, load_pascal_module};

#[test]
#[ignore = "requires real SM 6.1 hardware and the RS03-A cubin cache"]
fn rs03_e_checks_fp16_kv_and_decode() -> anyhow::Result<()> {
    const HD: usize = 256;
    const NKV: usize = 2;
    const POSITIONS: usize = 1061;
    const STRIDE: usize = NKV * HD;
    const DECODE_DYNAMIC: u32 = (8 * HD * 4) as u32;
    const SCALE: f32 = 0.0625;
    const CANARY: u16 = 0x7e00;
    let (ctx, fns, cache_hit) = load_pascal_module(0)?;
    anyhow::ensure!(cache_hit, "RS03-E requires a cache hit on the RS03-A cubin");
    let stream = ctx.new_stream().context("create KV/decode CUDA stream")?;
    let limit = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?;
    for (name, dynamic) in [
        ("kv_store", 0), ("attn_decode_256", DECODE_DYNAMIC),
        ("attn_decode_gqa_256", DECODE_DYNAMIC), ("attn_merge", 0),
    ] {
        let fun = fns.get(name).with_context(|| format!("missing {name}"))?;
        let stat = fun.shared_size_bytes()?;
        let max_dynamic = fun.get_attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)?;
        anyhow::ensure!(stat + dynamic as i32 <= limit && dynamic as i32 <= max_dynamic,
            "{name}: {stat} B static + {dynamic} B dynamic (max dynamic {max_dynamic}, block limit {limit})");
        eprintln!("RS03-E: {name} shared memory: {stat} B static, {dynamic} B dynamic, {max_dynamic} B max dynamic");
    }
    let store = &fns["kv_store"];
    let merge = &fns["attn_merge"];
    let hd = HD as i32;
    let row_width = STRIDE as i32;
    let null = 0u64;
    let zero = 0i32;
    let nt = 1i32;

    for extreme in [false, true] {
        let count = POSITIONS * STRIDE;
        let mut k = xs(count);
        let mut v = xs(count + 5).split_off(5);
        // Round-to-nearest-even ties, negative zero and the minimum FP16 subnormal.
        k[1..5].copy_from_slice(&[1.00048828125, -1.00146484375, -0.0, 2f32.powi(-24)]);
        if extreme {
            for (p, value) in [(0, 4096.0), (1, -4096.0)] {
                for head in 0..NKV {
                    k[p * STRIDE + head * HD] = value;
                    v[p * STRIDE + head * HD] = if p == 0 { 64.0 } else { -64.0 };
                }
            }
            v[count - 2..].copy_from_slice(&[65504.0, -65504.0]);
        }
        let (mut kh, mut vh) = (fp16_bits(&k), fp16_bits(&v));
        kh.resize(count + STRIDE, CANARY);
        vh.resize(count + STRIDE, CANARY);
        let unwritten = vec![CANARY; count + STRIDE];
        let mut dk = stream.clone_htod(unwritten.as_slice())?;
        let mut dv = stream.clone_htod(unwritten.as_slice())?;
        for (start, end) in [(0usize, 17usize), (17, POSITIONS)] {
            let range = start * STRIDE..end * STRIDE;
            let dxk = stream.clone_htod(&k[range.clone()])?;
            let dxv = stream.clone_htod(&v[range.clone()])?;
            let start_pos = [start as i32];
            let dst = stream.clone_htod(&start_pos[..])?;
            let total = range.len() as i32;
            let mut launch = stream.launch_builder(store);
            launch.arg(&dxk).arg(&dxv).arg(&mut dk).arg(&mut dv)
                .arg(&row_width).arg(&total).arg(&dst).arg(&hd);
            // SAFETY: the sources cover total values and the destination range fits both caches.
            unsafe { launch.launch(Gpu::grid(range.len())) }.context("launch kv_store")?;
            stream.synchronize().context("synchronize kv_store")?;
        }
        for (what, device, want) in [("K", &dk, &kh), ("V", &dv, &vh)] {
            let got = stream.clone_dtoh(device)?;
            if let Some(index) = got.iter().zip(want).position(|(a, b)| a != b) {
                anyhow::bail!("kv_store {what} index {index}: got {:#06x}, expected {:#06x}", got[index], want[index]);
            }
        }
        eprintln!("RS03-E: kv_store {POSITIONS} positions bit-exact, trailing canary intact, extreme={extreme}");

        for (name, nh, group, splits, threshold) in [
            ("attn_decode_256", NKV, 1, ATT_SPLITS_1, i32::MAX),
            ("attn_decode_gqa_256", 16, 8, ATT_SPLITS, 0),
        ] {
            let decode = &fns[name];
            let (heads, kv_heads) = (nh as i32, NKV as i32);
            let parts_per_token = (nh * ATT_SPLITS * (HD + 2)) as i32;
            let mut q = xs(nh * HD + 3).split_off(3);
            if extreme {
                for (h, qh) in q.chunks_exact_mut(HD).enumerate() {
                    qh[0] = if h % 2 == 0 { -32.0 } else { 32.0 };
                }
            }
            let dq = stream.clone_htod(q.as_slice())?;
            let no_parts = vec![f32::NAN; parts_per_token as usize];
            let no_output = vec![f32::NAN; nh * HD];
            for n in [1usize, 17, 33, 529, POSITIONS] {
                let step = [(n - 1) as i32, 0];
                let dstep = stream.clone_htod(&step[..])?;
                let mut part = stream.clone_htod(no_parts.as_slice())?;
                let mut output = stream.clone_htod(no_output.as_slice())?;
                let mut launch = stream.launch_builder(decode);
                launch.arg(&dq).arg(&dk).arg(&dv).arg(&mut part).arg(&dstep)
                    .arg(&heads).arg(&kv_heads).arg(&hd).arg(&SCALE).arg(&threshold)
                    .arg(&parts_per_token).arg(&nt).arg(&null).arg(&zero).arg(&null).arg(&zero).arg(&null);
                // SAFETY: one token, cache prefix <= POSITIONS, one partial per head and split.
                unsafe { launch.launch(cfg(((nh / group) as u32, splits as u32), 256, DECODE_DYNAMIC)) }
                    .with_context(|| format!("launch {name} at prefix {n}"))?;

                let (ns, ns1) = (ATT_SPLITS as i32, ATT_SPLITS_1 as i32);
                let mut launch = stream.launch_builder(merge);
                launch.arg(&part).arg(&null).arg(&mut output).arg(&hd).arg(&ns)
                    .arg(&dstep).arg(&ns1).arg(&threshold).arg(&null).arg(&null);
                // SAFETY: the merge uses the same split layout, threshold and token count as decode.
                unsafe { launch.launch(cfg((nh as u32, 1), 256, 0)) }.context("launch attn_merge")?;
                stream.synchronize().with_context(|| format!("synchronize {name} and attn_merge at prefix {n}"))?;

                let per_split = n.div_ceil(splits).max(16);
                let partials = stream.clone_dtoh(&part)?;
                for (i, pp) in partials.chunks_exact(HD + 2).take(nh * splits).enumerate() {
                    let split = i % splits;
                    if split * per_split < n {
                        anyhow::ensure!(pp.iter().all(|x| x.is_finite()) && pp[HD + 1] > 0.0,
                            "{name} prefix {n} head {} split {split}: invalid active partial", i / splits);
                    } else {
                        anyhow::ensure!(pp[HD] == f32::NEG_INFINITY && pp[HD + 1] == 0.0 && pp[..HD].iter().all(|&x| x == 0.0),
                            "{name} prefix {n} head {} split {split}: invalid empty partial", i / splits);
                    }
                }

                let got = stream.clone_dtoh(&output)?;
                let want = decode_f64(&q, &kh[..n * STRIDE], &vh[..n * STRIDE], NKV, HD, SCALE);
                anyhow::ensure!(got.iter().chain(&want).all(|x| x.is_finite()), "{name} prefix {n}: non-finite attention output");
                let err = rel_l2(&got, &want);
                anyhow::ensure!(err <= DECODE_REL_L2_TOLERANCE,
                    "{name} prefix {n} extreme={extreme}: relative L2 error {err:.3e}");
                eprintln!("RS03-E: {name} + attn_merge prefix {n}, {splits} splits, extreme={extreme}, relative L2 error {err:.3e}");
            }
        }
    }
    Ok(())
}
