use super::{GpuModel, LayerKind, Mixer, Model};
use anyhow::{Context, ensure};

pub(super) fn check_bonsai(m: &Model<'_>, ctx: usize, chunk: usize) -> anyhow::Result<()> {
    ensure!(ctx <= 256 && (4..=32.min(ctx)).contains(&chunk) && chunk.is_multiple_of(4),
        "experimental Bonsai CUDA requires context <=256 and a chunk divisible by 4 in 4..=min(32, context)");
    let c = &m.cfg;
    let g = m.w.g;
    ensure!(c.arch == "qwen35" && g.meta.get("general.name").and_then(|v| v.as_str()) == Some("Ternary-Bonsai-2-2B")
        && (c.n_layer, c.n_embd, c.n_ff, c.n_vocab) == (24, 2048, 6144, 248320)
        && (c.n_head, c.n_head_kv, c.head_dim, c.n_rot) == (8, 2, 256, 64)
        && c.rope_base == 10_000_000.0 && c.eps == 1e-6 && c.mrope_sections == Some([11, 11, 10, 0])
        && c.q_gate && !c.k_interleave
        && (c.ssm_n_group, c.ssm_dt_rank, c.ssm_d_state, c.ssm_dv(), c.ssm_conv) == (16, 16, 128, 128, 4)
        && c.ssm_d_inner == 2048
        && c.hadamard.as_ref().is_some_and(|h| h.dense && h.block == 512)
        && g.meta.get("prism.hadamard.version").and_then(|v| v.as_u64()) == Some(2)
        && g.meta.get("prism.hadamard.sign_mode").and_then(|v| v.as_str()) == Some("explicit"),
        "experimental Bonsai CUDA requires the RS05-A dense qwen35 Q2_0 profile");
    ensure!(!c.is_moe() && c.n_expert == 0 && c.hc_n == 0 && c.mhc_streams == 0 && c.n_embd_ple == 0
        && c.idx_top_k == 0 && !c.attn_sinks && c.n_swa == 0 && !c.swa.iter().any(|&s| s)
        && c.rope_layer.iter().all(|&r| r) && c.phys_layer.iter().copied().eq(0..24)
        && c.layers.iter().copied().eq((0..24).map(|i| if i % 4 == 3 { LayerKind::Attn } else { LayerKind::Delta }))
        && c.n_nextn == 0 && c.eagle3.is_none() && c.dflash.is_none() && m.draft_model.is_none() && m.loras.is_empty()
        && m.w.aux_g.is_none() && m.w.built.is_empty(),
        "experimental Bonsai CUDA requires the original layer schedule, with no adapters, attention extensions or draft");
    ensure!(!g.moe.prefill_cpu && g.moe.cpu_frac.is_none() && g.moe.host_share == 0
        && !g.moe.no_fused && !(0..24).any(crate::host_attn::on_host)
        && std::env::var_os("STRATA_SPEC_SNAP").is_none()
        && ["STRATA_KV_GROW_MOE", "STRATA_KV_WINDOW"].into_iter()
            .all(|key| !std::env::var_os(key).is_some_and(|v| v != "0")),
        "experimental Bonsai CUDA does not support CPU experts, host/growing/windowed KV or speculative snapshots");

    check_inventory(g)?;
    let (path, _) = g.file_of(&g.tensors["token_embd.weight"]);
    ensure!(std::fs::metadata(path)?.len() == 546_689_504,
        "experimental Bonsai CUDA requires the RS05-A GGUF size (546689504 bytes)");
    Ok(())
}

/// Validate the whole range before the first layer can write K/V or update recurrent state.
pub(super) fn check_kv(model: &GpuModel<'_>, tokens: usize) -> anyhow::Result<()> {
    let end = model.pos.checked_add(tokens).context("Pascal KV position overflow")?;
    ensure!(tokens > 0 && end <= model.ctx && model.kv_drop.get(model.cur).is_none_or(|&drop| drop == 0),
        "Pascal requires a nonempty, linear KV range within the context");
    let bytes = end * model.m.cfg.n_head_kv * model.m.cfg.head_dim * std::mem::size_of::<u16>();
    for layer in &model.layers {
        if let Mixer::Attn { kc, vc, .. } = &layer.mixer {
            ensure!(kc[model.cur].len() >= bytes && vc[model.cur].len() >= bytes,
                "Pascal KV allocation too small for positions {}..{end}", model.pos);
        }
    }
    Ok(())
}

fn check_inventory(g: &crate::gguf::Gguf) -> anyhow::Result<()> {
    ensure!(g.tensors.len() == 320, "experimental Bonsai CUDA requires exactly 320 tensors");
    let check = |name: &str, ty: u32, dims: &[u64]| -> anyhow::Result<()> {
        let t = g.tensors.get(name).with_context(|| format!("missing Bonsai tensor {name}"))?;
        ensure!(t.ty == ty && t.dims == dims && t.file == 0,
            "Bonsai tensor {name}: expected type {ty}, dimensions {dims:?}, file 0");
        Ok(())
    };
    check("token_embd.weight", 42, &[2048, 248320])?;
    check("output_norm.weight", 0, &[2048])?;
    for il in 0..24 {
        let layer = |name, ty, dims: &[u64]| check(&format!("blk.{il}.{name}"), ty, dims);
        for (name, dims) in [
            ("ffn_gate.weight", [2048, 6144]), ("ffn_up.weight", [2048, 6144]),
            ("ffn_down.weight", [6144, 2048]),
        ] { layer(name, 42, &dims)?; }
        for name in ["attn_norm.weight", "post_attention_norm.weight"] { layer(name, 0, &[2048])?; }
        if il % 4 == 3 {
            for (name, out) in [("attn_q.weight", 4096), ("attn_k.weight", 512),
                ("attn_v.weight", 512), ("attn_output.weight", 2048)] {
                layer(name, 42, &[2048, out])?;
            }
            for name in ["attn_q_norm.weight", "attn_k_norm.weight"] { layer(name, 0, &[256])?; }
        } else {
            for (name, out) in [("attn_qkv.weight", 6144), ("attn_gate.weight", 2048), ("ssm_out.weight", 2048)] {
                layer(name, 42, &[2048, out])?;
            }
            for name in ["ssm_alpha.weight", "ssm_beta.weight"] { layer(name, 0, &[2048, 16])?; }
            for name in ["ssm_a", "ssm_dt.bias"] { layer(name, 0, &[16])?; }
            layer("ssm_norm.weight", 0, &[128])?;
            layer("ssm_conv1d.weight", 0, &[4, 6144])?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{check_bonsai, Model};
    use super::super::{GpuModel, Mixer};
    use anyhow::{Context, ensure};
    use crate::backend::Backend;
    use crate::model::{LayerState, State};
    use half::f16;
    use std::io::Write;
    use std::time::Instant;

    fn compare(label: &str, got: &[f32], reference: &[f32], rel_limit: f64, abs_limit: f64) -> anyhow::Result<()> {
        ensure!(got.len() == reference.len() && !got.is_empty(), "{label}: mismatched lengths");
        let (mut sq, mut norm, mut abs) = (0.0, 0.0, 0.0_f64);
        for (&a, &b) in got.iter().zip(reference) {
            ensure!(a.is_finite() && b.is_finite(), "{label}: non-finite value");
            let (a, b) = (f64::from(a), f64::from(b));
            sq += (a - b).powi(2);
            norm += b * b;
            abs = abs.max((a - b).abs());
        }
        let rel = (sq / norm.max(1e-30)).sqrt();
        eprintln!("{label}: relative L2 {rel:.6e}, max abs {abs:.6e}");
        ensure!(rel <= rel_limit && abs <= abs_limit, "{label}: exceeds {rel_limit} relative L2 or {abs_limit} max abs");
        Ok(())
    }

    // Read the GGUF bytes directly so the reference doesn't share the engine's Q2_0 unpacker.
    fn q2_dot(row: &[u8], x: &[f32], round_weight: fn(f32) -> f32) -> f32 {
        row.chunks_exact(18).zip(x.chunks_exact(64)).map(|(block, x)| {
            let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
            x.iter().enumerate().map(|(i, &a)| {
                let code = (block[2 + i / 4] >> (2 * (i % 4))) & 3;
                f64::from(a) * f64::from(round_weight((f32::from(code) - 1.0) * d))
            }).sum::<f64>()
        }).sum::<f64>() as f32
    }

    fn check_q2(model: &Model<'_>, g: &dyn Backend) -> anyhow::Result<()> {
        let had = model.cfg.hadamard.as_ref().unwrap();
        for name in ["blk.0.attn_qkv.weight", "blk.0.ffn_down.weight"] {
            let tensor = model.w.get(name)?;
            let w = g.upload(&tensor)?;
            let n = tensor.cols;
            let input: Vec<f32> = (0..2 * n).map(|i| ((i * 17 % 251) as f32 - 125.0) / 125.0).collect();
            let mut rotated = input.clone();
            for row in rotated.chunks_exact_mut(n) { had.rotate(row); }
            let x = g.zeros::<f32>(2 * n)?;
            g.put(&input, &x, 0)?;
            let sign = g.zeros::<f32>(n)?;
            g.put(had.signs(n), &sign, 0)?;
            g.hadamard(x.addr(), 0, sign.addr(), 0, x.addr(), n, 512, 2)?;
            let device_rotated = g.get::<f32>(&x, 0, 2 * n)?;
            compare(name, &device_rotated, &rotated, 1e-6, 1e-5)?;
            let expected = |x: &[f32], round_weight: fn(f32) -> f32| -> Vec<f32> {
                x.chunks_exact(n).flat_map(|row|
                    tensor.data.chunks_exact(tensor.row_bytes()).map(move |w| q2_dot(w, row, round_weight)))
                    .collect()
            };
            let out = g.zeros::<f32>(2 * w.rows + 1)?;
            let sentinel = vec![f32::NAN; 2 * w.rows + 1];
            let xq = g.zeros::<u8>(n * 9 / 8)?;
            // Same Q8-per-32 operand rounding used by the existing RS03 GEMV reference.
            let quantized: Vec<f32> = device_rotated[..n].chunks_exact(32).flat_map(|block| {
                let max = block.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                let inv = if max == 0.0 { 0.0 } else { 127.0 / max };
                block.iter().map(move |v| (v * inv).round_ties_even() * (max / 127.0))
            }).collect();
            let gemv = expected(&quantized, |v| v);
            g.put(&sentinel, &out, 0)?;
            g.quant_xq(x.addr(), n, n, 1, xq.addr())?;
            g.gemvq(&w, x.addr(), n, xq.addr(), out.addr(), w.rows, 1)?;
            let got = g.get::<f32>(&out, 0, sentinel.len())?;
            compare(&format!("{name} DP4A GEMV"), &got[..w.rows], &gemv, 1e-4, 1e-4)?;
            ensure!(got[w.rows..].iter().all(|v| v.to_bits() == f32::NAN.to_bits()), "{name}: GEMV output overrun");

            let half = |v| f16::from_f32(v).to_f32();
            let rounded: Vec<f32> = device_rotated.into_iter().map(half).collect();
            let fma = expected(&rounded, half);
            g.put(&sentinel, &out, 0)?;
            g.gemm_dense(&w, 2, x.addr(), n, out.addr(), w.rows, 0)?;
            let got = g.get::<f32>(&out, 0, sentinel.len())?;
            compare(&format!("{name} FP32 FMA GEMM"), &got[..2 * w.rows], &fma, 1e-4, 1e-4)?;
            ensure!(got[2 * w.rows].to_bits() == f32::NAN.to_bits(), "{name}: GEMM output overrun");
        }
        Ok(())
    }

    fn check_recurrent(gpu: &GpuModel<'_>, state: &State, saved: bool) -> anyhow::Result<()> {
        ensure!(gpu.layers.len() == state.layers.len(), "CPU and CUDA layer counts differ");
        let mut copies = gpu.saved.iter();
        let phase = if saved { "prefill" } else { "decode" };
        for (il, (layer, reference)) in gpu.layers.iter().zip(&state.layers).enumerate() {
            match (&layer.mixer, reference) {
                (Mixer::Delta { conv, s, .. }, LayerState::Recurrent { conv: rc, s: rs }) => {
                    let (conv, state) = if saved {
                        let (conv, state) = copies.next().context("missing saved recurrent layer")?;
                        (conv, state)
                    } else { (&conv[0], &s[0]) };
                    compare(&format!("{phase} layer {il} conv FIFO"), &gpu.gpu.get::<f32>(conv, 0, rc.len())?, rc, 0.08, 0.8)?;
                    compare(&format!("{phase} layer {il} DeltaNet state"), &gpu.gpu.get::<f32>(state, 0, rs.len())?, rs, 0.10, 0.3)?;
                }
                (Mixer::Attn { .. }, LayerState::Attn { .. }) => {}
                _ => anyhow::bail!("CPU and CUDA disagree on layer {il}"),
            }
        }
        ensure!(!saved || copies.next().is_none(), "unexpected extra saved recurrent layers");
        Ok(())
    }

    #[test]
    #[ignore = "requires the exact RS05-A GGUF, SM 6.1, and the Lenovo CUDA environment"]
    fn rs05_b_bonsai_cuda() -> anyhow::Result<()> {
        let path = std::env::var("RS05_B_GGUF").context("set RS05_B_GGUF to the verified RS05-A model")?;
        let output = std::env::var("RS05_B_LOGITS").context("set RS05_B_LOGITS to a new output file")?;
        let gguf = crate::gguf::Gguf::open(std::path::Path::new(&path))?;
        let model = Model::load(&gguf)?;
        assert!(check_bonsai(&model, 257, 32).is_err());
        assert!(check_bonsai(&model, 256, 33).is_err());
        assert!(check_bonsai(&model, 256, 17).is_err());
        let mut gpu = GpuModel::load_pascal(&model, 0, 256, 32, 256 << 20)?;
        let memory = |gpu: &GpuModel<'_>, phase| -> anyhow::Result<()> {
            gpu.gpu.sync()?;
            let (free, total) = gpu.gpu.mem_info()?;
            eprintln!("{phase}: device used {} B, free {free} B, total {total} B", total - free);
            Ok(())
        };
        memory(&gpu, "loaded")?;
        let prompt: Vec<u32> = (33..=97).collect(); // 32 + 32 + 1, with a nonzero-prefix tail.
        let decode = [100, 101, 102, 103];
        let start = Instant::now();
        let prefill = gpu.prefill(&prompt)?;
        eprintln!("prefill 65 tokens: {:.3} ms", start.elapsed().as_secs_f64() * 1e3);
        memory(&gpu, "prefill")?;
        gpu.save_state()?;
        memory(&gpu, "saved recurrent state")?;

        let start = Instant::now();
        let mut logits = vec![prefill];
        for token in decode { logits.push(gpu.step(token)?); }
        eprintln!("decode 4 tokens: {:.3} ms", start.elapsed().as_secs_f64() * 1e3);
        memory(&gpu, "decode")?;

        let mut file = std::io::BufWriter::new(std::fs::File::create_new(output)?);
        for row in &logits {
            for &value in row { file.write_all(&value.to_le_bytes())?; }
        }
        file.flush()?;

        // The CPU implementation uses scalar FP32 projections and FP32 K/V. Expect drift from CUDA's
        // Q8 activations in decode and its FP16 K/V storage. The separate llama.cpp run matches FP16 K/V.
        let mut state = State::new(&model.cfg);
        for &token in &prompt[..prompt.len() - 1] { model.step(&mut state, token); }
        let reference = model.step(&mut state, prompt[prompt.len() - 1]);
        compare("prefill logits vs CPU", &logits[0], &reference, 0.05, 1.0)?;
        check_recurrent(&gpu, &state, true)?;
        for (i, token) in decode.into_iter().enumerate() {
            let reference = model.step(&mut state, token);
            compare(&format!("decode row {i} vs CPU"), &logits[i + 1], &reference, 0.05, 1.0)?;
        }
        check_recurrent(&gpu, &state, false)?;
        gpu.restore_state()?;
        compare("restore and replay first decode", &gpu.step(decode[0])?, &logits[1], 1e-6, 1e-5)?;

        gpu.reset()?;
        gpu.prefill(&prompt[..17])?;
        let split = gpu.prefill(&prompt[17..])?;
        compare("alternate prefill boundaries", &split, &logits[0], 1e-4, 0.002)?;
        compare("alternate boundaries then decode", &gpu.step(decode[0])?, &logits[1], 0.005, 0.1)?;
        check_q2(&model, &*gpu.gpu)?;

        Ok(())
    }
}
