use super::{GpuModel, LayerKind, Mixer, Model};
use anyhow::{Context, ensure};

pub(super) fn check_bonsai(m: &Model<'_>, ctx: usize, chunk: usize) -> anyhow::Result<()> {
    ensure!((4..=4096).contains(&ctx) && (4..=32.min(ctx)).contains(&chunk) && chunk.is_multiple_of(4),
        "experimental Bonsai CUDA requires context in 4..=4096 and a chunk divisible by 4 in 4..=min(32, context)");
    let c = &m.cfg;
    let g = m.w.g;
    ensure!(c.arch == "qwen35"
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
    Ok(())
}

/// FP16 K/V cache bytes required by the attention layers for `ctx` tokens.
pub(super) fn kv_bytes(m: &Model<'_>, ctx: usize) -> usize {
    let attn_layers = m.cfg.layers.iter().filter(|&&k| k == LayerKind::Attn).count();
    attn_layers * 2 * m.cfg.n_head_kv * m.cfg.head_dim * std::mem::size_of::<u16>() * ctx
}

/// Verify that free VRAM stays at or above `required_free` bytes.
pub(super) fn check_vram_budget(free: usize, total: usize, required_free: usize, ctx: usize, phase: &str) -> anyhow::Result<()> {
    ensure!(free >= required_free,
        "Pascal VRAM budget exceeded ({phase}, ctx {ctx}): {} MiB free < {} MiB required (total {} MiB)",
        free >> 20, required_free >> 20, total >> 20);
    Ok(())
}

/// Validate dense layer streaming configuration for Pascal.
pub(super) fn check_streaming(m: &Model<'_>, resident_layers: usize) -> anyhow::Result<()> {
    ensure!(resident_layers <= m.cfg.n_layer,
        "Pascal dense streaming: --pascal-resident-layers {resident_layers} exceeds model layer count {}",
        m.cfg.n_layer);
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
        assert!(check_bonsai(&model, 4097, 32).is_err());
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

    #[derive(Clone)]
    struct SyntheticOpts<'a> {
        arch: &'a str,
        name: &'a str,
        extra_note: Option<&'a str>,
        head_dim: u32,
        skip_tensor: Option<&'a str>,
        bad_shape_tensor: Option<&'a str>,
        bad_type_tensor: Option<&'a str>,
    }

    impl<'a> Default for SyntheticOpts<'a> {
        fn default() -> Self {
            Self {
                arch: "qwen35",
                name: "Ternary-Bonsai-2-2B",
                extra_note: None,
                head_dim: 256,
                skip_tensor: None,
                bad_shape_tensor: None,
                bad_type_tensor: None,
            }
        }
    }

    fn write_synthetic_bonsai_gguf(path: &std::path::Path, opts: &SyntheticOpts<'_>) -> anyhow::Result<()> {
        fn push_str(b: &mut Vec<u8>, s: &str) {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
            push_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(b, v);
        }
        fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
            push_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
            push_str(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_bool(b: &mut Vec<u8>, k: &str, v: bool) {
            push_str(b, k);
            b.extend_from_slice(&7u32.to_le_bytes());
            b.push(u8::from(v));
        }
        fn kv_arr_u32(b: &mut Vec<u8>, k: &str, vals: &[u32]) {
            push_str(b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals { b.extend_from_slice(&v.to_le_bytes()); }
        }
        fn kv_arr_i32(b: &mut Vec<u8>, k: &str, vals: &[i32]) {
            push_str(b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&5u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals { b.extend_from_slice(&v.to_le_bytes()); }
        }
        fn kv_arr_str(b: &mut Vec<u8>, k: &str, vals: &[&str]) {
            push_str(b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals { push_str(b, v); }
        }

        let mut tensors: Vec<(String, Vec<u64>, u32)> = Vec::new();
        let mut push_t = |name: String, dims: &[u64], ty: u32| {
            if opts.skip_tensor == Some(name.as_str()) { return; }
            let dims = if opts.bad_shape_tensor == Some(name.as_str()) { vec![1024] } else { dims.to_vec() };
            let ty = if opts.bad_type_tensor == Some(name.as_str()) { if ty == 0 { 42 } else { 0 } } else { ty };
            tensors.push((name, dims, ty));
        };
        push_t("token_embd.weight".into(), &[2048, 248320], 42);
        push_t("output_norm.weight".into(), &[2048], 0);
        let mut rotated = Vec::new();
        for il in 0..24 {
            for (name, dims) in [
                ("ffn_gate.weight", [2048u64, 6144]),
                ("ffn_up.weight", [2048, 6144]),
                ("ffn_down.weight", [6144, 2048]),
            ] {
                let full = format!("blk.{il}.{name}");
                rotated.push(full.clone());
                push_t(full, &dims, 42);
            }
            for name in ["attn_norm.weight", "post_attention_norm.weight"] {
                push_t(format!("blk.{il}.{name}"), &[2048], 0);
            }
            if il % 4 == 3 {
                for (name, out) in [
                    ("attn_q.weight", 4096u64), ("attn_k.weight", 512),
                    ("attn_v.weight", 512), ("attn_output.weight", 2048),
                ] {
                    let full = format!("blk.{il}.{name}");
                    rotated.push(full.clone());
                    push_t(full, &[2048, out], 42);
                }
                for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                    push_t(format!("blk.{il}.{name}"), &[256], 0);
                }
            } else {
                for (name, out) in [("attn_qkv.weight", 6144u64), ("attn_gate.weight", 2048), ("ssm_out.weight", 2048)] {
                    let full = format!("blk.{il}.{name}");
                    rotated.push(full.clone());
                    push_t(full, &[2048, out], 42);
                }
                for name in ["ssm_alpha.weight", "ssm_beta.weight"] {
                    push_t(format!("blk.{il}.{name}"), &[2048, 16], 0);
                }
                for name in ["ssm_a", "ssm_dt.bias"] {
                    push_t(format!("blk.{il}.{name}"), &[16], 0);
                }
                push_t(format!("blk.{il}.ssm_norm.weight"), &[128], 0);
                push_t(format!("blk.{il}.ssm_conv1d.weight"), &[4, 6144], 0);
            }
        }

        let arch = opts.arch;
        let rot_refs: Vec<&str> = rotated.iter().map(String::as_str).collect();
        let sign_vals = vec![1i32; 512 + 2048 + 4096 + 6144];
        let mut kvs = Vec::new();
        let mut nkv = 0u64;
        macro_rules! add_kv {
            ($f:ident, $k:expr, $v:expr) => {{ $f(&mut kvs, $k, $v); nkv += 1; }};
        }
        add_kv!(kv_str, "general.architecture", arch);
        add_kv!(kv_str, "general.name", opts.name);
        if let Some(note) = opts.extra_note {
            add_kv!(kv_str, "general.description", note);
        }
        add_kv!(kv_u32, &format!("{arch}.block_count"), 24);
        add_kv!(kv_u32, &format!("{arch}.embedding_length"), 2048);
        add_kv!(kv_u32, &format!("{arch}.feed_forward_length"), 6144);
        add_kv!(kv_u32, &format!("{arch}.attention.head_count"), 8);
        add_kv!(kv_u32, &format!("{arch}.attention.head_count_kv"), 2);
        add_kv!(kv_u32, &format!("{arch}.attention.key_length"), opts.head_dim);
        add_kv!(kv_u32, &format!("{arch}.rope.dimension_count"), 64);
        add_kv!(kv_f32, &format!("{arch}.rope.freq_base"), 10_000_000.0);
        add_kv!(kv_f32, &format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        add_kv!(kv_arr_u32, &format!("{arch}.rope.dimension_sections"), &[11, 11, 10, 0]);
        add_kv!(kv_u32, &format!("{arch}.ssm.group_count"), 16);
        add_kv!(kv_u32, &format!("{arch}.ssm.time_step_rank"), 16);
        add_kv!(kv_u32, &format!("{arch}.ssm.state_size"), 128);
        add_kv!(kv_u32, &format!("{arch}.ssm.inner_size"), 2048);
        add_kv!(kv_u32, &format!("{arch}.ssm.conv_kernel"), 4);
        add_kv!(kv_u32, "prism.hadamard.version", 2);
        add_kv!(kv_bool, "prism.hadamard.tied_output", true);
        add_kv!(kv_str, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
        add_kv!(kv_str, "prism.hadamard.axis", "input-last-dimension");
        add_kv!(kv_u32, "prism.hadamard.block_size", 512);
        add_kv!(kv_arr_str, "prism.hadamard.inverse_weight_names", &["token_embd.weight"]);
        add_kv!(kv_arr_str, "prism.hadamard.weight_names", &rot_refs);
        add_kv!(kv_str, "prism.hadamard.sign_mode", "explicit");
        add_kv!(kv_arr_u32, "prism.hadamard.sign_widths", &[512, 2048, 4096, 6144]);
        add_kv!(kv_arr_i32, "prism.hadamard.sign_values", &sign_vals);

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&nkv.to_le_bytes());
        buf.extend_from_slice(&kvs);
        for (name, dims, ty) in &tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims { buf.extend_from_slice(&d.to_le_bytes()); }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
        }
        let data_offset = buf.len().next_multiple_of(32);
        buf.resize(data_offset, 0);
        let mut f = std::fs::File::create(path)?;
        f.write_all(&buf)?;
        // Sparse backing so all 320 tensors fit within the mapped data region without writing 167 MB.
        f.set_len((data_offset + 2048 * 248320 / 256 * 84) as u64)?;
        Ok(())
    }

    #[test]
    fn rs06_a_allows_compatible_profile_with_other_name_and_size() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs06_a_ok_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("renamed-bonsai.gguf");
        let opts = SyntheticOpts {
            name: "Renamed-Custom-Bonsai",
            extra_note: Some("harmless metadata changing file size"),
            ..Default::default()
        };
        write_synthetic_bonsai_gguf(&path, &opts)?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let model = Model::load(&gguf)?;
        check_bonsai(&model, 256, 32)?;
        drop(model);
        drop(gguf);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn rs06_a_rejects_incompatible_arch_geometry_and_tensors() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs06_a_err_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let cases = [
            ("bad_arch.gguf", SyntheticOpts { arch: "qwen3", ..Default::default() }),
            ("bad_geom.gguf", SyntheticOpts { head_dim: 128, ..Default::default() }),
            ("missing_tensor.gguf", SyntheticOpts { skip_tensor: Some("blk.0.attn_norm.weight"), ..Default::default() }),
            ("bad_shape.gguf", SyntheticOpts { bad_shape_tensor: Some("blk.0.attn_norm.weight"), ..Default::default() }),
            ("bad_type.gguf", SyntheticOpts { bad_type_tensor: Some("blk.3.attn_q.weight"), ..Default::default() }),
        ];
        for (file, opts) in cases {
            let path = dir.join(file);
            write_synthetic_bonsai_gguf(&path, &opts)?;
            let gguf = crate::gguf::Gguf::open(&path)?;
            let model = Model::load(&gguf)?;
            assert!(check_bonsai(&model, 256, 32).is_err(), "{file} should be rejected");
        }
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn rs06_b_allows_ctx_512_to_4096_and_checks_vram_budget() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs06_b_ctx_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("bonsai-ctx.gguf");
        write_synthetic_bonsai_gguf(&path, &SyntheticOpts::default())?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let model = Model::load(&gguf)?;
        for ctx in [256usize, 512, 1024, 2048, 4096] {
            check_bonsai(&model, ctx, 32)?;
        }
        assert!(check_bonsai(&model, 0, 32).is_err());
        assert!(check_bonsai(&model, 3, 4).is_err());
        assert!(check_bonsai(&model, 4097, 32).is_err());
        assert_eq!(super::kv_bytes(&model, 256), 3 << 20);
        assert_eq!(super::kv_bytes(&model, 4096), 48 << 20);
        super::check_vram_budget(600 << 20, 2048 << 20, 256 << 20, 4096, "test")?;
        assert!(super::check_vram_budget(200 << 20, 2048 << 20, 256 << 20, 4096, "test").is_err());
        drop(model);
        drop(gguf);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn rs07_a_streaming_rejects_resident_layers_over_n_layer() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs07_a_cfg_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("bonsai-stream.gguf");
        write_synthetic_bonsai_gguf(&path, &SyntheticOpts::default())?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let model = Model::load(&gguf)?;
        for k in [0usize, 12, 18, 24] {
            super::check_streaming(&model, k)?;
        }
        assert!(super::check_streaming(&model, 25).is_err());
        drop(model);
        drop(gguf);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn rs07_a_pack_dense_stream_layout_alignment_and_bounds() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("rs07_a_pack_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("bonsai-pack.gguf");
        write_synthetic_bonsai_gguf(&path, &SyntheticOpts::default())?;
        let gguf = crate::gguf::Gguf::open(&path)?;
        let model = Model::load(&gguf)?;

        assert!(super::super::pack_dense_stream_layers(&model, 24).is_err());
        for (resident, expected_layers, expected_pass_bytes) in [(18usize, 6usize, 97_099_776usize), (12, 12, 196_328_448)] {
            let packed = super::super::pack_dense_stream_layers(&model, resident)?;
            assert_eq!(packed.resident_layers, resident);
            assert_eq!(packed.layers.len(), expected_layers);
            assert_eq!(packed.max_bytes, 16_892_928);
            assert_eq!(packed.layers.iter().map(Vec::len).sum::<usize>(), expected_pass_bytes);
            for (idx, layer_bytes) in packed.layers.iter().enumerate() {
                let il = resident + idx;
                let want_len = if il % 4 == 3 { 14_764_032 } else { 16_892_928 };
                assert_eq!(layer_bytes.len(), want_len, "layer {il} packed size");
                assert!(layer_bytes.len() <= packed.max_bytes);
                let mut prev_end = 0usize;
                for s in packed.specs.iter().filter(|s| s.il == il) {
                    assert_eq!(s.off % super::super::STREAM_ALIGN, 0, "blk.{il}.{} unaligned", s.name);
                    assert!(s.off >= prev_end, "blk.{il}.{} overlaps prior tensor", s.name);
                    let end = s.off.checked_add(s.len).expect("spec end overflow");
                    assert!(end <= layer_bytes.len() && end <= packed.max_bytes, "blk.{il}.{} out of bounds", s.name);
                    prev_end = end;
                }
            }
        }

        // Verify F16 -> F32 packing matches half::f16::to_f32 bit-for-bit and rejects truncated data.
        let vals = [1.0f32, -2.5, 0.25, 0.0];
        let raw_f16: Vec<u8> = vals.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
        let t_f16 = crate::weights::Tensor {
            data: &raw_f16, ty: crate::quant::GgmlType::F16, rows: 2, cols: 2, scale: 1.0,
        };
        let mut out = Vec::new();
        let (ty, len) = super::super::pack_tensor_bytes(&t_f16, &mut out)?;
        assert_eq!(ty, crate::quant::GgmlType::F32);
        assert_eq!(len, 16);
        let want_f32: Vec<u8> = vals.iter().flat_map(|&v| f16::from_f32(v).to_f32().to_le_bytes()).collect();
        assert_eq!(out, want_f32);
        let bad_f16 = crate::weights::Tensor {
            data: &raw_f16[..6], ty: crate::quant::GgmlType::F16, rows: 2, cols: 2, scale: 1.0,
        };
        assert!(super::super::pack_tensor_bytes(&bad_f16, &mut Vec::new()).is_err());

        drop(model);
        drop(gguf);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    #[ignore = "requires the exact RS05-A GGUF, SM 6.1, and the Lenovo CUDA environment"]
    fn rs07_a_dense_streaming_profiles() -> anyhow::Result<()> {
        let path = std::env::var("RS05_B_GGUF").context("set RS05_B_GGUF to the verified RS05-A model")?;
        let gguf = crate::gguf::Gguf::open(std::path::Path::new(&path))?;
        let model = Model::load(&gguf)?;
        let prompt: Vec<u32> = (33..=97).collect(); // 65 tokens = 32 + 32 + 1 (3 chunks)
        let turn1: Vec<u32> = (33..=64).collect();  // 32 tokens
        let mut turn2 = turn1[..24].to_vec();
        turn2.extend(70..=85);                      // 24 reused + 16 new = 40 tokens
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
        let rss_status = || -> String {
            std::fs::read_to_string("/proc/self/status").ok()
                .map(|s| s.lines().filter(|l| l.starts_with("VmRSS:") || l.starts_with("VmHWM:")).collect::<Vec<_>>().join(", "))
                .unwrap_or_default()
        };

        let mut baseline_used = 0usize;
        let mut prev_used = usize::MAX;
        let mut baseline_greedy_tokens = Vec::new();
        let mut baseline_greedy_logits = Vec::new();
        let mut baseline_split_logits = Vec::new();
        let mut baseline_turn1_logits = Vec::new();
        let mut baseline_turn2_logits = Vec::new();

        // Exact forward passes per profile:
        // prefill 65 (3) + greedy decode 16 (16) + replay (1) + reset split prefill 17 + 48 (1 + 2)
        // + cached turn1 keep=24 (1 + 1) + 2 decode (2) + cached turn2 reuse=24 keep=32 (1 + 1) = 29 passes.
        const EXPECTED_PASSES: u64 = 29;
        const STREAM_BUF_BYTES: usize = 16_892_928;

        for (label, resident, min_vram_saved, pass_bytes) in [
            ("baseline_24", 24usize, 0usize, 0u64),
            ("streaming_a_18_6", 18, 64 << 20, 97_099_776),
            ("streaming_b_12_12", 12, 150 << 20, 196_328_448),
        ] {
            let mut gpu = GpuModel::load_pascal_with_streaming(&model, 0, 256, 32, 256 << 20, Some(resident))?;
            gpu.gpu.sync()?;
            let (free, total) = gpu.gpu.mem_info()?;
            let used = total - free;
            eprintln!("{label}: loaded used {used} B, free {free} B, total {total} B | {}", rss_status());

            let t0 = Instant::now();
            let pf = gpu.prefill(&prompt)?;
            let pf_ms = t0.elapsed().as_secs_f64() * 1e3;
            gpu.save_state()?;

            let t1 = Instant::now();
            let mut greedy_tokens = Vec::with_capacity(16);
            let mut greedy_logits = vec![pf];
            for _ in 0..16 {
                let tok = argmax(greedy_logits.last().unwrap());
                greedy_tokens.push(tok);
                greedy_logits.push(gpu.step(tok)?);
            }
            let dec_ms = t1.elapsed().as_secs_f64() * 1e3;

            gpu.restore_state()?;
            let replay = gpu.step(greedy_tokens[0])?;
            compare(&format!("{label} restore/replay"), &replay, &greedy_logits[1], 1e-6, 1e-5)?;

            gpu.reset()?;
            gpu.prefill(&prompt[..17])?;
            let split_logits = gpu.prefill(&prompt[17..])?;
            compare(&format!("{label} split vs full prefill"), &split_logits, &greedy_logits[0], 1e-4, 0.002)?;

            gpu.reset()?;
            let (t1_logits, reused1) = gpu.prefill_cached(&turn1, 0, 24)?;
            assert_eq!(reused1, 0, "{label} turn1 reused");
            let mut t1_tok = argmax(&t1_logits);
            for _ in 0..2 {
                let l = gpu.step(t1_tok)?;
                t1_tok = argmax(&l);
            }
            let (t2_logits, reused2) = gpu.prefill_cached(&turn2, 0, 32)?;
            assert_eq!(reused2, 24, "{label} turn2 must reuse 24 cached tokens");

            eprintln!("{label}: prefill {:.3} ms, decode 16 tok {:.3} ms, stats {:?} | {}",
                pf_ms, dec_ms, gpu.stream_stats(), rss_status());

            if resident == 24 {
                assert!(gpu.stream_stats().is_none(), "baseline must not activate DenseStream");
                baseline_used = used;
                baseline_greedy_tokens = greedy_tokens;
                baseline_greedy_logits = greedy_logits;
                baseline_split_logits = split_logits;
                baseline_turn1_logits = t1_logits;
                baseline_turn2_logits = t2_logits;
            } else {
                assert!(used < prev_used, "{label}: VRAM used {used} did not decrease below {prev_used}");
                assert!(baseline_used.saturating_sub(used) >= min_vram_saved,
                    "{label}: VRAM saving {} B < expected minimum {min_vram_saved} B", baseline_used.saturating_sub(used));
                assert_eq!(greedy_tokens, baseline_greedy_tokens, "{label}: greedy token sequence mismatch");
                for (i, (got, base)) in greedy_logits.iter().zip(&baseline_greedy_logits).enumerate() {
                    compare(&format!("{label} greedy row {i} vs baseline"), got, base, 1e-6, 1e-5)?;
                }
                compare(&format!("{label} split prefill vs baseline"), &split_logits, &baseline_split_logits, 1e-6, 1e-5)?;
                compare(&format!("{label} turn1 cached vs baseline"), &t1_logits, &baseline_turn1_logits, 1e-6, 1e-5)?;
                compare(&format!("{label} turn2 cached vs baseline"), &t2_logits, &baseline_turn2_logits, 1e-6, 1e-5)?;

                let (res, total_layers, buf_bytes, htod_bytes, htod_transfers) =
                    gpu.stream_stats().context("expected active DenseStream stats")?;
                assert_eq!((res, total_layers, buf_bytes), (resident, 24, STREAM_BUF_BYTES));
                assert_eq!(htod_transfers, EXPECTED_PASSES * (24 - resident) as u64, "{label} H2D transfer count");
                assert_eq!(htod_bytes, EXPECTED_PASSES * pass_bytes, "{label} H2D byte volume");
            }
            prev_used = used;
        }
        Ok(())
    }
}
