//! Deterministic generator for the official MongrelKV `conformance/` suite.
//!
//! Usage:
//!   cargo run --bin mongrelkv_gen_conformance -- <output_dir>
//!
//! Every positive vector uses exact IEEE-754 dyadic values so Rust, Python/NumPy,
//! and C11/C++17 produce byte-identical wire outputs and dequantized FP32 digests.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use mongrelkv::{
    compute_combined_page_checksum, crc32_ieee, decode_mkkv, decode_mkkv_with_options,
    dequantize_hybrid_kv_to_f32, dequantize_mkkv_page_to_f32, encode_mkkv_v1, encode_mkkv_v2,
    encode_mkkv_v2_with_options, quantize_f32_to_f16_bytes, quantize_f32_to_q8_0_bytes,
    quantize_mkkv_layer_kv, quantize_mkkv_tensor, rebase_rope_keys_f32, sha256_bytes, sha256_hex,
    try_compute_prefix_cache_isolation_salt, BaseFingerprint, CascadeAttnLayer, CascadeHeader,
    CascadeKvType, CascadeMambaLayer, CascadeStatePage, HybridEnvelope, HybridFamily,
    HybridRecurrentQuant, KvQuantKind, MemoryPageManifest, MhspMultimodalExt, MkkvLayer, MkkvPage,
    MongrelKvScope, Qwen4GdnState, Qwen4Header, Qwen4IndexerState, Qwen4KvType, Qwen4LayerRow,
    Qwen4LayerState, Qwen4StatePage, Result, RopeStyle, BASE_FINGERPRINT_SCHEMA_V2,
    BOLT_GLOBAL_HEAD_DIM, BOLT_GLOBAL_ROPE_BASE, BOLT_GLOBAL_ROPE_DIM, BOLT_KV_HEADS,
    BOLT_LOCAL_HEAD_DIM, HYBRID_FINGERPRINT_BYTES, MHSP_INDEXER_RING_ENTRIES, MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_QSA, MHSP_MM_FLAG_HAS_CANVAS_MROPE, MHSP_MM_FLAG_HAS_MEDIA, MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN, MHSP_PRESENCE_INDEXER, MHSP_PRESENCE_KV, MKKV_HEADER_BYTES, MKKV_MAGIC,
    MKKV_QUANT_MIXED_V2, MKKV_VERSION_V2, MLA_B512_HEAD_DIM,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// Deterministic exact IEEE-754 dyadic float in `[-4.0, +3.9375]` (step `1/16`, zero libm drift).
fn dyadic_f32(index: usize, salt: usize) -> f32 {
    let x = ((index.wrapping_mul(37).wrapping_add(salt.wrapping_mul(131))) % 128) as i32 - 64;
    (x as f32) * 0.0625
}

fn dyadic_vec(len: usize, salt: usize) -> Vec<f32> {
    (0..len).map(|i| dyadic_f32(i, salt)).collect()
}

fn f32_slice_le_sha256(slices: &[&[f32]]) -> String {
    let mut h = Sha256::new();
    for sl in slices {
        for &v in *sl {
            h.update(v.to_le_bytes());
        }
    }
    let digest = h.finalize();
    mongrelkv::security::bytes_to_hex(&digest)
}

fn fp32_seed(seed: u8) -> [u8; HYBRID_FINGERPRINT_BYTES] {
    let mut out = [0u8; HYBRID_FINGERPRINT_BYTES];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = seed.wrapping_add(i as u8);
    }
    out
}

fn write_bytes(base: &Path, rel: &str, data: &[u8]) -> Result<()> {
    let full = base.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(full, data)?;
    Ok(())
}

fn build_mkkv_page(
    scope: MongrelKvScope,
    n_tokens: u32,
    is_mixed_v2: bool,
    page_quant: KvQuantKind,
    per_layer_quant: &[(u16, KvQuantKind)],
    seed_base: usize,
) -> Result<(MkkvPage, Vec<u8>)> {
    let mut layers = Vec::new();
    for (idx, &lid) in scope.layer_ids().iter().enumerate() {
        let is_global = MongrelKvScope::is_global_layer(lid);
        let head_dim = if is_global {
            BOLT_GLOBAL_HEAD_DIM
        } else {
            BOLT_LOCAL_HEAD_DIM
        };
        let eff_quant = if is_mixed_v2 {
            per_layer_quant
                .iter()
                .find(|&&(id, _)| id == lid)
                .map(|&(_, q)| q)
                .unwrap_or(page_quant)
        } else {
            page_quant
        };
        let n_el = (n_tokens as usize) * (BOLT_KV_HEADS as usize) * (head_dim as usize);
        let k_f32 = dyadic_vec(n_el, seed_base + idx * 2);
        let v_f32 = dyadic_vec(n_el, seed_base + idx * 2 + 1);
        let (k_data, k_scales_f16) = quantize_mkkv_tensor(&k_f32, eff_quant)?;
        let (v_data, v_scales_f16) = quantize_mkkv_tensor(&v_f32, eff_quant)?;
        layers.push(MkkvLayer {
            layer_id: lid,
            head_dim,
            is_global,
            quant: if is_mixed_v2 { Some(eff_quant) } else { None },
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        });
    }
    let page = MkkvPage {
        scope,
        quant: if is_mixed_v2 {
            KvQuantKind::Bf16
        } else {
            page_quant
        },
        group_size: if is_mixed_v2 {
            0
        } else {
            page_quant.group_size()
        },
        n_tokens,
        n_kv_heads: BOLT_KV_HEADS,
        is_mixed_v2,
        layers,
    };
    let wire = if is_mixed_v2 {
        encode_mkkv_v2(&page)?
    } else {
        encode_mkkv_v1(&page)?
    };
    // Verify round-trip decode immediately.
    let decoded = decode_mkkv(&wire)?;
    assert_eq!(decoded, page);
    Ok((page, wire))
}

fn build_qwen4_page(kv_type: Qwen4KvType, n_pos: u32, seed: usize) -> Result<Qwen4StatePage> {
    let header = Qwen4Header {
        hidden: 32,
        n_layers: 2,
        n_qsa: 1,
        n_gdn: 1,
        n_kv_heads: 2,
        head_dim: 64,
        idx_hd: 16,
        idx_kpool: 2,
        ple_index: 1,
        hc: 2,
        gdn_nk: 2,
        gdn_nv: 4,
        gdn_dk: 16,
        gdn_dv: 16,
        gdn_dconv: 4,
        ple_conv_k: 3,
        ple_ngram: 2,
        vocab: 1024,
        kv_type,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let kv_elems = (n_pos as usize) * (header.n_kv_heads as usize) * (header.head_dim as usize);
    let k_f32 = dyadic_vec(kv_elems, seed);
    let v_f32 = dyadic_vec(kv_elems, seed + 1);
    let (k_bytes, v_bytes) = match kv_type {
        Qwen4KvType::F16 => (
            quantize_f32_to_f16_bytes(&k_f32, "mhsp k")?,
            quantize_f32_to_f16_bytes(&v_f32, "mhsp v")?,
        ),
        Qwen4KvType::Q8_0 => (
            quantize_f32_to_q8_0_bytes(&k_f32, "mhsp k")?,
            quantize_f32_to_q8_0_bytes(&v_f32, "mhsp v")?,
        ),
    };
    let idx_hd = header.idx_hd as usize;
    let mut ring = vec![0.0f32; MHSP_INDEXER_RING_ENTRIES * idx_hd];
    let active_ring_entries = (n_pos as usize).min(MHSP_INDEXER_RING_ENTRIES);
    let active_vals = dyadic_vec(active_ring_entries * idx_hd, seed + 2);
    for m in 0..active_ring_entries {
        let pos = (n_pos as usize) - active_ring_entries + m;
        let slot = pos & (MHSP_INDEXER_RING_ENTRIES - 1);
        ring[slot * idx_hd..(slot + 1) * idx_hd]
            .copy_from_slice(&active_vals[m * idx_hd..(m + 1) * idx_hd]);
    }
    let pool_stride = 2u32;
    let n_pool = n_pos / pool_stride;
    let pooled_keys = dyadic_vec((n_pool as usize) * (header.idx_hd as usize), seed + 3);
    let conv_state = dyadic_vec(header.gdn_conv_elements()?, seed + 4);
    let gdn_state = dyadic_vec(header.gdn_state_elements()?, seed + 5);
    let ple_conv = dyadic_vec(header.ple_conv_elements()?, seed + 6);
    let tok_hist: Vec<i32> = (0..n_pos).map(|i| (100 + i * 7) as i32).collect();
    let tok_hist_le: Vec<u8> = tok_hist
        .iter()
        .flat_map(|&t| (t as u32).to_le_bytes())
        .collect();
    let prefix_token_sha256 = sha256_bytes(&tok_hist_le);
    let last_h_nextn = dyadic_vec(header.nextn_elements()?, seed + 7);

    let envelope = HybridEnvelope::new(
        HybridFamily::Qwen4,
        n_pos,
        64,
        fp32_seed(0x11),
        fp32_seed(0x22),
        fp32_seed(0x33),
        prefix_token_sha256,
    );
    let qsa_layer = Qwen4LayerState {
        row: Qwen4LayerRow {
            layer_id: 0,
            layer_type: MHSP_LAYER_TYPE_QSA,
            presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
            pool_stride,
            n_pool,
            reserved: 0,
        },
        k_bytes: Some(k_bytes),
        v_bytes: Some(v_bytes),
        indexer: Some(Qwen4IndexerState { ring, pooled_keys }),
        gdn: None,
    };
    let gdn_layer = Qwen4LayerState {
        row: Qwen4LayerRow {
            layer_id: 1,
            layer_type: MHSP_LAYER_TYPE_GDN,
            presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
            pool_stride: 1,
            n_pool: n_pos,
            reserved: 0,
        },
        k_bytes: None,
        v_bytes: None,
        indexer: None,
        gdn: Some(Qwen4GdnState {
            conv_state: Some(conv_state),
            state: Some(gdn_state),
        }),
    };
    Ok(Qwen4StatePage {
        envelope,
        header,
        multimodal: None,
        layers: vec![qsa_layer, gdn_layer],
        ple_conv,
        tok_hist,
        last_h_nextn,
    })
}

fn build_cascade_page(
    kv_type: CascadeKvType,
    n_pos: u32,
    rope_dim: u32,
    seed: usize,
) -> Result<CascadeStatePage> {
    let header = CascadeHeader {
        hidden: 32,
        n_mamba: 2,
        n_attn: 1,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        rope_dim,
        ssm_conv_kernel: 4,
        ssm_inner_size: 64,
        ssm_n_groups: 2,
        ssm_state_size: 16,
        ssm_n_heads: 4,
        ssm_head_dim: 16,
        kv_type,
        last_hidden_valid: 1,
        position_contract: if rope_dim == 0 {
            b"pure_nope".to_vec()
        } else {
            b"engine_post_rope".to_vec()
        },
        layer_pattern: b"MMA".to_vec(),
    };
    let conv_el = header.conv_elements()?;
    let ssm_el = header.ssm_elements()?;
    let mut mamba_layers = Vec::new();
    for i in 0..header.n_mamba as usize {
        mamba_layers.push(CascadeMambaLayer {
            conv_state: dyadic_vec(conv_el, seed + i * 2),
            ssm_state: dyadic_vec(ssm_el, seed + i * 2 + 1),
        });
    }
    let kv_elems = (n_pos as usize) * (header.n_kv_heads as usize) * (header.head_dim as usize);
    let k_f32 = dyadic_vec(kv_elems, seed + 10);
    let v_f32 = dyadic_vec(kv_elems, seed + 11);
    let (k_bytes, v_bytes) = match kv_type {
        CascadeKvType::F16 => (
            quantize_f32_to_f16_bytes(&k_f32, "chsp k")?,
            quantize_f32_to_f16_bytes(&v_f32, "chsp v")?,
        ),
        CascadeKvType::Q8_0 => (
            quantize_f32_to_q8_0_bytes(&k_f32, "chsp k")?,
            quantize_f32_to_q8_0_bytes(&v_f32, "chsp v")?,
        ),
    };
    let attn_layers = vec![CascadeAttnLayer { k_bytes, v_bytes }];
    let last_hidden = dyadic_vec(header.hidden as usize, seed + 12);
    let envelope = HybridEnvelope::new(
        HybridFamily::Cascade,
        n_pos,
        64,
        fp32_seed(0x55),
        fp32_seed(0x66),
        fp32_seed(0x77),
        fp32_seed(0x88),
    );
    Ok(CascadeStatePage {
        envelope,
        header,
        mamba_layers,
        attn_layers,
        last_hidden,
    })
}

fn generate_all(out_dir: &Path) -> Result<()> {
    fs::create_dir_all(out_dir)?;
    let mut positive_entries: Vec<Value> = Vec::new();

    // --- 1. MKKV v1 & v2 positive fixtures ---
    struct MkkvSpec<'a> {
        id: &'a str,
        version: u16,
        scope: MongrelKvScope,
        is_v2: bool,
        pquant: KvQuantKind,
        lquants: Vec<(u16, KvQuantKind)>,
        seed: usize,
    }

    let mkkv_specs = vec![
        MkkvSpec {
            id: "mkkv_v1_bf16",
            version: 1,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            is_v2: false,
            pquant: KvQuantKind::Bf16,
            lquants: vec![],
            seed: 1,
        },
        MkkvSpec {
            id: "mkkv_v1_int8_g32",
            version: 1,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            is_v2: false,
            pquant: KvQuantKind::Int8Group32,
            lquants: vec![],
            seed: 11,
        },
        MkkvSpec {
            id: "mkkv_v1_int4_g32",
            version: 1,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            is_v2: false,
            pquant: KvQuantKind::Int4Group32,
            lquants: vec![],
            seed: 21,
        },
        MkkvSpec {
            id: "mkkv_v2_mixed_l23q8_restq4",
            version: 2,
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            is_v2: true,
            pquant: KvQuantKind::Int4Group32,
            lquants: vec![
                (5, KvQuantKind::Int4Group32),
                (11, KvQuantKind::Int4Group32),
                (17, KvQuantKind::Int4Group32),
                (23, KvQuantKind::Int8Group32),
            ],
            seed: 31,
        },
        MkkvSpec {
            id: "mkkv_v1_fa_plus_22_int4",
            version: 1,
            scope: MongrelKvScope::FaPlus22,
            is_v2: false,
            pquant: KvQuantKind::Int4Group32,
            lquants: vec![],
            seed: 41,
        },
    ];

    let mut mkkv_v1_bf16_wire = Vec::new();
    let mut mkkv_v1_int8_wire = Vec::new();
    let mut mkkv_v1_int4_wire = Vec::new();
    let mut mkkv_v2_mixed_wire = Vec::new();
    let mut mkkv_v1_fa_plus_22_wire = Vec::new();

    for spec in &mkkv_specs {
        let MkkvSpec {
            id,
            version,
            scope,
            is_v2,
            pquant,
            lquants,
            seed,
        } = spec;
        let (page, wire) = build_mkkv_page(*scope, 4, *is_v2, *pquant, lquants, *seed)?;
        let rel = format!("positive/{id}.mkkv");
        write_bytes(out_dir, &rel, &wire)?;
        let (ks, vs) = dequantize_mkkv_page_to_f32(&page)?;
        let mut all_slices: Vec<&[f32]> = Vec::with_capacity(ks.len() * 2);
        for (k, v) in ks.iter().zip(vs.iter()) {
            all_slices.push(k.as_slice());
            all_slices.push(v.as_slice());
        }
        let deq_sha = f32_slice_le_sha256(&all_slices);
        let first8: Vec<f32> = ks[0].iter().take(8).copied().collect();
        let crc = crc32_ieee(&wire);
        let sha = sha256_hex(&wire);
        let layer_ids: Vec<u16> = page.layers.iter().map(|l| l.layer_id).collect();
        let layer_quants: Vec<&str> = page
            .layers
            .iter()
            .map(|l| l.effective_quant(page.quant).as_str())
            .collect();
        positive_entries.push(json!({
            "id": id,
            "format": "MKKV",
            "version": version,
            "path": rel,
            "byte_len": wire.len(),
            "crc32": crc,
            "crc32_hex": format!("{crc:08x}"),
            "sha256": sha,
            "scope": scope.as_str(),
            "quant": page.effective_quant_str(),
            "n_tokens": page.n_tokens,
            "n_kv_heads": page.n_kv_heads,
            "n_layers": page.layers.len(),
            "layer_ids": layer_ids,
            "layer_quants": layer_quants,
            "dequant_f32_le_sha256": deq_sha,
            "dequant_f32_first8": first8,
        }));
        match *id {
            "mkkv_v1_bf16" => mkkv_v1_bf16_wire = wire,
            "mkkv_v1_int8_g32" => mkkv_v1_int8_wire = wire,
            "mkkv_v1_int4_g32" => mkkv_v1_int4_wire = wire,
            "mkkv_v2_mixed_l23q8_restq4" => mkkv_v2_mixed_wire = wire,
            "mkkv_v1_fa_plus_22_int4" => mkkv_v1_fa_plus_22_wire = wire,
            _ => {}
        }
    }

    // --- 1b. MKKV v2 Hadamard-Rotated (FWHT) positive fixtures (V-FWHT & MLA-FWHT) ---
    struct FwhtSpec<'a> {
        id: &'a str,
        scope: MongrelKvScope,
        strict_bolt: bool,
        n_tokens: u32,
        n_kv_heads: u16,
        head_dim: u16,
        layer_specs: Vec<(u16, KvQuantKind)>,
        seed: usize,
    }
    let fwht_specs = vec![
        FwhtSpec {
            id: "mkkv_v2_fa_k8_v4_fwht",
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            strict_bolt: true,
            n_tokens: 4,
            n_kv_heads: BOLT_KV_HEADS,
            head_dim: BOLT_GLOBAL_HEAD_DIM,
            layer_specs: vec![
                (5, KvQuantKind::KInt8VInt4Group32Fwht),
                (11, KvQuantKind::KInt8VInt4Group32Fwht),
                (17, KvQuantKind::KInt8VInt4Group32Fwht),
                (23, KvQuantKind::Int8Group32),
            ],
            seed: 51,
        },
        FwhtSpec {
            id: "mkkv_v2_fa_k4_v4_fwht",
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            strict_bolt: true,
            n_tokens: 4,
            n_kv_heads: BOLT_KV_HEADS,
            head_dim: BOLT_GLOBAL_HEAD_DIM,
            layer_specs: vec![
                (5, KvQuantKind::KInt4VInt4Group32Fwht),
                (11, KvQuantKind::KInt4VInt4Group32Fwht),
                (17, KvQuantKind::KInt4VInt4Group32Fwht),
                (23, KvQuantKind::KInt4VInt4Group32Fwht),
            ],
            seed: 61,
        },
        FwhtSpec {
            id: "mkkv_v2_mla_d512_int4_fwht",
            scope: MongrelKvScope::GenericMla,
            strict_bolt: false,
            n_tokens: 4,
            n_kv_heads: 1,
            head_dim: 512,
            layer_specs: vec![
                (0, KvQuantKind::MlaInt4Group32Fwht),
                (1, KvQuantKind::MlaInt4Group32Fwht),
            ],
            seed: 71,
        },
        FwhtSpec {
            id: "mkkv_v2_mla_d576_int4_fwht_b512",
            scope: MongrelKvScope::GenericMla,
            strict_bolt: false,
            n_tokens: 4,
            n_kv_heads: 1,
            head_dim: MLA_B512_HEAD_DIM as u16,
            layer_specs: vec![
                (0, KvQuantKind::MlaInt4Group32FwhtB512),
                (1, KvQuantKind::MlaInt4Group32FwhtB512),
            ],
            seed: 81,
        },
    ];

    let mut mkkv_v2_mla_d512_fwht_wire = Vec::new();
    for spec in &fwht_specs {
        let is_mla = spec.scope.is_k_only_mla();
        let mut layers = Vec::with_capacity(spec.layer_specs.len());
        for (idx, &(lid, lq)) in spec.layer_specs.iter().enumerate() {
            let n_el =
                (spec.n_tokens as usize) * (spec.n_kv_heads as usize) * (spec.head_dim as usize);
            let k_f32 = dyadic_vec(n_el, spec.seed + idx * 2);
            let v_f32 = if is_mla {
                None
            } else {
                Some(dyadic_vec(n_el, spec.seed + idx * 2 + 1))
            };
            let (k_data, v_data, k_scales_f16, v_scales_f16) = quantize_mkkv_layer_kv(
                &k_f32,
                v_f32.as_deref(),
                spec.scope,
                lq,
                spec.n_tokens,
                spec.n_kv_heads,
                spec.head_dim,
            )?;
            layers.push(MkkvLayer {
                layer_id: lid,
                head_dim: spec.head_dim,
                is_global: true,
                quant: Some(lq),
                k_data,
                v_data,
                k_scales_f16,
                v_scales_f16,
            });
        }
        let page = MkkvPage {
            scope: spec.scope,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens: spec.n_tokens,
            n_kv_heads: spec.n_kv_heads,
            is_mixed_v2: true,
            layers,
        };
        let wire = encode_mkkv_v2_with_options(&page, spec.strict_bolt)?;
        let decoded = decode_mkkv_with_options(&wire, spec.strict_bolt)?;
        assert_eq!(decoded, page);

        // Verify decode -> re-quantize idempotence so Python's strict conformance check holds bit-exact!
        let (ks, vs) = dequantize_mkkv_page_to_f32(&page)?;
        let mut re_layers = Vec::with_capacity(page.layers.len());
        for (idx, l) in page.layers.iter().enumerate() {
            let lq = l.quant.expect("v2 quant");
            let v_opt = if is_mla {
                None
            } else {
                Some(vs[idx].as_slice())
            };
            let (kd, vd, ks_b, vs_b) = quantize_mkkv_layer_kv(
                &ks[idx],
                v_opt,
                spec.scope,
                lq,
                spec.n_tokens,
                spec.n_kv_heads,
                l.head_dim,
            )?;
            re_layers.push(MkkvLayer {
                layer_id: l.layer_id,
                head_dim: l.head_dim,
                is_global: l.is_global,
                quant: l.quant,
                k_data: kd,
                v_data: vd,
                k_scales_f16: ks_b,
                v_scales_f16: vs_b,
            });
        }
        let re_page = MkkvPage {
            layers: re_layers,
            ..page.clone()
        };
        let re_wire = encode_mkkv_v2_with_options(&re_page, spec.strict_bolt)?;
        assert_eq!(
            re_wire, wire,
            "FWHT positive fixture {} must be bit-exact idempotent on decode->reencode",
            spec.id
        );

        let rel = format!("positive/{}.mkkv", spec.id);
        write_bytes(out_dir, &rel, &wire)?;
        let mut all_slices: Vec<&[f32]> = Vec::with_capacity(ks.len() * 2);
        for (k, v) in ks.iter().zip(vs.iter()) {
            all_slices.push(k.as_slice());
            if !is_mla {
                all_slices.push(v.as_slice());
            }
        }
        let deq_sha = f32_slice_le_sha256(&all_slices);
        let first8: Vec<f32> = ks[0].iter().take(8).copied().collect();
        let crc = crc32_ieee(&wire);
        let sha = sha256_hex(&wire);
        let layer_ids: Vec<u16> = page.layers.iter().map(|l| l.layer_id).collect();
        let layer_quants: Vec<&str> = page
            .layers
            .iter()
            .map(|l| l.effective_quant(page.quant).as_str())
            .collect();
        positive_entries.push(json!({
            "id": spec.id,
            "format": "MKKV",
            "version": 2,
            "path": rel,
            "byte_len": wire.len(),
            "crc32": crc,
            "crc32_hex": format!("{crc:08x}"),
            "sha256": sha,
            "scope": spec.scope.as_str(),
            "strict_bolt_geometry": spec.strict_bolt,
            "quant": page.effective_quant_str(),
            "n_tokens": page.n_tokens,
            "n_kv_heads": page.n_kv_heads,
            "n_layers": page.layers.len(),
            "layer_ids": layer_ids,
            "layer_quants": layer_quants,
            "dequant_f32_le_sha256": deq_sha,
            "dequant_f32_first8": first8,
        }));
        if spec.id == "mkkv_v2_mla_d512_int4_fwht" {
            mkkv_v2_mla_d512_fwht_wire = wire;
        }
    }

    // --- 2. MHSP v1, v2 & v3 positive fixtures ---
    let mhsp_f16_src = build_qwen4_page(Qwen4KvType::F16, 4, 100)?;
    let mhsp_q8_src = build_qwen4_page(Qwen4KvType::Q8_0, 4, 120)?;
    let mut mhsp_v3_fp32_src = mhsp_f16_src.clone();
    mhsp_v3_fp32_src.multimodal = Some(MhspMultimodalExt {
        mrope_delta: -2,
        mrope_sec: [11, 11, 10],
        mm_flags: MHSP_MM_FLAG_HAS_MEDIA | MHSP_MM_FLAG_HAS_CANVAS_MROPE,
        next_image_idx: 1,
        media_digest: fp32_seed(0x44),
    });
    let mut mhsp_v3_int8_src = mhsp_q8_src.clone();
    mhsp_v3_int8_src.multimodal = Some(MhspMultimodalExt {
        mrope_delta: -2,
        mrope_sec: [11, 11, 10],
        mm_flags: MHSP_MM_FLAG_HAS_MEDIA | MHSP_MM_FLAG_HAS_CANVAS_MROPE,
        next_image_idx: 2,
        media_digest: fp32_seed(0x45),
    });
    let mut mhsp_v3_bf16_src = mhsp_f16_src.clone();
    mhsp_v3_bf16_src.multimodal = Some(MhspMultimodalExt {
        mrope_delta: 0,
        mrope_sec: [0, 0, 0],
        mm_flags: MHSP_MM_FLAG_HAS_MEDIA,
        next_image_idx: 1,
        media_digest: fp32_seed(0x46),
    });
    let mhsp_cases: Vec<(&str, &Qwen4StatePage, HybridRecurrentQuant)> = vec![
        ("mhsp_v1", &mhsp_f16_src, HybridRecurrentQuant::Fp32),
        (
            "mhsp_v2_int8_g32",
            &mhsp_q8_src,
            HybridRecurrentQuant::Int8Group32,
        ),
        ("mhsp_v2_bf16", &mhsp_f16_src, HybridRecurrentQuant::Bf16),
        (
            "mhsp_v3_mm_fp32",
            &mhsp_v3_fp32_src,
            HybridRecurrentQuant::Fp32,
        ),
        (
            "mhsp_v3_mm_int8_g32",
            &mhsp_v3_int8_src,
            HybridRecurrentQuant::Int8Group32,
        ),
        (
            "mhsp_v3_mm_bf16",
            &mhsp_v3_bf16_src,
            HybridRecurrentQuant::Bf16,
        ),
    ];
    let mut mhsp_v1_wire = Vec::new();
    let mut mhsp_v2_int8_wire = Vec::new();
    let mut mhsp_v3_fp32_wire = Vec::new();
    let mut mhsp_v3_bf16_wire = Vec::new();
    let mhsp_q8_v1_len = mhsp_q8_src
        .encode_with_quant(HybridRecurrentQuant::Fp32)?
        .len();
    let mut mhsp_v2_len = 0usize;

    for (id, src, rquant) in mhsp_cases {
        let wire = src.encode_with_quant(rquant)?;
        let decoded = Qwen4StatePage::decode(&wire)?;
        let rel = format!("positive/{id}.mhsp");
        write_bytes(out_dir, &rel, &wire)?;
        let gdn_states: Vec<&[f32]> = decoded
            .layers
            .iter()
            .filter_map(|l| l.gdn.as_ref().and_then(|g| g.state.as_deref()))
            .collect();
        let state_sha = f32_slice_le_sha256(&gdn_states);
        let mut kv_vecs: Vec<Vec<f32>> = Vec::new();
        for l in &decoded.layers {
            if let (Some(k), Some(v)) = (&l.k_bytes, &l.v_bytes) {
                kv_vecs.push(dequantize_hybrid_kv_to_f32(
                    k,
                    decoded.header.kv_type.is_q8_0(),
                    decoded.envelope.n_pos,
                    decoded.header.n_kv_heads,
                    decoded.header.head_dim,
                    "mhsp k",
                )?);
                kv_vecs.push(dequantize_hybrid_kv_to_f32(
                    v,
                    decoded.header.kv_type.is_q8_0(),
                    decoded.envelope.n_pos,
                    decoded.header.n_kv_heads,
                    decoded.header.head_dim,
                    "mhsp v",
                )?);
            }
        }
        let kv_slices: Vec<&[f32]> = kv_vecs.iter().map(|v| v.as_slice()).collect();
        let kv_sha = f32_slice_le_sha256(&kv_slices);
        let ple_sha = f32_slice_le_sha256(&[decoded.ple_conv.as_slice()]);
        let crc = crc32_ieee(&wire);
        let sha = sha256_hex(&wire);
        let mut entry = json!({
            "id": id,
            "format": "MHSP",
            "version": decoded.envelope.version,
            "path": rel,
            "byte_len": wire.len(),
            "crc32": crc,
            "crc32_hex": format!("{crc:08x}"),
            "sha256": sha,
            "recurrent_quant": rquant.as_str(),
            "kv_type": decoded.header.kv_type.as_str(),
            "n_pos": decoded.envelope.n_pos,
            "tmax": decoded.envelope.tmax,
            "n_layers": decoded.header.n_layers,
            "n_qsa": decoded.header.n_qsa,
            "n_gdn": decoded.header.n_gdn,
            "decoded_state_f32_le_sha256": state_sha,
            "decoded_kv_f32_le_sha256": kv_sha,
            "ple_conv_f32_le_sha256": ple_sha,
        });
        if let Some(ext) = decoded.multimodal {
            let obj = entry.as_object_mut().expect("object");
            obj.insert("header_bytes".into(), json!(decoded.envelope.header_bytes));
            obj.insert("mm_flags".into(), json!(ext.mm_flags));
            obj.insert("mrope_delta".into(), json!(ext.mrope_delta));
            obj.insert("mrope_sec".into(), json!(ext.mrope_sec));
            obj.insert("next_image_idx".into(), json!(ext.next_image_idx));
            obj.insert(
                "media_digest".into(),
                json!(mongrelkv::security::bytes_to_hex(&ext.media_digest)),
            );
        }
        positive_entries.push(entry);
        if id == "mhsp_v1" {
            mhsp_v1_wire = wire;
        } else if id == "mhsp_v2_int8_g32" {
            mhsp_v2_len = wire.len();
            mhsp_v2_int8_wire = wire;
        } else if id == "mhsp_v3_mm_fp32" {
            mhsp_v3_fp32_wire = wire;
        } else if id == "mhsp_v3_mm_bf16" {
            mhsp_v3_bf16_wire = wire;
        }
    }

    // --- 3. CHSP v1 & v2 positive fixtures (pure-NoPE rope_dim=0!) ---
    let chsp_f16_src = build_cascade_page(CascadeKvType::F16, 4, 0, 200)?;
    let chsp_q8_src = build_cascade_page(CascadeKvType::Q8_0, 4, 0, 220)?;
    let chsp_cases: Vec<(&str, &CascadeStatePage, HybridRecurrentQuant)> = vec![
        ("chsp_v1", &chsp_f16_src, HybridRecurrentQuant::Fp32),
        (
            "chsp_v2_int8_g32",
            &chsp_q8_src,
            HybridRecurrentQuant::Int8Group32,
        ),
        ("chsp_v2_bf16", &chsp_f16_src, HybridRecurrentQuant::Bf16),
    ];
    let mut chsp_v1_wire = Vec::new();
    let mut chsp_v2_int8_wire = Vec::new();
    let chsp_q8_v1_len = chsp_q8_src
        .encode_with_quant(HybridRecurrentQuant::Fp32)?
        .len();
    let mut chsp_v2_len = 0usize;

    for (id, src, rquant) in chsp_cases {
        let wire = src.encode_with_quant(rquant)?;
        let decoded = CascadeStatePage::decode(&wire)?;
        let rel = format!("positive/{id}.chsp");
        write_bytes(out_dir, &rel, &wire)?;
        let ssm_slices: Vec<&[f32]> = decoded
            .mamba_layers
            .iter()
            .map(|l| l.ssm_state.as_slice())
            .collect();
        let ssm_sha = f32_slice_le_sha256(&ssm_slices);
        let mut kv_vecs: Vec<Vec<f32>> = Vec::new();
        for l in &decoded.attn_layers {
            kv_vecs.push(dequantize_hybrid_kv_to_f32(
                &l.k_bytes,
                decoded.header.kv_type.is_q8_0(),
                decoded.envelope.n_pos,
                decoded.header.n_kv_heads,
                decoded.header.head_dim,
                "chsp k",
            )?);
            kv_vecs.push(dequantize_hybrid_kv_to_f32(
                &l.v_bytes,
                decoded.header.kv_type.is_q8_0(),
                decoded.envelope.n_pos,
                decoded.header.n_kv_heads,
                decoded.header.head_dim,
                "chsp v",
            )?);
        }
        let kv_slices: Vec<&[f32]> = kv_vecs.iter().map(|v| v.as_slice()).collect();
        let kv_sha = f32_slice_le_sha256(&kv_slices);
        let lh_sha = f32_slice_le_sha256(&[decoded.last_hidden.as_slice()]);
        let crc = crc32_ieee(&wire);
        let sha = sha256_hex(&wire);
        positive_entries.push(json!({
            "id": id,
            "format": "CHSP",
            "version": decoded.envelope.version,
            "path": rel,
            "byte_len": wire.len(),
            "crc32": crc,
            "crc32_hex": format!("{crc:08x}"),
            "sha256": sha,
            "recurrent_quant": rquant.as_str(),
            "kv_type": decoded.header.kv_type.as_str(),
            "n_pos": decoded.envelope.n_pos,
            "tmax": decoded.envelope.tmax,
            "n_mamba": decoded.header.n_mamba,
            "n_attn": decoded.header.n_attn,
            "rope_dim": decoded.header.rope_dim,
            "decoded_ssm_f32_le_sha256": ssm_sha,
            "decoded_kv_f32_le_sha256": kv_sha,
            "last_hidden_f32_le_sha256": lh_sha,
        }));
        if id == "chsp_v1" {
            chsp_v1_wire = wire;
        } else if id == "chsp_v2_int8_g32" {
            chsp_v2_len = wire.len();
            chsp_v2_int8_wire = wire;
        }
    }

    // --- 4. Security / Manifest / HMAC golden fixtures ---
    // 4a. Frozen Mindfall Rust HMAC-SHA256 golden manifest (verified byte-exact against Mindfall).
    let mut rust_golden_manifest = MemoryPageManifest {
        memory_id: 42,
        revision_id: 1,
        parent_id: None,
        lineage_id: 7,
        principal_scope: (100, 200),
        policy_generation: 3,
        transaction_generation: 9,
        valid_from_ts: 1_700_000_000,
        valid_to_ts: 1_800_000_000,
        content_hash: "a".repeat(64),
        source_byte_ranges: vec![(0, 12)],
        tokenizer_fingerprint: "bolt-tok-v1".into(),
        token_ids: vec![1, 2, 3, 4],
        byte_token_map: vec![(0, 0), (3, 1)],
        embedder_fingerprint: "none".into(),
        representation_kind: "mongrel_kv".into(),
        model_fingerprint: "bolt-e4b-v1".into(),
        adapter_fingerprint: None,
        layer_set: vec![5, 11, 17, 23],
        shape: vec![4, 4, 2],
        dtype: "mixed_v2".into(),
        quantization: "mixed_v2".into(),
        position_contract: "rope_delta".into(),
        payload_reference: "doc1.mkkv".into(),
        checksum: "b".repeat(64),
        ..Default::default()
    };
    let golden_hmac_key = b"mindfall-hmac-golden-key";
    rust_golden_manifest.sign_hmac(golden_hmac_key)?;
    let golden_hmac = rust_golden_manifest
        .manifest_hmac_hex
        .clone()
        .expect("signed");
    assert_eq!(
        golden_hmac,
        "4490e62d1234e7f69ac29ee90d171dcf352c6a9051b7de3ba25ccf621174f5d2"
    );
    write_bytes(
        out_dir,
        "security/golden_manifest.json",
        &serde_json::to_vec(&rust_golden_manifest)?,
    )?;
    write_bytes(
        out_dir,
        "security/golden_manifest_pretty.json",
        format!("{}\n", serde_json::to_string_pretty(&rust_golden_manifest)?).as_bytes(),
    )?;

    // 4a-neg. Adversarial manifest JSONs (unbound HMAC, unknown unsigned field, duplicate key)
    let mut unbound_manifest = rust_golden_manifest.clone();
    unbound_manifest.content_hash = String::new();
    unbound_manifest.checksum = String::new();
    unbound_manifest.sign_hmac(bundle_hmac_key_const())?;
    write_bytes(
        out_dir,
        "security/unbound_hmac_manifest.json",
        &serde_json::to_vec(&unbound_manifest)?,
    )?;
    let mut unknown_field_val = serde_json::to_value(&rust_golden_manifest)?;
    unknown_field_val["vo_basis_sha256"] = json!("e".repeat(64));
    write_bytes(
        out_dir,
        "security/unknown_field_manifest.json",
        &serde_json::to_vec(&unknown_field_val)?,
    )?;
    let dup_key_json = format!(
        "{{\"memory_id\":42,\"memory_id\":99,\"checksum\":\"{}\",\"manifest_hmac_hex\":\"{}\"}}",
        "b".repeat(64),
        golden_hmac
    );
    write_bytes(
        out_dir,
        "security/duplicate_key_manifest.json",
        dup_key_json.as_bytes(),
    )?;

    // 4b. Complete bound security bundle (page + .raw + manifest + base_fingerprint).
    let bundle_raw = b"MongrelKV conformance bound memory document payload.\n";
    let bundle_sys_prompt = b"You are a concise, faithful assistant answering from memory.";
    let bundle_sys_sha = sha256_hex(bundle_sys_prompt);
    let bundle_vo_sha = sha256_hex(b"conformance-bolt-e4b-vo-basis-v2");
    let bundle_bfp = BaseFingerprint {
        schema: Some(BASE_FINGERPRINT_SCHEMA_V2.into()),
        base_model_name_or_path: Some("bolt-e4b-conformance".into()),
        vo_basis_sha256: Some(bundle_vo_sha.clone()),
        is_oscar_rv_folded: Some(true),
        rotation_kind: Some("oscar_rv".into()),
        rotation_layers: Some(vec![5, 11, 17, 23]),
        rotation_sha256: Some(sha256_hex(b"conformance-oscar-rv")),
    };
    let bundle_combined = compute_combined_page_checksum(bundle_raw, Some(&mkkv_v2_mixed_wire));
    let bundle_raw_sha = sha256_hex(bundle_raw);
    let bundle_page_sha = sha256_hex(&mkkv_v2_mixed_wire);
    let bundle_page_crc = crc32_ieee(&mkkv_v2_mixed_wire);
    let mut bundle_manifest = MemoryPageManifest {
        memory_id: 101,
        revision_id: 101,
        parent_id: None,
        lineage_id: 10,
        principal_scope: (1, 1),
        policy_generation: 1,
        transaction_generation: 1,
        valid_from_ts: 1_700_000_000,
        valid_to_ts: 1_900_000_000,
        content_hash: bundle_raw_sha.clone(),
        source_byte_ranges: vec![(0, bundle_raw.len())],
        tokenizer_fingerprint: "bolt-e4b-tok-conformance".into(),
        token_ids: vec![10, 20, 30, 40],
        byte_token_map: vec![(0, 0), (10, 1), (20, 2), (30, 3)],
        embedder_fingerprint: "none".into(),
        representation_kind: "mongrel_kv".into(),
        model_fingerprint: "bolt-e4b-model-conformance".into(),
        adapter_fingerprint: Some("bolt-e4b-adapter-conformance".into()),
        layer_set: vec![5, 11, 17, 23],
        shape: vec![4, 4, 2],
        dtype: "mixed_v2".into(),
        quantization: "mixed_v2".into(),
        position_contract: "rope_delta".into(),
        payload_reference: "bound_page.mkkv".into(),
        checksum: bundle_combined.clone(),
        enable_thinking: Some(false),
        system_prompt_sha256: Some(bundle_sys_sha.clone()),
        captured_token_origin: Some(0),
        base_fingerprint: Some(bundle_bfp.clone()),
        ..Default::default()
    };
    let bundle_hmac_key = bundle_hmac_key_const();
    bundle_manifest.sign_hmac(bundle_hmac_key)?;
    let bundle_hmac = bundle_manifest.manifest_hmac_hex.clone().expect("signed");

    write_bytes(out_dir, "security/bound_page.mkkv", &mkkv_v2_mixed_wire)?;
    write_bytes(out_dir, "security/bound_page.raw", bundle_raw)?;
    write_bytes(
        out_dir,
        "security/bound_page.manifest.json",
        &serde_json::to_vec(&bundle_manifest)?,
    )?;
    write_bytes(
        out_dir,
        "security/mindfall_base_fingerprint.json",
        &serde_json::to_vec_pretty(&bundle_bfp)?,
    )?;

    // --- 5. RoPE rebase reference fixtures ---
    let mut rope_entries: Vec<Value> = Vec::new();
    let rope_specs = vec![
        (
            "gemma4_proportional_hd512_rd128_d64",
            RopeStyle::Gemma4Proportional,
            BOLT_GLOBAL_HEAD_DIM as usize,
            BOLT_GLOBAL_ROPE_DIM,
            BOLT_GLOBAL_ROPE_BASE,
            64i128,
            vec![[64usize, 256usize], [320usize, 512usize]],
            300usize,
        ),
        (
            "neox_hd64_rd32_d16",
            RopeStyle::NeoX,
            64usize,
            32usize,
            10_000.0,
            16i128,
            vec![[32usize, 64usize]],
            310usize,
        ),
        (
            "norm_hd64_rd32_dneg8",
            RopeStyle::Norm,
            64usize,
            32usize,
            10_000.0,
            -8i128,
            vec![[32usize, 64usize]],
            320usize,
        ),
    ];
    for (id, style, hd, rd, base, delta, unrot_ranges, seed) in rope_specs {
        let inp = dyadic_vec(hd * 2, seed); // 2 key vectors (e.g. 2 KV heads)
        let out = rebase_rope_keys_f32(&inp, hd, delta, rd, base, style, 1.0, None, false, 0.0)?;
        let inp_bytes: Vec<u8> = inp.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out_bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        let in_rel = format!("rope/{id}_in.f32");
        let out_rel = format!("rope/{id}_out.f32");
        write_bytes(out_dir, &in_rel, &inp_bytes)?;
        write_bytes(out_dir, &out_rel, &out_bytes)?;
        rope_entries.push(json!({
            "id": id,
            "style": style.as_str(),
            "head_dim": hd,
            "rope_dim": rd,
            "rope_base": base,
            "delta_pos": delta,
            "freq_scale": 1.0,
            "n_vectors": 2,
            "input_f32_path": in_rel,
            "expected_f32_path": out_rel,
            "input_sha256": sha256_hex(&inp_bytes),
            "expected_sha256": sha256_hex(&out_bytes),
            "max_abs_tol": 1e-6,
            "unrotated_exact_ranges": unrot_ranges,
        }));
    }

    // --- 6. Adversarial negative fixtures (all MUST fail closed!) ---
    let mut neg_entries: Vec<Value> = Vec::new();
    let mut add_neg = |id: &str,
                       format: &str,
                       ext: &str,
                       expected_err: &str,
                       desc: &str,
                       bytes: &[u8]|
     -> Result<()> {
        let rel = format!("negative/{id}.{ext}");
        write_bytes(out_dir, &rel, bytes)?;
        neg_entries.push(json!({
            "id": id,
            "format": format,
            "path": rel,
            "byte_len": bytes.len(),
            "expected_error": expected_err,
            "description": desc,
        }));
        Ok(())
    };

    // 6.1 Bad magic
    add_neg(
        "bad_magic",
        "ANY",
        "bin",
        "bad_magic",
        "Unknown 4-byte wire magic 'NOPE'",
        b"NOPE\x01\x00\x04\x00\x00\x00\x02\x00\x04\x00\x00\x00\x04\x00\x00\x00",
    )?;

    // 6.2 MKKV bad version
    let mut b = mkkv_v1_bf16_wire.clone();
    b[4..6].copy_from_slice(&99u16.to_le_bytes());
    add_neg(
        "mkkv_bad_version",
        "MKKV",
        "mkkv",
        "bad_version",
        "Unsupported MKKV version 99",
        &b,
    )?;

    // 6.3 MKKV truncated header
    add_neg(
        "mkkv_truncated_header",
        "MKKV",
        "mkkv",
        "truncated",
        "Truncated 12-byte MKKV header",
        &mkkv_v1_bf16_wire[..12],
    )?;

    // 6.4 MKKV truncated payload
    add_neg(
        "mkkv_truncated_payload",
        "MKKV",
        "mkkv",
        "truncated",
        "Valid MKKV header with truncated layer payload",
        &mkkv_v1_bf16_wire[..mkkv_v1_bf16_wire.len() - 17],
    )?;

    // 6.5 MKKV trailing bytes
    let mut b = mkkv_v1_bf16_wire.clone();
    b.push(0xAA);
    add_neg(
        "mkkv_trailing_bytes",
        "MKKV",
        "mkkv",
        "trailing_bytes",
        "Valid MKKV page with 1 trailing byte",
        &b,
    )?;

    // 6.6 MKKV non-zero header flags
    let mut b = mkkv_v1_bf16_wire.clone();
    b[18..20].copy_from_slice(&1u16.to_le_bytes());
    add_neg(
        "mkkv_nonzero_flags",
        "MKKV",
        "mkkv",
        "nonzero_flags",
        "Non-zero MKKV header flags=1",
        &b,
    )?;

    // 6.7 MKKV v2 layer_quant_id=0 (must fail closed!)
    let mut b = mkkv_v2_mixed_wire.clone();
    b[20 + 4] = 0; // first v2 descriptor layer_quant_id = 0
    add_neg(
        "mkkv_v2_quant_id_zero",
        "MKKV",
        "mkkv",
        "invalid_quant_id",
        "MKKV v2 layer_quant_id=0 must fail closed",
        &b,
    )?;

    // 6.8 MKKV NaN BF16 payload
    let mut b = mkkv_v1_bf16_wire.clone();
    // First layer k_data begins at offset 20 (header) + 22 (v1 desc) = 42
    b[42..44].copy_from_slice(&0x7FC0u16.to_le_bytes());
    add_neg(
        "mkkv_nan_bf16",
        "MKKV",
        "mkkv",
        "non_finite",
        "MKKV v1 BF16 K tensor contains NaN (0x7FC0)",
        &b,
    )?;

    // 6.9 MKKV NaN FP16 scale (int8_g32)
    let mut b = mkkv_v1_int8_wire.clone();
    // First layer: k_len = 4*2*512 = 4096, v_len = 4096 -> k_scales_f16 starts at 20 + 22 + 8192 = 8234
    let ks_off_i8 = 20 + 22 + 4096 + 4096;
    b[ks_off_i8..ks_off_i8 + 2].copy_from_slice(&0x7E00u16.to_le_bytes());
    add_neg(
        "mkkv_nan_scale",
        "MKKV",
        "mkkv",
        "non_finite",
        "MKKV v1 int8_g32 K scales contain FP16 NaN (0x7E00)",
        &b,
    )?;

    // 6.10 MKKV +Inf FP16 scale (int4_g32)
    let mut b = mkkv_v1_int4_wire.clone();
    // First layer: k_len = 2048, v_len = 2048 -> k_scales_f16 starts at 20 + 22 + 4096 = 4138
    let ks_off_i4 = 20 + 22 + 2048 + 2048;
    b[ks_off_i4..ks_off_i4 + 2].copy_from_slice(&0x7C00u16.to_le_bytes());
    add_neg(
        "mkkv_inf_scale",
        "MKKV",
        "mkkv",
        "non_finite",
        "MKKV v1 int4_g32 K scales contain FP16 +Inf (0x7C00)",
        &b,
    )?;

    // 6.11 MKKV out-of-range / wrong layer_id
    let mut b = mkkv_v1_bf16_wire.clone();
    b[20..22].copy_from_slice(&99u16.to_le_bytes());
    add_neg(
        "mkkv_out_of_range_layer",
        "MKKV",
        "mkkv",
        "invalid_layer_id",
        "MKKV layer[0] declares invalid layer_id=99",
        &b,
    )?;

    // 6.12 MHSP bad version (version 4 unsupported after v3)
    let mut b = mhsp_v1_wire.clone();
    b[4..6].copy_from_slice(&4u16.to_le_bytes());
    add_neg(
        "mhsp_bad_version",
        "MHSP",
        "mhsp",
        "bad_version",
        "Unsupported MHSP version 4",
        &b,
    )?;

    // 6.13 MHSP truncated
    add_neg(
        "mhsp_truncated",
        "MHSP",
        "mhsp",
        "truncated",
        "MHSP payload truncated by 32 bytes",
        &mhsp_v1_wire[..mhsp_v1_wire.len() - 32],
    )?;

    // 6.14 MHSP enable_thinking flag set
    let mut b = mhsp_v1_wire.clone();
    b[6..8].copy_from_slice(&0x0001u16.to_le_bytes());
    add_neg(
        "mhsp_enable_thinking_set",
        "MHSP",
        "mhsp",
        "enable_thinking_forbidden",
        "MHSP envelope flags bit 0 (enable_thinking) set",
        &b,
    )?;

    // 6.15 MHSP v1 NaN in GDN recurrent state
    // Offset of GDN state in mhsp_v1_wire:
    // envelope(152) + family_hdr(76) + rows(2*16=32) + kv(2*4*2*64*2=2048) +
    // indexer((64*16 + 2*16)*4 = 4224) + conv(3*(2*2*16 + 4*16)*4 = 3*128*4 = 1536)
    let mhsp_v1_gdn_off = 152 + 76 + 32 + 2048 + 4224 + 1536;
    let mut b = mhsp_v1_wire.clone();
    b[mhsp_v1_gdn_off..mhsp_v1_gdn_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    add_neg(
        "mhsp_nan_recurrent",
        "MHSP",
        "mhsp",
        "non_finite",
        "MHSP v1 GDN recurrent state contains FP32 NaN",
        &b,
    )?;

    // 6.16 MHSP v2 Int8Group32 non-canonical q == -128
    // Offset of GDN state in mhsp_v2_int8_wire:
    // envelope(152) + family_hdr(76) + rows(32) + q8_kv(2 * 4 * 2 * (64/32) * 34 = 1088) +
    // indexer(4224) + conv(1536)
    let mhsp_v2_gdn_off = 152 + 76 + 32 + 1088 + 4224 + 1536;
    let mut b = mhsp_v2_int8_wire.clone();
    b[mhsp_v2_gdn_off + 2] = 0x80u8; // q = -128
    add_neg(
        "mhsp_v2_q_min_i8",
        "MHSP",
        "mhsp",
        "non_canonical_int8",
        "MHSP v2 Int8Group32 contains non-canonical q == -128",
        &b,
    )?;

    // 6.17 MHSP v2 Int8Group32 negative FP16 scale
    let mut b = mhsp_v2_int8_wire.clone();
    b[mhsp_v2_gdn_off..mhsp_v2_gdn_off + 2].copy_from_slice(&0xBC00u16.to_le_bytes()); // -1.0
    add_neg(
        "mhsp_v2_neg_scale",
        "MHSP",
        "mhsp",
        "negative_scale",
        "MHSP v2 Int8Group32 contains negative FP16 scale (-1.0)",
        &b,
    )?;

    // 6.18 MHSP v2 Int8Group32 zero scale with non-zero quant
    let mut b = mhsp_v2_int8_wire.clone();
    b[mhsp_v2_gdn_off..mhsp_v2_gdn_off + 2].copy_from_slice(&0x0000u16.to_le_bytes());
    b[mhsp_v2_gdn_off + 2] = 1u8;
    add_neg(
        "mhsp_v2_zero_scale_nonzero_q",
        "MHSP",
        "mhsp",
        "non_canonical_zero_scale",
        "MHSP v2 Int8Group32 has scale=0 with non-zero element q=1",
        &b,
    )?;

    // 6.19 MHSP FP16 KV NaN
    let mhsp_v1_kv_off = 152 + 76 + 32;
    let mut b = mhsp_v1_wire.clone();
    b[mhsp_v1_kv_off..mhsp_v1_kv_off + 2].copy_from_slice(&0x7E00u16.to_le_bytes());
    add_neg(
        "mhsp_nan_f16_kv",
        "MHSP",
        "mhsp",
        "non_finite",
        "MHSP QSA FP16 K tensor contains NaN (0x7E00)",
        &b,
    )?;

    // 6.20 CHSP kv_type=2 (F32 rejected)
    let mut b = chsp_v1_wire.clone();
    // kv_type is at 152 + 13*4 = 204
    b[204] = 2u8;
    add_neg(
        "chsp_f32_kv_rejected",
        "CHSP",
        "chsp",
        "unsupported_kv_type",
        "CHSP kv_type=2 (F32) must be rejected",
        &b,
    )?;

    // 6.21 CHSP truncated
    add_neg(
        "chsp_truncated",
        "CHSP",
        "chsp",
        "truncated",
        "CHSP payload truncated by 24 bytes",
        &chsp_v1_wire[..chsp_v1_wire.len() - 24],
    )?;

    // 6.22 CHSP +Inf in last_hidden
    let mut b = chsp_v1_wire.clone();
    let lh_off = b.len() - 32 * 4;
    b[lh_off..lh_off + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    add_neg(
        "chsp_nan_last_hidden",
        "CHSP",
        "chsp",
        "non_finite",
        "CHSP last_hidden[0] contains FP32 +Inf",
        &b,
    )?;

    // 6.23 CHSP Q8_0 KV +Inf scale
    let mut b = chsp_v2_int8_wire.clone();
    // attn KV starts just before last_hidden (hidden=32 -> 128 B) and has 2 * 4 * 2 * 2 * 34 = 1088 B
    let chsp_q8_kv_off = b.len() - 128 - 1088;
    b[chsp_q8_kv_off..chsp_q8_kv_off + 2].copy_from_slice(&0x7C00u16.to_le_bytes());
    add_neg(
        "chsp_nan_q8_scale",
        "CHSP",
        "chsp",
        "non_finite",
        "CHSP attention Q8_0 K block contains FP16 +Inf scale (0x7C00)",
        &b,
    )?;

    // 6.24 CHSP n_pos > tmax
    let mut b = chsp_v1_wire.clone();
    b[16..20].copy_from_slice(&65u32.to_le_bytes()); // n_pos=65 > tmax=64
    add_neg(
        "chsp_n_pos_gt_tmax",
        "CHSP",
        "chsp",
        "n_pos_exceeds_tmax",
        "CHSP envelope n_pos=65 exceeds tmax=64",
        &b,
    )?;

    // 6.25 MKKV int8_g32 non-canonical q == -128
    let mut b = mkkv_v1_int8_wire.clone();
    b[20 + 22] = 0x80u8; // first K element q = -128
    add_neg(
        "mkkv_int8_q_min_i8",
        "MKKV",
        "mkkv",
        "non_canonical_int8",
        "MKKV int8_g32 contains non-canonical q == -128",
        &b,
    )?;

    // 6.26 MKKV int8_g32 negative FP16 scale (-1.0)
    let mut b = mkkv_v1_int8_wire.clone();
    b[ks_off_i8..ks_off_i8 + 2].copy_from_slice(&0xBC00u16.to_le_bytes());
    add_neg(
        "mkkv_int8_neg_scale",
        "MKKV",
        "mkkv",
        "negative_scale",
        "MKKV int8_g32 contains negative FP16 scale (-1.0)",
        &b,
    )?;

    // 6.27 MKKV int8_g32 negative-zero FP16 scale (0x8000)
    let mut b = mkkv_v1_int8_wire.clone();
    b[ks_off_i8..ks_off_i8 + 2].copy_from_slice(&0x8000u16.to_le_bytes());
    b[20 + 22..20 + 22 + 32].fill(0u8);
    add_neg(
        "mkkv_int8_neg_zero_scale",
        "MKKV",
        "mkkv",
        "negative_scale",
        "MKKV int8_g32 contains negative-zero FP16 scale (0x8000)",
        &b,
    )?;

    // 6.28 MKKV int8_g32 zero scale with non-zero quantized element
    let mut b = mkkv_v1_int8_wire.clone();
    b[ks_off_i8..ks_off_i8 + 2].copy_from_slice(&0x0000u16.to_le_bytes());
    b[20 + 22] = 1u8;
    add_neg(
        "mkkv_int8_zero_scale_nonzero_q",
        "MKKV",
        "mkkv",
        "non_canonical_zero_scale",
        "MKKV int8_g32 has zero scale with non-zero element q=1",
        &b,
    )?;

    // 6.29 MKKV spoofed is_global=1 on local layer 22 (fa_plus_22)
    // Layer 22 is index 3 (after global layers 5, 11, 17). Each global int4 layer is:
    // 22 desc + 2048 k + 2048 v + 256 ks + 256 vs = 4630 bytes.
    let mut b = mkkv_v1_fa_plus_22_wire.clone();
    let l22_desc_off = 20 + 3 * (22 + 2048 + 2048 + 256 + 256);
    assert_eq!(
        u16::from_le_bytes([b[l22_desc_off], b[l22_desc_off + 1]]),
        22
    );
    b[l22_desc_off + 4] = 1u8; // spoof local layer 22 as global!
    add_neg(
        "mkkv_spoofed_is_global",
        "MKKV",
        "mkkv",
        "invalid_layer_id",
        "MKKV local layer 22 spoofed with is_global=1",
        &b,
    )?;

    // 6.30 MHSP prefix_token_sha256 mismatch against tok_hist
    let mut b = mhsp_v1_wire.clone();
    b[120] ^= 0xFF;
    add_neg(
        "mhsp_prefix_sha_mismatch",
        "MHSP",
        "mhsp",
        "prefix_sha_mismatch",
        "MHSP envelope prefix_token_sha256 does not match SHA256(le32(tok_hist))",
        &b,
    )?;

    // 6.31 CHSP ssm_inner_size != ssm_n_heads * ssm_head_dim
    let mut b = chsp_v1_wire.clone();
    // ssm_inner_size is field 8 -> offset 152 + 8*4 = 184; set to 32 (4*16=64)
    b[184..188].copy_from_slice(&32u32.to_le_bytes());
    add_neg(
        "chsp_ssm_inner_mismatch",
        "CHSP",
        "chsp",
        "invalid_header",
        "CHSP ssm_inner_size=32 does not match ssm_n_heads*ssm_head_dim=64",
        &b,
    )?;

    // 6.32 CHSP invalid layer_pattern character
    let mut b = chsp_v1_wire.clone();
    // position_contract="pure_nope" (9 bytes) at 152+58=210..219, layer_pattern="MMA" at 219..222
    b[219] = b'X';
    add_neg(
        "chsp_invalid_layer_pattern",
        "CHSP",
        "chsp",
        "invalid_header",
        "CHSP layer_pattern contains unsupported char 'X'",
        &b,
    )?;

    // 6.33 CHSP embedded NUL in position_contract
    let mut b = chsp_v1_wire.clone();
    b[214] = 0u8;
    add_neg(
        "chsp_nul_position_contract",
        "CHSP",
        "chsp",
        "invalid_header",
        "CHSP position_contract contains embedded NUL byte",
        &b,
    )?;

    // 6.34 MKKV v2 unknown layer_quant_id=8
    {
        let mut b = mkkv_v2_mixed_wire.clone();
        b[20 + 4] = 8u8;
        add_neg(
            "mkkv_v2_fwht_unknown_quant_id",
            "MKKV",
            "mkkv",
            "invalid_quant_id",
            "MKKV v2 unknown layer_quant_id=8 must fail closed",
            &b,
        )?;
    }

    // 6.35 MKKV v2 MLA-only FWHT layer_quant_id=6 on non-MLA fa_5_11_17_23 scope
    {
        let mut b = mkkv_v2_mixed_wire.clone();
        b[20 + 4] = KvQuantKind::MlaInt4Group32Fwht.as_v2_u8();
        add_neg(
            "mkkv_v2_fwht_mla_wrong_scope",
            "MKKV",
            "mkkv",
            "invalid_quant_id",
            "MKKV v2 mla_int4_g32_fwht (id=6) on non-MLA scope must fail closed",
            &b,
        )?;
    }

    // 6.36 MKKV v2 FWHT non-power-of-2 head_dim (96, divisible by 32 but not power of 2)
    {
        let hd: u16 = 96;
        let n_tok: u32 = 2;
        let n_kv: u16 = 2;
        let n_el = (n_tok as usize) * (n_kv as usize) * (hd as usize);
        let k_len = n_el as u32;
        let v_len = (n_el / 2) as u32;
        let s_len = ((n_el / 32) * 2) as u32;
        let mut b =
            Vec::with_capacity(MKKV_HEADER_BYTES + 24 + (k_len + v_len + 2 * s_len) as usize);
        b.extend_from_slice(&MKKV_MAGIC);
        b.extend_from_slice(&MKKV_VERSION_V2.to_le_bytes());
        b.push(MongrelKvScope::GenericGlobal.to_wire_id());
        b.push(MKKV_QUANT_MIXED_V2);
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&n_kv.to_le_bytes());
        b.extend_from_slice(&n_tok.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&0u16.to_le_bytes());
        // v2 layer descriptor: layer_id=0, head_dim=96, quant=4 (k_int8_v_int4_g32_fwht), gs=32
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&hd.to_le_bytes());
        b.push(KvQuantKind::KInt8VInt4Group32Fwht.as_v2_u8());
        b.push(32u8);
        b.push(0u8);
        b.push(0u8);
        b.extend_from_slice(&k_len.to_le_bytes());
        b.extend_from_slice(&v_len.to_le_bytes());
        b.extend_from_slice(&s_len.to_le_bytes());
        b.extend_from_slice(&s_len.to_le_bytes());
        b.resize(b.len() + (k_len + v_len) as usize, 0u8);
        for _ in 0..(2 * (n_el / 32)) {
            b.extend_from_slice(&0x3C00u16.to_le_bytes());
        }
        let rel = "negative/mkkv_v2_fwht_non_pow2_hd.mkkv";
        write_bytes(out_dir, rel, &b)?;
        neg_entries.push(json!({
            "id": "mkkv_v2_fwht_non_pow2_hd",
            "format": "MKKV",
            "path": rel,
            "byte_len": b.len(),
            "strict_bolt_geometry": false,
            "expected_error": "invalid_header",
            "description": "MKKV v2 k_int8_v_int4_g32_fwht with non-power-of-2 head_dim=96 must fail closed",
        }));
    }

    // 6.37 MKKV v2 mla_int4_g32_fwht_b512 (id=7) with head_dim=512 instead of 576
    {
        let mut b = mkkv_v2_mla_d512_fwht_wire.clone();
        b[20 + 4] = KvQuantKind::MlaInt4Group32FwhtB512.as_v2_u8();
        let rel = "negative/mkkv_v2_fwht_b512_bad_hd.mkkv";
        write_bytes(out_dir, rel, &b)?;
        neg_entries.push(json!({
            "id": "mkkv_v2_fwht_b512_bad_hd",
            "format": "MKKV",
            "path": rel,
            "byte_len": b.len(),
            "strict_bolt_geometry": false,
            "expected_error": "invalid_header",
            "description": "MKKV v2 mla_int4_g32_fwht_b512 (id=7) requires head_dim=576 (head_dim=512 fails closed)",
        }));
    }

    // 6.38 MKKV v2 K+V FWHT layer_quant_id=4 on K-only generic_mla scope
    {
        let mut b = mkkv_v2_mla_d512_fwht_wire.clone();
        b[20 + 4] = KvQuantKind::KInt8VInt4Group32Fwht.as_v2_u8();
        let rel = "negative/mkkv_v2_fwht_kv_on_mla_scope.mkkv";
        write_bytes(out_dir, rel, &b)?;
        neg_entries.push(json!({
            "id": "mkkv_v2_fwht_kv_on_mla_scope",
            "format": "MKKV",
            "path": rel,
            "byte_len": b.len(),
            "strict_bolt_geometry": false,
            "expected_error": "invalid_quant_id",
            "description": "MKKV v2 k_int8_v_int4_g32_fwht (id=4) on K-only generic_mla scope must fail closed",
        }));
    }

    // 6.39..6.56 MHSP v3 multimodal & CHSP v3 fail-closed negative fixtures
    let mut add_neg_v3 = |id: &str,
                          format: &str,
                          ext: &str,
                          expected_err: &str,
                          desc: &str,
                          bytes: &[u8]|
     -> Result<()> {
        let rel = format!("negative/{id}.{ext}");
        write_bytes(out_dir, &rel, bytes)?;
        neg_entries.push(json!({
            "id": id,
            "format": format,
            "path": rel,
            "byte_len": bytes.len(),
            "expected_error": expected_err,
            "description": desc,
        }));
        Ok(())
    };

    // 6.39 MHSP v3 with legacy 228-byte header_bytes
    {
        let mut b = mhsp_v1_wire.clone();
        b[4..6].copy_from_slice(&3u16.to_le_bytes());
        add_neg_v3(
            "mhsp_v3_header_bytes_228",
            "MHSP",
            "mhsp",
            "invalid_header",
            "MHSP v3 with legacy header_bytes=228 instead of 272 must fail closed",
            &b,
        )?;
    }

    // 6.40 MHSP v3 truncated inside [228..272) multimodal extension block
    add_neg_v3(
        "mhsp_v3_truncated_header",
        "MHSP",
        "mhsp",
        "truncated",
        "MHSP v3 truncated to 250 bytes inside multimodal extension header",
        &mhsp_v3_fp32_wire[..250],
    )?;

    // 6.41 MHSP v3 invalid recurrent quantization code in flags (0x0006)
    {
        let mut b = mhsp_v3_fp32_wire.clone();
        b[6..8].copy_from_slice(&0x0006u16.to_le_bytes());
        add_neg_v3(
            "mhsp_v3_bad_quant_flags",
            "MHSP",
            "mhsp",
            "invalid_quant_id",
            "MHSP v3 flags=0x0006 carries invalid recurrent quantization code",
            &b,
        )?;
    }

    // 6.42 MHSP v3 reserved envelope flag bit set (0x0010)
    {
        let mut b = mhsp_v3_fp32_wire.clone();
        b[6..8].copy_from_slice(&0x0010u16.to_le_bytes());
        add_neg_v3(
            "mhsp_v3_reserved_flags",
            "MHSP",
            "mhsp",
            "nonzero_flags",
            "MHSP v3 envelope reserved flag bit 4 (0x0010) must fail closed",
            &b,
        )?;
    }

    // 6.43 MHSP v3 enable_thinking bit 0 set (0x0001)
    {
        let mut b = mhsp_v3_fp32_wire.clone();
        b[6..8].copy_from_slice(&0x0001u16.to_le_bytes());
        add_neg_v3(
            "mhsp_v3_enable_thinking_set",
            "MHSP",
            "mhsp",
            "enable_thinking_forbidden",
            "MHSP v3 envelope flags bit 0 (enable_thinking) must fail closed",
            &b,
        )?;
    }

    // 6.44 MHSP v3 reserved mm_flags bit set (0x04)
    {
        let mut b = mhsp_v3_fp32_wire.clone();
        b[238] |= 0x04u8;
        add_neg_v3(
            "mhsp_v3_reserved_mm_flags",
            "MHSP",
            "mhsp",
            "nonzero_flags",
            "MHSP v3 mm_flags reserved bit 2 (0x04) must fail closed",
            &b,
        )?;
    }

    // 6.45 MHSP v3 non-zero mrope_delta when HAS_CANVAS_MROPE is clear
    {
        let mut b = mhsp_v3_bf16_wire.clone();
        b[228..232].copy_from_slice(&(-1i32).to_le_bytes());
        add_neg_v3(
            "mhsp_v3_delta_without_mrope",
            "MHSP",
            "mhsp",
            "invalid_header",
            "MHSP v3 non-zero mrope_delta=-1 with HAS_CANVAS_MROPE clear must fail closed",
            &b,
        )?;
    }

    // 6.46 MHSP v3 non-zero mrope_sec when HAS_CANVAS_MROPE is clear
    {
        let mut b = mhsp_v3_bf16_wire.clone();
        b[232..234].copy_from_slice(&11u16.to_le_bytes());
        add_neg_v3(
            "mhsp_v3_sec_without_mrope",
            "MHSP",
            "mhsp",
            "invalid_header",
            "MHSP v3 non-zero mrope_sec with HAS_CANVAS_MROPE clear must fail closed",
            &b,
        )?;
    }

    // 6.47 MHSP v3 mrope_delta < -n_pos (-5 < -4)
    {
        let mut b = mhsp_v3_fp32_wire.clone();
        b[228..232].copy_from_slice(&(-5i32).to_le_bytes());
        add_neg_v3(
            "mhsp_v3_delta_below_neg_npos",
            "MHSP",
            "mhsp",
            "invalid_header",
            "MHSP v3 mrope_delta=-5 below -n_pos (-4) must fail closed",
            &b,
        )?;
    }

    // 6.48 MHSP v3 mrope_delta > tmax (65 > 64)
    {
        let mut b = mhsp_v3_fp32_wire.clone();
        b[228..232].copy_from_slice(&65i32.to_le_bytes());
        add_neg_v3(
            "mhsp_v3_delta_above_tmax",
            "MHSP",
            "mhsp",
            "invalid_header",
            "MHSP v3 mrope_delta=65 above tmax=64 must fail closed",
            &b,
        )?;
    }

    // 6.49 MHSP v3 zero element in mrope_sec when HAS_CANVAS_MROPE is set
    {
        let mut b = mhsp_v3_fp32_wire.clone();
        b[234..236].copy_from_slice(&0u16.to_le_bytes());
        add_neg_v3(
            "mhsp_v3_mrope_zero_sec",
            "MHSP",
            "mhsp",
            "invalid_header",
            "MHSP v3 mrope_sec=[11,0,10] with HAS_CANVAS_MROPE set must fail closed",
            &b,
        )?;
    }

    // 6.50 MHSP v3 2 * sum(mrope_sec) > head_dim (2 * (12+11+10) = 66 > 64)
    {
        let mut b = mhsp_v3_fp32_wire.clone();
        b[232..234].copy_from_slice(&12u16.to_le_bytes());
        add_neg_v3(
            "mhsp_v3_mrope_sec_exceeds_hd",
            "MHSP",
            "mhsp",
            "invalid_header",
            "MHSP v3 2*sum(mrope_sec)=66 exceeding head_dim=64 must fail closed",
            &b,
        )?;
    }

    // 6.51 MHSP v3 all-zero media_digest when HAS_MEDIA is set
    {
        let mut b = mhsp_v3_fp32_wire.clone();
        b[240..272].fill(0u8);
        add_neg_v3(
            "mhsp_v3_media_zero_digest",
            "MHSP",
            "mhsp",
            "invalid_header",
            "MHSP v3 all-zero media_digest with HAS_MEDIA set must fail closed",
            &b,
        )?;
    }

    // 6.52 MHSP v3 non-zero media_digest when HAS_MEDIA is clear
    {
        let mut b = mhsp_v3_fp32_wire.clone();
        b[238] = MHSP_MM_FLAG_HAS_CANVAS_MROPE;
        b[239] = 0u8;
        add_neg_v3(
            "mhsp_v3_digest_without_media",
            "MHSP",
            "mhsp",
            "invalid_header",
            "MHSP v3 non-zero media_digest with HAS_MEDIA clear must fail closed",
            &b,
        )?;
    }

    // 6.53 MHSP v3 next_image_idx=0 when HAS_MEDIA is set
    {
        let mut b = mhsp_v3_fp32_wire.clone();
        b[239] = 0u8;
        add_neg_v3(
            "mhsp_v3_media_zero_img_idx",
            "MHSP",
            "mhsp",
            "invalid_header",
            "MHSP v3 next_image_idx=0 with HAS_MEDIA set must fail closed",
            &b,
        )?;
    }

    // 6.54 MHSP v3 non-zero next_image_idx when HAS_MEDIA is clear
    {
        let mut b = mhsp_v3_bf16_wire.clone();
        b[238] = 0u8;
        b[240..272].fill(0u8);
        add_neg_v3(
            "mhsp_v3_img_idx_without_media",
            "MHSP",
            "mhsp",
            "invalid_header",
            "MHSP v3 next_image_idx=1 with HAS_MEDIA clear must fail closed",
            &b,
        )?;
    }

    // 6.55 MHSP v3 next_image_idx=17 > 16
    {
        let mut b = mhsp_v3_fp32_wire.clone();
        b[239] = 17u8;
        add_neg_v3(
            "mhsp_v3_img_idx_over_max",
            "MHSP",
            "mhsp",
            "invalid_header",
            "MHSP v3 next_image_idx=17 exceeds maximum 16 and must fail closed",
            &b,
        )?;
    }

    // 6.56 CHSP version 3 must fail closed (v3 is strictly MHSP-only)
    {
        let mut b = chsp_v1_wire.clone();
        b[4..6].copy_from_slice(&3u16.to_le_bytes());
        add_neg_v3(
            "chsp_v3_rejected",
            "CHSP",
            "chsp",
            "bad_version",
            "CHSP version 3 is unsupported and must fail closed",
            &b,
        )?;
    }

    // --- 7. Cross-language Q8_0 direct-division boundary & cache-salt golden vectors ---
    let mut q8_boundary_vals = vec![0.0f32; 32];
    q8_boundary_vals[0] = 173_990.0f32 / 1024.0f32; // exact 169.912109375
    q8_boundary_vals[1] = 2_055.0f32 / 1024.0f32; // exact 2.0068359375
    q8_boundary_vals[2] = -2_055.0f32 / 1024.0f32; // exact -2.0068359375
    let q8_boundary_bytes = quantize_f32_to_q8_0_bytes(&q8_boundary_vals, "q8 boundary")?;
    let q8_boundary_hex = mongrelkv::security::bytes_to_hex(&q8_boundary_bytes);

    let cache_salt_expected = try_compute_prefix_cache_isolation_salt(
        "tenant-alpha",
        &[&bundle_page_sha, &"01".repeat(32)],
        Some(&bundle_sys_sha),
        Some(&bundle_vo_sha),
        128,
    )?;

    // --- 8. Negative security fixture (CRC32 corruption of syntactically valid page) ---
    let mut crc_bad = mkkv_v2_mixed_wire.clone();
    let flip_idx = crc_bad.len() - 3;
    crc_bad[flip_idx] ^= 0x01; // flip 1 bit inside quantized data (still syntactically valid!)
    write_bytes(out_dir, "negative/mkkv_corrupt_crc32.mkkv", &crc_bad)?;
    let corrupt_crc = crc32_ieee(&crc_bad);
    assert_ne!(corrupt_crc, bundle_page_crc);

    // --- 8. Write conformance/vectors.json ---
    let vectors = json!({
        "schema_version": 1,
        "description": "Official MongrelKV cross-language conformance test vectors (MKKV v1/v2, MHSP v1/v2/v3, CHSP v1/v2, Security/HMAC, RoPE, and Adversarial Negative fixtures).",
        "positive": positive_entries,
        "hybrid_compression_ratios": {
            "note": "Production ratios reflect full Qwen4-27B and Cascade-3-30B-A3B Q8_0 KV geometries; fixture byte counts compare identical Q8_0 KV geometries in v1 (FP32 recurrent) vs v2 (Int8Group32 recurrent).",
            "mhsp_v2_int8_g32_qwen4_27b_production_ratio": 3.22,
            "chsp_v2_int8_g32_cascade3_30b_production_ratio": 3.42,
            "mhsp_q8_0_fixture_v1_bytes": mhsp_q8_v1_len,
            "mhsp_q8_0_fixture_v2_int8_g32_bytes": mhsp_v2_len,
            "chsp_q8_0_fixture_v1_bytes": chsp_q8_v1_len,
            "chsp_q8_0_fixture_v2_int8_g32_bytes": chsp_v2_len,
        },
        "numeric_parity": {
            "q8_0_direct_division_boundary": {
                "description": "Exact direct FP32 division x / s_eff (must emit q[1]=2, NOT reciprocal q[1]=1).",
                "input_f32_32": q8_boundary_vals,
                "expected_q8_0_hex": q8_boundary_hex,
            }
        },
        "security": {
            "hmac_golden": {
                "manifest_path": "security/golden_manifest.json",
                "pretty_manifest_path": "security/golden_manifest_pretty.json",
                "hmac_key_utf8": "mindfall-hmac-golden-key",
                "expected_hmac_hex": golden_hmac,
            },
            "cache_salt_golden": {
                "tenant_id": "tenant-alpha",
                "pos_offset": 128,
                "system_prompt_sha256": bundle_sys_sha,
                "base_fingerprint": bundle_vo_sha,
                "page_sha256s": [bundle_page_sha, "01".repeat(32)],
                "expected_salt": cache_salt_expected,
            },
            "bound_bundle": {
                "page_path": "security/bound_page.mkkv",
                "raw_path": "security/bound_page.raw",
                "manifest_path": "security/bound_page.manifest.json",
                "base_fingerprint_path": "security/mindfall_base_fingerprint.json",
                "hmac_key_utf8": "mongrelkv-conformance-bundle-key",
                "expected_crc32": bundle_page_crc,
                "expected_crc32_hex": format!("{bundle_page_crc:08x}"),
                "expected_page_sha256": bundle_page_sha,
                "expected_raw_sha256": bundle_raw_sha,
                "expected_combined_checksum": bundle_combined,
                "expected_system_prompt_sha256": bundle_sys_sha,
                "expected_vo_basis_sha256": bundle_vo_sha,
                "expected_is_oscar_rv_folded": true,
                "expected_manifest_hmac_hex": bundle_hmac,
            }
        },
        "rope": rope_entries,
        "negative": neg_entries,
        "negative_security": [
            {
                "id": "corrupt_crc32",
                "page_path": "negative/mkkv_corrupt_crc32.mkkv",
                "expected_crc32": bundle_page_crc,
                "expected_crc32_hex": format!("{bundle_page_crc:08x}"),
                "actual_crc32": corrupt_crc,
                "actual_crc32_hex": format!("{corrupt_crc:08x}"),
                "expected_error": "crc32_mismatch",
            },
            {
                "id": "wrong_hmac_key",
                "manifest_path": "security/golden_manifest.json",
                "wrong_hmac_key_utf8": "wrong-hmac-key",
                "expected_error": "hmac_mismatch",
            },
            {
                "id": "system_prompt_sha256_mismatch",
                "page_path": "security/bound_page.mkkv",
                "manifest_path": "security/bound_page.manifest.json",
                "raw_path": "security/bound_page.raw",
                "wrong_system_prompt_sha256": "0".repeat(64),
                "expected_error": "system_prompt_mismatch",
            },
            {
                "id": "base_fingerprint_mismatch",
                "page_path": "security/bound_page.mkkv",
                "manifest_path": "security/bound_page.manifest.json",
                "raw_path": "security/bound_page.raw",
                "wrong_vo_basis_sha256": "f".repeat(64),
                "expected_error": "base_fingerprint_mismatch",
            },
            {
                "id": "manifest_less_provenance_bypass",
                "page_path": "security/bound_page.mkkv",
                "expected_system_prompt_sha256": bundle_sys_sha,
                "expected_vo_basis_sha256": bundle_vo_sha,
                "expected_error": "missing_manifest_provenance",
            },
            {
                "id": "unbound_hmac_manifest",
                "page_path": "security/bound_page.mkkv",
                "manifest_path": "security/unbound_hmac_manifest.json",
                "raw_path": "security/bound_page.raw",
                "hmac_key_utf8": "mongrelkv-conformance-bundle-key",
                "expected_error": "unbound_manifest_checksum",
            },
            {
                "id": "unknown_field_manifest",
                "manifest_path": "security/unknown_field_manifest.json",
                "hmac_key_utf8": "mindfall-hmac-golden-key",
                "expected_error": "unknown_manifest_field",
            },
            {
                "id": "duplicate_key_manifest",
                "manifest_path": "security/duplicate_key_manifest.json",
                "hmac_key_utf8": "mindfall-hmac-golden-key",
                "expected_error": "duplicate_manifest_key",
            }
        ]
    });

    let pretty = serde_json::to_string_pretty(&vectors)?;
    write_bytes(out_dir, "vectors.json", format!("{pretty}\n").as_bytes())?;
    Ok(())
}

fn bundle_hmac_key_const() -> &'static [u8] {
    b"mongrelkv-conformance-bundle-key"
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let out_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../conformance"));
    generate_all(&out_dir)?;
    println!(
        "Generated MongrelKV conformance suite in {}",
        out_dir.display()
    );
    Ok(())
}
