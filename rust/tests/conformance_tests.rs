use std::fs;
use std::path::PathBuf;

use mongrelkv::{
    compute_combined_page_checksum, compute_prefix_cache_isolation_salt, constant_time_eq,
    crc32_ieee, decode_mkkv, decode_mkkv_with_options, dequantize_hybrid_kv_to_f32,
    dequantize_mkkv_layer_to_bf16, dequantize_mkkv_layer_to_f16, dequantize_mkkv_layer_to_f32,
    dequantize_mkkv_page_to_f32, dequantize_mkkv_tensor_to_bf16, dequantize_mkkv_tensor_to_f16,
    dequantize_mkkv_tensor_to_f32, encode_mkkv_v1, encode_mkkv_v1_with_options, encode_mkkv_v2,
    encode_mkkv_v2_with_options, escape_standard_cache_salt, f16_to_f32, f32_to_bf16, f32_to_f16,
    hmac_sha256_hex, parse_manifest_json, quantize_f32_to_q8_0_bytes, quantize_mkkv_tensor,
    read_base_fingerprint_file, read_bounded_regular_file, read_confined_file,
    rebase_rope_keys_f32, rebase_rope_keys_f32_in_place, resolve_confined_path, sha256_bytes,
    sha256_hex, try_compute_prefix_cache_isolation_salt, verify_page_security, CascadeAttnLayer,
    CascadeHeader, CascadeKvType, CascadeMambaLayer, CascadeStatePage, HybridEnvelope,
    HybridFamily, HybridRecurrentQuant, KvQuantKind, MemoryPageManifest, MhspMultimodalExt,
    MkkvLayer, MkkvPage, MongrelKvScope, PageFormat, PageSecurityPolicy, PartialRopeDeltaTable,
    Qwen4GdnState, Qwen4Header, Qwen4IndexerState, Qwen4KvType, Qwen4LayerRow, Qwen4LayerState,
    Qwen4StatePage, RopeStyle, BOLT_GLOBAL_HEAD_DIM, BOLT_KV_HEADS, HYBRID_STATE_PAGE_VERSION_V3,
    MAX_HYBRID_DECODED_BYTES, MAX_HYBRID_PAGE_BYTES, MAX_ROPE_DELTA_POS, MHSP_INDEXER_RING_ENTRIES,
    MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA, MHSP_MAX_IMAGES, MHSP_MM_FLAG_HAS_CANVAS_MROPE,
    MHSP_MM_FLAG_HAS_MEDIA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN, MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV, MHSP_V3_HEADER_BYTES, MKKV_HEADER_BYTES, MKKV_MAX_GENERIC_LAYERS,
    MKKV_V1_LAYER_DESC_BYTES, MKKV_V2_LAYER_DESC_BYTES,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn conformance_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../conformance")
}

fn f32_slice_le_sha256(slices: &[&[f32]]) -> String {
    let mut h = Sha256::new();
    for sl in slices {
        for &v in *sl {
            h.update(v.to_le_bytes());
        }
    }
    mongrelkv::security::bytes_to_hex(&h.finalize())
}

fn load_f32_le_file(path: &std::path::Path) -> Vec<f32> {
    let raw = fs::read(path).expect("read f32 file");
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn conformance_all_positive_vectors_roundtrip_and_match_digests() {
    let cdir = conformance_dir();
    let vectors: Value =
        serde_json::from_slice(&fs::read(cdir.join("vectors.json")).expect("read vectors.json"))
            .expect("parse vectors.json");
    assert_eq!(vectors["schema_version"], 1);

    let pos = vectors["positive"].as_array().expect("positive array");
    assert_eq!(pos.len(), 18, "expected 18 positive vectors");

    for entry in pos {
        let id = entry["id"].as_str().unwrap();
        let format = entry["format"].as_str().unwrap();
        let rel = entry["path"].as_str().unwrap();
        let bytes = fs::read(cdir.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));

        assert_eq!(
            bytes.len(),
            entry["byte_len"].as_u64().unwrap() as usize,
            "{id}"
        );
        assert_eq!(
            crc32_ieee(&bytes),
            entry["crc32"].as_u64().unwrap() as u32,
            "{id}"
        );
        assert_eq!(
            sha256_hex(&bytes),
            entry["sha256"].as_str().unwrap(),
            "{id}"
        );
        assert_eq!(PageFormat::detect(&bytes).unwrap().as_str(), format, "{id}");

        match format {
            "MKKV" => {
                let strict_bolt = entry
                    .get("strict_bolt_geometry")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let page = decode_mkkv_with_options(&bytes, strict_bolt)
                    .unwrap_or_else(|e| panic!("decode {id}: {e}"));
                let version = entry["version"].as_u64().unwrap() as u16;
                assert_eq!(page.is_mixed_v2, version == 2, "{id}");
                assert_eq!(
                    page.scope.as_str(),
                    entry["scope"].as_str().unwrap(),
                    "{id}"
                );
                assert_eq!(
                    page.effective_quant_str(),
                    entry["quant"].as_str().unwrap(),
                    "{id}"
                );
                assert_eq!(
                    page.n_tokens,
                    entry["n_tokens"].as_u64().unwrap() as u32,
                    "{id}"
                );
                assert_eq!(
                    page.n_kv_heads,
                    entry["n_kv_heads"].as_u64().unwrap() as u16,
                    "{id}"
                );

                let reencoded = if page.is_mixed_v2 {
                    encode_mkkv_v2_with_options(&page, strict_bolt).unwrap()
                } else {
                    encode_mkkv_v1_with_options(&page, strict_bolt).unwrap()
                };
                assert_eq!(reencoded, bytes, "re-encode {id} must be byte-exact");

                let (ks, vs) = dequantize_mkkv_page_to_f32(&page).unwrap();
                let mut all_slices: Vec<&[f32]> = Vec::with_capacity(ks.len() * 2);
                for (k, v) in ks.iter().zip(vs.iter()) {
                    all_slices.push(k.as_slice());
                    if !page.scope.is_k_only_mla() {
                        all_slices.push(v.as_slice());
                    }
                }
                assert_eq!(
                    f32_slice_le_sha256(&all_slices),
                    entry["dequant_f32_le_sha256"].as_str().unwrap(),
                    "{id} dequant digest"
                );
            }
            "MHSP" => {
                let page =
                    Qwen4StatePage::decode(&bytes).unwrap_or_else(|e| panic!("decode {id}: {e}"));
                assert_eq!(
                    page.envelope.version,
                    entry["version"].as_u64().unwrap() as u16
                );
                let rquant = page.recurrent_quant().unwrap();
                assert_eq!(rquant.as_str(), entry["recurrent_quant"].as_str().unwrap());
                assert_eq!(
                    page.header.kv_type.as_str(),
                    entry["kv_type"].as_str().unwrap()
                );
                assert_eq!(page.envelope.n_pos, entry["n_pos"].as_u64().unwrap() as u32);
                assert_eq!(page.envelope.tmax, entry["tmax"].as_u64().unwrap() as u32);

                let gdn_states: Vec<&[f32]> = page
                    .layers
                    .iter()
                    .filter_map(|l| l.gdn.as_ref().and_then(|g| g.state.as_deref()))
                    .collect();
                assert_eq!(
                    f32_slice_le_sha256(&gdn_states),
                    entry["decoded_state_f32_le_sha256"].as_str().unwrap(),
                    "{id} gdn state digest"
                );
                let mut kv_vecs: Vec<Vec<f32>> = Vec::new();
                for l in &page.layers {
                    if let (Some(k), Some(v)) = (&l.k_bytes, &l.v_bytes) {
                        kv_vecs.push(
                            dequantize_hybrid_kv_to_f32(
                                k,
                                page.header.kv_type.is_q8_0(),
                                page.envelope.n_pos,
                                page.header.n_kv_heads,
                                page.header.head_dim,
                                "k",
                            )
                            .unwrap(),
                        );
                        kv_vecs.push(
                            dequantize_hybrid_kv_to_f32(
                                v,
                                page.header.kv_type.is_q8_0(),
                                page.envelope.n_pos,
                                page.header.n_kv_heads,
                                page.header.head_dim,
                                "v",
                            )
                            .unwrap(),
                        );
                    }
                }
                let kv_slices: Vec<&[f32]> = kv_vecs.iter().map(|v| v.as_slice()).collect();
                assert_eq!(
                    f32_slice_le_sha256(&kv_slices),
                    entry["decoded_kv_f32_le_sha256"].as_str().unwrap(),
                    "{id} kv digest"
                );
                assert_eq!(
                    f32_slice_le_sha256(&[page.ple_conv.as_slice()]),
                    entry["ple_conv_f32_le_sha256"].as_str().unwrap(),
                    "{id} ple digest"
                );
                if page.envelope.version == HYBRID_STATE_PAGE_VERSION_V3 {
                    assert_eq!(
                        page.envelope.header_bytes as usize, MHSP_V3_HEADER_BYTES,
                        "{id} v3 header_bytes"
                    );
                    let ext = page.multimodal.expect("v3 multimodal ext");
                    assert_eq!(ext.mm_flags, entry["mm_flags"].as_u64().unwrap() as u8);
                    assert_eq!(
                        ext.mrope_delta,
                        entry["mrope_delta"].as_i64().unwrap() as i32
                    );
                    let exp_sec: Vec<u16> = entry["mrope_sec"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap() as u16)
                        .collect();
                    assert_eq!(ext.mrope_sec.as_slice(), exp_sec.as_slice());
                    assert_eq!(
                        ext.next_image_idx,
                        entry["next_image_idx"].as_u64().unwrap() as u8
                    );
                    assert_eq!(
                        mongrelkv::security::bytes_to_hex(&ext.media_digest),
                        entry["media_digest"].as_str().unwrap()
                    );
                    assert_eq!(
                        page.encode_with_quant(rquant).unwrap(),
                        bytes,
                        "{id} v3 bit-exact roundtrip"
                    );
                } else {
                    assert!(
                        page.multimodal.is_none(),
                        "{id} v1/v2 has no multimodal ext"
                    );
                    if rquant == HybridRecurrentQuant::Fp32 {
                        assert_eq!(page.encode().unwrap(), bytes, "{id} v1 bit-exact roundtrip");
                    }
                }
            }
            "CHSP" => {
                let page =
                    CascadeStatePage::decode(&bytes).unwrap_or_else(|e| panic!("decode {id}: {e}"));
                assert_eq!(
                    page.envelope.version,
                    entry["version"].as_u64().unwrap() as u16
                );
                let rquant = page.recurrent_quant().unwrap();
                assert_eq!(rquant.as_str(), entry["recurrent_quant"].as_str().unwrap());
                assert_eq!(
                    page.header.kv_type.as_str(),
                    entry["kv_type"].as_str().unwrap()
                );
                assert_eq!(
                    page.header.rope_dim,
                    entry["rope_dim"].as_u64().unwrap() as u32
                );
                assert_eq!(
                    page.header.rope_dim, 0,
                    "{id} pure-NoPE rope_dim=0 preserved"
                );

                let ssm_slices: Vec<&[f32]> = page
                    .mamba_layers
                    .iter()
                    .map(|l| l.ssm_state.as_slice())
                    .collect();
                assert_eq!(
                    f32_slice_le_sha256(&ssm_slices),
                    entry["decoded_ssm_f32_le_sha256"].as_str().unwrap(),
                    "{id} ssm digest"
                );
                let mut kv_vecs: Vec<Vec<f32>> = Vec::new();
                for l in &page.attn_layers {
                    kv_vecs.push(
                        dequantize_hybrid_kv_to_f32(
                            &l.k_bytes,
                            page.header.kv_type.is_q8_0(),
                            page.envelope.n_pos,
                            page.header.n_kv_heads,
                            page.header.head_dim,
                            "k",
                        )
                        .unwrap(),
                    );
                    kv_vecs.push(
                        dequantize_hybrid_kv_to_f32(
                            &l.v_bytes,
                            page.header.kv_type.is_q8_0(),
                            page.envelope.n_pos,
                            page.header.n_kv_heads,
                            page.header.head_dim,
                            "v",
                        )
                        .unwrap(),
                    );
                }
                let kv_slices: Vec<&[f32]> = kv_vecs.iter().map(|v| v.as_slice()).collect();
                assert_eq!(
                    f32_slice_le_sha256(&kv_slices),
                    entry["decoded_kv_f32_le_sha256"].as_str().unwrap(),
                    "{id} kv digest"
                );
                assert_eq!(
                    f32_slice_le_sha256(&[page.last_hidden.as_slice()]),
                    entry["last_hidden_f32_le_sha256"].as_str().unwrap(),
                    "{id} last_hidden digest"
                );
                if rquant == HybridRecurrentQuant::Fp32 {
                    assert_eq!(page.encode().unwrap(), bytes, "{id} v1 bit-exact roundtrip");
                }
            }
            other => panic!("unexpected format {other}"),
        }
    }
}

fn assert_matches_expected_error(id: &str, exp_err: &str, msg: &str) {
    let lower = msg.to_ascii_lowercase();
    let ok = match exp_err {
        "bad_magic" => lower.contains("magic"),
        "bad_version" => lower.contains("version"),
        "truncated" => {
            lower.contains("truncat") || lower.contains("too short") || lower.contains("size")
        }
        "trailing_bytes" => lower.contains("trailing"),
        "nonzero_flags" => lower.contains("flag"),
        "enable_thinking_forbidden" => lower.contains("enable_thinking") || lower.contains("flag"),
        "invalid_quant_id" => {
            lower.contains("quant") || lower.contains("restricted") || lower.contains("forbidden")
        }
        "unsupported_kv_type" => lower.contains("kv_type") || lower.contains("f32"),
        "non_canonical_int8" => lower.contains("-128") || lower.contains("non-canonical"),
        "negative_scale" => lower.contains("negative"),
        "non_canonical_zero_scale" => lower.contains("zero scale"),
        "non_finite" => lower.contains("non-finite") || lower.contains("finite"),
        "prefix_sha_mismatch" => {
            lower.contains("prefix_token_sha256") || lower.contains("mismatch")
        }
        "invalid_layer_id" => lower.contains("layer") || lower.contains("is_global"),
        "n_pos_exceeds_tmax" => lower.contains("n_pos") || lower.contains("tmax"),
        "invalid_header" => {
            lower.contains("head_dim")
                || lower.contains("header")
                || lower.contains("ssm_inner")
                || lower.contains("layer_pattern")
                || lower.contains("position_contract")
                || lower.contains("printable")
                || lower.contains("power of 2")
        }
        other => panic!("unmapped expected_error {other:?} for fixture {id}"),
    };
    assert!(
        ok,
        "fixture {id}: expected error category {exp_err:?}, got unrelated error: {msg}"
    );
}

#[test]
fn conformance_all_negative_vectors_fail_closed() {
    let cdir = conformance_dir();
    let vectors: Value =
        serde_json::from_slice(&fs::read(cdir.join("vectors.json")).expect("read vectors.json"))
            .expect("parse vectors.json");
    let negs = vectors["negative"].as_array().expect("negative array");
    assert_eq!(negs.len(), 56);

    for entry in negs {
        let id = entry["id"].as_str().unwrap();
        let format = entry["format"].as_str().unwrap();
        let rel = entry["path"].as_str().unwrap();
        let exp_err = entry["expected_error"].as_str().unwrap();
        let bytes = fs::read(cdir.join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));

        let err = match format {
            "ANY" => PageFormat::detect(&bytes).expect_err(&format!("{id} must fail")),
            "MKKV" => {
                let strict_bolt = entry
                    .get("strict_bolt_geometry")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                decode_mkkv_with_options(&bytes, strict_bolt).expect_err(&format!(
                    "{id} must fail closed (strict_bolt={strict_bolt})"
                ))
            }
            "MHSP" => Qwen4StatePage::decode(&bytes).expect_err(&format!("{id} must fail closed")),
            "CHSP" => {
                CascadeStatePage::decode(&bytes).expect_err(&format!("{id} must fail closed"))
            }
            other => panic!("unexpected negative format {other}"),
        };
        assert_matches_expected_error(id, exp_err, &err.to_string());
    }
}

#[test]
fn conformance_security_hmac_bundle_and_negative_policies() {
    let cdir = conformance_dir();
    let vectors: Value =
        serde_json::from_slice(&fs::read(cdir.join("vectors.json")).expect("read vectors.json"))
            .expect("parse vectors.json");

    // 1. Frozen Mindfall Rust HMAC-SHA256 golden manifest (compact AND pretty whitespace-varied)
    let hg = &vectors["security"]["hmac_golden"];
    let m_raw = fs::read(cdir.join(hg["manifest_path"].as_str().unwrap())).unwrap();
    let manifest = parse_manifest_json(&m_raw).unwrap();
    let key = hg["hmac_key_utf8"].as_str().unwrap().as_bytes();
    manifest.verify_hmac(key).unwrap();
    assert_eq!(
        manifest.manifest_hmac_hex.as_deref().unwrap(),
        hg["expected_hmac_hex"].as_str().unwrap()
    );
    assert!(manifest.verify_hmac(b"wrong-hmac-key").is_err());
    let pretty_raw = fs::read(cdir.join(hg["pretty_manifest_path"].as_str().unwrap())).unwrap();
    let pretty_manifest = parse_manifest_json(&pretty_raw).unwrap();
    pretty_manifest.verify_hmac(key).unwrap();

    // 1b. Cross-language cache-salt golden vector + Q8_0 direct-division boundary
    let cs = &vectors["security"]["cache_salt_golden"];
    let cs_pages: Vec<&str> = cs["page_sha256s"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let got_salt = try_compute_prefix_cache_isolation_salt(
        cs["tenant_id"].as_str().unwrap(),
        &cs_pages,
        cs["system_prompt_sha256"].as_str(),
        cs["base_fingerprint"].as_str(),
        cs["pos_offset"].as_u64().unwrap() as u32,
    )
    .unwrap();
    assert_eq!(got_salt, cs["expected_salt"].as_str().unwrap());

    let q8b = &vectors["numeric_parity"]["q8_0_direct_division_boundary"];
    let q8_in: Vec<f32> = q8b["input_f32_32"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let q8_out = quantize_f32_to_q8_0_bytes(&q8_in, "q8 boundary").unwrap();
    assert_eq!(
        mongrelkv::security::bytes_to_hex(&q8_out),
        q8b["expected_q8_0_hex"].as_str().unwrap()
    );

    // 1c. Negative manifest vectors (unknown field, duplicate key, unbound HMAC manifest)
    let unk_raw = fs::read(cdir.join("security/unknown_field_manifest.json")).unwrap();
    assert!(parse_manifest_json(&unk_raw).is_err());
    let dup_raw = fs::read(cdir.join("security/duplicate_key_manifest.json")).unwrap();
    assert!(parse_manifest_json(&dup_raw).is_err());

    // 2. Complete bound security bundle
    let bb = &vectors["security"]["bound_bundle"];
    let page_bytes = fs::read(cdir.join(bb["page_path"].as_str().unwrap())).unwrap();
    let raw_bytes = fs::read(cdir.join(bb["raw_path"].as_str().unwrap())).unwrap();
    let bm =
        parse_manifest_json(&fs::read(cdir.join(bb["manifest_path"].as_str().unwrap())).unwrap())
            .unwrap();
    let unbound_raw = fs::read(cdir.join("security/unbound_hmac_manifest.json")).unwrap();
    let unbound_m = parse_manifest_json(&unbound_raw).unwrap();
    let unbound_pol = PageSecurityPolicy {
        manifest_hmac_key: Some(bb["hmac_key_utf8"].as_str().unwrap().as_bytes().to_vec()),
        ..Default::default()
    };
    assert!(verify_page_security(
        &page_bytes,
        &unbound_pol,
        Some(&unbound_m),
        Some(&raw_bytes),
        None,
        None,
        None,
        None,
    )
    .is_err());
    let bfp = read_base_fingerprint_file(&cdir.join(bb["base_fingerprint_path"].as_str().unwrap()))
        .unwrap();
    assert_eq!(
        bfp.vo_basis_sha256.as_deref(),
        bb["expected_vo_basis_sha256"].as_str()
    );
    assert_eq!(
        bfp.is_oscar_rv_folded,
        Some(bb["expected_is_oscar_rv_folded"].as_bool().unwrap())
    );
    let page = decode_mkkv(&page_bytes).unwrap();
    assert_eq!(
        compute_combined_page_checksum(&raw_bytes, Some(&page_bytes)),
        bb["expected_combined_checksum"].as_str().unwrap()
    );

    let policy = PageSecurityPolicy {
        expected_crc32: Some(bb["expected_crc32"].as_u64().unwrap() as u32),
        expected_sha256: Some(bb["expected_page_sha256"].as_str().unwrap().into()),
        expected_system_prompt_sha256: Some(
            bb["expected_system_prompt_sha256"].as_str().unwrap().into(),
        ),
        expected_base_fingerprint: Some(bb["expected_vo_basis_sha256"].as_str().unwrap().into()),
        expected_is_oscar_rv_folded: Some(true),
        manifest_hmac_key: Some(bb["hmac_key_utf8"].as_str().unwrap().as_bytes().to_vec()),
        require_manifest: true,
        require_system_prompt_sha256: true,
        require_base_fingerprint: true,
        require_checksum: true,
        ..Default::default()
    };
    verify_page_security(
        &page_bytes,
        &policy,
        Some(&bm),
        Some(&raw_bytes),
        Some(&page),
        None,
        bb["expected_system_prompt_sha256"].as_str(),
        bb["expected_vo_basis_sha256"].as_str(),
    )
    .unwrap();

    // Negative security checks:
    // (a) Corrupt CRC32
    let bad_crc_bytes = fs::read(cdir.join("negative/mkkv_corrupt_crc32.mkkv")).unwrap();
    assert!(verify_page_security(
        &bad_crc_bytes,
        &policy,
        Some(&bm),
        Some(&raw_bytes),
        None,
        None,
        None,
        None
    )
    .is_err());

    // (b) Manifest-less provenance bypass (echoing expected_* without manifest) MUST fail closed!
    let prov_policy = PageSecurityPolicy {
        expected_system_prompt_sha256: Some(
            bb["expected_system_prompt_sha256"].as_str().unwrap().into(),
        ),
        expected_base_fingerprint: Some(bb["expected_vo_basis_sha256"].as_str().unwrap().into()),
        ..Default::default()
    };
    assert!(verify_page_security(
        &page_bytes,
        &prov_policy,
        None,
        None,
        Some(&page),
        None,
        bb["expected_system_prompt_sha256"].as_str(),
        bb["expected_vo_basis_sha256"].as_str(),
    )
    .is_err());

    // (c) Wrong system_prompt_sha256
    let mut bad_sys = policy.clone();
    bad_sys.expected_system_prompt_sha256 = Some("0".repeat(64));
    assert!(verify_page_security(
        &page_bytes,
        &bad_sys,
        Some(&bm),
        Some(&raw_bytes),
        Some(&page),
        None,
        None,
        None,
    )
    .is_err());

    // (d) Wrong vo_basis_sha256
    let mut bad_bfp = policy.clone();
    bad_bfp.expected_base_fingerprint = Some("f".repeat(64));
    assert!(verify_page_security(
        &page_bytes,
        &bad_bfp,
        Some(&bm),
        Some(&raw_bytes),
        Some(&page),
        None,
        None,
        None,
    )
    .is_err());

    // (e) Missing .raw when manifest declares checksum
    assert!(verify_page_security(
        &page_bytes,
        &policy,
        Some(&bm),
        None,
        Some(&page),
        None,
        None,
        None,
    )
    .is_err());

    // (f) enable_thinking=true in manifest
    let mut bad_et = bm.clone();
    bad_et.enable_thinking = Some(true);
    let mut et_pol = policy.clone();
    et_pol.manifest_hmac_key = None;
    assert!(verify_page_security(
        &page_bytes,
        &et_pol,
        Some(&bad_et),
        Some(&raw_bytes),
        Some(&page),
        None,
        None,
        None,
    )
    .is_err());
}

#[test]
fn conformance_rope_vectors_match_tolerance_and_preserve_unrotated_bits() {
    let cdir = conformance_dir();
    let vectors: Value =
        serde_json::from_slice(&fs::read(cdir.join("vectors.json")).expect("read vectors.json"))
            .expect("parse vectors.json");
    for entry in vectors["rope"].as_array().unwrap() {
        let id = entry["id"].as_str().unwrap();
        let style = match entry["style"].as_str().unwrap() {
            "gemma4_proportional" => RopeStyle::Gemma4Proportional,
            "neox" => RopeStyle::NeoX,
            "norm" => RopeStyle::Norm,
            other => panic!("unknown style {other}"),
        };
        let hd = entry["head_dim"].as_u64().unwrap() as usize;
        let rd = entry["rope_dim"].as_u64().unwrap() as usize;
        let base = entry["rope_base"].as_f64().unwrap();
        let fscale = entry["freq_scale"].as_f64().unwrap();
        let delta = entry["delta_pos"].as_i64().unwrap() as i128;
        let tol = entry["max_abs_tol"].as_f64().unwrap() as f32;

        let inp = load_f32_le_file(&cdir.join(entry["input_f32_path"].as_str().unwrap()));
        let exp = load_f32_le_file(&cdir.join(entry["expected_f32_path"].as_str().unwrap()));
        let got = rebase_rope_keys_f32(&inp, hd, delta, rd, base, style, fscale, None, false, 0.0)
            .unwrap();
        assert_eq!(got.len(), exp.len(), "{id}");
        for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            assert!((g - e).abs() <= tol, "{id}[{i}]: {g} vs {e}");
        }
        // Unrotated coordinate ranges must be bit-identical to input.
        for range in entry["unrotated_exact_ranges"].as_array().unwrap() {
            let lo = range[0].as_u64().unwrap() as usize;
            let hi = range[1].as_u64().unwrap() as usize;
            for (v_in, v_out) in inp.chunks_exact(hd).zip(got.chunks_exact(hd)) {
                for j in lo..hi {
                    assert_eq!(
                        v_out[j].to_bits(),
                        v_in[j].to_bits(),
                        "{id} unrotated dim {j} altered"
                    );
                }
            }
        }
        // Guard checks: post-RoPE K-norm and non-zero ext_factor fail closed on non-zero delta.
        assert!(
            rebase_rope_keys_f32(&inp, hd, delta, rd, base, style, 1.0, None, true, 0.0).is_err()
        );
        assert!(
            rebase_rope_keys_f32(&inp, hd, delta, rd, base, style, 1.0, None, false, 0.25).is_err()
        );
    }
}

#[test]
fn signed_int4_twos_complement_full_range_and_hybrid_compression_ratios() {
    // Explicitly test every signed 4-bit two's-complement nibble in [-8, 7].
    let scale = f16_to_f32(f32_to_f16(0.5));
    let mut packed = Vec::with_capacity(16);
    for pair in 0..16 {
        let q0 = ((pair * 2) as i8 % 16) - 8; // spans -8..7
        let q1 = ((pair * 2 + 1) as i8 % 16) - 8;
        packed.push(((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4));
    }
    let scales = f32_to_f16(0.5).to_le_bytes();
    let decoded =
        dequantize_mkkv_tensor_to_f32(&packed, &scales, KvQuantKind::Int4Group32, 32).unwrap();
    for (idx, &v) in decoded.iter().enumerate() {
        let exp_q = (idx as i32 % 16) - 8;
        assert_eq!(v, (exp_q as f32) * scale, "nibble idx {idx}");
    }

    // Verify quantization roundtrip for exact dyadic values.
    let vals: Vec<f32> = (0i32..64).map(|i| (i - 32) as f32 * 0.125).collect();
    let (d8, s8) = quantize_mkkv_tensor(&vals, KvQuantKind::Int8Group32).unwrap();
    let rt8 = dequantize_mkkv_tensor_to_f32(&d8, &s8, KvQuantKind::Int8Group32, 64).unwrap();
    for (&a, &b) in vals.iter().zip(rt8.iter()) {
        assert!((a - b).abs() < 0.05, "{a} vs {b}");
    }

    // Verify MHSP v2 (~3.22x on recurrent-heavy Qwen4 geometry) and CHSP v2 (~3.42x on Cascade 3).
    let q_hdr = Qwen4Header {
        hidden: 64,
        n_layers: 4,
        n_qsa: 1,
        n_gdn: 3,
        n_kv_heads: 2,
        head_dim: 64,
        idx_hd: 16,
        idx_kpool: 2,
        ple_index: 1,
        hc: 1,
        gdn_nk: 4,
        gdn_nv: 16,
        gdn_dk: 64,
        gdn_dv: 64,
        gdn_dconv: 4,
        ple_conv_k: 2,
        ple_ngram: 1,
        vocab: 256,
        kv_type: Qwen4KvType::Q8_0,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let kv_bytes = q_hdr.kv_tensor_bytes(4).unwrap();
    let q_layers = vec![
        Qwen4LayerState {
            row: Qwen4LayerRow {
                layer_id: 0,
                layer_type: MHSP_LAYER_TYPE_QSA,
                presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                pool_stride: 2,
                n_pool: 2,
                reserved: 0,
            },
            k_bytes: Some(vec![0; kv_bytes]),
            v_bytes: Some(vec![0; kv_bytes]),
            indexer: Some(Qwen4IndexerState {
                ring: vec![0.25; MHSP_INDEXER_RING_ENTRIES * 16],
                pooled_keys: vec![0.25; 2 * 16],
            }),
            gdn: None,
        },
        Qwen4LayerState {
            row: Qwen4LayerRow {
                layer_id: 1,
                layer_type: MHSP_LAYER_TYPE_GDN,
                presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride: 1,
                n_pool: 4,
                reserved: 0,
            },
            k_bytes: None,
            v_bytes: None,
            indexer: None,
            gdn: Some(Qwen4GdnState {
                conv_state: Some(vec![0.125; q_hdr.gdn_conv_elements().unwrap()]),
                state: Some(vec![0.25; q_hdr.gdn_state_elements().unwrap()]),
            }),
        },
        Qwen4LayerState {
            row: Qwen4LayerRow {
                layer_id: 2,
                layer_type: MHSP_LAYER_TYPE_GDN,
                presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride: 1,
                n_pool: 4,
                reserved: 0,
            },
            k_bytes: None,
            v_bytes: None,
            indexer: None,
            gdn: Some(Qwen4GdnState {
                conv_state: Some(vec![0.125; q_hdr.gdn_conv_elements().unwrap()]),
                state: Some(vec![0.25; q_hdr.gdn_state_elements().unwrap()]),
            }),
        },
        Qwen4LayerState {
            row: Qwen4LayerRow {
                layer_id: 3,
                layer_type: MHSP_LAYER_TYPE_GDN,
                presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride: 1,
                n_pool: 4,
                reserved: 0,
            },
            k_bytes: None,
            v_bytes: None,
            indexer: None,
            gdn: Some(Qwen4GdnState {
                conv_state: Some(vec![0.125; q_hdr.gdn_conv_elements().unwrap()]),
                state: Some(vec![0.25; q_hdr.gdn_state_elements().unwrap()]),
            }),
        },
    ];
    let tok_hist = vec![1, 2, 3, 4];
    let tok_hist_le: Vec<u8> = tok_hist
        .iter()
        .flat_map(|&t: &i32| (t as u32).to_le_bytes())
        .collect();
    let q_page = Qwen4StatePage {
        envelope: HybridEnvelope::new(
            HybridFamily::Qwen4,
            4,
            32,
            [1; 32],
            [2; 32],
            [3; 32],
            sha256_bytes(&tok_hist_le),
        ),
        ple_conv: vec![0.0; q_hdr.ple_conv_elements().unwrap()],
        tok_hist,
        last_h_nextn: vec![0.0; q_hdr.nextn_elements().unwrap()],
        header: q_hdr,
        multimodal: None,
        layers: q_layers,
    };
    let q_v1 = q_page.encode().unwrap();
    let q_v2 = q_page
        .encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .unwrap();
    let q_ratio = (q_v1.len() as f64) / (q_v2.len() as f64);
    assert!(
        q_ratio > 2.8,
        "MHSP v2 compression ratio {q_ratio:.2}x too low"
    );

    // CHSP v2 compression ratio
    let c_hdr = CascadeHeader {
        hidden: 64,
        n_mamba: 4,
        n_attn: 1,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        rope_dim: 0,
        ssm_conv_kernel: 4,
        ssm_inner_size: 256,
        ssm_n_groups: 2,
        ssm_state_size: 128,
        ssm_n_heads: 8,
        ssm_head_dim: 32,
        kv_type: CascadeKvType::Q8_0,
        last_hidden_valid: 1,
        position_contract: b"pure_nope".to_vec(),
        layer_pattern: b"MMMMA".to_vec(),
    };
    let c_conv_el = c_hdr.conv_elements().unwrap();
    let c_ssm_el = c_hdr.ssm_elements().unwrap();
    let c_kv_bytes = c_hdr.attn_tensor_bytes(4).unwrap();
    let c_page = CascadeStatePage {
        envelope: HybridEnvelope::new(
            HybridFamily::Cascade,
            4,
            32,
            [1; 32],
            [2; 32],
            [3; 32],
            [4; 32],
        ),
        mamba_layers: (0..4)
            .map(|_| CascadeMambaLayer {
                conv_state: vec![0.125; c_conv_el],
                ssm_state: vec![0.25; c_ssm_el],
            })
            .collect(),
        attn_layers: vec![CascadeAttnLayer {
            k_bytes: vec![0; c_kv_bytes],
            v_bytes: vec![0; c_kv_bytes],
        }],
        last_hidden: vec![0.0; 64],
        header: c_hdr,
    };
    let c_v1 = c_page.encode().unwrap();
    let c_v2 = c_page
        .encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .unwrap();
    let c_ratio = (c_v1.len() as f64) / (c_v2.len() as f64);
    assert!(
        c_ratio > 3.0,
        "CHSP v2 compression ratio {c_ratio:.2}x too low"
    );
}

#[test]
fn path_confinement_symlink_traversal_and_isolation_salts() {
    let tmp = tempfile::tempdir().unwrap();
    let allowed = tmp.path().join("allowed");
    let outside = tmp.path().join("outside");
    fs::create_dir_all(&allowed).unwrap();
    fs::create_dir_all(&outside).unwrap();

    let good_file = allowed.join("page.mkkv");
    fs::write(&good_file, b"payload").unwrap();
    let secret_file = outside.join("secret.mkkv");
    fs::write(&secret_file, b"secret").unwrap();

    // Allowed regular file resolves and reads cleanly.
    let resolved = resolve_confined_path(
        std::path::Path::new("page.mkkv"),
        std::slice::from_ref(&allowed),
    )
    .unwrap();
    assert_eq!(
        read_bounded_regular_file(&resolved, 64).unwrap(),
        b"payload"
    );
    // Oversized file fails closed.
    assert!(read_bounded_regular_file(&resolved, 4).is_err());

    // Traversal, NUL byte, empty allowed_dirs, and escaping paths all fail closed.
    assert!(resolve_confined_path(
        std::path::Path::new("../outside/secret.mkkv"),
        std::slice::from_ref(&allowed)
    )
    .is_err());
    assert!(resolve_confined_path(&secret_file, std::slice::from_ref(&allowed)).is_err());
    assert!(resolve_confined_path(
        std::path::Path::new("bad\0name"),
        std::slice::from_ref(&allowed)
    )
    .is_err());
    assert!(resolve_confined_path(std::path::Path::new("page.mkkv"), &[]).is_err());

    #[cfg(unix)]
    {
        let link = allowed.join("escape.mkkv");
        std::os::unix::fs::symlink(&secret_file, &link).unwrap();
        assert!(resolve_confined_path(
            std::path::Path::new("escape.mkkv"),
            std::slice::from_ref(&allowed)
        )
        .is_err());
        assert!(read_bounded_regular_file(&link, 64).is_err());
    }

    // Prefix-cache isolation salt + spoofing escape + constant-time comparison + HMAC.
    let s1 =
        compute_prefix_cache_isolation_salt("tenant_a", &["aa"], Some("sys1"), Some("bfp1"), 0);
    let s2 =
        compute_prefix_cache_isolation_salt("tenant_b", &["aa"], Some("sys1"), Some("bfp1"), 0);
    assert!(s1.starts_with("mongrelkv:"));
    assert_ne!(s1, s2);
    assert_eq!(
        escape_standard_cache_salt("mongrelkv:spoof"),
        "standard:mongrelkv:spoof"
    );
    assert_eq!(escape_standard_cache_salt("normal_salt"), "normal_salt");
    assert!(constant_time_eq(b"abc", b"abc"));
    assert!(!constant_time_eq(b"abc", b"abd"));
    assert_eq!(
        hmac_sha256_hex(b"key", b"The quick brown fox jumps over the lazy dog").unwrap(),
        "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8"
    );
    assert!(hmac_sha256_hex(b"", b"msg").is_err());

    // Descriptor-pinned TOCTOU-free confined loader works on regular files & rejects escapes/symlinks.
    assert_eq!(
        read_confined_file(
            std::path::Path::new("page.mkkv"),
            std::slice::from_ref(&allowed),
            64
        )
        .unwrap(),
        b"payload"
    );
    assert!(read_confined_file(
        std::path::Path::new("../outside/secret.mkkv"),
        std::slice::from_ref(&allowed),
        64
    )
    .is_err());
    assert!(read_confined_file(
        std::path::Path::new("page.mkkv"),
        std::slice::from_ref(&allowed),
        4
    )
    .is_err());
    // Cache salt rejects embedded NUL bytes.
    assert!(try_compute_prefix_cache_isolation_salt("t\0a", &["aa"], None, None, 0).is_err());
    // Debug redacts HMAC key material.
    let dbg_pol = format!(
        "{:?}",
        PageSecurityPolicy {
            manifest_hmac_key: Some(b"super-secret-hmac-key".to_vec()),
            ..Default::default()
        }
    );
    assert!(!dbg_pol.contains("super-secret-hmac-key"));
    assert!(dbg_pol.contains("[REDACTED]"));

    // Confirm empty-bolt MKKV encode fails closed on invalid n_tokens=0.
    let bad_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens: 0,
        n_kv_heads: BOLT_KV_HEADS,
        is_mixed_v2: false,
        layers: vec![MkkvLayer {
            layer_id: 5,
            head_dim: BOLT_GLOBAL_HEAD_DIM,
            is_global: true,
            quant: None,
            k_data: vec![],
            v_data: vec![],
            k_scales_f16: vec![],
            v_scales_f16: vec![],
        }],
    };
    assert!(encode_mkkv_v1(&bad_page).is_err());
}

#[test]
fn hybrid_subnormal_clamp_partial_tail_and_envelope_fingerprints() {
    // Test partial tail (33 elements = 32-element group + 1-element tail) AND
    // FP16 subnormal clamp (weak magnitude 2^-23 preserved with s_bits=0x0001).
    let c_hdr = CascadeHeader {
        hidden: 4,
        n_mamba: 1,
        n_attn: 0,
        n_heads: 1,
        n_kv_heads: 1,
        head_dim: 32,
        rope_dim: 0,
        ssm_conv_kernel: 2,
        ssm_inner_size: 1,
        ssm_n_groups: 1,
        ssm_state_size: 33, // 1 * 1 * 33 = 33 elements (non-multiple of 32!)
        ssm_n_heads: 1,
        ssm_head_dim: 1,
        kv_type: CascadeKvType::F16,
        last_hidden_valid: 1,
        position_contract: b"pure_nope".to_vec(),
        layer_pattern: b"M".to_vec(),
    };
    let mut ssm = vec![0.0f32; 33];
    // Group 0: weak subnormal-clamped value 2^-23 (~1.19e-7) -> raw_scale = 2^-23 / 127 < 2^-24
    // -> clamped to smallest positive FP16 subnormal 0x0001 (2^-24), q = 2, restored = 2^-23!
    ssm[0] = 2.0f32.powi(-23);
    // Tail group 1 (len 1): exact 0.5
    ssm[32] = 0.5;
    let env = HybridEnvelope::new(
        HybridFamily::Cascade,
        2,
        16,
        [0xAA; 32],
        [0xBB; 32],
        [0xCC; 32],
        [0xDD; 32],
    );
    let page = CascadeStatePage {
        envelope: env,
        mamba_layers: vec![CascadeMambaLayer {
            conv_state: vec![0.25; c_hdr.conv_elements().unwrap()],
            ssm_state: ssm,
        }],
        attn_layers: vec![],
        last_hidden: vec![0.5; 4],
        header: c_hdr,
    };
    let wire = page
        .encode_with_quant(HybridRecurrentQuant::Int8Group32)
        .unwrap();
    let dec = CascadeStatePage::decode(&wire).unwrap();
    assert_eq!(dec.mamba_layers[0].ssm_state.len(), 33);
    assert!(
        (dec.mamba_layers[0].ssm_state[0] - 2.0f32.powi(-23)).abs() < 1e-8,
        "subnormal-clamped weak association must survive Int8Group32"
    );
    assert!((dec.mamba_layers[0].ssm_state[32] - 0.5).abs() < 1e-2);

    // HybridEnvelope::verify_fingerprints & complete 4-digest verify_serving_contract
    dec.envelope
        .verify_fingerprints(Some(&[0xAA; 32]), Some(&[0xBB; 32]), Some(&[0xCC; 32]))
        .unwrap();
    dec.envelope
        .verify_serving_contract(&[0xAA; 32], &[0xBB; 32], &[0xCC; 32], &[0xDD; 32])
        .unwrap();
    assert!(dec
        .envelope
        .verify_serving_contract(&[0xAA; 32], &[0xBB; 32], &[0x00; 32], &[0xDD; 32])
        .is_err());
    assert!(dec
        .envelope
        .verify_serving_contract(&[0xAA; 32], &[0xBB; 32], &[0xCC; 32], &[0x00; 32])
        .is_err());
    assert!(dec
        .envelope
        .verify_fingerprints(None, Some(&[0xBB; 32]), None)
        .is_err());
    assert!(dec
        .envelope
        .verify_fingerprints(Some(&[0xAA; 32]), None, None)
        .is_err());
    assert!(dec
        .envelope
        .verify_fingerprints(Some(&[0xAA; 32]), Some(&[0xBB; 32]), Some(&[0x00; 32]))
        .is_err());
}

#[test]
fn security_fifo_intermediate_symlink_manifestless_fp_and_quant_none() {
    let cdir = conformance_dir();

    // 1. Intermediate directory symlink, intra-dir leaf symlink, and POSIX FIFO DoS checks.
    let tmp = tempfile::tempdir().unwrap();
    let allowed = tmp.path().join("allowed");
    let outside = tmp.path().join("outside");
    let real_sub = allowed.join("real_sub");
    fs::create_dir_all(&real_sub).unwrap();
    fs::create_dir_all(&outside).unwrap();

    let real_page = real_sub.join("good.mkkv");
    fs::write(&real_page, b"ok").unwrap();
    let outside_page = outside.join("secret.mkkv");
    fs::write(&outside_page, b"secret").unwrap();

    // Legitimate nested file (no symlinks anywhere) resolves cleanly (both relative and absolute).
    let ok_rel = resolve_confined_path(
        std::path::Path::new("real_sub/good.mkkv"),
        std::slice::from_ref(&allowed),
    )
    .unwrap();
    assert_eq!(read_bounded_regular_file(&ok_rel, 64).unwrap(), b"ok");
    let ok_abs = resolve_confined_path(&real_page, std::slice::from_ref(&allowed)).unwrap();
    assert_eq!(ok_abs, ok_rel);

    #[cfg(unix)]
    {
        // Intermediate directory symlink escaping outside AND staying inside allowed_dirs MUST fail.
        let sub_link_out = allowed.join("sub_link_out");
        std::os::unix::fs::symlink(&outside, &sub_link_out).unwrap();
        assert!(resolve_confined_path(
            std::path::Path::new("sub_link_out/secret.mkkv"),
            std::slice::from_ref(&allowed)
        )
        .is_err());
        assert!(resolve_confined_path(
            &sub_link_out.join("secret.mkkv"),
            std::slice::from_ref(&allowed)
        )
        .is_err());

        let sub_link_in = allowed.join("sub_link_in");
        std::os::unix::fs::symlink(&real_sub, &sub_link_in).unwrap();
        assert!(resolve_confined_path(
            std::path::Path::new("sub_link_in/good.mkkv"),
            std::slice::from_ref(&allowed)
        )
        .is_err());

        // Intra-dir leaf symlink MUST fail.
        let intra_leaf = allowed.join("intra_leaf.mkkv");
        std::os::unix::fs::symlink(&real_page, &intra_leaf).unwrap();
        assert!(resolve_confined_path(
            std::path::Path::new("intra_leaf.mkkv"),
            std::slice::from_ref(&allowed)
        )
        .is_err());

        // POSIX FIFO (named pipe) MUST fail closed immediately without blocking!
        let fifo_path = allowed.join("hang.fifo");
        let c_path = std::ffi::CString::new(fifo_path.to_str().unwrap()).unwrap();
        let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");
        let fifo_err = read_bounded_regular_file(&fifo_path, 64);
        assert!(fifo_err.is_err(), "FIFO must fail closed immediately");
    }

    // 2. Manifest-less expected model/tokenizer/adapter/prefix fingerprints MUST fail closed on MKKV.
    let int4_bytes = fs::read(cdir.join("positive/mkkv_v1_int4_g32.mkkv")).unwrap();
    let int4_page = decode_mkkv(&int4_bytes).unwrap();
    for pol in [
        PageSecurityPolicy {
            expected_model_fingerprint: Some("model-v1".into()),
            ..Default::default()
        },
        PageSecurityPolicy {
            expected_tokenizer_fingerprint: Some("tok-v1".into()),
            ..Default::default()
        },
        PageSecurityPolicy {
            expected_adapter_fingerprint: Some("adp-v1".into()),
            ..Default::default()
        },
        PageSecurityPolicy {
            expected_prefix_token_sha256: Some("a".repeat(64)),
            ..Default::default()
        },
    ] {
        assert!(verify_page_security(
            &int4_bytes,
            &pol,
            None,
            None,
            Some(&int4_page),
            None,
            None,
            None
        )
        .is_err());
    }

    // 3. manifest.quantization == "none" is permitted ONLY for BF16, NOT int4/int8/mixed_v2!
    let bf16_bytes = fs::read(cdir.join("positive/mkkv_v1_bf16.mkkv")).unwrap();
    let bf16_page = decode_mkkv(&bf16_bytes).unwrap();
    let int8_bytes = fs::read(cdir.join("positive/mkkv_v1_int8_g32.mkkv")).unwrap();
    let int8_page = decode_mkkv(&int8_bytes).unwrap();
    let v2_bytes = fs::read(cdir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv")).unwrap();
    let v2_page = decode_mkkv(&v2_bytes).unwrap();

    let m_none = MemoryPageManifest {
        quantization: "none".into(),
        layer_set: vec![5, 11, 17, 23],
        ..Default::default()
    };
    let empty_pol = PageSecurityPolicy::default();
    verify_page_security(
        &bf16_bytes,
        &empty_pol,
        Some(&m_none),
        None,
        Some(&bf16_page),
        None,
        None,
        None,
    )
    .expect("manifest quantization='none' must be allowed for uniform BF16");
    for (bytes, page, label) in [
        (&int4_bytes, &int4_page, "int4_g32"),
        (&int8_bytes, &int8_page, "int8_g32"),
        (&v2_bytes, &v2_page, "mixed_v2"),
    ] {
        assert!(
            verify_page_security(
                bytes,
                &empty_pol,
                Some(&m_none),
                None,
                Some(page),
                None,
                None,
                None,
            )
            .is_err(),
            "manifest quantization='none' must fail closed on {label}"
        );
    }

    // 4. Generic relaxed MKKV BF16 odd head_dim=13 works, while spoofed is_global fails even relaxed.
    let odd_vals = vec![0.25f32; 2 * 13];
    let (kd, ks) = quantize_mkkv_tensor(&odd_vals, KvQuantKind::Bf16).unwrap();
    let odd_page = MkkvPage {
        scope: MongrelKvScope::Donor23Only,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens: 2,
        n_kv_heads: 1,
        is_mixed_v2: false,
        layers: vec![MkkvLayer {
            layer_id: 23,
            head_dim: 13,
            is_global: true,
            quant: None,
            k_data: kd.clone(),
            v_data: kd,
            k_scales_f16: ks.clone(),
            v_scales_f16: ks,
        }],
    };
    let odd_wire = encode_mkkv_v1_with_options(&odd_page, false).unwrap();
    let odd_dec = decode_mkkv_with_options(&odd_wire, false).unwrap();
    assert_eq!(odd_dec.layers[0].head_dim, 13);
    assert!(decode_mkkv(&odd_wire).is_err());

    let spoof_wire = fs::read(cdir.join("negative/mkkv_spoofed_is_global.mkkv")).unwrap();
    assert!(decode_mkkv_with_options(&spoof_wire, false).is_err());

    // 5. PartialRopeDeltaTable rejects mutated inconsistent cos/sin lengths and delta > 2^53-1; atomic failure!
    let mut bad_tbl = PartialRopeDeltaTable::new(4, 8, 4, 10_000.0).unwrap();
    bad_tbl.sin.pop();
    let mut k_vec = vec![1.0f32; 8];
    assert!(bad_tbl.apply_in_place(&mut k_vec).is_err());
    assert!(PartialRopeDeltaTable::new(MAX_ROPE_DELTA_POS + 1, 8, 4, 10_000.0).is_err());
    let mut atom_keys = vec![1.0f32; 16];
    atom_keys[15] = f32::NAN;
    let good_tbl = PartialRopeDeltaTable::new(4, 8, 4, 10_000.0).unwrap();
    assert!(good_tbl.apply_batch_in_place(&mut atom_keys).is_err());
    assert_eq!(
        atom_keys[0], 1.0f32,
        "atomic RoPE failure must not mutate earlier keys"
    );

    // 6. MHSP rejects PRESENCE_INDEXER with header idx_hd == 0 on both encode and decode,
    //    even when wire payload_bytes matches the zero-width indexer section exactly.
    let mhsp_ok_bytes = fs::read(cdir.join("positive/mhsp_v1.mhsp")).unwrap();
    let mut bad_idx_page = Qwen4StatePage::decode(&mhsp_ok_bytes).unwrap();
    assert!(
        bad_idx_page
            .layers
            .iter()
            .any(|l| (l.row.presence & MHSP_PRESENCE_INDEXER) != 0),
        "positive mhsp_v1 fixture must include an indexer layer"
    );
    let idx_hd = bad_idx_page.header.idx_hd as usize;
    let mut idx_section_bytes = 0usize;
    let mut kv_section_bytes = 0usize;
    let kv_bytes = bad_idx_page
        .header
        .kv_tensor_bytes(bad_idx_page.envelope.n_pos)
        .unwrap();
    for l in &bad_idx_page.layers {
        if (l.row.presence & MHSP_PRESENCE_KV) != 0 {
            kv_section_bytes += 2 * kv_bytes;
        }
        if (l.row.presence & MHSP_PRESENCE_INDEXER) != 0 {
            idx_section_bytes += (MHSP_INDEXER_RING_ENTRIES + l.row.n_pool as usize) * idx_hd * 4;
        }
    }
    let idx_start = 228 + bad_idx_page.layers.len() * 16 + kv_section_bytes;
    let mut bad_idx_wire = Vec::with_capacity(mhsp_ok_bytes.len() - idx_section_bytes);
    bad_idx_wire.extend_from_slice(&mhsp_ok_bytes[..idx_start]);
    bad_idx_wire.extend_from_slice(&mhsp_ok_bytes[idx_start + idx_section_bytes..]);
    let new_payload = (bad_idx_wire.len() - 228) as u32;
    bad_idx_wire[12..16].copy_from_slice(&new_payload.to_le_bytes());
    bad_idx_wire[152 + 24..152 + 28].copy_from_slice(&0u32.to_le_bytes());
    let err = Qwen4StatePage::decode(&bad_idx_wire).unwrap_err();
    assert!(
        err.to_string().contains("idx_hd == 0"),
        "expected explicit idx_hd == 0 error, got: {err}"
    );
    bad_idx_page.header.idx_hd = 0;
    for l in &mut bad_idx_page.layers {
        if let Some(idx) = &mut l.indexer {
            idx.ring.clear();
            idx.pooled_keys.clear();
        }
    }
    assert!(
        bad_idx_page.validate().is_err(),
        "MHSP validate must reject idx_hd == 0 when PRESENCE_INDEXER is set"
    );
}

#[test]
fn rope_in_place_delta0_fast_path_and_direct_bf16_f16_dequant_parity() {
    // 1. rebase_rope_keys_f32_in_place matches allocating API & fast-paths delta_pos == 0.
    let base_keys: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.125).collect();
    let expected_rot = rebase_rope_keys_f32(
        &base_keys,
        16,
        13,
        8,
        1_000_000.0,
        RopeStyle::Gemma4Proportional,
        1.0,
        None,
        false,
        0.0,
    )
    .unwrap();
    let mut in_place = base_keys.clone();
    rebase_rope_keys_f32_in_place(
        &mut in_place,
        16,
        13,
        8,
        1_000_000.0,
        RopeStyle::Gemma4Proportional,
        1.0,
        None,
        false,
        0.0,
    )
    .unwrap();
    assert_eq!(in_place, expected_rot);

    // delta_pos == 0 preserves bits exactly AND still fails closed on NaN & invalid params!
    let mut zero_delta = base_keys.clone();
    rebase_rope_keys_f32_in_place(
        &mut zero_delta,
        16,
        0,
        8,
        1_000_000.0,
        RopeStyle::Gemma4Proportional,
        1.0,
        None,
        true, // post-RoPE K-norm allowed when delta_pos == 0
        0.5,  // finite YaRN ext_factor allowed when delta_pos == 0
    )
    .unwrap();
    assert_eq!(zero_delta, base_keys);

    let mut nan_keys = base_keys.clone();
    nan_keys[17] = f32::NAN;
    assert!(rebase_rope_keys_f32_in_place(
        &mut nan_keys,
        16,
        0,
        8,
        1_000_000.0,
        RopeStyle::Gemma4Proportional,
        1.0,
        None,
        false,
        0.0,
    )
    .is_err());
    assert!(rebase_rope_keys_f32(
        &nan_keys,
        16,
        0,
        8,
        1_000_000.0,
        RopeStyle::Gemma4Proportional,
        1.0,
        None,
        false,
        0.0,
    )
    .is_err());
    assert!(rebase_rope_keys_f32_in_place(
        &mut zero_delta,
        16,
        0,
        8,
        0.5, // invalid rope_base <= 1.0 still rejected on delta_pos == 0!
        RopeStyle::Gemma4Proportional,
        1.0,
        None,
        false,
        0.0,
    )
    .is_err());

    // 2. Direct BF16 and FP16 MKKV dequantization parity across all positive MKKV vectors.
    let cdir = conformance_dir();
    for rel in [
        "positive/mkkv_v1_bf16.mkkv",
        "positive/mkkv_v1_int8_g32.mkkv",
        "positive/mkkv_v1_int4_g32.mkkv",
        "positive/mkkv_v2_mixed_l23q8_restq4.mkkv",
    ] {
        let raw = fs::read(cdir.join(rel)).unwrap();
        let page = decode_mkkv(&raw).unwrap();
        for layer in &page.layers {
            let (ref_k, ref_v) =
                dequantize_mkkv_layer_to_f32(layer, page.quant, page.n_tokens, page.n_kv_heads)
                    .unwrap();
            let (bf_k, bf_v) =
                dequantize_mkkv_layer_to_bf16(layer, page.quant, page.n_tokens, page.n_kv_heads)
                    .unwrap();
            let (f16_k, f16_v) =
                dequantize_mkkv_layer_to_f16(layer, page.quant, page.n_tokens, page.n_kv_heads)
                    .unwrap();
            let exp_bf_k: Vec<u16> = ref_k.iter().map(|&x| f32_to_bf16(x)).collect();
            let exp_bf_v: Vec<u16> = ref_v.iter().map(|&x| f32_to_bf16(x)).collect();
            let exp_f16_k: Vec<u16> = ref_k.iter().map(|&x| f32_to_f16(x)).collect();
            let exp_f16_v: Vec<u16> = ref_v.iter().map(|&x| f32_to_f16(x)).collect();
            assert_eq!(bf_k, exp_bf_k, "{rel} layer {} K bf16", layer.layer_id);
            assert_eq!(bf_v, exp_bf_v, "{rel} layer {} V bf16", layer.layer_id);
            assert_eq!(f16_k, exp_f16_k, "{rel} layer {} K f16", layer.layer_id);
            assert_eq!(f16_v, exp_f16_v, "{rel} layer {} V f16", layer.layer_id);
        }
    }

    // 3. Direct FP16 dequant fails closed on BF16 value > 65504.0 while BF16 succeeds; NaN rejected by both.
    let big_bf16 = f32_to_bf16(100_000.0).to_le_bytes();
    assert_eq!(
        dequantize_mkkv_tensor_to_bf16(&big_bf16, &[], KvQuantKind::Bf16, 1).unwrap(),
        vec![f32_to_bf16(100_000.0)]
    );
    assert!(dequantize_mkkv_tensor_to_f16(&big_bf16, &[], KvQuantKind::Bf16, 1).is_err());

    let nan_bf16 = 0x7FC0u16.to_le_bytes();
    assert!(dequantize_mkkv_tensor_to_bf16(&nan_bf16, &[], KvQuantKind::Bf16, 1).is_err());
    assert!(dequantize_mkkv_tensor_to_f16(&nan_bf16, &[], KvQuantKind::Bf16, 1).is_err());
}

#[test]
fn mkkv_generic_global_scope8_gemma4_30l_60l_and_negatives() {
    assert_eq!(MongrelKvScope::GenericGlobal.to_wire_id(), 8);
    assert_eq!(
        MongrelKvScope::from_wire_id(8).unwrap(),
        MongrelKvScope::GenericGlobal
    );
    assert_eq!(MongrelKvScope::GenericGlobal.as_str(), "generic_global");
    assert!(!MongrelKvScope::GenericGlobal.has_local_layers());
    assert!(MongrelKvScope::GenericGlobal.is_dynamic_layer_set());
    assert_eq!(MKKV_MAX_GENERIC_LAYERS, 64);
    assert!(MongrelKvScope::from_wire_id(99).is_err());
    assert!(MongrelKvScope::from_wire_id(255).is_err());

    let make_layer = |lid: u16,
                      n_tokens: u32,
                      n_kv_heads: u16,
                      head_dim: u16,
                      is_global: bool,
                      quant: KvQuantKind,
                      v2: bool|
     -> MkkvLayer {
        let n_el = (n_tokens as usize) * (n_kv_heads as usize) * (head_dim as usize);
        let k_vals: Vec<f32> = (0..n_el)
            .map(|i| (((i + lid as usize * 7) % 19) as f32 - 9.0) * 0.125)
            .collect();
        let v_vals: Vec<f32> = (0..n_el)
            .map(|i| (((i + lid as usize * 11) % 17) as f32 - 8.0) * 0.0625)
            .collect();
        let (k_data, k_scales_f16) = quantize_mkkv_tensor(&k_vals, quant).unwrap();
        let (v_data, v_scales_f16) = quantize_mkkv_tensor(&v_vals, quant).unwrap();
        MkkvLayer {
            layer_id: lid,
            head_dim,
            is_global,
            quant: if v2 { Some(quant) } else { None },
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        }
    };

    // 1. Gemma 4 30L (gemma-4-26B-A4B): [5,11,17,23,29], 2 KV heads, 512 dim (v1 + v2)
    let lids30 = [5u16, 11, 17, 23, 29];
    let page30_v1 = MkkvPage {
        scope: MongrelKvScope::GenericGlobal,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens: 2,
        n_kv_heads: 2,
        is_mixed_v2: false,
        layers: lids30
            .iter()
            .map(|&lid| make_layer(lid, 2, 2, 512, true, KvQuantKind::Bf16, false))
            .collect(),
    };
    assert!(!page30_v1.has_local_layers());
    // strict_bolt_geometry=true MUST reject scope_id=8
    assert!(encode_mkkv_v1(&page30_v1).is_err());
    let wire30_v1 = encode_mkkv_v1_with_options(&page30_v1, false).unwrap();
    assert_eq!(wire30_v1[6], 8);
    assert!(decode_mkkv(&wire30_v1).is_err());
    let dec30_v1 = decode_mkkv_with_options(&wire30_v1, false).unwrap();
    assert_eq!(dec30_v1, page30_v1);
    assert!(!dec30_v1.has_local_layers());

    let page30_v2 = MkkvPage {
        scope: MongrelKvScope::GenericGlobal,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens: 2,
        n_kv_heads: 2,
        is_mixed_v2: true,
        layers: lids30
            .iter()
            .map(|&lid| {
                let q = if lid == 29 {
                    KvQuantKind::Int8Group32
                } else {
                    KvQuantKind::Int4Group32
                };
                make_layer(lid, 2, 2, 512, true, q, true)
            })
            .collect(),
    };
    assert!(encode_mkkv_v2(&page30_v2).is_err());
    let wire30_v2 = encode_mkkv_v2_with_options(&page30_v2, false).unwrap();
    assert_eq!(wire30_v2[6], 8);
    assert!(decode_mkkv(&wire30_v2).is_err());
    let dec30_v2 = decode_mkkv_with_options(&wire30_v2, false).unwrap();
    assert_eq!(dec30_v2, page30_v2);
    assert!(!dec30_v2.has_local_layers());

    // 2. Gemma 4 60L (gemma-4-31B): [5,11,17,23,29,35,41,47,53,59], 4 KV heads, 512 dim
    let lids60 = [5u16, 11, 17, 23, 29, 35, 41, 47, 53, 59];
    let page60_v2 = MkkvPage {
        scope: MongrelKvScope::GenericGlobal,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens: 2,
        n_kv_heads: 4,
        is_mixed_v2: true,
        layers: lids60
            .iter()
            .map(|&lid| {
                let q = if lid == 59 {
                    KvQuantKind::Int8Group32
                } else {
                    KvQuantKind::Int4Group32
                };
                make_layer(lid, 2, 4, 512, true, q, true)
            })
            .collect(),
    };
    let wire60_v2 = encode_mkkv_v2_with_options(&page60_v2, false).unwrap();
    assert!(decode_mkkv(&wire60_v2).is_err());
    let dec60_v2 = decode_mkkv_with_options(&wire60_v2, false).unwrap();
    assert_eq!(dec60_v2, page60_v2);
    assert_eq!(dec60_v2.n_kv_heads, 4);
    assert_eq!(dec60_v2.layers.len(), 10);

    // 3. Gemma 4 E2B ([4,9,14]) & pure-GQA 64-layer max boundary ([0..63])
    let page_e2b = MkkvPage {
        scope: MongrelKvScope::GenericGlobal,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: 1,
        n_kv_heads: 1,
        is_mixed_v2: false,
        layers: [4u16, 9, 14]
            .iter()
            .map(|&lid| make_layer(lid, 1, 1, 64, true, KvQuantKind::Int8Group32, false))
            .collect(),
    };
    let w_e2b = encode_mkkv_v1_with_options(&page_e2b, false).unwrap();
    assert_eq!(decode_mkkv_with_options(&w_e2b, false).unwrap(), page_e2b);

    let page64 = MkkvPage {
        scope: MongrelKvScope::GenericGlobal,
        quant: KvQuantKind::Int4Group32,
        group_size: 32,
        n_tokens: 1,
        n_kv_heads: 1,
        is_mixed_v2: false,
        layers: (0u16..64)
            .map(|lid| make_layer(lid, 1, 1, 32, true, KvQuantKind::Int4Group32, false))
            .collect(),
    };
    let w64 = encode_mkkv_v1_with_options(&page64, false).unwrap();
    assert_eq!(
        decode_mkkv_with_options(&w64, false).unwrap().layers.len(),
        64
    );

    // 4. Encode negatives: unsorted, duplicate, is_global=false, n_layers=0, n_layers=65
    let mut bad_unsorted = page30_v1.clone();
    bad_unsorted.layers.swap(1, 2);
    assert!(encode_mkkv_v1_with_options(&bad_unsorted, false).is_err());

    let mut bad_dup = page30_v1.clone();
    bad_dup.layers[2].layer_id = bad_dup.layers[1].layer_id;
    assert!(encode_mkkv_v1_with_options(&bad_dup, false).is_err());

    let mut bad_local = page30_v1.clone();
    bad_local.layers[0].is_global = false;
    assert!(encode_mkkv_v1_with_options(&bad_local, false).is_err());

    let mut bad_empty = page30_v1.clone();
    bad_empty.layers.clear();
    assert!(encode_mkkv_v1_with_options(&bad_empty, false).is_err());

    let mut bad_65 = page64.clone();
    bad_65.layers.push(make_layer(
        64,
        1,
        1,
        32,
        true,
        KvQuantKind::Int4Group32,
        false,
    ));
    assert!(encode_mkkv_v1_with_options(&bad_65, false).is_err());

    // 5. Wire decode negatives: v1 is_global=0/2, unsorted, duplicate, n_layers=0/65, scope=99/255
    let mut mut_v1 = wire30_v1.clone();
    mut_v1[MKKV_HEADER_BYTES + 4] = 0;
    assert!(decode_mkkv_with_options(&mut_v1, false).is_err());
    mut_v1[MKKV_HEADER_BYTES + 4] = 2;
    assert!(decode_mkkv_with_options(&mut_v1, false).is_err());

    let l1_v1_off = MKKV_HEADER_BYTES + MKKV_V1_LAYER_DESC_BYTES + 2 * (2 * 2 * 512 * 2);
    let mut mut_dup_v1 = wire30_v1.clone();
    mut_dup_v1[l1_v1_off..l1_v1_off + 2].copy_from_slice(&5u16.to_le_bytes());
    assert!(decode_mkkv_with_options(&mut_dup_v1, false).is_err());
    let mut mut_unsorted_v1 = wire30_v1.clone();
    mut_unsorted_v1[l1_v1_off..l1_v1_off + 2].copy_from_slice(&3u16.to_le_bytes());
    assert!(decode_mkkv_with_options(&mut_unsorted_v1, false).is_err());

    let l1_v2_off = MKKV_HEADER_BYTES
        + MKKV_V2_LAYER_DESC_BYTES
        + 2 * (2 * 2 * 512 / 2)
        + 2 * ((2 * 2 * 512 / 32) * 2);
    let mut mut_dup_v2 = wire30_v2.clone();
    mut_dup_v2[l1_v2_off..l1_v2_off + 2].copy_from_slice(&5u16.to_le_bytes());
    assert!(decode_mkkv_with_options(&mut_dup_v2, false).is_err());
    let mut mut_unsorted_v2 = wire30_v2.clone();
    mut_unsorted_v2[l1_v2_off..l1_v2_off + 2].copy_from_slice(&2u16.to_le_bytes());
    assert!(decode_mkkv_with_options(&mut_unsorted_v2, false).is_err());

    for bad_n in [0u16, 65u16] {
        let mut mut_n = wire30_v2.clone();
        mut_n[16..18].copy_from_slice(&bad_n.to_le_bytes());
        assert!(decode_mkkv_with_options(&mut_n, false).is_err());
    }
    for bad_scope in [99u8, 255u8] {
        let mut mut_s = wire30_v2.clone();
        mut_s[6] = bad_scope;
        assert!(decode_mkkv_with_options(&mut_s, false).is_err());
    }
}

#[test]
fn mkkv_generic_mla_scope9_roundtrip_and_negatives() {
    assert_eq!(MongrelKvScope::GenericMla.to_wire_id(), 9);
    assert_eq!(
        MongrelKvScope::from_wire_id(9).unwrap(),
        MongrelKvScope::GenericMla
    );
    assert_eq!(MongrelKvScope::GenericMla.as_str(), "generic_mla");
    assert!(MongrelKvScope::GenericMla.is_dynamic_layer_set());
    assert!(MongrelKvScope::GenericMla.is_k_only_mla());
    assert!(!MongrelKvScope::GenericMla.has_local_layers());
    assert!(MongrelKvScope::from_wire_id(10).is_err());

    let n_tokens = 2u32;
    let n_kv_heads = 1u16;
    let head_dim = 576u16;
    let n_layers = 27u16;
    let n_el = (n_tokens as usize) * (n_kv_heads as usize) * (head_dim as usize);

    let make_mla_layer = |lid: u16, quant: KvQuantKind, v2: bool| -> MkkvLayer {
        let k_vals: Vec<f32> = (0..n_el)
            .map(|i| (((i + lid as usize * 13) % 23) as f32 - 11.0) * 0.125)
            .collect();
        let (k_data, k_scales_f16) = quantize_mkkv_tensor(&k_vals, quant).unwrap();
        MkkvLayer {
            layer_id: lid,
            head_dim,
            is_global: true,
            quant: if v2 { Some(quant) } else { None },
            k_data,
            v_data: Vec::new(),
            k_scales_f16,
            v_scales_f16: Vec::new(),
        }
    };

    // 1. Canonical INT8_G32 v2 roundtrip (27L DeepSeek-V2-Lite geometry, 1-plane K-only)
    let page_v2_i8 = MkkvPage {
        scope: MongrelKvScope::GenericMla,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: (0..n_layers)
            .map(|lid| make_mla_layer(lid, KvQuantKind::Int8Group32, true))
            .collect(),
    };
    assert_eq!(
        page_v2_i8.decoded_f32_bytes().unwrap(),
        (n_layers as usize) * n_el * 4
    );
    // strict_bolt_geometry=true MUST reject scope_id=9
    assert!(encode_mkkv_v2(&page_v2_i8).is_err());
    let wire_v2_i8 = encode_mkkv_v2_with_options(&page_v2_i8, false).unwrap();
    assert_eq!(wire_v2_i8[6], 9);
    assert!(decode_mkkv(&wire_v2_i8).is_err());
    let dec_v2_i8 = decode_mkkv_with_options(&wire_v2_i8, false).unwrap();
    assert_eq!(dec_v2_i8, page_v2_i8);

    let (ks, vs) = dequantize_mkkv_page_to_f32(&dec_v2_i8).unwrap();
    assert_eq!(ks.len(), n_layers as usize);
    assert_eq!(vs.len(), n_layers as usize);
    for (k, v) in ks.iter().zip(vs.iter()) {
        assert_eq!(k.len(), n_el);
        assert!(v.is_empty());
    }
    let (k_bf16, v_bf16) =
        dequantize_mkkv_layer_to_bf16(&dec_v2_i8.layers[0], dec_v2_i8.quant, n_tokens, n_kv_heads)
            .unwrap();
    assert_eq!(k_bf16.len(), n_el);
    assert!(v_bf16.is_empty());
    let (k_f16, v_f16) =
        dequantize_mkkv_layer_to_f16(&dec_v2_i8.layers[0], dec_v2_i8.quant, n_tokens, n_kv_heads)
            .unwrap();
    assert_eq!(k_f16.len(), n_el);
    assert!(v_f16.is_empty());

    // 2. BF16 and historical INT4_G32 v1 roundtrips
    for (q, gs) in [
        (KvQuantKind::Bf16, 0u16),
        (KvQuantKind::Int8Group32, 32u16),
        (KvQuantKind::Int4Group32, 32u16),
    ] {
        let page_v1 = MkkvPage {
            scope: MongrelKvScope::GenericMla,
            quant: q,
            group_size: gs,
            n_tokens,
            n_kv_heads,
            is_mixed_v2: false,
            layers: (0..4u16).map(|lid| make_mla_layer(lid, q, false)).collect(),
        };
        assert!(encode_mkkv_v1(&page_v1).is_err());
        let wire_v1 = encode_mkkv_v1_with_options(&page_v1, false).unwrap();
        assert_eq!(wire_v1[6], 9);
        let dec_v1 = decode_mkkv_with_options(&wire_v1, false).unwrap();
        assert_eq!(dec_v1, page_v1);
        let (dk, dv) =
            dequantize_mkkv_layer_to_f32(&dec_v1.layers[0], q, n_tokens, n_kv_heads).unwrap();
        assert_eq!(dk.len(), n_el);
        assert!(dv.is_empty());
    }

    // 3. Fail-closed negatives: non-empty v_data / v_scales_f16 on encode, non-zero v_bytes on wire, is_global=false
    let mut bad_v = page_v2_i8.clone();
    bad_v.layers[0].v_data = bad_v.layers[0].k_data.clone();
    assert!(encode_mkkv_v2_with_options(&bad_v, false).is_err());

    let mut bad_vs = page_v2_i8.clone();
    bad_vs.layers[0].v_scales_f16 = bad_vs.layers[0].k_scales_f16.clone();
    assert!(encode_mkkv_v2_with_options(&bad_vs, false).is_err());

    let mut bad_local = page_v2_i8.clone();
    bad_local.layers[0].is_global = false;
    assert!(encode_mkkv_v2_with_options(&bad_local, false).is_err());

    // Wire corruption: set v_bytes (offset +12 in v2 desc) to non-zero
    let mut mut_vlen = wire_v2_i8.clone();
    mut_vlen[MKKV_HEADER_BYTES + 12..MKKV_HEADER_BYTES + 16].copy_from_slice(&4u32.to_le_bytes());
    assert!(decode_mkkv_with_options(&mut_vlen, false).is_err());
}

#[test]
fn parallel_direct_buffer_mhsp_chsp_encode_determinism_and_errors() {
    // 1. Multi-layer MHSP page (12 layers, > 1 MiB -> exercises auto-parallel & forced thread counts)
    let n_pos = 128u32;
    let header = Qwen4Header {
        hidden: 64,
        n_layers: 12,
        n_qsa: 3,
        n_gdn: 9,
        n_kv_heads: 2,
        head_dim: 64,
        idx_hd: 16,
        idx_kpool: 16,
        ple_index: 0,
        hc: 1,
        gdn_nk: 4,
        gdn_nv: 8,
        gdn_dk: 64,
        gdn_dv: 64,
        gdn_dconv: 4,
        ple_conv_k: 4,
        ple_ngram: 1,
        vocab: 32000,
        kv_type: Qwen4KvType::Q8_0,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let mut tok_hist = Vec::with_capacity(n_pos as usize);
    let mut tok_le = Vec::with_capacity(n_pos as usize * 4);
    for i in 0..n_pos {
        let t = ((i * 97 + 3) % header.vocab) as i32;
        tok_hist.push(t);
        tok_le.extend_from_slice(&(t as u32).to_le_bytes());
    }
    let envelope = HybridEnvelope::new_with_quant(
        HybridFamily::Qwen4,
        n_pos,
        4096,
        [0xA1; 32],
        [0xB2; 32],
        [0x00; 32],
        sha256_bytes(&tok_le),
        HybridRecurrentQuant::Int8Group32,
    );
    let kv_bytes = header.kv_tensor_bytes(n_pos).unwrap();
    let ring_el = header.indexer_ring_elements().unwrap();
    let n_pool = n_pos / header.idx_kpool;
    let pooled_el = (n_pool * header.idx_hd) as usize;
    let conv_el = header.gdn_conv_elements().unwrap();
    let state_el = header.gdn_state_elements().unwrap();

    let mut layers = Vec::with_capacity(header.n_layers as usize);
    for i in 0..header.n_layers {
        if i % 4 == 3 {
            let mut k = vec![0u8; kv_bytes];
            let mut v = vec![0u8; kv_bytes];
            for off in (0..kv_bytes).step_by(34) {
                k[off] = 0x00;
                k[off + 1] = 0x3C;
                v[off] = 0x00;
                v[off + 1] = 0x3C;
                for j in 0..32 {
                    k[off + 2 + j] = ((i as usize + off + j) % 90) as u8;
                    v[off + 2 + j] = ((i as usize * 3 + off + j) % 90) as u8;
                }
            }
            layers.push(Qwen4LayerState {
                row: Qwen4LayerRow {
                    layer_id: i as u16,
                    layer_type: MHSP_LAYER_TYPE_QSA,
                    presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                    pool_stride: header.idx_kpool,
                    n_pool,
                    reserved: 0,
                },
                k_bytes: Some(k),
                v_bytes: Some(v),
                indexer: Some(Qwen4IndexerState {
                    ring: (0..ring_el)
                        .map(|j| ((j % 19) as i32 - 9) as f32 * 0.25)
                        .collect(),
                    pooled_keys: (0..pooled_el)
                        .map(|j| ((j % 17) as i32 - 8) as f32 * 0.25)
                        .collect(),
                }),
                gdn: None,
            });
        } else {
            layers.push(Qwen4LayerState {
                row: Qwen4LayerRow {
                    layer_id: i as u16,
                    layer_type: MHSP_LAYER_TYPE_GDN,
                    presence: MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                    pool_stride: header.idx_kpool,
                    n_pool,
                    reserved: 0,
                },
                k_bytes: None,
                v_bytes: None,
                indexer: None,
                gdn: Some(Qwen4GdnState {
                    conv_state: Some(
                        (0..conv_el)
                            .map(|j| (((j + i as usize) % 21) as i32 - 10) as f32 * 0.1)
                            .collect(),
                    ),
                    state: Some(
                        (0..state_el)
                            .map(|j| {
                                if j % 97 == 0 {
                                    0.0
                                } else if j % 53 == 0 {
                                    1e-8
                                } else {
                                    (((j * 7 + i as usize * 13) % 251) as i32 - 125) as f32 * 0.01
                                }
                            })
                            .collect(),
                    ),
                }),
            });
        }
    }
    let page = Qwen4StatePage {
        envelope,
        header,
        multimodal: None,
        layers,
        ple_conv: vec![0.0f32; 3 * 64],
        tok_hist,
        last_h_nextn: vec![0.0f32; 64],
    };

    for quant in [
        HybridRecurrentQuant::Fp32,
        HybridRecurrentQuant::Int8Group32,
        HybridRecurrentQuant::Bf16,
    ] {
        let ref_bytes = page.encode_with_quant_threads(quant, 1).unwrap();
        let ref_sha = sha256_hex(&ref_bytes);
        let decoded = Qwen4StatePage::decode(&ref_bytes).unwrap();
        assert_eq!(decoded.recurrent_quant().unwrap(), quant);

        for threads in [2usize, 4, 8, 0] {
            let par_bytes = page.encode_with_quant_threads(quant, threads).unwrap();
            assert_eq!(sha256_hex(&par_bytes), ref_sha);
            assert_eq!(par_bytes, ref_bytes);
        }
    }

    // Fail-closed NaN error determinism across 1T vs 4T
    let mut bad_page = page.clone();
    bad_page.layers[8]
        .gdn
        .as_mut()
        .unwrap()
        .state
        .as_mut()
        .unwrap()[1234] = f32::NAN;
    assert!(bad_page
        .encode_with_quant_threads(HybridRecurrentQuant::Int8Group32, 1)
        .is_err());
    assert!(bad_page
        .encode_with_quant_threads(HybridRecurrentQuant::Int8Group32, 4)
        .is_err());

    // 2. Multi-layer CHSP page (8 Mamba + 4 Attn layers): 1T vs 4T vs auto bit-exact parity
    let chsp_header = CascadeHeader {
        hidden: 64,
        n_mamba: 8,
        n_attn: 4,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        rope_dim: 0,
        ssm_conv_kernel: 4,
        ssm_inner_size: 64,
        ssm_n_groups: 1,
        ssm_state_size: 32,
        ssm_n_heads: 4,
        ssm_head_dim: 16,
        kv_type: CascadeKvType::F16,
        last_hidden_valid: 1,
        position_contract: b"full_prefix_v1".to_vec(),
        layer_pattern: b"MMMMMMMMAAAA".to_vec(),
    };
    let c_conv_el = chsp_header.conv_elements().unwrap();
    let c_ssm_el = chsp_header.ssm_elements().unwrap();
    let c_attn_b = chsp_header.attn_tensor_bytes(64).unwrap();
    let chsp = CascadeStatePage {
        envelope: HybridEnvelope::new_with_quant(
            HybridFamily::Cascade,
            64,
            4096,
            [0x33; 32],
            [0x44; 32],
            [0x00; 32],
            [0x55; 32],
            HybridRecurrentQuant::Int8Group32,
        ),
        header: chsp_header,
        mamba_layers: (0..8usize)
            .map(|i| CascadeMambaLayer {
                conv_state: (0..c_conv_el)
                    .map(|j| (((j + i) % 15) as i32 - 7) as f32 * 0.1)
                    .collect(),
                ssm_state: (0..c_ssm_el)
                    .map(|j| (((j * 5 + i) % 211) as i32 - 105) as f32 * 0.02)
                    .collect(),
            })
            .collect(),
        attn_layers: (0..4)
            .map(|_| CascadeAttnLayer {
                k_bytes: vec![0u8; c_attn_b],
                v_bytes: vec![0u8; c_attn_b],
            })
            .collect(),
        last_hidden: vec![0.0f32; 64],
    };

    for quant in [
        HybridRecurrentQuant::Fp32,
        HybridRecurrentQuant::Int8Group32,
        HybridRecurrentQuant::Bf16,
    ] {
        let ref_bytes = chsp.encode_with_quant_threads(quant, 1).unwrap();
        let ref_sha = sha256_hex(&ref_bytes);
        for threads in [2usize, 4, 0] {
            let par_bytes = chsp.encode_with_quant_threads(quant, threads).unwrap();
            assert_eq!(sha256_hex(&par_bytes), ref_sha);
            assert_eq!(par_bytes, ref_bytes);
        }
    }

    // 3. Re-encode every golden MHSP and CHSP positive conformance vector under 1T vs 4T
    let conf = conformance_dir();
    for (fname, is_mhsp) in [
        ("positive/mhsp_v1.mhsp", true),
        ("positive/mhsp_v2_int8_g32.mhsp", true),
        ("positive/mhsp_v2_bf16.mhsp", true),
        ("positive/chsp_v1.chsp", false),
        ("positive/chsp_v2_int8_g32.chsp", false),
        ("positive/chsp_v2_bf16.chsp", false),
    ] {
        let golden = fs::read(conf.join(fname)).unwrap();
        let golden_sha = sha256_hex(&golden);
        if is_mhsp {
            let p = Qwen4StatePage::decode(&golden).unwrap();
            let q = p.recurrent_quant().unwrap();
            let b1 = p.encode_with_quant_threads(q, 1).unwrap();
            let b4 = p.encode_with_quant_threads(q, 4).unwrap();
            assert_eq!(sha256_hex(&b1), golden_sha, "{fname} 1T digest");
            assert_eq!(sha256_hex(&b4), golden_sha, "{fname} 4T digest");
            assert_eq!(b1, b4, "{fname} 1T vs 4T bytes");
        } else {
            let p = CascadeStatePage::decode(&golden).unwrap();
            let q = p.recurrent_quant().unwrap();
            let b1 = p.encode_with_quant_threads(q, 1).unwrap();
            let b4 = p.encode_with_quant_threads(q, 4).unwrap();
            assert_eq!(sha256_hex(&b1), golden_sha, "{fname} 1T digest");
            assert_eq!(sha256_hex(&b4), golden_sha, "{fname} 4T digest");
            assert_eq!(b1, b4, "{fname} 1T vs 4T bytes");
        }
    }
}

#[test]
fn mkkv_byte_caps_gemma4_31b_and_limits_enforcement() {
    use mongrelkv::{
        decode_mkkv_with_limits, KvQuantKind, MkkvLayer, MkkvPage, MongrelKvScope,
        HARD_MAX_MKKV_BLOB_BYTES, HARD_MAX_MKKV_DECODED_BYTES, MAX_MKKV_BLOB_BYTES,
        MAX_MKKV_DECODED_BYTES,
    };

    assert_eq!(MAX_MKKV_BLOB_BYTES, 1024 * 1024 * 1024);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(MAX_MKKV_DECODED_BYTES, 4 * 1024 * 1024 * 1024);
    #[cfg(not(target_pointer_width = "64"))]
    assert_eq!(MAX_MKKV_DECODED_BYTES, 1024 * 1024 * 1024);

    // Gemma-4-31B 4,004-token page (~95.8 MiB wire, 656,015,360 B expanded FP32):
    // succeeds under default 1 GiB blob / 4 GiB decoded caps, fails under 256 MiB cap.
    let lids: [u16; 10] = [5, 11, 17, 23, 29, 35, 41, 47, 53, 59];
    let n_tokens: u32 = 4004;
    let n_kv_heads: u16 = 4;
    let hd: u16 = 512;
    let n_el = (n_tokens as usize) * (n_kv_heads as usize) * (hd as usize);
    let scales_len = (n_el / 32) * 2;
    let mut scales_one = Vec::with_capacity(scales_len);
    for _ in 0..(scales_len / 2) {
        scales_one.extend_from_slice(&0x3C00u16.to_le_bytes());
    }
    let q4_zeros = vec![0u8; n_el / 2];
    let q8_zeros = vec![0u8; n_el];
    let mut layers = Vec::with_capacity(lids.len());
    for (idx, &lid) in lids.iter().enumerate() {
        let is_last = idx + 1 == lids.len();
        let (q, data) = if is_last {
            (KvQuantKind::Int8Group32, q8_zeros.clone())
        } else {
            (KvQuantKind::Int4Group32, q4_zeros.clone())
        };
        layers.push(MkkvLayer {
            layer_id: lid,
            head_dim: hd,
            is_global: true,
            quant: Some(q),
            k_data: data.clone(),
            v_data: data,
            k_scales_f16: scales_one.clone(),
            v_scales_f16: scales_one.clone(),
        });
    }
    let page = MkkvPage {
        is_mixed_v2: true,
        scope: MongrelKvScope::GenericGlobal,
        quant: KvQuantKind::Bf16,
        group_size: 0,
        n_kv_heads,
        n_tokens,
        layers,
    };
    let blob = mongrelkv::encode_mkkv_v2_with_options(&page, false).unwrap();
    let decoded = mongrelkv::decode_mkkv_with_options(&blob, false).unwrap();
    assert_eq!(decoded.n_tokens, 4004);
    assert_eq!(decoded.layers.len(), 10);

    // Enforcing legacy 256 MiB decoded limit fails closed with override hint.
    let err = decode_mkkv_with_limits(&blob, false, MAX_MKKV_BLOB_BYTES, 256 * 1024 * 1024)
        .unwrap_err()
        .to_string();
    assert!(err.contains("MONGRELKV_MAX_DECODED_BYTES"), "err={err}");

    // Enforcing tighter blob limit fails closed with override hint.
    let err_b = decode_mkkv_with_limits(&blob, false, blob.len() - 1, MAX_MKKV_DECODED_BYTES)
        .unwrap_err()
        .to_string();
    assert!(err_b.contains("MONGRELKV_MAX_BLOB_BYTES"), "err={err_b}");

    // Zero or above hard ceiling fails closed.
    assert!(decode_mkkv_with_limits(&blob, false, 0, MAX_MKKV_DECODED_BYTES).is_err());
    assert!(decode_mkkv_with_limits(&blob, false, MAX_MKKV_BLOB_BYTES, 0).is_err());
    if let Some(over_blob) = HARD_MAX_MKKV_BLOB_BYTES.checked_add(1) {
        assert!(decode_mkkv_with_limits(&blob, false, over_blob, MAX_MKKV_DECODED_BYTES).is_err());
    }
    if let Some(over_dec) = HARD_MAX_MKKV_DECODED_BYTES.checked_add(1) {
        assert!(decode_mkkv_with_limits(&blob, false, MAX_MKKV_BLOB_BYTES, over_dec).is_err());
    }
    // Custom decoded ceiling slightly above page's expanded FP32 size (656,015,360 B) passes;
    // one byte below fails closed consistently across parse and post-parse validation.
    let exact_decoded = 10usize * 4004 * 4 * 512 * 2 * 4;
    assert!(decode_mkkv_with_limits(&blob, false, MAX_MKKV_BLOB_BYTES, exact_decoded).is_ok());
    assert!(decode_mkkv_with_limits(&blob, false, MAX_MKKV_BLOB_BYTES, exact_decoded - 1).is_err());
}

#[test]
fn zero_borrow_int4_swar_bit_exact_parity_and_edge_cases() {
    use mongrelkv::{
        dequantize_int4_g32_swar_to_f32, dot_int4_g32_f32, dot_int4_g32_i8_groups,
        prepare_int4_g32_query_i8, unpack_int4_swar_to_i8,
    };

    let scalar_nibble = |packed: &[u8], idx: usize| -> i8 {
        let b = packed[idx / 2];
        if (idx & 1) == 0 {
            ((b as i8) << 4) >> 4
        } else {
            (b as i8) >> 4
        }
    };

    // 1. Exhaustive 256-byte nibble pair check (all 16x16 pairs in [-8, 7]^2).
    let all_bytes: Vec<u8> = (0u8..=255u8).collect();
    let unpacked = unpack_int4_swar_to_i8(&all_bytes, 512).unwrap();
    for (idx, &val) in unpacked.iter().enumerate() {
        assert_eq!(val, scalar_nibble(&all_bytes, idx), "idx={idx}");
    }
    assert!(unpack_int4_swar_to_i8(&all_bytes[..255], 512).is_err());

    // 2. Edge & odd tail lengths across positive, negative, +/-0.0, subnormal, and max FP16 scales.
    let edge_scales: [u16; 8] = [
        0x3C00, // +1.0
        0xBC00, // -1.0
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // +2^-24 subnormal
        0x8001, // -2^-24 subnormal
        0x3555, // ~0.33325
        0x7BFF, // 65504.0 (max finite FP16)
    ];
    for &n in &[0usize, 1, 2, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 97] {
        let n_groups = (n / 32) + usize::from(!n.is_multiple_of(32));
        let packed: Vec<u8> = (0..n_groups * 16)
            .map(|i| ((i * 53 + n * 17 + 0xA5) & 0xFF) as u8)
            .collect();
        let u = unpack_int4_swar_to_i8(&packed, n).unwrap();
        assert_eq!(u.len(), n);
        for (i, &val) in u.iter().enumerate() {
            assert_eq!(val, scalar_nibble(&packed, i), "n={n} i={i}");
        }

        for (si, _) in edge_scales.iter().enumerate() {
            let mut scales = Vec::with_capacity(n_groups * 2);
            for g in 0..n_groups {
                scales.extend_from_slice(&edge_scales[(si + g) % edge_scales.len()].to_le_bytes());
            }
            let got = dequantize_int4_g32_swar_to_f32(&packed, &scales, n).unwrap();
            assert_eq!(got.len(), n);
            for (i, &val) in got.iter().enumerate() {
                let sb = u16::from_le_bytes([scales[(i / 32) * 2], scales[(i / 32) * 2 + 1]]);
                let ref_val = (scalar_nibble(&packed, i) as f32) * f16_to_f32(sb);
                assert_eq!(
                    val.to_bits(),
                    ref_val.to_bits(),
                    "bit mismatch n={n} si={si} i={i}"
                );
            }
        }
    }

    // 3. Truly exhaustive 65,536 FP16 scale sweep across all 16 signed int4 nibbles [-8, 7]
    //    for FP32, BF16, and FP16 (including 8188.0 safe threshold vs 8192.0 FP16 overflow).
    let mut all_nibbles_grp = [0u8; 16];
    for (i, slot) in all_nibbles_grp.iter_mut().enumerate() {
        let q0 = ((i * 2) % 16) as i8 - 8;
        let q1 = ((i * 2 + 1) % 16) as i8 - 8;
        *slot = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
    }
    for s_bits in 0u16..=0xFFFFu16 {
        let sb = s_bits.to_le_bytes();
        let r32 =
            dequantize_mkkv_tensor_to_f32(&all_nibbles_grp, &sb, KvQuantKind::Int4Group32, 32);
        let rbf =
            dequantize_mkkv_tensor_to_bf16(&all_nibbles_grp, &sb, KvQuantKind::Int4Group32, 32);
        let r16 =
            dequantize_mkkv_tensor_to_f16(&all_nibbles_grp, &sb, KvQuantKind::Int4Group32, 32);
        if (s_bits & 0x7C00) == 0x7C00 {
            assert!(r32.is_err());
            assert!(rbf.is_err());
            assert!(r16.is_err());
            continue;
        }
        let s = f16_to_f32(s_bits);
        let v32 = r32.unwrap();
        let vbf = rbf.unwrap();
        for i in 0..32 {
            let ref_f = (scalar_nibble(&all_nibbles_grp, i) as f32) * s;
            assert_eq!(v32[i].to_bits(), ref_f.to_bits(), "s=0x{s_bits:04x} i={i}");
            assert_eq!(vbf[i], f32_to_bf16(ref_f), "bf16 s=0x{s_bits:04x} i={i}");
        }
        if s.abs() <= 8188.0 {
            let v16 = r16.unwrap();
            for (i, &got_h) in v16.iter().enumerate() {
                let ref_f = (scalar_nibble(&all_nibbles_grp, i) as f32) * s;
                assert_eq!(got_h, f32_to_f16(ref_f), "f16 s=0x{s_bits:04x} i={i}");
            }
        } else {
            assert!(
                r16.is_err(),
                "expected FP16 overflow for scale 0x{s_bits:04x}"
            );
        }
    }

    // 4. Zero-borrow group-32 dot product exact integer & FP32 parity (incl. extremes & production shapes).
    let n_groups = 64usize;
    let mut k_data = vec![0u8; n_groups * 16];
    let mut k_scales = Vec::with_capacity(n_groups * 2);
    let mut q_i8 = vec![0i8; n_groups * 32];
    let mut q_scales = Vec::with_capacity(n_groups);

    // Extremes: (-8 * -128), (+7 * -128), (+7 * +127)
    k_data[0..16].fill(0x88);
    q_i8[0..32].fill(-128);
    k_data[16..32].fill(0x77);
    q_i8[32..64].fill(-128);
    k_data[32..48].fill(0x77);
    q_i8[64..96].fill(127);

    let mut rng: u32 = 0x51A7_BEEF;
    for b in &mut k_data[48..] {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (rng >> 24) as u8;
    }
    for q in &mut q_i8[96..] {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *q = (rng >> 24) as i8;
    }
    for g in 0..n_groups {
        k_scales.extend_from_slice(&f32_to_f16(0.05 + 0.01 * (g % 13) as f32).to_le_bytes());
        q_scales.push(0.02 * ((g % 9) as i32 - 4) as f32);
    }

    let prepared = prepare_int4_g32_query_i8(&q_i8).unwrap();
    assert_eq!(prepared.n_groups(), n_groups);
    let dots = dot_int4_g32_i8_groups(&k_data, &prepared).unwrap();
    let score = dot_int4_g32_f32(&k_data, &k_scales, &prepared, &q_scales).unwrap();

    let mut ref_score = 0.0f32;
    for g in 0..n_groups {
        let mut ref_dot = 0i32;
        for j in 0..32 {
            let k_val = scalar_nibble(&k_data[g * 16..(g + 1) * 16], j) as i32;
            ref_dot += k_val * (q_i8[g * 32 + j] as i32);
        }
        assert_eq!(dots[g], ref_dot, "group {g} dot mismatch");
        let ks = f16_to_f32(u16::from_le_bytes([k_scales[g * 2], k_scales[g * 2 + 1]]));
        ref_score += (ref_dot as f32) * (ks * q_scales[g]);
    }
    assert_eq!(score.to_bits(), ref_score.to_bits());

    // Fail closed on non-finite scales & misaligned query length.
    assert!(prepare_int4_g32_query_i8(&q_i8[..31]).is_err());
    let mut bad_qs = q_scales.clone();
    bad_qs[0] = f32::NAN;
    assert!(dot_int4_g32_f32(&k_data, &k_scales, &prepared, &bad_qs).is_err());
}

#[test]
fn mkkv_v2_hadamard_fwht_v_mla_roundtrip_negatives_and_heavy_tail_snr() {
    use mongrelkv::{
        block_fwht_512_f32_rows, block_fwht_512_f32_rows_in_place, expected_layer_kv_lengths,
        expected_layer_lengths, fwht_f32_rows, fwht_f32_rows_in_place, quantize_mkkv_layer_kv,
        MLA_B512_HEAD_DIM,
    };

    // 1. Self-involutivity, Parseval energy preservation, bit-exact [512..576) RoPE tail,
    //    and atomic in-place rollback on FP32 overflow.
    let mut rng: u32 = 0x2027_F00D;
    let mut next_f32 = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let centered = ((rng >> 8) & 0xFFFF) as i32 - 32_768;
        (centered as f32 / 32_768.0) * scale
    };
    for &d in &[32usize, 64, 128, 256, 512] {
        let inp: Vec<f32> = (0..(3 * d)).map(|_| next_f32(2.0)).collect();
        let h = fwht_f32_rows(&inp, d).unwrap();
        let hh = fwht_f32_rows(&h, d).unwrap();
        let e_in: f64 = inp.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let e_h: f64 = h.iter().map(|&x| (x as f64) * (x as f64)).sum();
        assert!((e_in - e_h).abs() < e_in * 1e-5, "d={d} energy drift");
        for (i, (&a, &b)) in inp.iter().zip(hh.iter()).enumerate() {
            assert!((a - b).abs() < 1e-5, "d={d}[{i}]: {a} vs {b}");
        }
    }

    let mut x576: Vec<f32> = (0..(2 * MLA_B512_HEAD_DIM))
        .map(|_| next_f32(1.5))
        .collect();
    x576[512] = -0.0f32;
    let orig576 = x576.clone();
    block_fwht_512_f32_rows_in_place(&mut x576).unwrap();
    for r in 0..2 {
        for j in 512..576 {
            assert_eq!(
                x576[r * 576 + j].to_bits(),
                orig576[r * 576 + j].to_bits(),
                "MLA RoPE tail altered at row {r} dim {j}"
            );
        }
    }
    let back576 = block_fwht_512_f32_rows(&x576).unwrap();
    for (&a, &b) in orig576.iter().zip(back576.iter()) {
        assert!((a - b).abs() < 1e-5);
    }

    // Atomic in-place rollback: row 0 valid, row 1 overflows FP32 -> row 0 MUST remain untouched!
    let mut atomic_buf = vec![1.0f32; 64];
    for v in &mut atomic_buf[32..64] {
        *v = 3.0e38f32;
    }
    let atomic_orig = atomic_buf.clone();
    assert!(fwht_f32_rows_in_place(&mut atomic_buf, 32).is_err());
    assert_eq!(atomic_buf, atomic_orig);

    let mut atomic_576 = vec![1.0f32; 2 * 576];
    for v in &mut atomic_576[576..(576 + 512)] {
        *v = 3.0e38f32;
    }
    let atomic_576_orig = atomic_576.clone();
    assert!(block_fwht_512_f32_rows_in_place(&mut atomic_576).is_err());
    assert_eq!(atomic_576, atomic_576_orig);

    // 2. All 4 v2 FWHT modes: encode -> decode -> F32/BF16/F16 bit-exact parity & RoPE-safe K
    let n_tok = 4u32;
    let n_kv = 2u16;
    let hd = 512u16;
    let n_el = (n_tok as usize) * (n_kv as usize) * (hd as usize);
    let k_src: Vec<f32> = (0..n_el).map(|_| next_f32(1.5)).collect();
    let v_src: Vec<f32> = (0..n_el).map(|_| next_f32(1.5)).collect();

    for &q in &[
        KvQuantKind::KInt8VInt4Group32Fwht,
        KvQuantKind::KInt4VInt4Group32Fwht,
    ] {
        let mut layers = Vec::new();
        for &lid in &[5u16, 11, 17, 23] {
            let (kd, vd, ks, vs) = quantize_mkkv_layer_kv(
                &k_src,
                Some(&v_src),
                MongrelKvScope::Fa5To23GlobalOnly,
                q,
                n_tok,
                n_kv,
                hd,
            )
            .unwrap();
            // Verify K plane bytes are bit-identical to unrotated K storage quant!
            let (ref_kd, ref_ks) = quantize_mkkv_tensor(&k_src, q.k_storage_quant()).unwrap();
            assert_eq!(kd, ref_kd);
            assert_eq!(ks, ref_ks);
            layers.push(MkkvLayer {
                layer_id: lid,
                head_dim: hd,
                is_global: true,
                quant: Some(q),
                k_data: kd,
                v_data: vd,
                k_scales_f16: ks,
                v_scales_f16: vs,
            });
        }
        let page = MkkvPage {
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens: n_tok,
            n_kv_heads: n_kv,
            is_mixed_v2: true,
            layers,
        };
        let wire = encode_mkkv_v2(&page).unwrap();
        let dec = decode_mkkv(&wire).unwrap();
        assert_eq!(dec, page);
        let (dk32, dv32) =
            dequantize_mkkv_layer_to_f32(&dec.layers[0], dec.quant, n_tok, n_kv).unwrap();
        let (dkbf, dvbf) =
            dequantize_mkkv_layer_to_bf16(&dec.layers[0], dec.quant, n_tok, n_kv).unwrap();
        let (dk16, dv16) =
            dequantize_mkkv_layer_to_f16(&dec.layers[0], dec.quant, n_tok, n_kv).unwrap();
        for i in 0..n_el {
            assert_eq!(dkbf[i], f32_to_bf16(dk32[i]));
            assert_eq!(dvbf[i], f32_to_bf16(dv32[i]));
            assert_eq!(dk16[i], f32_to_f16(dk32[i]));
            assert_eq!(dv16[i], f32_to_f16(dv32[i]));
        }
    }

    // 3. MLA d=512 and d=576 FWHT encode -> decode -> F32/BF16/F16 bit-exact parity
    for &(q, mla_hd) in &[
        (KvQuantKind::MlaInt4Group32Fwht, 512u16),
        (KvQuantKind::MlaInt4Group32FwhtB512, 576u16),
    ] {
        let m_el = (n_tok as usize) * (mla_hd as usize);
        let mk_src: Vec<f32> = (0..m_el).map(|_| next_f32(1.5)).collect();
        let (kd, vd, ks, vs) = quantize_mkkv_layer_kv(
            &mk_src,
            None,
            MongrelKvScope::GenericMla,
            q,
            n_tok,
            1,
            mla_hd,
        )
        .unwrap();
        assert!(vd.is_empty() && vs.is_empty());
        let page = MkkvPage {
            scope: MongrelKvScope::GenericMla,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens: n_tok,
            n_kv_heads: 1,
            is_mixed_v2: true,
            layers: vec![MkkvLayer {
                layer_id: 0,
                head_dim: mla_hd,
                is_global: true,
                quant: Some(q),
                k_data: kd,
                v_data: vd,
                k_scales_f16: ks,
                v_scales_f16: vs,
            }],
        };
        let wire = encode_mkkv_v2_with_options(&page, false).unwrap();
        let dec = decode_mkkv_with_options(&wire, false).unwrap();
        assert_eq!(dec, page);
        let (dk32, dv32) =
            dequantize_mkkv_layer_to_f32(&dec.layers[0], dec.quant, n_tok, 1).unwrap();
        let (dkbf, dvbf) =
            dequantize_mkkv_layer_to_bf16(&dec.layers[0], dec.quant, n_tok, 1).unwrap();
        let (dk16, dv16) =
            dequantize_mkkv_layer_to_f16(&dec.layers[0], dec.quant, n_tok, 1).unwrap();
        assert!(dv32.is_empty() && dvbf.is_empty() && dv16.is_empty());
        for i in 0..m_el {
            assert_eq!(dkbf[i], f32_to_bf16(dk32[i]));
            assert_eq!(dk16[i], f32_to_f16(dk32[i]));
        }
    }

    // 4. Fail-closed negatives
    for &fwht_q in &[
        KvQuantKind::KInt8VInt4Group32Fwht,
        KvQuantKind::KInt4VInt4Group32Fwht,
        KvQuantKind::MlaInt4Group32Fwht,
        KvQuantKind::MlaInt4Group32FwhtB512,
    ] {
        assert!(!fwht_q.is_v1_supported());
        assert_eq!(fwht_q.try_as_v1_u8(), None);
        assert!(expected_layer_lengths(fwht_q, 2, 2, 512).is_err());
        assert!(quantize_mkkv_tensor(&k_src, fwht_q).is_err());
        assert!(dequantize_mkkv_tensor_to_f32(&[0u8; 16], &[0u8, 0x3C], fwht_q, 32).is_err());
        assert!(dequantize_mkkv_tensor_to_bf16(&[0u8; 16], &[0u8, 0x3C], fwht_q, 32).is_err());
        assert!(dequantize_mkkv_tensor_to_f16(&[0u8; 16], &[0u8, 0x3C], fwht_q, 32).is_err());
    }
    assert_eq!(KvQuantKind::from_v2_u8(0), None);
    assert_eq!(KvQuantKind::from_v2_u8(8), None);
    assert_eq!(KvQuantKind::from_v2_u8(255), None);
    for &bad_hd in &[16u16, 48, 96, 160, 192, 384, 576] {
        assert!(expected_layer_kv_lengths(
            MongrelKvScope::GenericGlobal,
            KvQuantKind::KInt8VInt4Group32Fwht,
            2,
            2,
            bad_hd
        )
        .is_err());
        assert!(expected_layer_kv_lengths(
            MongrelKvScope::GenericMla,
            KvQuantKind::MlaInt4Group32Fwht,
            2,
            1,
            bad_hd
        )
        .is_err());
    }
    assert!(expected_layer_kv_lengths(
        MongrelKvScope::GenericMla,
        KvQuantKind::MlaInt4Group32FwhtB512,
        2,
        1,
        512
    )
    .is_err());
    assert!(expected_layer_kv_lengths(
        MongrelKvScope::GenericMla,
        KvQuantKind::KInt8VInt4Group32Fwht,
        2,
        1,
        512
    )
    .is_err());
    assert!(expected_layer_kv_lengths(
        MongrelKvScope::Fa5To23GlobalOnly,
        KvQuantKind::MlaInt4Group32Fwht,
        2,
        2,
        512
    )
    .is_err());

    // 4b. Direct page & scope-explicit dequantization fail-closed checks (wrong scope, missing V, v2 quant=None)
    {
        use mongrelkv::{
            dequantize_mkkv_layer_with_scope_to_bf16, dequantize_mkkv_layer_with_scope_to_f16,
            dequantize_mkkv_layer_with_scope_to_f32,
        };
        let (kd_m, vd_m, ks_m, vs_m) = quantize_mkkv_layer_kv(
            &[0.25f32; 32],
            None,
            MongrelKvScope::GenericMla,
            KvQuantKind::MlaInt4Group32Fwht,
            1,
            1,
            32,
        )
        .unwrap();
        let mla_layer = MkkvLayer {
            layer_id: 0,
            head_dim: 32,
            is_global: true,
            quant: Some(KvQuantKind::MlaInt4Group32Fwht),
            k_data: kd_m,
            v_data: vd_m,
            k_scales_f16: ks_m,
            v_scales_f16: vs_m,
        };
        // MLA quant (id=6) under non-MLA GenericGlobal MUST fail closed across page + F32/BF16/F16!
        let bad_scope_page = MkkvPage {
            is_mixed_v2: true,
            scope: MongrelKvScope::GenericGlobal,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_kv_heads: 1,
            n_tokens: 1,
            layers: vec![mla_layer.clone()],
        };
        assert!(dequantize_mkkv_page_to_f32(&bad_scope_page).is_err());
        assert!(dequantize_mkkv_layer_with_scope_to_f32(
            &mla_layer,
            MongrelKvScope::GenericGlobal,
            KvQuantKind::Bf16,
            1,
            1
        )
        .is_err());
        assert!(dequantize_mkkv_layer_with_scope_to_bf16(
            &mla_layer,
            MongrelKvScope::GenericGlobal,
            KvQuantKind::Bf16,
            1,
            1
        )
        .is_err());
        assert!(dequantize_mkkv_layer_with_scope_to_f16(
            &mla_layer,
            MongrelKvScope::GenericGlobal,
            KvQuantKind::Bf16,
            1,
            1
        )
        .is_err());

        // Non-MLA Int8Group32 missing V MUST fail closed on page & scope-explicit APIs!
        let (kd_8, ks_8) = quantize_mkkv_tensor(&[0.5f32; 32], KvQuantKind::Int8Group32).unwrap();
        let missing_v_layer = MkkvLayer {
            layer_id: 0,
            head_dim: 32,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: kd_8.clone(),
            v_data: Vec::new(),
            k_scales_f16: ks_8.clone(),
            v_scales_f16: Vec::new(),
        };
        let missing_v_page = MkkvPage {
            is_mixed_v2: true,
            scope: MongrelKvScope::GenericGlobal,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_kv_heads: 1,
            n_tokens: 1,
            layers: vec![missing_v_layer.clone()],
        };
        assert!(dequantize_mkkv_page_to_f32(&missing_v_page).is_err());
        assert!(dequantize_mkkv_layer_with_scope_to_f32(
            &missing_v_layer,
            MongrelKvScope::GenericGlobal,
            KvQuantKind::Bf16,
            1,
            1
        )
        .is_err());
        assert!(dequantize_mkkv_layer_with_scope_to_bf16(
            &missing_v_layer,
            MongrelKvScope::GenericGlobal,
            KvQuantKind::Bf16,
            1,
            1
        )
        .is_err());
        assert!(dequantize_mkkv_layer_with_scope_to_f16(
            &missing_v_layer,
            MongrelKvScope::GenericGlobal,
            KvQuantKind::Bf16,
            1,
            1
        )
        .is_err());

        // MLA Int8Group32 with non-empty V MUST fail closed!
        let extra_v_layer = MkkvLayer {
            layer_id: 0,
            head_dim: 32,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: kd_8.clone(),
            v_data: kd_8.clone(),
            k_scales_f16: ks_8.clone(),
            v_scales_f16: ks_8.clone(),
        };
        assert!(dequantize_mkkv_layer_with_scope_to_f32(
            &extra_v_layer,
            MongrelKvScope::GenericMla,
            KvQuantKind::Bf16,
            1,
            1
        )
        .is_err());

        // v2 page with layer.quant == None MUST fail closed!
        let none_quant_page = MkkvPage {
            is_mixed_v2: true,
            scope: MongrelKvScope::GenericGlobal,
            quant: KvQuantKind::Int8Group32,
            group_size: 0,
            n_kv_heads: 1,
            n_tokens: 1,
            layers: vec![MkkvLayer {
                layer_id: 0,
                head_dim: 32,
                is_global: true,
                quant: None,
                k_data: kd_8.clone(),
                v_data: kd_8,
                k_scales_f16: ks_8.clone(),
                v_scales_f16: ks_8,
            }],
        };
        assert!(dequantize_mkkv_page_to_f32(&none_quant_page).is_err());

        // Canonical 1/sqrt(d) bit parity across all 11 permitted power-of-2 dims (32..=32768):
        // FWHT([1, 0, ..., 0]) must equal [canonical_inv_sqrt(d) as f32; d].
        let expected_bits: [(usize, u64); 11] = [
            (32, 0x3fc6_a09e_667f_3bcc),
            (64, 0x3fc0_0000_0000_0000),
            (128, 0x3fb6_a09e_667f_3bcc),
            (256, 0x3fb0_0000_0000_0000),
            (512, 0x3fa6_a09e_667f_3bcc),
            (1024, 0x3fa0_0000_0000_0000),
            (2048, 0x3f96_a09e_667f_3bcc),
            (4096, 0x3f90_0000_0000_0000),
            (8192, 0x3f86_a09e_667f_3bcc),
            (16384, 0x3f80_0000_0000_0000),
            (32768, 0x3f76_a09e_667f_3bcc),
        ];
        for (d, bits) in expected_bits {
            let mut basis = vec![0.0f32; d];
            basis[0] = 1.0f32;
            let got = fwht_f32_rows(&basis, d).unwrap();
            let want = (f64::from_bits(bits)) as f32;
            assert_eq!(got[0].to_bits(), want.to_bits(), "dim={d} idx=0");
            assert_eq!(got[d - 1].to_bits(), want.to_bits(), "dim={d} idx=last");
        }
    }

    // 5. Synthetic heavy-tail MSE/SNR gain vs standard unrotated int4_g32
    let make_heavy_tail = |rows: usize, dim: usize, state: &mut u32| -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * dim);
        for _ in 0..rows {
            for c in 0..dim {
                *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let u = (((*state >> 8) & 0xFFFF) as i32 - 32_768) as f32 / 32_768.0;
                let mut val = u * 0.90;
                if c < 512 && (c % 32) == (((c / 32) * 7 + 3) % 32) {
                    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let sign = if ((*state >> 24) & 1) == 0 {
                        1.0f32
                    } else {
                        -1.0f32
                    };
                    let amp = 8.0f32 + (((*state >> 16) & 0xFF) as f32 / 255.0f32) * 8.0f32;
                    val += sign * amp;
                }
                out.push(val);
            }
        }
        out
    };
    let mut ht_rng = 0xCAFE_1234u32;
    let mla_ht = make_heavy_tail(16, 576, &mut ht_rng);
    let (std_d, std_s) = quantize_mkkv_tensor(&mla_ht, KvQuantKind::Int4Group32).unwrap();
    let std_dec =
        dequantize_mkkv_tensor_to_f32(&std_d, &std_s, KvQuantKind::Int4Group32, mla_ht.len())
            .unwrap();
    let (fd, fv, fs, fvs) = quantize_mkkv_layer_kv(
        &mla_ht,
        None,
        MongrelKvScope::GenericMla,
        KvQuantKind::MlaInt4Group32FwhtB512,
        16,
        1,
        576,
    )
    .unwrap();
    let f_layer = MkkvLayer {
        layer_id: 0,
        head_dim: 576,
        is_global: true,
        quant: Some(KvQuantKind::MlaInt4Group32FwhtB512),
        k_data: fd,
        v_data: fv,
        k_scales_f16: fs,
        v_scales_f16: fvs,
    };
    let (f_dec, _) = dequantize_mkkv_layer_to_f32(&f_layer, KvQuantKind::Bf16, 16, 1).unwrap();
    let mse_std: f64 = mla_ht
        .iter()
        .zip(std_dec.iter())
        .map(|(&a, &b)| ((a - b) as f64).powi(2))
        .sum::<f64>()
        / (mla_ht.len() as f64);
    let mse_fwht: f64 = mla_ht
        .iter()
        .zip(f_dec.iter())
        .map(|(&a, &b)| ((a - b) as f64).powi(2))
        .sum::<f64>()
        / (mla_ht.len() as f64);
    assert!(
        mse_fwht < mse_std * 0.50,
        "MLA576 FWHT MSE ({mse_fwht:.6}) did not beat std int4_g32 ({mse_std:.6}) by >50%"
    );
}

#[test]
fn mhsp_v3_multimodal_roundtrip_boundaries_and_caps() {
    assert_eq!(MAX_HYBRID_PAGE_BYTES, 1024 * 1024 * 1024);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(MAX_HYBRID_DECODED_BYTES, 4 * 1024 * 1024 * 1024);
    #[cfg(not(target_pointer_width = "64"))]
    assert_eq!(MAX_HYBRID_DECODED_BYTES, 1024 * 1024 * 1024);

    // Realistic MiniCPM-V-4.7-1B 384x384 prefix boundary: n_pos=73, mrope_delta=-58, mrope_sec=[11,11,10].
    let n_pos = 73u32;
    let tmax = 512u32;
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
        hc: 1,
        gdn_nk: 2,
        gdn_nv: 4,
        gdn_dk: 16,
        gdn_dv: 16,
        gdn_dconv: 4,
        ple_conv_k: 2,
        ple_ngram: 1,
        vocab: 248_320,
        kv_type: Qwen4KvType::Q8_0,
        has_mtp: 0,
        enable_thinking: 0,
        reserved: 0,
    };
    let kv_bytes = header.kv_tensor_bytes(n_pos).unwrap();
    let tok_hist: Vec<i32> = (0..n_pos).map(|i| 1000 + i as i32).collect();
    let tok_le: Vec<u8> = tok_hist
        .iter()
        .flat_map(|&t| (t as u32).to_le_bytes())
        .collect();
    let prefix_sha = sha256_bytes(&tok_le);
    let media_digest = sha256_bytes(b"TRIPI-MM-MHSP-V3|shapes_384");
    let ext = MhspMultimodalExt {
        mrope_delta: -58,
        mrope_sec: [11, 11, 10],
        mm_flags: MHSP_MM_FLAG_HAS_MEDIA | MHSP_MM_FLAG_HAS_CANVAS_MROPE,
        next_image_idx: 1,
        media_digest,
    };
    let base_page = Qwen4StatePage {
        envelope: HybridEnvelope::new_v3_with_quant(
            n_pos,
            tmax,
            [0x11; 32],
            [0x22; 32],
            [0x00; 32],
            prefix_sha,
            HybridRecurrentQuant::Fp32,
        ),
        header: header.clone(),
        multimodal: Some(ext),
        layers: vec![
            Qwen4LayerState {
                row: Qwen4LayerRow {
                    layer_id: 0,
                    layer_type: MHSP_LAYER_TYPE_QSA,
                    presence: MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                    pool_stride: 2,
                    n_pool: n_pos / 2,
                    reserved: 0,
                },
                k_bytes: Some(vec![0u8; kv_bytes]),
                v_bytes: Some(vec![0u8; kv_bytes]),
                indexer: Some(Qwen4IndexerState {
                    ring: vec![0.125f32; MHSP_INDEXER_RING_ENTRIES * 16],
                    pooled_keys: vec![0.25f32; (n_pos as usize / 2) * 16],
                }),
                gdn: None,
            },
            Qwen4LayerState {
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
                    conv_state: Some(vec![0.5f32; header.gdn_conv_elements().unwrap()]),
                    state: Some(vec![-0.25f32; header.gdn_state_elements().unwrap()]),
                }),
            },
        ],
        ple_conv: vec![0.0f32; header.ple_conv_elements().unwrap()],
        tok_hist,
        last_h_nextn: vec![0.0f32; header.nextn_elements().unwrap()],
    };

    for (quant, exp_flags) in [
        (HybridRecurrentQuant::Fp32, 0x0000u16),
        (HybridRecurrentQuant::Int8Group32, 0x0002u16),
        (HybridRecurrentQuant::Bf16, 0x0004u16),
    ] {
        let w1 = base_page.encode_with_quant_threads(quant, 1).unwrap();
        let w4 = base_page.encode_with_quant_threads(quant, 4).unwrap();
        assert_eq!(w1, w4);
        let dec = Qwen4StatePage::decode(&w1).unwrap();
        assert_eq!(dec.envelope.version, HYBRID_STATE_PAGE_VERSION_V3);
        assert_eq!(dec.envelope.flags, exp_flags);
        assert_eq!(dec.envelope.header_bytes as usize, MHSP_V3_HEADER_BYTES);
        assert_eq!(dec.recurrent_quant().unwrap(), quant);
        assert_eq!(dec.multimodal, Some(ext));
        dec.multimodal
            .unwrap()
            .verify_media_digest(&media_digest)
            .unwrap();
        let mut wrong_digest = media_digest;
        wrong_digest[31] ^= 1;
        assert!(dec
            .multimodal
            .unwrap()
            .verify_media_digest(&wrong_digest)
            .is_err());
        // Exact v3 re-encode idempotence
        assert_eq!(dec.encode_with_quant(quant).unwrap(), w1);
    }

    // All 4 valid mm_flags combinations (0x00, 0x01, 0x02, 0x03) + exact inclusive bounds
    let valid_exts = [
        MhspMultimodalExt::default(),
        MhspMultimodalExt {
            mrope_delta: 0,
            mrope_sec: [0, 0, 0],
            mm_flags: MHSP_MM_FLAG_HAS_MEDIA,
            next_image_idx: MHSP_MAX_IMAGES,
            media_digest,
        },
        MhspMultimodalExt {
            mrope_delta: -(n_pos as i32),
            mrope_sec: [1, 1, 1],
            mm_flags: MHSP_MM_FLAG_HAS_CANVAS_MROPE,
            next_image_idx: 0,
            media_digest: [0u8; 32],
        },
        MhspMultimodalExt {
            mrope_delta: tmax as i32,
            mrope_sec: [11, 11, 10],
            mm_flags: MHSP_MM_FLAG_HAS_MEDIA | MHSP_MM_FLAG_HAS_CANVAS_MROPE,
            next_image_idx: 2,
            media_digest,
        },
    ];
    for candidate in valid_exts {
        let mut p = base_page.clone();
        p.multimodal = Some(candidate);
        let wire = p.encode_with_quant(HybridRecurrentQuant::Fp32).unwrap();
        let dec = Qwen4StatePage::decode(&wire).unwrap();
        assert_eq!(dec.multimodal, Some(candidate));
    }

    // Verify v3 envelope without multimodal extension fails closed on validate/encode
    let mut missing_mm = base_page.clone();
    missing_mm.multimodal = None;
    assert!(missing_mm.validate().is_err());
    assert!(missing_mm.encode().is_err());

    // Verify verify_media_digest fails closed when HAS_MEDIA is clear
    assert!(MhspMultimodalExt::default()
        .verify_media_digest(&[0u8; 32])
        .is_err());

    // Verify extreme i32::MIN / u32::MAX bounds do not panic or wrap
    let ext_min = MhspMultimodalExt {
        mrope_delta: i32::MIN,
        mrope_sec: [11, 11, 10],
        mm_flags: MHSP_MM_FLAG_HAS_CANVAS_MROPE,
        next_image_idx: 0,
        media_digest: [0u8; 32],
    };
    assert!(ext_min.validate(n_pos, tmax, 64).is_err());
    let ext_large_tmax = MhspMultimodalExt {
        mrope_delta: i32::MAX,
        mrope_sec: [11, 11, 10],
        mm_flags: MHSP_MM_FLAG_HAS_CANVAS_MROPE,
        next_image_idx: 0,
        media_digest: [0u8; 32],
    };
    assert!(ext_large_tmax.validate(n_pos, u32::MAX, 64).is_ok());

    // CHSP v3 with enable_thinking=1 MUST still fail closed with unsupported version (not bad flags)
    let chsp_v3_thinking = HybridEnvelope {
        magic: mongrelkv::CHSP_MAGIC,
        version: HYBRID_STATE_PAGE_VERSION_V3,
        flags: 0x0001,
        header_bytes: 272,
        payload_bytes: 0,
        n_pos: 1,
        tmax: 64,
        model_fingerprint: [0x11; 32],
        tokenizer_fingerprint: [0x22; 32],
        adapter_fingerprint: [0x00; 32],
        prefix_token_sha256: [0x33; 32],
    };
    let err_msg = chsp_v3_thinking
        .recurrent_quant()
        .unwrap_err()
        .to_string()
        .to_lowercase();
    assert!(
        err_msg.contains("unsupported") && err_msg.contains("version"),
        "expected unsupported version for CHSP v3 with enable_thinking=1, got: {err_msg}"
    );
}
