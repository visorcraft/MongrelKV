//! Cascade 3 `CHSP` v1 / v2 self-describing hybrid recurrent-state page codec.
//!
//! `v1` stores Mamba-2 `ssm_state` in FP32. `v2` applies disk-only quantization
//! (`Int8Group32` or `Bf16`) to `ssm_state` (achieving ~3.42x compression on
//! Cascade 3 30B-A3B geometry) while keeping `conv_state`, attention KV (including
//! pure-NoPE `rope_dim = 0`), and `last_hidden` exact, restoring `ssm_state` once
//! back to FP32 on decode.

use std::mem::MaybeUninit;

use crate::{
    hybrid::{
        checked_byte_len, checked_byte_len_with_limit, copy_bytes_to_uninit, detect_hybrid_family,
        run_tasks_parallel, split_header_payload, validate_hybrid_kv_bytes, write_f32_slice_uninit,
        write_recurrent_state_uninit, HybridEnvelope, HybridFamily, HybridReader,
        HybridRecurrentQuant, CHSP_MAGIC, HYBRID_ENVELOPE_BYTES, MAX_HYBRID_DECODED_BYTES,
        MAX_HYBRID_PAGE_BYTES,
    },
    Error, Result,
};

/// `kv_type` 0: FP16 attention KV.
pub const CHSP_KV_TYPE_F16: u8 = 0;
/// `kv_type` 1: Q8_0 attention KV (`2 B FP16 scale + 32 i8`).
pub const CHSP_KV_TYPE_Q8_0: u8 = 1;
/// `kv_type` 2: FP32 attention KV, which fails closed.
pub const CHSP_KV_TYPE_F32_REJECTED: u8 = 2;
/// Fixed part of the CHSP family header (13 `u32` fields + 6 trailing bytes).
pub const CHSP_FIXED_HEADER_BYTES: usize = 58;
/// Maximum Mamba-2 or attention layer count (prevents metadata allocation amplification).
pub const CHSP_MAX_LAYERS: u32 = 65_536;

/// Attention KV element layout recorded in a `CHSP` page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CascadeKvType {
    F16,
    Q8_0,
}

impl CascadeKvType {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            CHSP_KV_TYPE_F16 => Ok(Self::F16),
            CHSP_KV_TYPE_Q8_0 => Ok(Self::Q8_0),
            CHSP_KV_TYPE_F32_REJECTED => Err(Error::Validation(
                "CHSP kv_type 2 (F32) is rejected; served Cascade KV is F16 or Q8_0".into(),
            )),
            other => Err(Error::Validation(format!("unknown CHSP kv_type {other}"))),
        }
    }

    pub const fn as_u8(self) -> u8 {
        match self {
            Self::F16 => CHSP_KV_TYPE_F16,
            Self::Q8_0 => CHSP_KV_TYPE_Q8_0,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }

    pub const fn is_q8_0(self) -> bool {
        matches!(self, Self::Q8_0)
    }

    pub fn head_bytes(self, head_dim: u32) -> Result<usize> {
        let hd = head_dim as u64;
        match self {
            Self::F16 => checked_byte_len(&[hd, 2], "CHSP F16 head bytes"),
            Self::Q8_0 => {
                if !head_dim.is_multiple_of(32) {
                    return Err(Error::Validation(format!(
                        "CHSP Q8_0 head_dim ({head_dim}) must be a multiple of 32"
                    )));
                }
                checked_byte_len(&[hd / 32, 34], "CHSP Q8_0 head bytes")
            }
        }
    }
}

/// Variable-length `CHSP` family header following the 152-byte common envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CascadeHeader {
    pub hidden: u32,
    pub n_mamba: u32,
    pub n_attn: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    /// `0` denotes pure-NoPE attention layers (must be preserved verbatim).
    pub rope_dim: u32,
    pub ssm_conv_kernel: u32,
    pub ssm_inner_size: u32,
    pub ssm_n_groups: u32,
    pub ssm_state_size: u32,
    pub ssm_n_heads: u32,
    pub ssm_head_dim: u32,
    pub kv_type: CascadeKvType,
    pub last_hidden_valid: u8,
    pub position_contract: Vec<u8>,
    pub layer_pattern: Vec<u8>,
}

impl CascadeHeader {
    /// `conv_dim = ssm_inner_size + 2 * ssm_n_groups * ssm_state_size`.
    pub fn conv_dim(&self) -> Result<u64> {
        let groups = (self.ssm_n_groups as u64)
            .checked_mul(self.ssm_state_size as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Error::Validation("CHSP conv_dim overflow".into()))?;
        (self.ssm_inner_size as u64)
            .checked_add(groups)
            .ok_or_else(|| Error::Validation("CHSP conv_dim overflow".into()))
    }

    pub fn conv_elements(&self) -> Result<usize> {
        if self.ssm_conv_kernel == 0 {
            return Err(Error::Validation(
                "CHSP ssm_conv_kernel must be >= 1".into(),
            ));
        }
        checked_byte_len(
            &[(self.ssm_conv_kernel - 1) as u64, self.conv_dim()?],
            "CHSP conv elements",
        )
    }

    pub fn ssm_elements(&self) -> Result<usize> {
        checked_byte_len_with_limit(
            &[
                self.ssm_n_heads as u64,
                self.ssm_head_dim as u64,
                self.ssm_state_size as u64,
            ],
            MAX_HYBRID_DECODED_BYTES / 4,
            "CHSP SSM elements",
        )
    }

    pub fn attn_tensor_bytes(&self, n_pos: u32) -> Result<usize> {
        checked_byte_len(
            &[
                n_pos as u64,
                self.n_kv_heads as u64,
                self.kv_type.head_bytes(self.head_dim)? as u64,
            ],
            "CHSP attention tensor bytes",
        )
    }

    pub fn attn_f32_tensor_bytes(&self, n_pos: u32) -> Result<usize> {
        checked_byte_len_with_limit(
            &[
                n_pos as u64,
                self.n_kv_heads as u64,
                self.head_dim as u64,
                4,
            ],
            MAX_HYBRID_DECODED_BYTES,
            "CHSP materialized FP32 attention tensor bytes",
        )
    }

    pub fn encoded_len(&self) -> Result<usize> {
        if self.position_contract.len() > u16::MAX as usize
            || self.layer_pattern.len() > u16::MAX as usize
        {
            return Err(Error::Validation(
                "CHSP position_contract / layer_pattern exceeds u16 length field".into(),
            ));
        }
        let variable = self
            .position_contract
            .len()
            .checked_add(self.layer_pattern.len())
            .ok_or_else(|| Error::Validation("CHSP header length overflow".into()))?;
        CHSP_FIXED_HEADER_BYTES
            .checked_add(variable)
            .ok_or_else(|| Error::Validation("CHSP header length overflow".into()))
    }

    pub fn validate(&self) -> Result<()> {
        if self.last_hidden_valid != 1 {
            return Err(Error::Validation(format!(
                "CHSP last_hidden_valid must be 1 (got {})",
                self.last_hidden_valid
            )));
        }
        if self.hidden == 0 || self.head_dim == 0 || self.n_kv_heads == 0 {
            return Err(Error::Validation(
                "CHSP hidden, head_dim, and n_kv_heads must be >= 1".into(),
            ));
        }
        if self.n_mamba > CHSP_MAX_LAYERS || self.n_attn > CHSP_MAX_LAYERS {
            return Err(Error::Validation(format!(
                "CHSP layer counts (n_mamba={}, n_attn={}) exceed limit {CHSP_MAX_LAYERS}",
                self.n_mamba, self.n_attn
            )));
        }
        if self.rope_dim != 0 && (!self.rope_dim.is_multiple_of(2) || self.rope_dim > self.head_dim)
        {
            return Err(Error::Validation(format!(
                "CHSP non-zero rope_dim ({}) must be even and <= head_dim ({})",
                self.rope_dim, self.head_dim
            )));
        }
        if self.n_mamba > 0 {
            if self.ssm_n_heads == 0 || self.ssm_head_dim == 0 || self.ssm_state_size == 0 {
                return Err(Error::Validation(
                    "CHSP with n_mamba > 0 requires ssm_n_heads, ssm_head_dim, and ssm_state_size >= 1"
                        .into(),
                ));
            }
            let expected_inner = (self.ssm_n_heads as u64)
                .checked_mul(self.ssm_head_dim as u64)
                .ok_or_else(|| {
                    Error::Validation("CHSP ssm_n_heads * ssm_head_dim overflow".into())
                })?;
            if self.ssm_inner_size as u64 != expected_inner {
                return Err(Error::Validation(format!(
                    "CHSP ssm_inner_size ({}) != ssm_n_heads * ssm_head_dim ({expected_inner})",
                    self.ssm_inner_size
                )));
            }
        }
        for &b in &self.position_contract {
            if !(0x20..=0x7E).contains(&b) {
                return Err(Error::Validation(format!(
                    "CHSP position_contract contains non-printable/non-ASCII byte 0x{b:02x}"
                )));
            }
        }
        if !self.layer_pattern.is_empty() {
            let mut pat_mamba = 0u32;
            let mut pat_attn = 0u32;
            for &b in &self.layer_pattern {
                match b {
                    b'M' => pat_mamba = pat_mamba.saturating_add(1),
                    b'A' | b'*' => pat_attn = pat_attn.saturating_add(1),
                    b'E' | b'-' => {}
                    other => {
                        return Err(Error::Validation(format!(
                            "CHSP layer_pattern contains unsupported byte 0x{other:02x}"
                        )));
                    }
                }
            }
            if pat_mamba != self.n_mamba || pat_attn != self.n_attn {
                return Err(Error::Validation(format!(
                    "CHSP layer_pattern declares ({pat_mamba} Mamba, {pat_attn} Attn) != header ({}, {})",
                    self.n_mamba, self.n_attn
                )));
            }
        }
        self.kv_type.head_bytes(self.head_dim)?;
        self.conv_elements()?;
        self.ssm_elements()?;
        self.encoded_len()?;
        Ok(())
    }

    fn write_direct(&self, dst: &mut [u8]) -> Result<()> {
        self.validate()?;
        let expected = self.encoded_len()?;
        if dst.len() != expected {
            return Err(Error::Validation(format!(
                "CHSP family header destination length {} != {expected}",
                dst.len()
            )));
        }
        let u32s = [
            self.hidden,
            self.n_mamba,
            self.n_attn,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.rope_dim,
            self.ssm_conv_kernel,
            self.ssm_inner_size,
            self.ssm_n_groups,
            self.ssm_state_size,
            self.ssm_n_heads,
            self.ssm_head_dim,
        ];
        for (i, v) in u32s.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        dst[52] = self.kv_type.as_u8();
        dst[53] = self.last_hidden_valid;
        dst[54..56].copy_from_slice(&(self.position_contract.len() as u16).to_le_bytes());
        dst[56..58].copy_from_slice(&(self.layer_pattern.len() as u16).to_le_bytes());
        let pc_end = CHSP_FIXED_HEADER_BYTES + self.position_contract.len();
        dst[CHSP_FIXED_HEADER_BYTES..pc_end].copy_from_slice(&self.position_contract);
        dst[pc_end..].copy_from_slice(&self.layer_pattern);
        Ok(())
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        let mut r = HybridReader::new(bytes);
        let mut u32s = [0u32; 13];
        for (idx, slot) in u32s.iter_mut().enumerate() {
            *slot = r.u32(&format!("CHSP geometry field {idx}"))?;
        }
        let kv_type = CascadeKvType::from_u8(r.u8("CHSP kv_type")?)?;
        let last_hidden_valid = r.u8("CHSP last_hidden_valid")?;
        let contract_len = r.u16("CHSP position_contract_len")? as usize;
        let pattern_len = r.u16("CHSP layer_pattern_len")? as usize;
        let position_contract = r.take(contract_len, "CHSP position contract")?.to_vec();
        let layer_pattern = r.take(pattern_len, "CHSP layer pattern")?.to_vec();
        r.expect_end("CHSP family header")?;
        let header = Self {
            hidden: u32s[0],
            n_mamba: u32s[1],
            n_attn: u32s[2],
            n_heads: u32s[3],
            n_kv_heads: u32s[4],
            head_dim: u32s[5],
            rope_dim: u32s[6],
            ssm_conv_kernel: u32s[7],
            ssm_inner_size: u32s[8],
            ssm_n_groups: u32s[9],
            ssm_state_size: u32s[10],
            ssm_n_heads: u32s[11],
            ssm_head_dim: u32s[12],
            kv_type,
            last_hidden_valid,
            position_contract,
            layer_pattern,
        };
        header.validate()?;
        Ok(header)
    }
}

/// One Mamba-2 layer's conv and SSM state (both FP32 in memory).
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeMambaLayer {
    pub conv_state: Vec<f32>,
    pub ssm_state: Vec<f32>,
}

/// One attention layer's K then V bytes in the recorded `kv_type`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CascadeAttnLayer {
    pub k_bytes: Vec<u8>,
    pub v_bytes: Vec<u8>,
}

/// Complete, validated `CHSP` v1/v2 page (always materialized with FP32 recurrent state).
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeStatePage {
    pub envelope: HybridEnvelope,
    pub header: CascadeHeader,
    pub mamba_layers: Vec<CascadeMambaLayer>,
    pub attn_layers: Vec<CascadeAttnLayer>,
    pub last_hidden: Vec<f32>,
}

impl CascadeStatePage {
    pub fn recurrent_quant(&self) -> Result<HybridRecurrentQuant> {
        self.envelope.recurrent_quant()
    }

    pub fn validate(&self) -> Result<()> {
        self.validate_inner(true)
    }

    fn validate_inner(&self, validate_kv: bool) -> Result<()> {
        self.envelope.validate()?;
        if self.envelope.family()? != HybridFamily::Cascade {
            return Err(Error::Validation(
                "CHSP page envelope magic is not CHSP".into(),
            ));
        }
        self.header.validate()?;
        if self.mamba_layers.len() != self.header.n_mamba as usize {
            return Err(Error::Validation(format!(
                "CHSP mamba layer count {} != n_mamba {}",
                self.mamba_layers.len(),
                self.header.n_mamba
            )));
        }
        if self.attn_layers.len() != self.header.n_attn as usize {
            return Err(Error::Validation(format!(
                "CHSP attention layer count {} != n_attn {}",
                self.attn_layers.len(),
                self.header.n_attn
            )));
        }
        let conv_el = self.header.conv_elements()?;
        let ssm_el = self.header.ssm_elements()?;
        for (idx, layer) in self.mamba_layers.iter().enumerate() {
            if layer.conv_state.len() != conv_el {
                return Err(Error::Validation(format!(
                    "CHSP mamba layer {idx} conv length {} != {conv_el}",
                    layer.conv_state.len()
                )));
            }
            if layer.ssm_state.len() != ssm_el {
                return Err(Error::Validation(format!(
                    "CHSP mamba layer {idx} ssm length {} != {ssm_el}",
                    layer.ssm_state.len()
                )));
            }
        }
        let tensor_bytes = self.header.attn_tensor_bytes(self.envelope.n_pos)?;
        for (idx, layer) in self.attn_layers.iter().enumerate() {
            if layer.k_bytes.len() != tensor_bytes || layer.v_bytes.len() != tensor_bytes {
                return Err(Error::Validation(format!(
                    "CHSP attention layer {idx} K/V length ({}/{}) != {tensor_bytes}",
                    layer.k_bytes.len(),
                    layer.v_bytes.len()
                )));
            }
            if validate_kv {
                validate_hybrid_kv_bytes(
                    &layer.k_bytes,
                    self.header.kv_type.is_q8_0(),
                    self.envelope.n_pos,
                    self.header.n_kv_heads,
                    self.header.head_dim,
                    &format!("CHSP attention layer {idx} K"),
                )?;
                validate_hybrid_kv_bytes(
                    &layer.v_bytes,
                    self.header.kv_type.is_q8_0(),
                    self.envelope.n_pos,
                    self.header.n_kv_heads,
                    self.header.head_dim,
                    &format!("CHSP attention layer {idx} V"),
                )?;
            }
        }
        if self.last_hidden.len() != self.header.hidden as usize {
            return Err(Error::Validation(format!(
                "CHSP last_hidden length {} != hidden {}",
                self.last_hidden.len(),
                self.header.hidden
            )));
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_quant(HybridRecurrentQuant::Fp32)
    }

    pub fn encode_with_quant(&self, quant: HybridRecurrentQuant) -> Result<Vec<u8>> {
        self.encode_with_quant_threads(quant, 0)
    }

    /// Encode this `CHSP` page directly into a single pre-allocated output buffer,
    /// parallelizing across Mamba and attention layers deterministically when
    /// `n_threads == 0` (auto) or `n_threads > 1` (`n_threads == 1` forces sequential).
    pub fn encode_with_quant_threads(
        &self,
        quant: HybridRecurrentQuant,
        n_threads: usize,
    ) -> Result<Vec<u8>> {
        self.validate_inner(false)?;
        let fh_len = self.header.encoded_len()?;

        let header_bytes = HYBRID_ENVELOPE_BYTES
            .checked_add(fh_len)
            .ok_or_else(|| Error::Validation("CHSP header size overflow".into()))?;

        // Pre-validate aggregate wire AND expanded FP32 budgets BEFORE allocating the output buffer.
        let conv_el = self.header.conv_elements()?;
        let ssm_el = self.header.ssm_elements()?;
        let attn_bytes = self.header.attn_tensor_bytes(self.envelope.n_pos)?;
        let attn_pair_bytes = checked_byte_len(&[2, attn_bytes as u64], "CHSP attn pair bytes")?;
        let conv_bytes = checked_byte_len(&[conv_el as u64, 4], "CHSP conv bytes")?;
        let ssm_bytes = quant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")?;
        let mamba_layer_wire = conv_bytes
            .checked_add(ssm_bytes)
            .ok_or_else(|| Error::Validation("CHSP mamba wire overflow".into()))?;
        let total_mamba_wire = checked_byte_len(
            &[self.header.n_mamba as u64, mamba_layer_wire as u64],
            "CHSP total mamba wire",
        )?;
        let total_attn_wire = checked_byte_len(
            &[self.header.n_attn as u64, attn_pair_bytes as u64],
            "CHSP total attn wire",
        )?;
        let expanded_last = checked_byte_len(&[self.header.hidden as u64, 4], "CHSP last_hidden")?;
        let payload_len = total_mamba_wire
            .checked_add(total_attn_wire)
            .and_then(|v| v.checked_add(expanded_last))
            .ok_or_else(|| Error::Validation("CHSP payload size overflow".into()))?;
        let total = header_bytes
            .checked_add(payload_len)
            .ok_or_else(|| Error::Validation("CHSP page size overflow".into()))?;
        if total > MAX_HYBRID_PAGE_BYTES {
            return Err(Error::Validation(format!(
                "CHSP page {total} bytes exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )));
        }

        let expanded_mamba_layer = checked_byte_len_with_limit(
            &[
                (conv_el as u64)
                    .checked_add(ssm_el as u64)
                    .ok_or_else(|| Error::Validation("CHSP expanded mamba overflow".into()))?,
                4,
            ],
            MAX_HYBRID_DECODED_BYTES,
            "CHSP expanded FP32 mamba layer",
        )?;
        let expanded_mamba = checked_byte_len_with_limit(
            &[self.header.n_mamba as u64, expanded_mamba_layer as u64],
            MAX_HYBRID_DECODED_BYTES,
            "CHSP expanded FP32 mamba bytes",
        )?;
        let expanded_attn = checked_byte_len_with_limit(
            &[
                self.header.n_attn as u64,
                2,
                self.header.attn_f32_tensor_bytes(self.envelope.n_pos)? as u64,
            ],
            MAX_HYBRID_DECODED_BYTES,
            "CHSP materialized FP32 attn bytes",
        )?;
        let expanded_total = header_bytes
            .checked_add(expanded_mamba)
            .and_then(|v| v.checked_add(expanded_attn))
            .and_then(|v| v.checked_add(expanded_last))
            .ok_or_else(|| Error::Validation("CHSP expanded FP32 size overflow".into()))?;
        if expanded_total > MAX_HYBRID_DECODED_BYTES {
            return Err(Error::Validation(format!(
                "CHSP expanded FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_DECODED_BYTES} byte ceiling"
            )));
        }

        // Single upfront uninitialized allocation so worker threads page-fault their own
        // disjoint output slices in parallel instead of single-threaded zero-filling.
        let mut out: Vec<u8> = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|e| Error::Validation(format!("CHSP output allocation failed: {e}")))?;

        let mut env = self.envelope;
        env.magic = CHSP_MAGIC;
        env.version = quant.wire_version();
        env.flags = quant.wire_flags();
        env.header_bytes = header_bytes as u32;
        env.payload_bytes = payload_len as u32;

        let spare = &mut out.spare_capacity_mut()[..total];
        let (env_dst, rest) = spare.split_at_mut(HYBRID_ENVELOPE_BYTES);
        let mut env_buf = [0u8; HYBRID_ENVELOPE_BYTES];
        env.write_direct(&mut env_buf)?;
        copy_bytes_to_uninit(env_dst, &env_buf);

        let (fh_dst, rest) = rest.split_at_mut(fh_len);
        let mut fh_buf = vec![0u8; fh_len];
        self.header.write_direct(&mut fh_buf)?;
        copy_bytes_to_uninit(fh_dst, &fh_buf);

        let (mut mamba_rem, rest) = rest.split_at_mut(total_mamba_wire);
        let (mut attn_rem, last_dst) = rest.split_at_mut(total_attn_wire);

        enum LayerTask<'a> {
            Mamba(&'a CascadeMambaLayer, &'a mut [MaybeUninit<u8>]),
            Attn(usize, &'a CascadeAttnLayer, &'a mut [MaybeUninit<u8>]),
        }

        let mut tasks = Vec::with_capacity(self.mamba_layers.len() + self.attn_layers.len());
        for layer in &self.mamba_layers {
            let (slice, next) = mamba_rem.split_at_mut(mamba_layer_wire);
            mamba_rem = next;
            tasks.push(LayerTask::Mamba(layer, slice));
        }
        for (idx, layer) in self.attn_layers.iter().enumerate() {
            let (slice, next) = attn_rem.split_at_mut(attn_pair_bytes);
            attn_rem = next;
            tasks.push(LayerTask::Attn(idx, layer, slice));
        }
        debug_assert!(mamba_rem.is_empty() && attn_rem.is_empty());

        let is_q8_0 = self.header.kv_type.is_q8_0();
        let n_pos = self.envelope.n_pos;
        let n_kv_heads = self.header.n_kv_heads;
        let head_dim = self.header.head_dim;

        run_tasks_parallel(
            tasks,
            n_threads,
            total_mamba_wire + total_attn_wire,
            |task| match task {
                LayerTask::Mamba(layer, dst) => {
                    let (conv_dst, ssm_dst) = dst.split_at_mut(conv_bytes);
                    write_f32_slice_uninit(conv_dst, &layer.conv_state, "CHSP conv state")?;
                    write_recurrent_state_uninit(ssm_dst, &layer.ssm_state, quant, "CHSP SSM state")
                }
                LayerTask::Attn(idx, layer, dst) => {
                    validate_hybrid_kv_bytes(
                        &layer.k_bytes,
                        is_q8_0,
                        n_pos,
                        n_kv_heads,
                        head_dim,
                        &format!("CHSP attention layer {idx} K"),
                    )?;
                    validate_hybrid_kv_bytes(
                        &layer.v_bytes,
                        is_q8_0,
                        n_pos,
                        n_kv_heads,
                        head_dim,
                        &format!("CHSP attention layer {idx} V"),
                    )?;
                    let (k_dst, v_dst) = dst.split_at_mut(attn_bytes);
                    copy_bytes_to_uninit(k_dst, &layer.k_bytes);
                    copy_bytes_to_uninit(v_dst, &layer.v_bytes);
                    Ok(())
                }
            },
        )?;

        write_f32_slice_uninit(last_dst, &self.last_hidden, "CHSP last_hidden")?;
        // SAFETY: Every byte of `spare[..total]` was initialized across the exact exhaustive
        // partition (envelope + header + mamba + attn + last_hidden) and all tasks succeeded.
        unsafe {
            out.set_len(total);
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let family = detect_hybrid_family(bytes)?;
        if family != HybridFamily::Cascade {
            return Err(Error::Validation(format!(
                "expected a CHSP page, got {} magic",
                family.as_str()
            )));
        }
        let envelope = HybridEnvelope::decode(bytes)?;
        let recurrent_quant = envelope.recurrent_quant()?;
        let (header_bytes, payload_bytes) = split_header_payload(bytes, &envelope)?;
        let header = CascadeHeader::decode(header_bytes)?;

        let conv_el = header.conv_elements()?;
        let ssm_el = header.ssm_elements()?;
        let tensor_bytes = header.attn_tensor_bytes(envelope.n_pos)?;

        let conv_bytes = checked_byte_len(&[conv_el as u64, 4], "CHSP conv bytes")?;
        let ssm_bytes = recurrent_quant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")?;
        let mamba_layer_bytes = conv_bytes
            .checked_add(ssm_bytes)
            .ok_or_else(|| Error::Validation("CHSP mamba layer byte overflow".into()))?;
        let total_mamba_bytes = checked_byte_len(
            &[header.n_mamba as u64, mamba_layer_bytes as u64],
            "CHSP total mamba payload bytes",
        )?;
        let total_attn_bytes = checked_byte_len(
            &[header.n_attn as u64, 2, tensor_bytes as u64],
            "CHSP total attention payload bytes",
        )?;
        let last_hidden_bytes =
            checked_byte_len(&[header.hidden as u64, 4], "CHSP last_hidden bytes")?;
        let expected_payload_bytes = total_mamba_bytes
            .checked_add(total_attn_bytes)
            .and_then(|v| v.checked_add(last_hidden_bytes))
            .ok_or_else(|| Error::Validation("CHSP total payload size overflow".into()))?;
        if expected_payload_bytes != payload_bytes.len() {
            return Err(Error::Validation(format!(
                "CHSP payload length {} does not match header geometry ({expected_payload_bytes} bytes expected)",
                payload_bytes.len()
            )));
        }

        let expanded_mamba_layer = checked_byte_len_with_limit(
            &[
                (conv_el as u64)
                    .checked_add(ssm_el as u64)
                    .ok_or_else(|| Error::Validation("CHSP expanded mamba overflow".into()))?,
                4,
            ],
            MAX_HYBRID_DECODED_BYTES,
            "CHSP expanded FP32 mamba layer",
        )?;
        let expanded_attn_bytes = checked_byte_len_with_limit(
            &[
                header.n_attn as u64,
                2,
                header.attn_f32_tensor_bytes(envelope.n_pos)? as u64,
            ],
            MAX_HYBRID_DECODED_BYTES,
            "CHSP materialized FP32 attention payload",
        )?;
        let expanded_total = (envelope.header_bytes as usize)
            .checked_add(checked_byte_len_with_limit(
                &[header.n_mamba as u64, expanded_mamba_layer as u64],
                MAX_HYBRID_DECODED_BYTES,
                "CHSP expanded FP32 mamba payload",
            )?)
            .and_then(|v| v.checked_add(expanded_attn_bytes))
            .and_then(|v| v.checked_add(last_hidden_bytes))
            .ok_or_else(|| Error::Validation("CHSP expanded FP32 size overflow".into()))?;
        if expanded_total > MAX_HYBRID_DECODED_BYTES {
            return Err(Error::Validation(format!(
                "CHSP expanded FP32 size {expanded_total} bytes exceeds the {MAX_HYBRID_DECODED_BYTES} byte ceiling"
            )));
        }

        let mut r = HybridReader::new(payload_bytes);
        let mut mamba_layers = Vec::new();
        mamba_layers
            .try_reserve_exact(header.n_mamba as usize)
            .map_err(|e| Error::Validation(format!("CHSP mamba layer alloc failed: {e}")))?;
        for idx in 0..header.n_mamba {
            let conv_state = r.f32_vec(conv_el, &format!("CHSP mamba layer {idx} conv"))?;
            let ssm_state = r.recurrent_state_vec(
                ssm_el,
                recurrent_quant,
                &format!("CHSP mamba layer {idx} ssm"),
            )?;
            mamba_layers.push(CascadeMambaLayer {
                conv_state,
                ssm_state,
            });
        }
        let mut attn_layers = Vec::new();
        attn_layers
            .try_reserve_exact(header.n_attn as usize)
            .map_err(|e| Error::Validation(format!("CHSP attn layer alloc failed: {e}")))?;
        for idx in 0..header.n_attn {
            let k_bytes = r
                .take(tensor_bytes, &format!("CHSP attention layer {idx} K"))?
                .to_vec();
            let v_bytes = r
                .take(tensor_bytes, &format!("CHSP attention layer {idx} V"))?
                .to_vec();
            validate_hybrid_kv_bytes(
                &k_bytes,
                header.kv_type.is_q8_0(),
                envelope.n_pos,
                header.n_kv_heads,
                header.head_dim,
                &format!("CHSP attention layer {idx} K"),
            )?;
            validate_hybrid_kv_bytes(
                &v_bytes,
                header.kv_type.is_q8_0(),
                envelope.n_pos,
                header.n_kv_heads,
                header.head_dim,
                &format!("CHSP attention layer {idx} V"),
            )?;
            attn_layers.push(CascadeAttnLayer { k_bytes, v_bytes });
        }
        let last_hidden = r.f32_vec(header.hidden as usize, "CHSP last_hidden")?;
        r.expect_end("CHSP payload")?;

        let page = Self {
            envelope,
            header,
            mamba_layers,
            attn_layers,
            last_hidden,
        };
        page.validate_inner(false)?;
        Ok(page)
    }
}
