/-
  MongrelKV.Int4Bijection — Machine-checked proofs for canonical MKKV `int4_g32`
  signed 4-bit nibble encoding, decoding, byte packing, Rust/C arithmetic-shift
  equivalence, and zero-borrow XOR-0x88 conversion to offset-8 unsigned nibbles.

  Matches `rust/src/mkkv.rs` (`quantize_mkkv_tensor`, `dequantize_mkkv_tensor_to_f32`)
  and `c/mongrelkv.h` (`mk_mkkv_dequantize_tensor`).
-/

namespace MongrelKV.Int4

/-- Canonical MKKV two's-complement 4-bit nibble encoding for `q ∈ [-8, 7]`.
    Matches Rust `((q as u8) & 0x0F)`. -/
def encodeInt4 (q : Int) : UInt8 :=
  UInt8.ofNat (Int.toNat ((q + 16) % 16))

/-- Canonical MKKV signed 4-bit nibble decoding from low 4 bits of a byte. -/
def decodeInt4 (n : UInt8) : Int :=
  let low : Nat := n.toNat % 16
  if low < 8 then (low : Int) else (low : Int) - 16

/-- Pack two signed int4 values `(lo, hi) ∈ [-8, 7]²` into one wire byte.
    Matches Rust `((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4)`. -/
def packPair (a b : Int) : UInt8 :=
  (encodeInt4 a) ||| ((encodeInt4 b) <<< 4)

/-- Unpack low signed nibble from packed wire byte. -/
def unpackLo (packed : UInt8) : Int :=
  decodeInt4 (packed &&& 0x0F)

/-- Unpack high signed nibble from packed wire byte. -/
def unpackHi (packed : UInt8) : Int :=
  decodeInt4 (packed >>> 4)

/-- Rust `((packed as i8) << 4) >> 4` modeled directly on `BitVec 8`. -/
def bvUnpackLo (packed : BitVec 8) : Int :=
  ((packed <<< 4).sshiftRight 4).toInt

/-- Rust `(packed as i8) >> 4` modeled directly on `BitVec 8`. -/
def bvUnpackHi (packed : BitVec 8) : Int :=
  (packed.sshiftRight 4).toInt

/-- Offset-8 unsigned nibble (`q + 8 ∈ [0, 15]`) used by zero-borrow DP4A/SWAR. -/
def encodeOffsetInt4 (q : Int) : UInt8 :=
  UInt8.ofNat (Int.toNat (q + 8))

/-- Theorem 1.1: `encodeInt4` always produces a 4-bit nibble `< 16`. -/
theorem encodeInt4_lt_16 (q : Int) (hlo : -8 ≤ q) (hhi : q ≤ 7) :
    (encodeInt4 q).toNat < 16 := by
  have hq : q = -8 ∨ q = -7 ∨ q = -6 ∨ q = -5 ∨ q = -4 ∨ q = -3 ∨ q = -2 ∨ q = -1 ∨
            q = 0 ∨ q = 1 ∨ q = 2 ∨ q = 3 ∨ q = 4 ∨ q = 5 ∨ q = 6 ∨ q = 7 := by omega
  rcases hq with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                 rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

/-- Theorem 1.2: `decodeInt4` always maps any byte into `[-8, 7]`. -/
theorem decodeInt4_bounds (n : UInt8) :
    -8 ≤ decodeInt4 n ∧ decodeInt4 n ≤ 7 := by
  unfold decodeInt4
  dsimp only
  split <;> omega

/-- Theorem 1.3 (Left inverse): `decodeInt4 (encodeInt4 q) = q` for all `q ∈ [-8, 7]`. -/
theorem decode_encode_int4 (q : Int) (hlo : -8 ≤ q) (hhi : q ≤ 7) :
    decodeInt4 (encodeInt4 q) = q := by
  unfold decodeInt4 encodeInt4
  have hq : q = -8 ∨ q = -7 ∨ q = -6 ∨ q = -5 ∨ q = -4 ∨ q = -3 ∨ q = -2 ∨ q = -1 ∨
            q = 0 ∨ q = 1 ∨ q = 2 ∨ q = 3 ∨ q = 4 ∨ q = 5 ∨ q = 6 ∨ q = 7 := by omega
  rcases hq with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                 rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

/-- Theorem 1.4 (Right inverse): `encodeInt4 (decodeInt4 n) = n` for all 4-bit nibbles `n < 16`.
    Together with `decode_encode_int4`, this establishes an exact bijection `[-8, 7] ≃ Fin 16`. -/
theorem encode_decode_int4 :
    ∀ n : UInt8, n.toNat < 16 → encodeInt4 (decodeInt4 n) = n := by
  decide

/-- Theorem 1.5 (Packed-byte round-trip): For all `(a, b) ∈ [-8, 7]²`, packing into
    `(lo | (hi << 4))` and unpacking recovers `(a, b)` identically without sign/mask corruption. -/
theorem pack_unpack_roundtrip (a b : Int)
    (ha1 : -8 ≤ a) (ha2 : a ≤ 7) (hb1 : -8 ≤ b) (hb2 : b ≤ 7) :
    unpackLo (packPair a b) = a ∧ unpackHi (packPair a b) = b := by
  have ha : a = -8 ∨ a = -7 ∨ a = -6 ∨ a = -5 ∨ a = -4 ∨ a = -3 ∨ a = -2 ∨ a = -1 ∨
            a = 0 ∨ a = 1 ∨ a = 2 ∨ a = 3 ∨ a = 4 ∨ a = 5 ∨ a = 6 ∨ a = 7 := by omega
  have hb : b = -8 ∨ b = -7 ∨ b = -6 ∨ b = -5 ∨ b = -4 ∨ b = -3 ∨ b = -2 ∨ b = -1 ∨
            b = 0 ∨ b = 1 ∨ b = 2 ∨ b = 3 ∨ b = 4 ∨ b = 5 ∨ b = 6 ∨ b = 7 := by omega
  rcases ha with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                 rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
  rcases hb with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                 rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
  decide

/-- Theorem 1.6 (BitVec 8 arithmetic-shift equivalence): Rust/C `((packed as i8) << 4) >> 4`
    and `(packed as i8) >> 4` match `unpackLo` / `unpackHi` for ALL 256 possible wire bytes. -/
theorem bitvec8_shift_matches_unpack :
    ∀ packed : BitVec 8,
      bvUnpackLo packed = unpackLo (UInt8.ofBitVec packed) ∧
      bvUnpackHi packed = unpackHi (UInt8.ofBitVec packed) := by
  decide

/-- Theorem 1.7 (Zero-borrow XOR-0x08 nibble conversion): Flipping bit 3 of a canonical MKKV
    two's-complement nibble converts it directly into the unsigned offset-8 code `q + 8 ∈ [0, 15]`
    with zero branches and zero arithmetic borrow. -/
theorem twosComp_xor8_eq_offset (q : Int) (hlo : -8 ≤ q) (hhi : q ≤ 7) :
    (encodeInt4 q ^^^ 0x08) = encodeOffsetInt4 q ∧ (encodeOffsetInt4 q).toNat < 16 := by
  have hq : q = -8 ∨ q = -7 ∨ q = -6 ∨ q = -5 ∨ q = -4 ∨ q = -3 ∨ q = -2 ∨ q = -1 ∨
            q = 0 ∨ q = 1 ∨ q = 2 ∨ q = 3 ∨ q = 4 ∨ q = 5 ∨ q = 6 ∨ q = 7 := by omega
  rcases hq with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                 rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

/-- Theorem 1.8 (Packed-byte XOR-0x88 zero-borrow conversion): XORing a packed canonical MKKV
    byte with `0x88` converts BOTH nibbles simultaneously into `(a + 8)` and `(b + 8)` in `[0, 15]`
    with zero cross-nibble borrow or sign-extension. -/
theorem packPair_xor88_eq_offset_lanes (a b : Int)
    (ha1 : -8 ≤ a) (ha2 : a ≤ 7) (hb1 : -8 ≤ b) (hb2 : b ≤ 7) :
    let u := packPair a b ^^^ 0x88
    (u &&& 0x0F) = encodeOffsetInt4 a ∧ (u >>> 4) = encodeOffsetInt4 b := by
  have ha : a = -8 ∨ a = -7 ∨ a = -6 ∨ a = -5 ∨ a = -4 ∨ a = -3 ∨ a = -2 ∨ a = -1 ∨
            a = 0 ∨ a = 1 ∨ a = 2 ∨ a = 3 ∨ a = 4 ∨ a = 5 ∨ a = 6 ∨ a = 7 := by omega
  have hb : b = -8 ∨ b = -7 ∨ b = -6 ∨ b = -5 ∨ b = -4 ∨ b = -3 ∨ b = -2 ∨ b = -1 ∨
            b = 0 ∨ b = 1 ∨ b = 2 ∨ b = 3 ∨ b = 4 ∨ b = 5 ∨ b = 6 ∨ b = 7 := by omega
  rcases ha with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                 rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
  rcases hb with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                 rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
  decide

end MongrelKV.Int4
