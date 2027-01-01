/-
  MongrelKV.ZeroBorrowDP4A — Machine-checked algebraic & BitVec 32 overflow-safety
  proofs for the zero-borrow offset-nibble DP4A / SWAR identity:
      (q + 8) * x - 8 * x == q * x
  over `Int`, arbitrary-length / group-32 dot products, `BitVec 32` signed accumulators
  with explicit overflow preconditions, and 8-lane packed `BitVec 32` XOR `0x88888888`.
-/

namespace MongrelKV.DP4A

/-- Signed dot product of two integer vectors represented as lists. -/
def dotSigned : List Int → List Int → Int
  | q :: qs, x :: xs => q * x + dotSigned qs xs
  | _, _ => 0

/-- Offset-8 unsigned-times-signed dot product `(q + 8) * x`. -/
def dotOffset8 : List Int → List Int → Int
  | q :: qs, x :: xs => (q + 8) * x + dotOffset8 qs xs
  | _, _ => 0

/-- Sum of query vector elements paired with `qs`. -/
def sumPaired : List Int → List Int → Int
  | _ :: qs, x :: xs => x + sumPaired qs xs
  | _, _ => 0

/-- Theorem 2.1 (Scalar identity): `(q + 8) * x - 8 * x = q * x` for all integers `q, x`. -/
theorem zero_borrow_lane_int (q x : Int) :
    (q + 8) * x - 8 * x = q * x := by
  have h1 : (q + 8) * x = q * x + 8 * x := Int.add_mul q 8 x
  omega

/-- Theorem 2.2 (4-lane DP4A identity): Exact identity for a 4-lane `__dp4a(u8x4, s8x4, acc)`
    or AVX-VNNI `vpdpbusd` instruction. -/
theorem zero_borrow_dp4a_4lane_int
    (q0 q1 q2 q3 x0 x1 x2 x3 : Int) :
    ((q0 + 8) * x0 + (q1 + 8) * x1 + (q2 + 8) * x2 + (q3 + 8) * x3)
      - 8 * (x0 + x1 + x2 + x3) =
    q0 * x0 + q1 * x1 + q2 * x2 + q3 * x3 := by
  have h0 : (q0 + 8) * x0 = q0 * x0 + 8 * x0 := Int.add_mul q0 8 x0
  have h1 : (q1 + 8) * x1 = q1 * x1 + 8 * x1 := Int.add_mul q1 8 x1
  have h2 : (q2 + 8) * x2 = q2 * x2 + 8 * x2 := Int.add_mul q2 8 x2
  have h3 : (q3 + 8) * x3 = q3 * x3 + 8 * x3 := Int.add_mul q3 8 x3
  have hs : 8 * (x0 + x1 + x2 + x3) = 8 * x0 + 8 * x1 + 8 * x2 + 8 * x3 := by
    rw [Int.mul_add, Int.mul_add, Int.mul_add]
  omega

/-- Theorem 2.3 (Vector / Group-32 general identity): For any lists `qs, xs` (in particular
    every 32-element `int4_g32` group), subtracting `8 * ∑ x_i` from the unsigned-offset
    dot product yields the exact signed dot product. -/
theorem zero_borrow_vec_int : ∀ (qs xs : List Int),
    dotOffset8 qs xs - 8 * sumPaired qs xs = dotSigned qs xs
  | [], _ => by simp [dotOffset8, sumPaired, dotSigned]
  | _ :: _, [] => by simp [dotOffset8, sumPaired, dotSigned]
  | q :: qs, x :: xs => by
    simp only [dotOffset8, sumPaired, dotSigned]
    have ih := zero_borrow_vec_int qs xs
    have hm : (q + 8) * x = q * x + 8 * x := Int.add_mul q 8 x
    have hs : 8 * (x + sumPaired qs xs) = 8 * x + 8 * sumPaired qs xs := Int.mul_add 8 x _
    omega

/-- Range predicate for quantized int4 codes `q ∈ [-8, 7]`. -/
def ValidInt4List : List Int → Prop
  | [] => True
  | q :: qs => (-8 ≤ q ∧ q ≤ 7) ∧ ValidInt4List qs

/-- Range predicate for INT8 query activations `x ∈ [-128, 127]`. -/
def ValidInt8List : List Int → Prop
  | [] => True
  | x :: xs => (-128 ≤ x ∧ x ≤ 127) ∧ ValidInt8List xs

/-- Helper bound for one lane: if `q ∈ [-8, 7]` and `x ∈ [-128, 127]`, then
    `|(q + 8) * x| ≤ 15 * 128 = 1920`. -/
theorem offset_lane_abs_bound (q x : Int)
    (hq1 : -8 ≤ q) (hq2 : q ≤ 7) (hx1 : -128 ≤ x) (hx2 : x ≤ 127) :
    -1920 ≤ (q + 8) * x ∧ (q + 8) * x ≤ 1920 := by
  have hu1 : 0 ≤ q + 8 := by omega
  have hu2 : q + 8 ≤ 15 := by omega
  constructor
  · have hmul : (q + 8) * (-128) ≤ (q + 8) * x := Int.mul_le_mul_of_nonneg_left hx1 hu1
    have hmul2 : 15 * (-128) ≤ (q + 8) * (-128) := by omega
    omega
  · have hmul : (q + 8) * x ≤ (q + 8) * 127 := Int.mul_le_mul_of_nonneg_left hx2 hu1
    have hmul2 : (q + 8) * 127 ≤ 15 * 127 := by omega
    omega

/-- Helper bound for signed lane: `|q * x| ≤ 8 * 128 = 1024`. -/
theorem signed_lane_abs_bound (q x : Int)
    (hq1 : -8 ≤ q) (hq2 : q ≤ 7) (hx1 : -128 ≤ x) (hx2 : x ≤ 127) :
    -1024 ≤ q * x ∧ q * x ≤ 1024 := by
  have h1 := offset_lane_abs_bound q x hq1 hq2 hx1 hx2
  have h2 : (q + 8) * x = q * x + 8 * x := Int.add_mul q 8 x
  by_cases hq0 : 0 ≤ q
  · have hlo : q * (-128) ≤ q * x := Int.mul_le_mul_of_nonneg_left hx1 hq0
    have hhi : q * x ≤ q * 127 := Int.mul_le_mul_of_nonneg_left hx2 hq0
    omega
  · have hqneg : 0 ≤ -q := by omega
    have hlo : (-q) * (-128) ≤ (-q) * x := Int.mul_le_mul_of_nonneg_left hx1 hqneg
    have hhi : (-q) * x ≤ (-q) * 127 := Int.mul_le_mul_of_nonneg_left hx2 hqneg
    have hneg : (-q) * x = -(q * x) := Int.neg_mul q x
    omega

/-- Theorem 2.4 (Accumulated DP4A magnitude bounds): Over any vector of length `n` with
    `q_i ∈ [-8, 7]` and `x_i ∈ [-128, 127]`, all three intermediate sums are tightly bounded. -/
theorem dp4a_accum_bounds :
    ∀ (qs xs : List Int),
      ValidInt4List qs → ValidInt8List xs →
      -(1920 * (qs.length : Int)) ≤ dotOffset8 qs xs ∧
        dotOffset8 qs xs ≤ 1920 * (qs.length : Int) ∧
      -(1024 * (qs.length : Int)) ≤ 8 * sumPaired qs xs ∧
        8 * sumPaired qs xs ≤ 1024 * (qs.length : Int) ∧
      -(1024 * (qs.length : Int)) ≤ dotSigned qs xs ∧
        dotSigned qs xs ≤ 1024 * (qs.length : Int)
  | [], _, _, _ => by simp [dotOffset8, sumPaired, dotSigned]
  | _ :: qs, [], _, _ => by
    simp only [dotOffset8, sumPaired, dotSigned, List.length_cons]
    omega
  | q :: qs, x :: xs, ⟨⟨hq1, hq2⟩, hqs⟩, ⟨⟨hx1, hx2⟩, hxs⟩ => by
    have ih := dp4a_accum_bounds qs xs hqs hxs
    have hOff := offset_lane_abs_bound q x hq1 hq2 hx1 hx2
    have hSig := signed_lane_abs_bound q x hq1 hq2 hx1 hx2
    simp only [dotOffset8, sumPaired, dotSigned, List.length_cons]
    have hs : 8 * (x + sumPaired qs xs) = 8 * x + 8 * sumPaired qs xs := Int.mul_add 8 x _
    omega

/-- Signed 32-bit `BitVec 32` representable range `[-2^31, 2^31 - 1]`. -/
def InInt32Range (v : Int) : Prop :=
  -(2147483648 : Int) ≤ v ∧ v ≤ 2147483647

/-- Lemma: `BitVec.ofInt 32 v` round-trips `.toInt` exactly when `v ∈ [-2^31, 2^31 - 1]`. -/
theorem bitvec32_ofInt_toInt_exact (v : Int) (hr : InInt32Range v) :
    (BitVec.ofInt 32 v).toInt = v := by
  unfold InInt32Range at hr
  rw [BitVec.toInt_ofInt]
  have h1 : (2 : Int) ^ 32 = 4294967296 := by decide
  have h2 : (2 : Int) ^ (32 - 1) = 2147483648 := by decide
  simp only [Int.bmod]
  omega

/-- Theorem 2.5 (`BitVec 32` zero-borrow DP4A exactness with explicit overflow preconditions):
    Whenever vector length `n ≤ 1_118_480` (e.g. any `group_size = 32`, or even full head_dim
    up to `34,952` groups = `1.1M` elements!), hardware 32-bit two's-complement subtraction
    `BitVec.ofInt 32 (dotOffset8 qs xs) - BitVec.ofInt 32 (8 * sumPaired qs xs)` NEVER overflows
    and recovers the EXACT mathematical signed dot product `dotSigned qs xs`. -/
theorem bitvec32_zero_borrow_dp4a_exact
    (qs xs : List Int)
    (hqs : ValidInt4List qs)
    (hxs : ValidInt8List xs)
    (hlen : qs.length ≤ 1118480) :
    let bvOff  : BitVec 32 := BitVec.ofInt 32 (dotOffset8 qs xs)
    let bvCorr : BitVec 32 := BitVec.ofInt 32 (8 * sumPaired qs xs)
    let bvTrue : BitVec 32 := BitVec.ofInt 32 (dotSigned qs xs)
    bvOff - bvCorr = bvTrue ∧ (bvOff - bvCorr).toInt = dotSigned qs xs := by
  have hvec := zero_borrow_vec_int qs xs
  have hb := dp4a_accum_bounds qs xs hqs hxs
  have hOffRange : InInt32Range (dotOffset8 qs xs) := by
    unfold InInt32Range
    omega
  have hCorrRange : InInt32Range (8 * sumPaired qs xs) := by
    unfold InInt32Range
    omega
  have hTrueRange : InInt32Range (dotSigned qs xs) := by
    unfold InInt32Range
    omega
  have htoInt :
      (BitVec.ofInt 32 (dotOffset8 qs xs) - BitVec.ofInt 32 (8 * sumPaired qs xs)).toInt =
      dotSigned qs xs := by
    rw [BitVec.toInt_sub,
        bitvec32_ofInt_toInt_exact (dotOffset8 qs xs) hOffRange,
        bitvec32_ofInt_toInt_exact (8 * sumPaired qs xs) hCorrRange,
        hvec]
    unfold InInt32Range at hTrueRange
    have h1 : (2 : Int) ^ 32 = 4294967296 := by decide
    simp only [Int.bmod]
    omega
  have hsub :
      BitVec.ofInt 32 (dotOffset8 qs xs) - BitVec.ofInt 32 (8 * sumPaired qs xs) =
      BitVec.ofInt 32 (dotSigned qs xs) := by
    apply BitVec.eq_of_toInt_eq
    rw [htoInt, bitvec32_ofInt_toInt_exact (dotSigned qs xs) hTrueRange]
  exact ⟨hsub, htoInt⟩

/-- Corollary 2.6 (Single group-32 overflow-freedom): Any 32-element `int4_g32` group
    satisfies `qs.length = 32 ≤ 1_118_480` with `35,000×` headroom against `Int32` overflow. -/
theorem bitvec32_group32_dp4a_exact
    (qs xs : List Int)
    (hqs : ValidInt4List qs)
    (hxs : ValidInt8List xs)
    (h32 : qs.length = 32) :
    (BitVec.ofInt 32 (dotOffset8 qs xs) - BitVec.ofInt 32 (8 * sumPaired qs xs)).toInt =
      dotSigned qs xs :=
  (bitvec32_zero_borrow_dp4a_exact qs xs hqs hxs (by omega)).2

/-- Extract the `k`-th 4-bit nibble (`k ∈ Fin 8`) from a 32-bit SWAR word. -/
def extractNibble32 (w : BitVec 32) (k : Fin 8) : BitVec 4 :=
  (w >>> (4 * k.val)).truncate 4

/-- Theorem 2.7 (8-lane SWAR `w ^^^ 0x88888888` zero-borrow lane independence):
    XORing a packed 32-bit word of 8 MKKV signed int4 nibbles with `0x88888888` flips bit 3
    of every 4-bit lane independently with ZERO cross-lane carry or borrow (pure kernel proof!). -/
theorem swar_u32_xor88888888_lane_independent (w : BitVec 32) (k : Fin 8) :
    extractNibble32 (w ^^^ 0x88888888#32) k = extractNibble32 w k ^^^ 0x8#4 := by
  unfold extractNibble32
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hk := k.isLt
  have hi4 : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
  have hk8 : k.val = 0 ∨ k.val = 1 ∨ k.val = 2 ∨ k.val = 3 ∨
             k.val = 4 ∨ k.val = 5 ∨ k.val = 6 ∨ k.val = 7 := by omega
  rcases hi4 with rfl | rfl | rfl | rfl <;>
  rcases hk8 with h | h | h | h | h | h | h | h <;>
  simp [h, BitVec.truncate]

/-- Signed 16-bit representable range `[-2^15, 2^15 - 1]`. -/
def InInt16Range (v : Int) : Prop :=
  -(32768 : Int) ≤ v ∧ v ≤ 32767

/-- Theorem 2.8 (AVX2 `_mm256_maddubs_epi16` pairwise saturation-freedom):
    For any two signed int4 codes `q0, q1 ∈ [-8, 7]` and two signed int8 activations
    `x0, x1 ∈ [-128, 127]`, the unsigned-offset pairwise sum
    `(q0 + 8) * x0 + (q1 + 8) * x1` stays strictly in `[-3840, 3810] ⊂ [-32768, 32767]`,
    guaranteeing ZERO signed 16-bit saturation in AVX2 `vpmaddubsw`. -/
theorem maddubs_pair_in_int16_range
    (q0 q1 x0 x1 : Int)
    (hq0_lo : -8 ≤ q0) (hq0_hi : q0 ≤ 7)
    (hq1_lo : -8 ≤ q1) (hq1_hi : q1 ≤ 7)
    (hx0_lo : -128 ≤ x0) (hx0_hi : x0 ≤ 127)
    (hx1_lo : -128 ≤ x1) (hx1_hi : x1 ≤ 127) :
    let pairSum : Int := (q0 + 8) * x0 + (q1 + 8) * x1;
    -(3840 : Int) ≤ pairSum ∧ pairSum ≤ 3810 ∧ InInt16Range pairSum := by
  have h0 := offset_lane_abs_bound q0 x0 hq0_lo hq0_hi hx0_lo hx0_hi
  have h1 := offset_lane_abs_bound q1 x1 hq1_lo hq1_hi hx1_lo hx1_hi
  have hu0_lo : 0 ≤ q0 + 8 := by omega
  have hu1_lo : 0 ≤ q1 + 8 := by omega
  have htop0 : (q0 + 8) * x0 ≤ 15 * 127 := by
    have a : (q0 + 8) * x0 ≤ (q0 + 8) * 127 := Int.mul_le_mul_of_nonneg_left hx0_hi hu0_lo
    have b : (q0 + 8) * 127 ≤ 15 * 127 := by omega
    omega
  have htop1 : (q1 + 8) * x1 ≤ 15 * 127 := by
    have a : (q1 + 8) * x1 ≤ (q1 + 8) * 127 := Int.mul_le_mul_of_nonneg_left hx1_hi hu1_lo
    have b : (q1 + 8) * 127 ≤ 15 * 127 := by omega
    omega
  unfold InInt16Range
  omega

end MongrelKV.DP4A
