/-
  MongrelKV.Group32Layout — Machine-checked abstract `Nat` proofs of group-32
  indexing, lane bounds, packed nibble & scale byte offsets, tail-padding
  containment, and non-overlapping sequential layer span layout.

  Note: Machine-width `UInt64` overflow safety and ceiling enforcement are
  proved separately in `MongrelKV.WireBounds`; parser descriptor framing and
  trailing-byte checks are verified by the C/Rust/Python conformance suites.
-/

import MongrelKV.WireBounds

namespace MongrelKV.Layout

open MongrelKV.Wire

/-- Group index for logical element `i` under `group_size = 32`. -/
def groupIdx (i : Nat) : Nat := i / 32

/-- Intra-group lane index for logical element `i`. -/
def laneIdx (i : Nat) : Nat := i % 32

/-- Packed byte offset of element `i` inside the `int4_g32` data section (`16 B` per group). -/
def nibbleByteOffset (i : Nat) : Nat := groupIdx i * 16 + laneIdx i / 2

/-- Nibble parity (`0` = low nibble, `1` = high nibble). -/
def nibbleShiftBits (i : Nat) : Nat := (laneIdx i % 2) * 4

/-- FP16 scale byte offset of element `i`'s group inside the scales section (`2 B` per group). -/
def scaleByteOffset (i : Nat) : Nat := groupIdx i * 2

/-- Theorem 4.1: Every valid element `i < n_elems` maps to a group strictly `< numGroups n_elems`. -/
theorem groupIdx_lt_numGroups (n_elems i : Nat) (hi : i < n_elems) :
    groupIdx i < numGroups n_elems := by
  unfold groupIdx numGroups
  omega

/-- Theorem 4.2: Every lane index satisfies `laneIdx i < 32` and reconstructs `i`. -/
theorem laneIdx_bounds_and_reconstruct (i : Nat) :
    laneIdx i < 32 ∧ groupIdx i * 32 + laneIdx i = i := by
  unfold groupIdx laneIdx
  omega

/-- Theorem 4.3: Every valid element's packed byte offset lies strictly within
    `int4DataBytes n_elems = numGroups n_elems * 16`. -/
theorem nibbleByteOffset_in_bounds (n_elems i : Nat) (hi : i < n_elems) :
    nibbleByteOffset i < int4DataBytes n_elems := by
  unfold nibbleByteOffset int4DataBytes groupIdx laneIdx numGroups
  omega

/-- Theorem 4.4: Every valid element's 2-byte FP16 scale lies strictly within
    `int4ScaleBytes n_elems = numGroups n_elems * 2`. -/
theorem scaleByteOffset_in_bounds (n_elems i : Nat) (hi : i < n_elems) :
    scaleByteOffset i + 2 ≤ int4ScaleBytes n_elems := by
  unfold scaleByteOffset int4ScaleBytes groupIdx numGroups
  omega

/-- Theorem 4.5 (Exact multiple of 32): When `n_elems = 32 * k` (canonical `head_dim % 32 == 0`
    in MKKV), there is zero tail waste: `numGroups (32 * k) = k` and `int4DataBytes = 16 * k`. -/
theorem exact_multiple_32_layout (k : Nat) :
    numGroups (32 * k) = k ∧
    int4DataBytes (32 * k) = 16 * k ∧
    int4ScaleBytes (32 * k) = 2 * k := by
  unfold int4DataBytes int4ScaleBytes
  unfold numGroups
  omega

/-- Theorem 4.6 (Distinct logical indices map to distinct `(byteOffset, nibbleShiftBits)` slots):
    No two distinct elements `i ≠ j` can alias the same nibble in the packed buffer! -/
theorem nibble_slot_injective (i j : Nat)
    (hbyte : nibbleByteOffset i = nibbleByteOffset j)
    (hshift : nibbleShiftBits i = nibbleShiftBits j) :
    i = j := by
  unfold nibbleByteOffset nibbleShiftBits groupIdx laneIdx at *
  omega

/-- Byte layout of a single MKKV layer starting at `base`. -/
structure LayerWireSpan where
  desc_bytes : Nat
  k_data_len : Nat
  v_data_len : Nat
  k_scales_len : Nat
  v_scales_len : Nat
deriving Repr, DecidableEq

def LayerWireSpan.totalBytes (s : LayerWireSpan) : Nat :=
  s.desc_bytes + s.k_data_len + s.v_data_len + s.k_scales_len + s.v_scales_len

def LayerWireSpan.kDataStart (base : Nat) (s : LayerWireSpan) : Nat :=
  base + s.desc_bytes

def LayerWireSpan.kDataEnd (base : Nat) (s : LayerWireSpan) : Nat :=
  base + s.desc_bytes + s.k_data_len

def LayerWireSpan.nextLayerBase (base : Nat) (s : LayerWireSpan) : Nat :=
  base + s.totalBytes

/-- Theorem 4.7 (Tail-padding containment & non-overlap):
    Even for padded tail lanes `n_elems ≤ j < numGroups n_elems * 32`, their packed byte
    `kDataStart + nibbleByteOffset j` stays strictly inside `[kDataStart, kDataEnd)` and
    NEVER overlaps `v_data`, `k_scales`, `v_scales`, or the next layer descriptor! -/
theorem tail_padding_disjoint_from_next_layer
    (base n_elems : Nat) (s : LayerWireSpan)
    (hk : s.k_data_len = int4DataBytes n_elems)
    (j : Nat) (hj : j < numGroups n_elems * 32) :
    s.kDataStart base ≤ s.kDataStart base + nibbleByteOffset j ∧
    s.kDataStart base + nibbleByteOffset j < s.kDataEnd base ∧
    s.kDataEnd base ≤ s.nextLayerBase base := by
  unfold LayerWireSpan.kDataStart LayerWireSpan.kDataEnd LayerWireSpan.nextLayerBase
    LayerWireSpan.totalBytes nibbleByteOffset int4DataBytes groupIdx laneIdx numGroups at *
  omega

/-- Compute the starting byte offset of layer `idx` in a sequential multi-layer MKKV page. -/
def layerOffset (header_bytes : Nat) (spans : List LayerWireSpan) (idx : Nat) : Nat :=
  header_bytes + (spans.take idx).foldl (fun acc s => acc + s.totalBytes) 0

/-- Helper lemma: `take (idx + 1)` advances offset by `s.totalBytes`. -/
theorem foldl_total_shift (spans : List LayerWireSpan) (init : Nat) :
    spans.foldl (fun acc s => acc + s.totalBytes) init =
    init + spans.foldl (fun acc s => acc + s.totalBytes) 0 := by
  induction spans generalizing init with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, Nat.zero_add]
    rw [ih (init + x.totalBytes), ih x.totalBytes]
    omega

/-- Helper: `layerOffset` is monotone with respect to layer index, and every earlier layer's
    end offset `≤` every strictly later layer's start offset. -/
theorem layerOffset_step
    (header_bytes : Nat) (spans : List LayerWireSpan) (i : Nat) (hi : i < spans.length) :
    layerOffset header_bytes spans (i + 1) =
    layerOffset header_bytes spans i + (spans[i]).totalBytes := by
  unfold layerOffset
  have htake : spans.take (i + 1) = spans.take i ++ [spans[i]] := List.take_succ_eq_append_getElem hi
  rw [htake, List.foldl_append, List.foldl_cons, List.foldl_nil]
  omega

theorem layerOffset_mono
    (header_bytes : Nat) (spans : List LayerWireSpan) (a b : Nat) (hab : a ≤ b) :
    layerOffset header_bytes spans a ≤ layerOffset header_bytes spans b := by
  induction b with
  | zero =>
    have ha : a = 0 := by omega
    subst ha
    exact Nat.le_refl _
  | succ b ih =>
    by_cases h : a ≤ b
    · have h1 := ih h
      by_cases hb : b < spans.length
      · rw [layerOffset_step header_bytes spans b hb]
        omega
      · have heq : spans.take (b + 1) = spans.take b := by
          rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega)]
        unfold layerOffset at *
        rw [heq]
        exact h1
    · have ha : a = b + 1 := by omega
      subst ha
      exact Nat.le_refl _

/-- Theorem 4.8 (Sequential multi-layer disjointness):
    For any two distinct layers `a < b < spans.length`, the end of layer `a` is `≤` the start
    of layer `b`, so layer `a`'s descriptor, K/V payloads, padded tail lanes, and scales can
    NEVER overlap layer `b`'s descriptor or payload. -/
theorem sequential_layers_non_overlapping
    (header_bytes : Nat) (spans : List LayerWireSpan) (a b : Nat)
    (hab : a < b) (hb : b < spans.length) :
    layerOffset header_bytes spans a + (spans[a]'(Nat.lt_trans hab hb)).totalBytes ≤
      layerOffset header_bytes spans b := by
  have ha : a < spans.length := Nat.lt_trans hab hb
  rw [← layerOffset_step header_bytes spans a ha]
  exact layerOffset_mono header_bytes spans (a + 1) b hab

end MongrelKV.Layout
