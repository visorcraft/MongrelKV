import Lean
import MongrelKV

open Lean Elab Command

/-!
  Machine-enforced axiom hygiene gate: `lake build VerifyAxioms` FAILS with a
  compile error if ANY listed theorem depends on `sorryAx`, compiler-trust
  axioms (`Lean.ofReduceBool`, `Lean.trustCompiler`), or any custom axiom
  outside Lean's standard core `{propext, Classical.choice, Quot.sound}`.
-/

private def allowedAxioms : List Name :=
  [``propext, ``Classical.choice, ``Quot.sound]

elab "#verify_standard_axioms " ids:ident+ : command => do
  let env ← getEnv
  for id in ids do
    let name ← resolveGlobalConstNoOverload id
    let axioms ← Lean.collectAxioms name
    for ax in axioms do
      if !(allowedAxioms.contains ax) then
        throwError "Theorem '{name}' depends on forbidden axiom '{ax}' (allowed: {allowedAxioms})"
    if !env.contains name then
      throwError "Unknown theorem '{name}'"
    logInfo m!"verified '{name}': {axioms.toList}"

#verify_standard_axioms
  MongrelKV.Int4.encodeInt4_lt_16
  MongrelKV.Int4.decodeInt4_bounds
  MongrelKV.Int4.decode_encode_int4
  MongrelKV.Int4.encode_decode_int4
  MongrelKV.Int4.pack_unpack_roundtrip
  MongrelKV.Int4.bitvec8_shift_matches_unpack
  MongrelKV.Int4.twosComp_xor8_eq_offset
  MongrelKV.Int4.packPair_xor88_eq_offset_lanes
  MongrelKV.DP4A.zero_borrow_lane_int
  MongrelKV.DP4A.zero_borrow_dp4a_4lane_int
  MongrelKV.DP4A.zero_borrow_vec_int
  MongrelKV.DP4A.dp4a_accum_bounds
  MongrelKV.DP4A.bitvec32_zero_borrow_dp4a_exact
  MongrelKV.DP4A.bitvec32_group32_dp4a_exact
  MongrelKV.DP4A.swar_u32_xor88888888_lane_independent
  MongrelKV.DP4A.maddubs_pair_in_int16_range
  MongrelKV.Wire.checkedAddU64_sound
  MongrelKV.Wire.checkedMulU64_sound
  MongrelKV.Wire.int4PayloadBytes_eq_mul_18
  MongrelKV.Wire.int4PayloadBytes_no_overflow_u64
  MongrelKV.Wire.accumulateDecodedBytes_safe
  MongrelKV.Wire.ceil_bomb_rejected
  MongrelKV.Layout.groupIdx_lt_numGroups
  MongrelKV.Layout.laneIdx_bounds_and_reconstruct
  MongrelKV.Layout.nibbleByteOffset_in_bounds
  MongrelKV.Layout.scaleByteOffset_in_bounds
  MongrelKV.Layout.exact_multiple_32_layout
  MongrelKV.Layout.nibble_slot_injective
  MongrelKV.Layout.tail_padding_disjoint_from_next_layer
  MongrelKV.Layout.sequential_layers_non_overlapping
