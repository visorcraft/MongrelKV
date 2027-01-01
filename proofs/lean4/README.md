# MongrelKV Lean 4 Formal Wire, Zero-Borrow, & Walsh-Hadamard Proofs

Machine-checked Lean 4 proofs (`Lean v4.37.1`, `Lake 5.0.0`) certifying the core
algebraic, bit-level, overflow-safety, abstract span-layout, and Walsh-Hadamard
rotation invariants of canonical `MKKV` v1/v2 `int4_g32` pages, the zero-borrow
`w ^ 0x88888888` SWAR / AVX2 / AVX-VNNI / DP4A fast path, and Hadamard-rotated
(FWHT) `int4_g32` on RoPE-free `V` and `scope_id = 9` MLA.

## Proved Theorems (45 Verified Theorems, 0 `sorry`, Enforced Axiom Gate)

| Module | Theorems | Certified Invariants |
|---|---:|---|
| [`MongrelKV/Int4Bijection.lean`](MongrelKV/Int4Bijection.lean) | 8 | Exact bijection `[-8, 7] ≃ Fin 16` for canonical two's-complement `int4_g32` nibbles; packed-byte `(lo \| (hi << 4))` round-trip over all `[-8, 7]²`; `BitVec 8` arithmetic-shift equivalence across all 256 wire bytes; **zero-borrow XOR-`0x08` / XOR-`0x88`** conversion from canonical signed wire nibbles directly into unsigned offset-8 codes `q + 8 ∈ [0, 15]` without cross-nibble borrow. |
| [`MongrelKV/ZeroBorrowDP4A.lean`](MongrelKV/ZeroBorrowDP4A.lean) | 8 | Exact identity `(q + 8) * x - 8 * x = q * x` over scalar, 4-lane DP4A/VNNI, and arbitrary-length / group-32 vectors; tight accumulator magnitude bounds for `q ∈ [-8, 7], x ∈ [-128, 127]`; **`BitVec 32` signed overflow-freedom & exactness** for all `n ≤ 1,118,480` (34,952 groups); pure-kernel 8-lane `BitVec 32` proof of `(w ^^^ 0x88888888)` zero-borrow lane independence; **AVX2 `vpmaddubsw` (`_mm256_maddubs_epi16`) `Int16` saturation-freedom** (`pairSum ∈ [-3840, 3810] ⊂ [-32768, 32767]`). |
| [`MongrelKV/WireBounds.lean`](MongrelKV/WireBounds.lean) | 6 | Soundness of checked `UInt64` addition & multiplication; exact `int4PayloadBytes = numGroups * 18`; `UInt64` non-overflow of `int4_g32` sizes parameterized over any `max_decoded_bytes ≤ HARD_MAX_DECODED_BYTES` (`16 GiB`, covering the `256 MiB` spec baseline, `4 GiB` default cap, and `16 GiB` hard cap); multi-layer checked expanded-FP32 budget soundness (`accumulateDecodedBytes_safe`) and fail-closed decompression-bomb rejection (`ceil_bomb_rejected`). |
| [`MongrelKV/Group32Layout.lean`](MongrelKV/Group32Layout.lean) | 8 | Abstract `Nat` layout invariants: `groupIdx < numGroups`, `laneIdx < 32`, in-bounds nibble byte & FP16 scale offsets, exact-32 zero waste, `(byteOffset, nibbleShiftBits)` slot injectivity, tail-padding containment strictly inside `[kDataStart, kDataEnd)`, and sequential multi-layer span non-overlap across arbitrary layer lists. |
| [`MongrelKV/WalshHadamard.lean`](MongrelKV/WalshHadamard.lean) | 15 | **Algebraic & Iterative-Butterfly Theorems (11, exact `Int` unnormalized `wht` / `whtIter`):** general induction proofs for ALL `k : Nat` of linearity (`wht_add`, `wht_sub`, `wht_smul`), involutivity (`wht k (wht k v) i = 2^k * v i`, yielding orthonormal `H_{2^k}² = I` upon `1/√(2^k)` scaling), inner-product orthogonality (`⟨wht u, wht v⟩ = 2^k · ⟨u, v⟩`), Parseval L2-energy scaling, symmetry (`⟨wht u, v⟩ = ⟨u, wht v⟩`), **iterative ascending-half-stride butterfly equivalence** (`whtIter_eq_wht`, proving the `h = 1, 2, ..., 2^(k-1)` loop matches recursive `wht`), and DeepSeek MLA block-FWHT `H_512 ⊕ I_64` RoPE-tail invariance (`[512..576)`) and `c_KV` involutivity. **Schema-Level Wire Contract Theorems (4, certifying `spec/MKKV-v2.md` §4.2–§4.3 tables/bounds, distinct from codec code extraction):** `layer_quant_id` (`1..=7`) fail-closed boundary (`0` and `≥ 8`), non-MLA K-plane schema RoPE-safety (`nonMla_k_never_fwht_rotated`), and `UInt64` non-overflow & compression bounds for asymmetric `layer_quant_id = 4` (`52 B/group`) and 1-plane MLA FWHT (`18 B/group`). |

All 45 theorems are enforced by `#verify_standard_axioms` in
[`VerifyAxioms.lean`](VerifyAxioms.lean), which **fails `lake build` with a
compile error** if any theorem depends on `sorryAx`, compiler-trust axioms
(`Lean.ofReduceBool` / `Lean.trustCompiler`), or any custom axiom outside Lean's
standard core `{propext, Classical.choice, Quot.sound}`.

## Building & Verifying

Requires Lean 4 via [`elan`](https://github.com/leanprover/elan) (matching
[`lean-toolchain`](lean-toolchain), `leanprover/lean4:v4.37.1`):

```bash
cd proofs/lean4
lake build
```

To force a full clean rebuild and axiom gate check:

```bash
lake clean
lake build VerifyAxioms
```
