/-
  MongrelKV.WalshHadamard — Machine-checked proofs over exact integers (`Int`) of:
  1. Algebraic & iterative-butterfly Walsh-Hadamard invariants:
     - Unnormalized recursive Sylvester transform `wht k` (`H_{2^k}` before `1/√(2^k)` scaling):
       linearity, involutivity (`wht k (wht k v) = 2^k • v`), inner-product orthogonality
       (`⟨wht u, wht v⟩ = 2^k • ⟨u, v⟩`), Parseval energy scaling, and symmetry.
     - Exact equivalence (`whtIter_eq_wht`) between the iterative ascending-half-stride
       butterfly loop (`h = 1, 2, 4, ..., 2^(k-1)`, matching the loop structure in
       `c/mongrelkv.h`, `rust/src/mkkv.rs`, and `python/mongrelkv/mkkv.py`) and recursive `wht`.
     - DeepSeek MLA block-FWHT (`H_512 ⊕ I_64` on `Fin 576 → Int`) exact RoPE-tail invariance
       (`[512..576)`) and `c_KV` prefix involutivity.
     (Orthonormal `H_{2^k}² = I` follows in real arithmetic upon scaling by `1/√(2^k)`;
     IEEE-754 FP64 rounding and cross-language FP32 bit parity are verified by the
     68-vector conformance suite rather than extracted from this integer model.)
  2. Schema-level MKKV v2 `layer_quant_id` (`1..=7`) wire-contract theorems:
     fail-closed bounds (`0` and `≥ 8`), non-MLA K-plane schema RoPE-safety, and `UInt64`
     non-overflow & compression bounds for asymmetric `layer_quant_id = 4` and 1-plane MLA
     `layer_quant_id ∈ {6, 7}` (`spec/MKKV-v2.md` §4.2, §4.3).

  Zero `sorry`, zero Mathlib, zero custom or compiler-trust axioms.
-/

import MongrelKV.WireBounds

namespace MongrelKV.WalshHadamard

open MongrelKV.Wire

/-! ## 1. Canonical Recursive Sylvester Walsh-Hadamard Transform (`H_{2^k}`) -/

private theorem pow2_succ (k : Nat) : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by
  rw [Nat.pow_succ]
  omega

private def loIdx {k : Nat} (j : Fin (2 ^ k)) : Fin (2 ^ (k + 1)) :=
  ⟨j.val, by have := j.isLt; have := pow2_succ k; omega⟩

private def hiIdx {k : Nat} (j : Fin (2 ^ k)) : Fin (2 ^ (k + 1)) :=
  ⟨j.val + 2 ^ k, by have := j.isLt; have := pow2_succ k; omega⟩

/-- Unnormalized Sylvester Walsh-Hadamard transform of order `2^k` over `Int`.
    In exact real arithmetic, the orthonormal transform is `(1 / √(2^k)) • wht k`;
    `whtIter_eq_wht` below proves exact algebraic equivalence with the iterative
    ascending-half-stride butterfly `h = 1, 2, ..., 2^(k-1)`. -/
def wht : (k : Nat) → (Fin (2 ^ k) → Int) → (Fin (2 ^ k) → Int)
  | 0, v => v
  | k + 1, v =>
    let a := wht k (fun j => v (loIdx j))
    let b := wht k (fun j => v (hiIdx j))
    fun i =>
      if h : i.val < 2 ^ k then
        a ⟨i.val, h⟩ + b ⟨i.val, h⟩
      else
        let j : Fin (2 ^ k) := ⟨i.val - 2 ^ k, by
          have := i.isLt
          have := pow2_succ k
          omega⟩
        a j - b j

/-- Theorem 5.1 (Additivity of `wht`): `wht k (u + v) = wht k u + wht k v`. -/
theorem wht_add : ∀ (k : Nat) (u v : Fin (2 ^ k) → Int) (i : Fin (2 ^ k)),
    wht k (fun j => u j + v j) i = wht k u i + wht k v i
  | 0, _, _, _ => rfl
  | k + 1, u, v, i => by
    simp only [wht]
    split
    · rw [wht_add k, wht_add k]
      omega
    · rw [wht_add k, wht_add k]
      omega

/-- Theorem 5.2 (Subtractivity of `wht`): `wht k (u - v) = wht k u - wht k v`. -/
theorem wht_sub : ∀ (k : Nat) (u v : Fin (2 ^ k) → Int) (i : Fin (2 ^ k)),
    wht k (fun j => u j - v j) i = wht k u i - wht k v i
  | 0, _, _, _ => rfl
  | k + 1, u, v, i => by
    simp only [wht]
    split
    · rw [wht_sub k, wht_sub k]
      omega
    · rw [wht_sub k, wht_sub k]
      omega

/-- Theorem 5.3 (Scalar homogeneity of `wht`): `wht k (c * v) = c * wht k v`. -/
theorem wht_smul : ∀ (k : Nat) (c : Int) (v : Fin (2 ^ k) → Int) (i : Fin (2 ^ k)),
    wht k (fun j => c * v j) i = c * wht k v i
  | 0, _, _, _ => rfl
  | k + 1, c, v, i => by
    simp only [wht]
    split
    · rw [wht_smul k, wht_smul k]
      exact (Int.mul_add c _ _).symm
    · rw [wht_smul k, wht_smul k]
      exact (Int.mul_sub c _ _).symm

private theorem wht_step_lo (k : Nat) (v : Fin (2 ^ (k + 1)) → Int) (j : Fin (2 ^ k)) :
    wht (k + 1) v (loIdx j) =
      wht k (fun m => v (loIdx m)) j + wht k (fun m => v (hiIdx m)) j := by
  simp only [wht, loIdx, j.isLt, dite_true]

private theorem wht_step_hi (k : Nat) (v : Fin (2 ^ (k + 1)) → Int) (j : Fin (2 ^ k)) :
    wht (k + 1) v (hiIdx j) =
      wht k (fun m => v (loIdx m)) j - wht k (fun m => v (hiIdx m)) j := by
  have hnot : ¬ (j.val + 2 ^ k < 2 ^ k) := by omega
  simp only [wht, hiIdx, hnot, dite_false]
  have hsub : (⟨j.val + 2 ^ k - 2 ^ k, by have := j.isLt; have := pow2_succ k; omega⟩ : Fin (2 ^ k)) = j := by
    apply Fin.ext
    dsimp
    omega
  rw [hsub]

/-- Theorem 5.4 (General Involutivity — `H_{2^k}² = I_{2^k}` for ALL `k : Nat`):
    Applying the unnormalized transform twice scales every coordinate by exactly `2^k`.
    Consequently the orthonormal transform `(1 / √(2^k)) • wht k` is strictly self-inverse
    (`FWHT⁻¹ = FWHT`) for all power-of-2 `head_dim` (`32, 64, 128, 256, 512, 1024, ...`). -/
theorem wht_involutive : ∀ (k : Nat) (v : Fin (2 ^ k) → Int) (i : Fin (2 ^ k)),
    wht k (wht k v) i = ((2 ^ k : Nat) : Int) * v i
  | 0, v, i => by
    simp [wht]
  | k + 1, v, i => by
    let lo : Fin (2 ^ k) → Int := fun m => v (loIdx m)
    let hi : Fin (2 ^ k) → Int := fun m => v (hiIdx m)
    have hlo_eq : (fun j : Fin (2 ^ k) => wht (k + 1) v (loIdx j)) =
        (fun j => wht k lo j + wht k hi j) := by
      funext j
      exact wht_step_lo k v j
    have hhi_eq : (fun j : Fin (2 ^ k) => wht (k + 1) v (hiIdx j)) =
        (fun j => wht k lo j - wht k hi j) := by
      funext j
      exact wht_step_hi k v j
    have hpow_int : ((2 ^ (k + 1) : Nat) : Int) = ((2 ^ k : Nat) : Int) + ((2 ^ k : Nat) : Int) := by
      rw [pow2_succ k, Int.natCast_add]
    by_cases h : i.val < 2 ^ k
    · have hi_lo : i = loIdx ⟨i.val, h⟩ := by
        apply Fin.ext
        rfl
      rw [hi_lo, wht_step_lo k (wht (k + 1) v) ⟨i.val, h⟩]
      rw [hlo_eq, hhi_eq, wht_add, wht_sub, wht_involutive k lo, wht_involutive k hi]
      rw [hpow_int, Int.add_mul]
      dsimp only [lo]
      omega
    · let j : Fin (2 ^ k) := ⟨i.val - 2 ^ k, by have := i.isLt; have := pow2_succ k; omega⟩
      have hi_hi : i = hiIdx j := by
        apply Fin.ext
        dsimp [hiIdx, j]
        omega
      rw [hi_hi, wht_step_hi k (wht (k + 1) v) j]
      rw [hlo_eq, hhi_eq, wht_add, wht_sub, wht_involutive k lo, wht_involutive k hi]
      rw [hpow_int, Int.add_mul]
      dsimp only [hi]
      omega

/-! ## 2. Inner-Product Orthogonality, Parseval Energy Preservation, and Symmetry -/

/-- Exact integer inner product `∑_{i=0}^{n-1} u(i) * v(i)` on `Fin n → Int`. -/
def dotSum : (n : Nat) → (Fin n → Int) → (Fin n → Int) → Int
  | 0, _, _ => 0
  | n + 1, u, v =>
    dotSum n (fun j => u ⟨j.val, by omega⟩) (fun j => v ⟨j.val, by omega⟩) +
      u ⟨n, by omega⟩ * v ⟨n, by omega⟩

private theorem dotSum_congr {n : Nat} (u₁ u₂ v₁ v₂ : Fin n → Int)
    (hu : ∀ i, u₁ i = u₂ i) (hv : ∀ i, v₁ i = v₂ i) :
    dotSum n u₁ v₁ = dotSum n u₂ v₂ := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [dotSum]
    rw [ih (fun j => u₁ ⟨j.val, by omega⟩) (fun j => u₂ ⟨j.val, by omega⟩)
           (fun j => v₁ ⟨j.val, by omega⟩) (fun j => v₂ ⟨j.val, by omega⟩)
           (fun j => hu _) (fun j => hv _),
        hu ⟨m, by omega⟩, hv ⟨m, by omega⟩]

private theorem dotSum_cast {m n : Nat} (h : m = n) (u v : Fin m → Int) :
    dotSum m u v = dotSum n (fun i => u ⟨i.val, h ▸ i.isLt⟩) (fun i => v ⟨i.val, h ▸ i.isLt⟩) := by
  subst h
  rfl

private theorem dotSum_split_add (a b : Nat) (u v : Fin (a + b) → Int) :
    dotSum (a + b) u v =
      dotSum a (fun j => u ⟨j.val, by omega⟩) (fun j => v ⟨j.val, by omega⟩) +
      dotSum b (fun j => u ⟨a + j.val, by omega⟩) (fun j => v ⟨a + j.val, by omega⟩) := by
  induction b with
  | zero =>
    change dotSum a u v = _
    simp only [dotSum, Int.add_zero]
    exact dotSum_congr _ _ _ _ (fun _ => rfl) (fun _ => rfl)
  | succ m ih =>
    have hL : dotSum (a + (m + 1)) u v =
        dotSum (a + m) (fun j => u ⟨j.val, by omega⟩) (fun j => v ⟨j.val, by omega⟩) +
        u ⟨a + m, by omega⟩ * v ⟨a + m, by omega⟩ := rfl
    have hR : dotSum (m + 1) (fun j => u ⟨a + j.val, by omega⟩) (fun j => v ⟨a + j.val, by omega⟩) =
        dotSum m (fun j => u ⟨a + j.val, by omega⟩) (fun j => v ⟨a + j.val, by omega⟩) +
        u ⟨a + m, by omega⟩ * v ⟨a + m, by omega⟩ := rfl
    rw [hL, hR, ih (fun j => u ⟨j.val, by omega⟩) (fun j => v ⟨j.val, by omega⟩)]
    dsimp only
    omega

private theorem dotSum_split_pow2 (k : Nat) (u v : Fin (2 ^ (k + 1)) → Int) :
    dotSum (2 ^ (k + 1)) u v =
      dotSum (2 ^ k) (fun j => u (loIdx j)) (fun j => v (loIdx j)) +
      dotSum (2 ^ k) (fun j => u (hiIdx j)) (fun j => v (hiIdx j)) := by
  rw [dotSum_cast (pow2_succ k) u v, dotSum_split_add (2 ^ k) (2 ^ k)]
  congr 1
  exact dotSum_congr _ _ _ _
    (fun j => by simp only [hiIdx]; congr 1; apply Fin.ext; dsimp; omega)
    (fun j => by simp only [hiIdx]; congr 1; apply Fin.ext; dsimp; omega)

private theorem dotSum_add_sub_parallelogram (n : Nat) (a b c d : Fin n → Int) :
    dotSum n (fun i => a i + b i) (fun i => c i + d i) +
      dotSum n (fun i => a i - b i) (fun i => c i - d i) =
      2 * (dotSum n a c + dotSum n b d) := by
  induction n with
  | zero => simp [dotSum]
  | succ m ih =>
    simp only [dotSum]
    have hprev := ih
      (fun j => a ⟨j.val, by omega⟩) (fun j => b ⟨j.val, by omega⟩)
      (fun j => c ⟨j.val, by omega⟩) (fun j => d ⟨j.val, by omega⟩)
    have hlast :
        (a ⟨m, by omega⟩ + b ⟨m, by omega⟩) * (c ⟨m, by omega⟩ + d ⟨m, by omega⟩) +
        (a ⟨m, by omega⟩ - b ⟨m, by omega⟩) * (c ⟨m, by omega⟩ - d ⟨m, by omega⟩) =
        2 * (a ⟨m, by omega⟩ * c ⟨m, by omega⟩ + b ⟨m, by omega⟩ * d ⟨m, by omega⟩) := by
      have h1 : (a ⟨m, by omega⟩ + b ⟨m, by omega⟩) * (c ⟨m, by omega⟩ + d ⟨m, by omega⟩) =
          a ⟨m, by omega⟩ * c ⟨m, by omega⟩ + a ⟨m, by omega⟩ * d ⟨m, by omega⟩ +
          (b ⟨m, by omega⟩ * c ⟨m, by omega⟩ + b ⟨m, by omega⟩ * d ⟨m, by omega⟩) := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have h2 : (a ⟨m, by omega⟩ - b ⟨m, by omega⟩) * (c ⟨m, by omega⟩ - d ⟨m, by omega⟩) =
          a ⟨m, by omega⟩ * c ⟨m, by omega⟩ - a ⟨m, by omega⟩ * d ⟨m, by omega⟩ -
          (b ⟨m, by omega⟩ * c ⟨m, by omega⟩ - b ⟨m, by omega⟩ * d ⟨m, by omega⟩) := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      rw [h1, h2]
      omega
    omega

private theorem dotSum_symm_step (n : Nat) (a b c d : Fin n → Int) :
    dotSum n (fun i => a i + b i) c + dotSum n (fun i => a i - b i) d =
      dotSum n a (fun i => c i + d i) + dotSum n b (fun i => c i - d i) := by
  induction n with
  | zero => simp [dotSum]
  | succ m ih =>
    simp only [dotSum]
    have hprev := ih
      (fun j => a ⟨j.val, by omega⟩) (fun j => b ⟨j.val, by omega⟩)
      (fun j => c ⟨j.val, by omega⟩) (fun j => d ⟨j.val, by omega⟩)
    have hlast :
        (a ⟨m, by omega⟩ + b ⟨m, by omega⟩) * c ⟨m, by omega⟩ +
        (a ⟨m, by omega⟩ - b ⟨m, by omega⟩) * d ⟨m, by omega⟩ =
        a ⟨m, by omega⟩ * (c ⟨m, by omega⟩ + d ⟨m, by omega⟩) +
        b ⟨m, by omega⟩ * (c ⟨m, by omega⟩ - d ⟨m, by omega⟩) := by
      rw [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
      omega
    omega

/-- Theorem 5.5 (General Orthogonality — `⟨H_{2^k} u, H_{2^k} v⟩ = ⟨u, v⟩` for ALL `k : Nat`):
    Inner products are preserved up to exact factor `2^k` by the unnormalized transform,
    proving exact orthogonality `H_{2^k}ᵀ H_{2^k} = I_{2^k}` after `1 / √(2^k)` scaling. -/
theorem wht_orthogonal_dot : ∀ (k : Nat) (u v : Fin (2 ^ k) → Int),
    dotSum (2 ^ k) (wht k u) (wht k v) = ((2 ^ k : Nat) : Int) * dotSum (2 ^ k) u v
  | 0, u, v => by
    simp [wht, dotSum]
  | k + 1, u, v => by
    rw [dotSum_split_pow2 k (wht (k + 1) u) (wht (k + 1) v),
        dotSum_split_pow2 k u v]
    let lu : Fin (2 ^ k) → Int := fun m => u (loIdx m)
    let hu : Fin (2 ^ k) → Int := fun m => u (hiIdx m)
    let lv : Fin (2 ^ k) → Int := fun m => v (loIdx m)
    let hv : Fin (2 ^ k) → Int := fun m => v (hiIdx m)
    have hlo : dotSum (2 ^ k) (fun j => wht (k + 1) u (loIdx j)) (fun j => wht (k + 1) v (loIdx j)) =
        dotSum (2 ^ k) (fun j => wht k lu j + wht k hu j) (fun j => wht k lv j + wht k hv j) :=
      dotSum_congr _ _ _ _ (fun j => wht_step_lo k u j) (fun j => wht_step_lo k v j)
    have hhi : dotSum (2 ^ k) (fun j => wht (k + 1) u (hiIdx j)) (fun j => wht (k + 1) v (hiIdx j)) =
        dotSum (2 ^ k) (fun j => wht k lu j - wht k hu j) (fun j => wht k lv j - wht k hv j) :=
      dotSum_congr _ _ _ _ (fun j => wht_step_hi k u j) (fun j => wht_step_hi k v j)
    rw [hlo, hhi, dotSum_add_sub_parallelogram,
        wht_orthogonal_dot k lu lv, wht_orthogonal_dot k hu hv]
    have hpow : ((2 ^ (k + 1) : Nat) : Int) = 2 * ((2 ^ k : Nat) : Int) := by
      have hp : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [pow2_succ k]; omega
      rw [hp, Int.natCast_mul]
      rfl
    rw [hpow, Int.mul_assoc, Int.mul_add, Int.mul_add]
    exact (Int.mul_add 2 _ _).symm

/-- Theorem 5.6 (Parseval Energy / L2-Norm Preservation):
    `‖H_{2^k} v‖₂² = ‖v‖₂²` (scaled by `2^k` in unnormalized integers). -/
theorem wht_energy_preservation (k : Nat) (v : Fin (2 ^ k) → Int) :
    dotSum (2 ^ k) (wht k v) (wht k v) = ((2 ^ k : Nat) : Int) * dotSum (2 ^ k) v v :=
  wht_orthogonal_dot k v v

/-- Theorem 5.7 (Symmetry — `H_{2^k}ᵀ = H_{2^k}` for ALL `k : Nat`):
    `⟨wht k u, v⟩ = ⟨u, wht k v⟩`. -/
theorem wht_symmetric : ∀ (k : Nat) (u v : Fin (2 ^ k) → Int),
    dotSum (2 ^ k) (wht k u) v = dotSum (2 ^ k) u (wht k v)
  | 0, u, v => by simp [wht]
  | k + 1, u, v => by
    rw [dotSum_split_pow2 k (wht (k + 1) u) v,
        dotSum_split_pow2 k u (wht (k + 1) v)]
    let lu : Fin (2 ^ k) → Int := fun m => u (loIdx m)
    let hu : Fin (2 ^ k) → Int := fun m => u (hiIdx m)
    let lv : Fin (2 ^ k) → Int := fun m => v (loIdx m)
    let hv : Fin (2 ^ k) → Int := fun m => v (hiIdx m)
    have hL1 : dotSum (2 ^ k) (fun j => wht (k + 1) u (loIdx j)) lv =
        dotSum (2 ^ k) (fun j => wht k lu j + wht k hu j) lv :=
      dotSum_congr _ _ _ _ (fun j => wht_step_lo k u j) (fun _ => rfl)
    have hL2 : dotSum (2 ^ k) (fun j => wht (k + 1) u (hiIdx j)) hv =
        dotSum (2 ^ k) (fun j => wht k lu j - wht k hu j) hv :=
      dotSum_congr _ _ _ _ (fun j => wht_step_hi k u j) (fun _ => rfl)
    have hR1 : dotSum (2 ^ k) lu (fun j => wht (k + 1) v (loIdx j)) =
        dotSum (2 ^ k) lu (fun j => wht k lv j + wht k hv j) :=
      dotSum_congr _ _ _ _ (fun _ => rfl) (fun j => wht_step_lo k v j)
    have hR2 : dotSum (2 ^ k) hu (fun j => wht (k + 1) v (hiIdx j)) =
        dotSum (2 ^ k) hu (fun j => wht k lv j - wht k hv j) :=
      dotSum_congr _ _ _ _ (fun _ => rfl) (fun j => wht_step_hi k v j)
    rw [hL1, hL2, hR1, hR2, dotSum_symm_step]
    have hA : dotSum (2 ^ k) (wht k lu) (fun j => lv j + hv j) =
        dotSum (2 ^ k) lu (fun j => wht k lv j + wht k hv j) := by
      rw [wht_symmetric k lu (fun j => lv j + hv j)]
      exact dotSum_congr _ _ _ _ (fun _ => rfl) (fun j => wht_add k lv hv j)
    have hB : dotSum (2 ^ k) (wht k hu) (fun j => lv j - hv j) =
        dotSum (2 ^ k) hu (fun j => wht k lv j - wht k hv j) := by
      rw [wht_symmetric k hu (fun j => lv j - hv j)]
      exact dotSum_congr _ _ _ _ (fun _ => rfl) (fun j => wht_sub k lv hv j)
    rw [hA, hB]

/-! ## 2b. Iterative Ascending-Half-Stride Butterfly Equivalence (`whtIter = wht`) -/

private theorem pow2_pos (n : Nat) : 0 < 2 ^ n :=
  Nat.pow_pos (by decide : 0 < 2)

private theorem pow2_dvd_pow2 {a b : Nat} (h : a ≤ b) : 2 ^ a ∣ 2 ^ b := by
  refine ⟨2 ^ (b - a), ?_⟩
  rw [← Nat.pow_add, Nat.add_sub_cancel' h]

private theorem add_half_lt_pow2 {k s x : Nat} (hs : s < k) (hx : x < 2 ^ k)
    (hbit : (x / 2 ^ s) % 2 = 0) : x + 2 ^ s < 2 ^ k := by
  have hpow : 2 ^ (s + 1) ∣ 2 ^ k := pow2_dvd_pow2 hs
  rcases hpow with ⟨q, hq⟩
  have hstep : 2 ^ (s + 1) = 2 * 2 ^ s := by rw [Nat.pow_succ]; omega
  have hpos : 0 < 2 ^ s := pow2_pos s
  have hq' : 2 ^ k = (2 * q) * 2 ^ s := by
    rw [hq, hstep, Nat.mul_right_comm]
  have hlt : x / 2 ^ s < 2 * q := by
    rw [hq'] at hx
    exact (Nat.div_lt_iff_lt_mul hpos).2 hx
  have hdiv2 : x / 2 ^ s + 2 ≤ 2 * q := by omega
  have hrem : x % 2 ^ s < 2 ^ s := Nat.mod_lt x hpos
  have hdecomp : x = (x / 2 ^ s) * 2 ^ s + x % 2 ^ s := (Nat.div_add_mod' x (2 ^ s)).symm
  have hmul : (x / 2 ^ s + 2) * 2 ^ s ≤ (2 * q) * 2 ^ s := Nat.mul_le_mul_right (2 ^ s) hdiv2
  have hmul2 : (x / 2 ^ s) * 2 ^ s + 2 ^ s + 2 ^ s ≤ 2 ^ k := by
    rw [hq']
    have heq : (x / 2 ^ s + 2) * 2 ^ s = (x / 2 ^ s) * 2 ^ s + 2 ^ s + 2 ^ s := by
      rw [Nat.add_mul, Nat.mul_comm 2 (2 ^ s)]; omega
    omega
  omega

private theorem sub_half_ge {s x : Nat} (hbit : (x / 2 ^ s) % 2 ≠ 0) : 2 ^ s ≤ x := by
  have hne : x / 2 ^ s ≠ 0 := by
    intro h0
    rw [h0] at hbit
    exact hbit rfl
  have hge1 : 1 ≤ x / 2 ^ s := Nat.pos_of_ne_zero hne
  calc 2 ^ s = 1 * 2 ^ s := (Nat.one_mul _).symm
    _ ≤ (x / 2 ^ s) * 2 ^ s := Nat.mul_le_mul_right _ hge1
    _ ≤ x := Nat.div_mul_le_self x (2 ^ s)

/-- One stage of the iterative ascending-half-stride Sylvester butterfly at stride `h = 2^s`:
    for each `base = 0, 2h, ...` and `j < h`, replaces `(v[base+j], v[base+j+h])` with
    `(v[base+j] + v[base+j+h], v[base+j] - v[base+j+h])`. -/
def whtStage (k s : Nat) (hs : s < k) (v : Fin (2 ^ k) → Int) : Fin (2 ^ k) → Int :=
  fun i =>
    if hbit : (i.val / 2 ^ s) % 2 = 0 then
      v i + v ⟨i.val + 2 ^ s, add_half_lt_pow2 hs i.isLt hbit⟩
    else
      v ⟨i.val - 2 ^ s, Nat.lt_of_le_of_lt (Nat.sub_le i.val (2 ^ s)) i.isLt⟩ - v i

/-- First `m` ascending stages (`s = 0, 1, ..., m - 1`) of the iterative butterfly. -/
def whtIterSteps (k : Nat) : (m : Nat) → (m ≤ k) → (Fin (2 ^ k) → Int) → (Fin (2 ^ k) → Int)
  | 0, _, v => v
  | m + 1, hm, v => whtStage k m (by omega) (whtIterSteps k m (by omega) v)

/-- Complete `k`-stage iterative ascending-half-stride Walsh-Hadamard transform (`h = 1, 2, ..., 2^(k-1)`),
    matching the exact butterfly loop structure of `c/mongrelkv.h`, `rust/src/mkkv.rs`, and `python/mongrelkv/mkkv.py`. -/
def whtIter (k : Nat) (v : Fin (2 ^ k) → Int) : Fin (2 ^ k) → Int :=
  whtIterSteps k k (Nat.le_refl k) v

private theorem hi_bit_eq {k s : Nat} (hs : s < k) (x : Nat) :
    ((x + 2 ^ k) / 2 ^ s) % 2 = (x / 2 ^ s) % 2 := by
  have hpos : 0 < 2 ^ s := pow2_pos s
  have hpow : 2 ^ k = 2 ^ s * 2 ^ (k - s) := by
    rw [← Nat.pow_add, Nat.add_sub_cancel' (Nat.le_of_lt hs)]
  have hdiv : (x + 2 ^ k) / 2 ^ s = x / 2 ^ s + 2 ^ (k - s) := by
    rw [hpow, Nat.mul_comm (2 ^ s) (2 ^ (k - s)), Nat.add_mul_div_right _ _ hpos]
  have heven : 2 ^ (k - s) % 2 = 0 := by
    have hk : k - s = (k - s - 1) + 1 := by omega
    rw [hk, Nat.pow_succ]
    omega
  rw [hdiv]
  omega

private theorem whtIterSteps_lo (k : Nat) : ∀ (m : Nat) (hm : m ≤ k)
    (v : Fin (2 ^ (k + 1)) → Int) (j : Fin (2 ^ k)),
    whtIterSteps (k + 1) m (by omega) v (loIdx j) =
      whtIterSteps k m hm (fun t => v (loIdx t)) j
  | 0, _, _, _ => rfl
  | m + 1, hm, v, j => by
    have hmk : m < k := by omega
    dsimp only [whtIterSteps, whtStage, loIdx]
    by_cases hbit : (j.val / 2 ^ m) % 2 = 0
    · rw [dite_eq_left hbit, dite_eq_left hbit]
      have h1 := whtIterSteps_lo k m (by omega) v j
      have h2 := whtIterSteps_lo k m (by omega) v ⟨j.val + 2 ^ m, add_half_lt_pow2 hmk j.isLt hbit⟩
      dsimp only [loIdx] at h1 h2
      rw [h1, h2]
    · rw [dite_eq_right hbit, dite_eq_right hbit]
      have h1 := whtIterSteps_lo k m (by omega) v ⟨j.val - 2 ^ m, Nat.lt_of_le_of_lt (Nat.sub_le j.val (2 ^ m)) j.isLt⟩
      have h2 := whtIterSteps_lo k m (by omega) v j
      dsimp only [loIdx] at h1 h2
      rw [h1, h2]

private theorem whtIterSteps_hi (k : Nat) : ∀ (m : Nat) (hm : m ≤ k)
    (v : Fin (2 ^ (k + 1)) → Int) (j : Fin (2 ^ k)),
    whtIterSteps (k + 1) m (by omega) v (hiIdx j) =
      whtIterSteps k m hm (fun t => v (hiIdx t)) j
  | 0, _, _, _ => rfl
  | m + 1, hm, v, j => by
    have hmk : m < k := by omega
    have hbit_eq : ((j.val + 2 ^ k) / 2 ^ m) % 2 = (j.val / 2 ^ m) % 2 := hi_bit_eq hmk j.val
    dsimp only [whtIterSteps, whtStage, hiIdx]
    by_cases hbit : (j.val / 2 ^ m) % 2 = 0
    · have hbit2 : ((j.val + 2 ^ k) / 2 ^ m) % 2 = 0 := by rw [hbit_eq]; exact hbit
      rw [dite_eq_left hbit2, dite_eq_left hbit]
      have h1 := whtIterSteps_hi k m (by omega) v j
      have h2 := whtIterSteps_hi k m (by omega) v ⟨j.val + 2 ^ m, add_half_lt_pow2 hmk j.isLt hbit⟩
      dsimp only [hiIdx] at h1 h2
      have hidx : (⟨j.val + 2 ^ k + 2 ^ m, add_half_lt_pow2 (by omega) (hiIdx j).isLt hbit2⟩ : Fin (2 ^ (k + 1))) =
          ⟨j.val + 2 ^ m + 2 ^ k, by have := add_half_lt_pow2 hmk j.isLt hbit; have := pow2_succ k; omega⟩ := by
        apply Fin.ext; dsimp; omega
      rw [hidx, h1, h2]
    · have hbit2 : ¬ (((j.val + 2 ^ k) / 2 ^ m) % 2 = 0) := by rw [hbit_eq]; exact hbit
      rw [dite_eq_right hbit2, dite_eq_right hbit]
      have hge : 2 ^ m ≤ j.val := sub_half_ge hbit
      have h1 := whtIterSteps_hi k m (by omega) v ⟨j.val - 2 ^ m, Nat.lt_of_le_of_lt (Nat.sub_le j.val (2 ^ m)) j.isLt⟩
      have h2 := whtIterSteps_hi k m (by omega) v j
      dsimp only [hiIdx] at h1 h2
      have hidx : (⟨j.val + 2 ^ k - 2 ^ m, Nat.lt_of_le_of_lt (Nat.sub_le (j.val + 2 ^ k) (2 ^ m)) (hiIdx j).isLt⟩ : Fin (2 ^ (k + 1))) =
          ⟨j.val - 2 ^ m + 2 ^ k, by have := Nat.lt_of_le_of_lt (Nat.sub_le j.val (2 ^ m)) j.isLt; have := pow2_succ k; omega⟩ := by
        apply Fin.ext; dsimp; omega
      rw [hidx, h1, h2]

/-- Theorem 5.7b (Iterative Ascending-Half-Stride Butterfly Equivalence):
    For ALL `k : Nat`, `v : Fin (2^k) → Int`, and `i : Fin (2^k)`, the `k`-stage iterative
    ascending-stride butterfly `whtIter k v` (`h = 1, 2, ..., 2^(k-1)`) produces the EXACT
    same output as the recursive Sylvester definition `wht k v`, transferring involutivity,
    orthogonality, Parseval scaling, and symmetry directly to the iterative loop. -/
theorem whtIter_eq_wht : ∀ (k : Nat) (v : Fin (2 ^ k) → Int) (i : Fin (2 ^ k)),
    whtIter k v i = wht k v i
  | 0, _, _ => rfl
  | k + 1, v, i => by
    unfold whtIter
    simp only [whtIterSteps, whtStage, wht]
    by_cases hlt : i.val < 2 ^ k
    · have hbit : (i.val / 2 ^ k) % 2 = 0 := by
        rw [Nat.div_eq_of_lt hlt]
      simp only [hlt, hbit, dite_true]
      let j : Fin (2 ^ k) := ⟨i.val, hlt⟩
      have h1 : whtIterSteps (k + 1) k (by omega) v i =
          wht k (fun m => v (loIdx m)) j := by
        have hlo : i = loIdx j := by apply Fin.ext; rfl
        calc whtIterSteps (k + 1) k (by omega) v i
            = whtIterSteps (k + 1) k (by omega) v (loIdx j) := congrArg _ hlo
          _ = whtIterSteps k k (Nat.le_refl k) (fun m => v (loIdx m)) j :=
              whtIterSteps_lo k k (Nat.le_refl k) v j
          _ = wht k (fun m => v (loIdx m)) j :=
              whtIter_eq_wht k (fun m => v (loIdx m)) j
      have h2 : whtIterSteps (k + 1) k (by omega) v ⟨i.val + 2 ^ k, add_half_lt_pow2 (Nat.lt_succ_self k) i.isLt hbit⟩ =
          wht k (fun m => v (hiIdx m)) j := by
        have hhi : (⟨i.val + 2 ^ k, add_half_lt_pow2 (Nat.lt_succ_self k) i.isLt hbit⟩ : Fin (2 ^ (k + 1))) =
            hiIdx j := by apply Fin.ext; rfl
        calc whtIterSteps (k + 1) k (by omega) v ⟨i.val + 2 ^ k, add_half_lt_pow2 (Nat.lt_succ_self k) i.isLt hbit⟩
            = whtIterSteps (k + 1) k (by omega) v (hiIdx j) := congrArg _ hhi
          _ = whtIterSteps k k (Nat.le_refl k) (fun m => v (hiIdx m)) j :=
              whtIterSteps_hi k k (Nat.le_refl k) v j
          _ = wht k (fun m => v (hiIdx m)) j :=
              whtIter_eq_wht k (fun m => v (hiIdx m)) j
      rw [h1, h2]
    · have hpos : 0 < 2 ^ k := pow2_pos k
      have hlt2 : i.val < 2 ^ k + 2 ^ k := by have := i.isLt; have := pow2_succ k; omega
      have hdiv1 : i.val / 2 ^ k = 1 := by
        have hsub : i.val - 2 ^ k < 2 ^ k := by omega
        have hge : 2 ^ k ≤ i.val := by omega
        rw [Nat.div_eq_sub_div hpos hge, Nat.div_eq_of_lt hsub]
      have hbit : ¬ ((i.val / 2 ^ k) % 2 = 0) := by rw [hdiv1]; decide
      simp only [hlt, hbit, dite_false]
      let j : Fin (2 ^ k) := ⟨i.val - 2 ^ k, by omega⟩
      have h1 : whtIterSteps (k + 1) k (by omega) v ⟨i.val - 2 ^ k, Nat.lt_of_le_of_lt (Nat.sub_le i.val (2 ^ k)) i.isLt⟩ =
          wht k (fun m => v (loIdx m)) j := by
        have hlo : (⟨i.val - 2 ^ k, Nat.lt_of_le_of_lt (Nat.sub_le i.val (2 ^ k)) i.isLt⟩ : Fin (2 ^ (k + 1))) = loIdx j := by
          apply Fin.ext; rfl
        calc whtIterSteps (k + 1) k (by omega) v ⟨i.val - 2 ^ k, Nat.lt_of_le_of_lt (Nat.sub_le i.val (2 ^ k)) i.isLt⟩
            = whtIterSteps (k + 1) k (by omega) v (loIdx j) := congrArg _ hlo
          _ = whtIterSteps k k (Nat.le_refl k) (fun m => v (loIdx m)) j :=
              whtIterSteps_lo k k (Nat.le_refl k) v j
          _ = wht k (fun m => v (loIdx m)) j :=
              whtIter_eq_wht k (fun m => v (loIdx m)) j
      have h2 : whtIterSteps (k + 1) k (by omega) v i =
          wht k (fun m => v (hiIdx m)) j := by
        have hhi : i = hiIdx j := by apply Fin.ext; dsimp [hiIdx, j]; omega
        calc whtIterSteps (k + 1) k (by omega) v i
            = whtIterSteps (k + 1) k (by omega) v (hiIdx j) := congrArg _ hhi
          _ = whtIterSteps k k (Nat.le_refl k) (fun m => v (hiIdx m)) j :=
              whtIterSteps_hi k k (Nat.le_refl k) v j
          _ = wht k (fun m => v (hiIdx m)) j :=
              whtIter_eq_wht k (fun m => v (hiIdx m)) j
      rw [h1, h2]

/-! ## 3. DeepSeek MLA Block-FWHT (`H_512 ⊕ I_64` on `head_dim = 576`) -/

/-- Unnormalized block-diagonal MLA transform `H_512 ⊕ I_64` on `Fin 576 → Int`
    (`layer_quant_id = 7`, `mla_int4_g32_fwht_b512`): applies `wht 9` (`2^9 = 512`)
    to compressed `c_KV` coordinates `[0..512)` and leaves decoupled RoPE `k_pe`
    coordinates `[512..576)` strictly identical. -/
def blockWht576 (v : Fin 576 → Int) : Fin 576 → Int :=
  fun i =>
    if h : i.val < 512 then
      wht 9 (fun j => v ⟨j.val, by have := j.isLt; omega⟩) ⟨i.val, by change i.val < 2 ^ 9; omega⟩
    else
      v i

/-- Theorem 5.8 (MLA RoPE-Tail Exact Invariance):
    Every coordinate in the 64-dim decoupled RoPE tail `[512..576)` is untouched by
    `blockWht576`, guaranteeing zero interference with position rebasing. -/
theorem blockWht576_rope_tail_invariant (v : Fin 576 → Int) (i : Fin 576) (h : 512 ≤ i.val) :
    blockWht576 v i = v i := by
  have hnot : ¬ (i.val < 512) := by omega
  simp [blockWht576, hnot]

/-- Theorem 5.9 (MLA `c_KV` Prefix Involutivity):
    On the compressed `c_KV` prefix `[0..512)`, applying `blockWht576` twice scales
    every coordinate by exactly `512` (so orthonormal `(H_512 ⊕ I_64)² = I_576`). -/
theorem blockWht576_ckv_involutive (v : Fin 576 → Int) (i : Fin 576) (h : i.val < 512) :
    blockWht576 (blockWht576 v) i = 512 * v i := by
  simp only [blockWht576, h, dite_true]
  have hfn : (fun j : Fin (2 ^ 9) =>
      if h' : j.val < 512 then
        wht 9 (fun m => v ⟨m.val, by have := m.isLt; omega⟩) ⟨j.val, by change j.val < 2 ^ 9; omega⟩
      else
        v ⟨j.val, by have := j.isLt; omega⟩) =
      wht 9 (fun m => v ⟨m.val, by have := m.isLt; omega⟩) := by
    funext j
    have hj : j.val < 512 := by have := j.isLt; omega
    simp [hj]
  rw [hfn, wht_involutive 9]
  rfl

/-- Theorem 5.10 (Full MLA Block-FWHT `H_512 ⊕ I_64` Combined Involutivity):
    For all `i : Fin 576`, `(H_512 ⊕ I_64)²` acts as `512 × id` on `[0..512)`
    and `1 × id` on `[512..576)`. -/
theorem blockWht576_full_involutive (v : Fin 576 → Int) (i : Fin 576) :
    (i.val < 512 → blockWht576 (blockWht576 v) i = 512 * v i) ∧
    (512 ≤ i.val → blockWht576 (blockWht576 v) i = v i) := by
  refine ⟨fun h => blockWht576_ckv_involutive v i h, fun h => ?_⟩
  rw [blockWht576_rope_tail_invariant _ i h, blockWht576_rope_tail_invariant v i h]

/-! ## 4. Schema-Level MKKV v2 `layer_quant_id` (1..=7) Wire Contract & Bounds

    NOTE: The 4 theorems below certify the normative MKKV v2 wire specification
    tables and `UInt64` byte-length formulas (`spec/MKKV-v2.md` §4.2, §4.3);
    they are schema-level proofs, distinct from runtime codec implementation
    verification (which is covered by the 68-vector cross-language conformance suite). -/

/-- Normative MKKV v2 `layer_quant_id` validity predicate (`1..=7`; `0` and `≥ 8` fail closed). -/
def isValidV2LayerQuant (id : Nat) : Bool :=
  1 ≤ id && id ≤ 7

/-- Normative MKKV `scope_id` validity (`0..=9`; `9 = generic_mla`). -/
def isValidScope (scope : Nat) : Bool :=
  scope ≤ 9

def isMlaScope (scope : Nat) : Bool :=
  scope == 9

/-- Whether a v2 `layer_quant_id` applies FWHT to the K plane (`6 = mla_int4_g32_fwht`,
    `7 = mla_int4_g32_fwht_b512`). -/
def kPlaneUsesFwht (id : Nat) : Bool :=
  id == 6 || id == 7

/-- Normative `(scope_id, layer_quant_id)` compatibility contract (`spec/MKKV-v2.md` §4.3):
    - `1, 2, 3` (`bf16`, `int8_g32`, `int4_g32`): valid for all scopes `0..=9`.
    - `4, 5` (`k_int8_v_int4_g32_fwht`, `k_int4_v_int4_g32_fwht`): valid ONLY for non-MLA `0..=8`.
    - `6, 7` (`mla_int4_g32_fwht`, `mla_int4_g32_fwht_b512`): valid ONLY for MLA `scope_id = 9`. -/
def isValidScopeQuant (scope id : Nat) : Bool :=
  if !isValidScope scope || !isValidV2LayerQuant id then
    false
  else if id == 4 || id == 5 then
    !isMlaScope scope
  else if id == 6 || id == 7 then
    isMlaScope scope
  else
    true

/-- Theorem 5.11 (MKKV v2 `layer_quant_id` fail-closed boundary):
    `0` and all values `≥ 8` are strictly rejected by `isValidV2LayerQuant` and
    `isValidScopeQuant`. -/
theorem v2LayerQuant_fail_closed (scope id : Nat) :
    isValidV2LayerQuant 0 = false ∧
    (8 ≤ id → isValidV2LayerQuant id = false) ∧
    (id = 0 ∨ 8 ≤ id → isValidScopeQuant scope id = false) := by
  refine ⟨by decide, ?_, ?_⟩
  · intro h
    unfold isValidV2LayerQuant
    simp [show ¬ (id ≤ 7) by omega]
  · intro h
    unfold isValidScopeQuant isValidV2LayerQuant
    rcases h with rfl | h8
    · simp
    · simp [show ¬ (id ≤ 7) by omega]

/-- Theorem 5.12 (Wire-Schema RoPE-Rebase Safety for Non-MLA Scopes):
    For EVERY valid `(scope_id, layer_quant_id)` pair on a non-MLA scope (`scope_id ∈ 0..=8`),
    the K plane is NEVER FWHT-rotated (`kPlaneUsesFwht id = false`). Only RoPE-free V planes
    are rotated on scopes `0..=8`, keeping K 100% RoPE-rebase-safe by schema construction. -/
theorem nonMla_k_never_fwht_rotated (scope id : Nat)
    (hvalid : isValidScopeQuant scope id = true)
    (hnonmla : isMlaScope scope = false) :
    kPlaneUsesFwht id = false := by
  unfold isValidScopeQuant at hvalid
  unfold kPlaneUsesFwht
  by_cases h67 : (id == 6 || id == 7) = true
  · simp only [Bool.or_eq_true, beq_iff_eq] at h67
    rcases h67 with rfl | rfl <;> simp [isValidScope, isValidV2LayerQuant, hnonmla] at hvalid
  · simpa using h67

/-- Exact wire byte payload for `layer_quant_id = 4` (`k_int8_v_int4_g32_fwht`):
    K plane `int8_g32` (`32 B` data + `2 B` scale = `34 B`/group) plus
    V plane `int4_g32` (`16 B` data + `2 B` scale = `18 B`/group) = `52 B`/group. -/
def kInt8VInt4FwhtWireBytes (n_elems : Nat) : Nat :=
  numGroups n_elems * 32 + numGroups n_elems * 16 +
  numGroups n_elems * 2 + numGroups n_elems * 2

/-- Theorem 5.13 (Asymmetric `k_int8_v_int4_g32_fwht` UInt64 non-overflow & compression bound):
    Whenever `n_elems % 32 = 0` and expanded FP32 K+V size `n_elems * 8 ≤ max_decoded_bytes`
    with `max_decoded_bytes ≤ HARD_MAX_DECODED_BYTES` (16 GiB):
    (a) Exact wire payload equals `numGroups n_elems * 52`.
    (b) Wire payload strictly fits inside `UInt64` (no overflow).
    (c) Wire payload is strictly `≤ max_decoded_bytes` (exact `52 / 256 = 13 / 64` of FP32). -/
theorem kInt8VInt4Fwht_wire_bounds_u64
    (n_elems max_decoded_bytes : Nat)
    (hcap : max_decoded_bytes ≤ HARD_MAX_DECODED_BYTES)
    (hbound : n_elems * 8 ≤ max_decoded_bytes)
    (hdiv : n_elems % 32 = 0) :
    kInt8VInt4FwhtWireBytes n_elems = numGroups n_elems * 52 ∧
    kInt8VInt4FwhtWireBytes n_elems < U64_MOD ∧
    kInt8VInt4FwhtWireBytes n_elems ≤ max_decoded_bytes := by
  unfold kInt8VInt4FwhtWireBytes numGroups HARD_MAX_DECODED_BYTES U64_MOD at *
  omega

/-- Theorem 5.14 (1-Plane MLA FWHT `layer_quant_id ∈ {6, 7}` UInt64 non-overflow & compression bound):
    For both `mla_int4_g32_fwht` (`head_dim = 2^k ≥ 32`) and `mla_int4_g32_fwht_b512` (`head_dim = 576`),
    V is empty (`0 B`) and K uses `18 B`/group. Whenever `n_elems % 32 = 0` and expanded 1-plane
    FP32 size `n_elems * 4 ≤ max_decoded_bytes ≤ HARD_MAX_DECODED_BYTES` (16 GiB),
    `int4PayloadBytes n_elems = numGroups n_elems * 18 < U64_MOD` and
    `int4PayloadBytes n_elems ≤ max_decoded_bytes` (exact `18 / 128 = 9 / 64` of FP32). -/
theorem mlaFwht_wire_bounds_u64
    (n_elems max_decoded_bytes : Nat)
    (hcap : max_decoded_bytes ≤ HARD_MAX_DECODED_BYTES)
    (hbound : n_elems * 4 ≤ max_decoded_bytes)
    (hdiv : n_elems % 32 = 0) :
    int4PayloadBytes n_elems = numGroups n_elems * 18 ∧
    int4PayloadBytes n_elems < U64_MOD ∧
    int4PayloadBytes n_elems ≤ max_decoded_bytes := by
  have h1 := int4PayloadBytes_eq_mul_18 n_elems
  have h2 := int4PayloadBytes_no_overflow_u64 n_elems max_decoded_bytes hcap hbound
  exact ⟨h1, h2.2.2.2.2.1, h2.2.2.2.2.2.2 hdiv⟩

end MongrelKV.WalshHadamard
