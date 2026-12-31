import Std

namespace V3

/-! ### Ternary quantisation -/

def clamp (x : Int) : Int := max (-1) (min 1 x)

@[simp] theorem clamp_idem (x : Int) : clamp (clamp x) = clamp x := by
  unfold clamp
  omega

theorem zero_lt_one_rat : (0 : Rat) < 1 := by
  rw [Rat.lt_iff]
  decide

def nearestEven (x : Rat) : Int :=
  let f := x.floor
  let r := x - (f : Rat)
  if 2 * r < 1 then f
  else if 1 < 2 * r then f + 1
  else if f % 2 = 0 then f else f + 1

theorem nearestEven_int (z : Int) : nearestEven (z : Rat) = z := by
  simp only [nearestEven, Rat.floor_intCast]
  rw [Rat.sub_self, Rat.mul_zero, ite_eq_left zero_lt_one_rat]

def code (x : Rat) : Int := clamp (nearestEven x)

theorem code_int (z : Int) : code (z : Rat) = clamp z := by
  simp [code, nearestEven_int]

theorem code_idem (x : Rat) : code ((code x : Int) : Rat) = code x := by
  rw [code_int]
  exact clamp_idem (nearestEven x)

def dequant (s : Rat) (q : Int) : Rat := s * (q : Rat)

theorem dequant_zero_scale (q : Int) : dequant 0 q = 0 := by
  simp [dequant, Rat.zero_mul]

/-! ### Masked softmax -/

def maskedSum : List (Bool × Rat) → Rat
  | [] => 0
  | (b, x) :: t => (if b then x else 0) + maskedSum t

theorem maskedSum_all_false (xs : List Rat) :
    maskedSum (xs.map (fun x => (false, x))) = 0 := by
  induction xs with
  | nil => simp [maskedSum]
  | cons x t ih => simp [maskedSum, ih, Rat.zero_add]

def Defined (den : Rat) : Prop := den ≠ 0

theorem all_masked_undefined (xs : List Rat) :
    ¬ Defined (maskedSum (xs.map (fun x => (false, x)))) := by
  unfold Defined
  rw [maskedSum_all_false]
  exact fun h => h rfl

/-! ## RMSNorm -/

/-- One scalar row of RMSNorm, given the positive denominator `s`. -/
def rmsRow (x s w : Rat) : Rat := x / s * w

/-- A zero row normalises to zero. -/
theorem rms_zero (s w : Rat) : rmsRow 0 s w = 0 := by
  rw [rmsRow, Rat.div_def]
  simp [Rat.zero_mul]

/-! ## KDA recurrence -/

def Mat (n m : Nat) := Fin n → Fin m → Rat

def outer {n m : Nat} (k : Fin n → Rat) (v : Fin m → Rat) : Mat n m :=
  fun i j => k i * v j

def hom {n m : Nat} (a : Rat) (S : Mat n m) : Mat n m :=
  fun i j => a * S i j

def step {n m : Nat} (a : Rat) (k : Fin n → Rat) (v : Fin m → Rat)
    (S : Mat n m) : Mat n m :=
  fun i j => a * S i j + k i * v j

theorem hom_add {n m : Nat} (a : Rat) (S1 S2 : Mat n m) :
    hom a (fun i j => S1 i j + S2 i j) =
      fun i j => hom a S1 i j + hom a S2 i j := by
  funext i j
  simp [hom, Rat.mul_add]

theorem step_add {n m : Nat} (a : Rat) (k : Fin n → Rat) (v : Fin m → Rat)
    (S1 S2 : Mat n m) :
    step a k v (fun i j => S1 i j + S2 i j) =
      fun i j => step a k v S1 i j + hom a S2 i j := by
  funext i j
  simp [step, hom, Rat.mul_add, Rat.add_assoc, Rat.add_left_comm, Rat.add_comm]

end V3

#print axioms V3.code_idem
#print axioms V3.dequant_zero_scale
#print axioms V3.all_masked_undefined
#print axioms V3.rms_zero
#print axioms V3.hom_add
#print axioms V3.step_add
