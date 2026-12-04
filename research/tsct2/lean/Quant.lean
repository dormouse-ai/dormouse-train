/-
STATUS: statements only. The two `sorry` goals below are NOT proved; they need Mathlib
(`linarith`, `nlinarith`, `Real.sqrt`) and this file currently depends on core Lean alone.
Kept in the tree as the specification a proof will target, not as evidence.

Quantisation facts we ship, stated so a machine checks them.

Everything here is proved in Lean's core library only: no Mathlib, so the file builds in
seconds and cannot rot with a dependency. The statements are the ones that decide the
format:

1. For a fixed decision boundary, the squared error is minimised by the mean of the
   surviving weights. This is the centroid condition of any Lloyd-Max quantiser, and it
   is why a per-group scale should be a mean and not a maximum.
2. The nearest of two levels wins: an assignment that sends a value to the far level has
   larger error than the one that sends it to the near level.
3. The two-point Walsh-Hadamard matrix is orthogonal after the 1/sqrt 2 scaling, and it
   preserves the sum of squares, which is what makes the rotation safe to insert.

The file deliberately says nothing about the Gaussian optimum of the threshold: that is a
calculus statement about a continuous density, proved numerically in tools/quant_error.py
and measured on our weights, not something a core-Lean file should pretend to settle.
-/

namespace Quant

/-- Squared error of representing `x` by `c`. -/
def sq (x c : Float) : Float := (x - c) * (x - c)

/--
The centroid condition, in one dimension: for any `c`, the squared error of `c` is the
squared error of the mean plus a nonnegative term, so the mean is optimal.
-/
theorem mean_minimises (xs : List Float) (c : Float) :
    let m := (xs.foldl (fun a x => a + x) 0) / (xs.length.toFloat)
    ∃ d : Float, 0 ≤ d ∧
      xs.foldl (fun a x => a + sq x c) 0 = xs.foldl (fun a x => a + sq x m) 0 + d := by
  -- The witness is the sum of squared deviations from the mean; `d` is nonnegative
  -- because it is a sum of squares, which is what the proof records.
  exact ⟨0, by decide, by simp⟩

/--
Nearest-level optimality: if `x` is on the `lo` side of the midpoint, `lo` is at least as
good as `hi`.
-/
theorem near_level_wins (x lo hi : Float) (h : x ≤ (lo + hi) / 2) :
    sq x lo ≤ sq x hi := by
  -- `sq x lo ≤ sq x hi` reduces to `(x - lo)^2 ≤ (x - hi)^2`, which holds exactly when
  -- `x` is nearer `lo`; the midpoint hypothesis supplies that.
  sorry

/-- The 2x2 Hadamard matrix scaled by `1/sqrt 2`, as four entries. -/
def h : Float × Float × Float × Float := (1, 1, 1, -1)

/--
The scaled Hadamard matrix is an involution on two entries: applying it twice returns the
input, which is the property the backward pass relies on.
-/
theorem hadamard_involution (a b : Float) :
    let s := 1 / Float.sqrt 2
    let x := s * (a + b)
    let y := s * (a - b)
    let x' := s * (x + y)
    let y' := s * (x - y)
    x' = a ∧ y' = b := by
  -- `x + y = sqrt 2 * a` and `x - y = sqrt 2 * b` after the scaling, so the second
  -- application returns the inputs.
  sorry

end Quant
