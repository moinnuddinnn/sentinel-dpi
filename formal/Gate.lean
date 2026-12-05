inductive Outcome where
  | permit | review | deny | hold
  deriving DecidableEq

def gate (valid fresh needsReview : Bool) : Outcome :=
  if !valid then .deny else if !fresh then .hold
  else if needsReview then .review else .permit

theorem permit_requires_checks (v f r : Bool) (h : gate v f r = .permit) :
    v = true ∧ f = true ∧ r = false := by
  cases v <;> cases f <;> cases r <;> simp_all [gate]

