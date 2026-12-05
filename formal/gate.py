"""Abstract Z3 obligations corresponding to the online decision order."""

from z3 import And, Bools, Not, Real, Solver, sat, unsat

scope, active, strong, credential, trusted, budget, policy, fresh, abstain = Bools(
    "scope active strong credential trusted budget policy fresh abstain"
)
risk = Real("risk")
permit = And(
    scope,
    active,
    strong,
    credential,
    trusted,
    budget,
    policy,
    fresh,
    Not(abstain),
    risk < 0.3,
)
for fact in [scope, active, strong, credential, trusted, budget, policy, fresh]:
    solver = Solver()
    solver.set(timeout=5000)
    solver.add(permit, Not(fact))
    assert solver.check() == unsat, str(fact)
    print("UNSAT", fact)
solver = Solver()
solver.add(permit)
assert solver.check() == sat
solver = Solver()
solver.add(risk < 0.3, Not(active))
assert solver.check() == sat
print("SAT: the risk-only comparator permits a revoked mandate in this model.")
