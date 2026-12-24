"""Deterministic linear solve for evidence-backed engineering dimensions."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction


ABS_TOLERANCE = 0.001  # millimetres or degrees, independent of the source hit-test tolerance
MAX_COMPONENT = 180


def _subtract(left, right, factor):
    for key, value in right.items():
        updated = left.get(key, 0) - factor * value
        if updated:
            left[key] = updated
        else:
            left.pop(key, None)


def _component(keys, equations):
    basis = {}
    for equation in equations:
        if equation["op"] != "eq":
            continue
        row = {key: Fraction(str(value)) for key, value in equation["terms"].items() if value}
        rhs = Fraction(str(equation["value"]))
        sources = {equation["id"]}
        for pivot, (previous, bound, prior_sources) in sorted(basis.items()):
            factor = row.get(pivot, 0)
            if factor:
                _subtract(row, previous, factor)
                rhs -= factor * bound
                sources.update(prior_sources)
        if row:
            pivot = min(row)
            divisor = row[pivot]
            basis[pivot] = ({k: v / divisor for k, v in row.items()}, rhs / divisor, sources)

    free = sorted(set(keys) - basis.keys())
    expressions = {key: (Fraction(0), {key: Fraction(1)}, set()) for key in free}
    for pivot, (row, rhs, sources) in sorted(basis.items(), reverse=True):
        coeffs = {}
        sources = set(sources)
        for other, factor in row.items():
            if other == pivot:
                continue
            other_value, other_coeffs, other_sources = expressions[other]
            rhs -= factor * other_value
            _subtract(coeffs, other_coeffs, factor)
            sources.update(other_sources)
        expressions[pivot] = (rhs, coeffs, sources)

    residuals = []
    for equation in equations:
        remaining = {}
        residual = -Fraction(str(equation["value"]))
        compared = {equation["id"]}
        for key, factor in equation["terms"].items():
            constant, coeffs, sources = expressions[key]
            residual += factor * constant
            _subtract(remaining, coeffs, -factor)
            compared.update(sources)
        output = {"constraint_id": equation["id"], "residual": None, "status": "undetermined",
                  "related_constraint_ids": sorted(compared)}
        if not remaining:
            error = float(residual)
            violated = (abs(error) if equation["op"] == "eq" else -error) > ABS_TOLERANCE
            output.update(residual=error, status="conflict" if violated else "satisfied")
        residuals.append(output)
    return expressions, free, residuals


def solve(variables: dict, equations: list[dict]) -> dict:
    groups = {key: key for key in variables}

    def root(key):
        while groups[key] != key:
            key = groups[key]
        return key

    for equation in equations:
        names = list(equation["terms"])
        first = root(names[0])
        for name in names[1:]:
            groups[root(name)] = first
    buckets = defaultdict(list)
    by_group = defaultdict(list)
    for key in variables:
        buckets[root(key)].append(key)
    for equation in equations:
        by_group[root(next(iter(equation["terms"])))].append(equation)

    values, residuals, issues = [], [], []
    dof = 0
    unknown_rank = False
    for representative, keys in buckets.items():
        if len(keys) > MAX_COMPONENT:
            unknown_rank = True
            issues.append({"kind": "solver_limit", "variable_ids": sorted(keys), "message": "连通尺寸链过大，未执行求解。"})
            values.extend({**variables[key], "id": key, "value": None, "status": "unsolved", "constraint_ids": []}
                          for key in sorted(keys))
            continue
        expressions, free, component_residuals = _component(keys, by_group[representative])
        residuals.extend(component_residuals)
        conflicts = [row for row in component_residuals if row["status"] == "conflict"]
        if conflicts:
            unknown_rank = True
            issues.append({"kind": "constraint_conflict", "variable_ids": sorted(keys),
                           "constraint_ids": sorted({source for row in conflicts for source in row["related_constraint_ids"]}),
                           "message": "同一尺寸链中的标注或显式输入互相矛盾。"})
        else:
            dof += len(free)
        for key, (constant, coefficients, sources) in sorted(expressions.items()):
            determined = not coefficients and not conflicts
            status = "conflict" if conflicts else "determined" if determined else "free"
            value = {**variables[key], "id": key, "value": float(constant) if determined else None,
                     "status": status, "constraint_ids": sorted(sources)}
            if status == "free":
                value["free_variables"] = sorted(coefficients)
            values.append(value)
    return {"values": values, "residuals": residuals, "issues": issues,
            "remaining_dof": None if unknown_rank else dof, "absolute_tolerance": ABS_TOLERANCE}
